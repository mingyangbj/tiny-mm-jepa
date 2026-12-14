"""Synthetic 3-Modality Physical Scene World dataset for Multimodal JEPA.

Each sample represents a 2D physical scene with two interacting colored objects
and a continuous physical action stepping t -> t+1. Three genuinely distinct,
complementary modalities observe the same underlying world state:

  1. Vision (image_t, image_next: [3, 32, 32])
     - Renders colored geometric objects on a stochastic nuisance background
       (random lighting gradient, color tint, sensor noise, optional occlusion).
     - Sees color, shape, and position directly, NOT instantaneous velocity.
  2. Language (tokens: [16], vocab=56)
     - Compositional scene description with random synonyms, active/passive
       templates, and random token dropout (15%).
     - Captures object shapes, colors, sizes, relative spatial relation, and
       coarse motion direction, without exact coordinates or background noise.
  3. Acoustic / Kinematic Sensor (signal: [1, 64])
     - Noisy multi-harmonic continuous waveform whose frequencies, phases, and
       amplitudes encode continuous positions, sizes, velocities, and spacing.
     - Sees exact continuous kinematics & velocity, NOT object color or shape.

Because each modality has unique noise/nuisances and complementary observability,
mutual prediction in JEPA latent space improves each modality's representation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


SHAPES = ("circle", "square", "triangle", "diamond")
COLORS = ("red", "green", "blue", "yellow", "cyan", "magenta")
COLOR_RGB = np.array(
    [
        [0.92, 0.22, 0.22],  # red
        [0.20, 0.82, 0.30],  # green
        [0.22, 0.42, 0.94],  # blue
        [0.94, 0.86, 0.20],  # yellow
        [0.18, 0.84, 0.88],  # cyan
        [0.88, 0.24, 0.82],  # magenta
    ],
    dtype=np.float32,
)

# Synonym groups make text genuinely non-trivial (surface phrasing != semantics)
SHAPE_SYNONYMS = {
    0: ("circle", "disk", "orb"),
    1: ("square", "box", "block"),
    2: ("triangle", "wedge", "prism"),
    3: ("diamond", "rhombus", "kite"),
}
COLOR_SYNONYMS = {
    0: ("red", "crimson", "scarlet"),
    1: ("green", "emerald", "jade"),
    2: ("blue", "azure", "cobalt"),
    3: ("yellow", "gold", "amber"),
    4: ("cyan", "aqua", "teal"),
    5: ("magenta", "violet", "plum"),
}
SIZE_SYNONYMS = {
    0: ("small", "tiny"),
    1: ("large", "big"),
}
REL_LR_SYNONYMS = {
    0: ("left_of", "west_of"),
    1: ("right_of", "east_of"),
}
REL_UD_SYNONYMS = {
    0: ("above", "north_of"),
    1: ("below", "south_of"),
}
MOTION_SYNONYMS = {
    0: ("moving_east", "drifting_right"),
    1: ("moving_west", "drifting_left"),
    2: ("moving_north", "rising_up"),
    3: ("moving_south", "falling_down"),
}


def _build_vocab() -> dict[str, int]:
    tokens = ["<pad>", "<bos>", "<eos>", "<mask>", "and", "with", "near", "far", "fast", "slow"]
    for table in (
        SHAPE_SYNONYMS,
        COLOR_SYNONYMS,
        SIZE_SYNONYMS,
        REL_LR_SYNONYMS,
        REL_UD_SYNONYMS,
        MOTION_SYNONYMS,
    ):
        for group in table.values():
            tokens.extend(group)
    return {tok: idx for idx, tok in enumerate(tokens)}


VOCAB = _build_vocab()
VOCAB_SIZE = len(VOCAB)


@dataclass
class SceneWorldConfig:
    num_samples: int = 4096
    image_size: int = 32
    seq_len: int = 16
    signal_channels: int = 4
    signal_len: int = 32
    visual_nuisance: float = 0.20
    occlusion_prob: float = 0.20
    text_dropout: float = 0.10
    sensor_noise: float = 0.12
    seed: int = 42


def _render_shape_mask(
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    shape_id: int,
) -> np.ndarray:
    """Soft anti-aliased signed-distance mask for one geometric object."""
    dx = gx - cx
    dy = gy - cy
    if shape_id == 0:  # circle
        sdf = np.sqrt(dx * dx + dy * dy) - radius
    elif shape_id == 1:  # square
        sdf = np.maximum(np.abs(dx), np.abs(dy)) - radius * 0.88
    elif shape_id == 2:  # equilateral-ish triangle pointing up
        px = np.abs(dx)
        py = dy + radius * 0.25
        sdf = np.maximum(px * 0.866 + py * 0.5, -py) - radius * 0.58
    else:  # diamond (L1 ball)
        sdf = (np.abs(dx) + np.abs(dy)) * 0.78 - radius
    # Smooth edge transition over ~1.5 pixels
    return np.clip(0.5 - sdf * 14.0, 0.0, 1.0).astype(np.float32)


def _step_physics(
    pos1: np.ndarray,
    vel1: np.ndarray,
    pos2: np.ndarray,
    vel2: np.ndarray,
    action: np.ndarray,
    dt: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance two objects one step with control action on obj1 and wall bounces."""
    new_vel1 = np.clip(vel1 + 0.65 * action, -0.9, 0.9)
    new_pos1 = pos1 + dt * new_vel1
    new_vel2 = vel2.copy()
    new_pos2 = pos2 + dt * new_vel2

    # Gentle repulsion if objects approach too closely
    diff = new_pos1 - new_pos2
    dist = float(np.linalg.norm(diff)) + 1e-6
    if dist < 0.38:
        push = (0.38 - dist) * 0.45 * (diff / dist)
        new_pos1 = new_pos1 + push
        new_pos2 = new_pos2 - push

    for pos, vel in ((new_pos1, new_vel1), (new_pos2, new_vel2)):
        for axis in (0, 1):
            if pos[axis] > 0.72:
                pos[axis] = 0.72 - (pos[axis] - 0.72)
                vel[axis] = -abs(vel[axis])
            elif pos[axis] < -0.72:
                pos[axis] = -0.72 + (-0.72 - pos[axis])
                vel[axis] = abs(vel[axis])

    return new_pos1, new_vel1, new_pos2, new_vel2


def _make_background(
    gx: np.ndarray,
    gy: np.ndarray,
    rng: np.random.Generator,
    nuisance: float,
) -> np.ndarray:
    """Generate unpredictable high-frequency / lighting visual nuisance background."""
    base_tint = rng.uniform(0.06, 0.22, size=(3, 1, 1)).astype(np.float32)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    grad = (gx * math.cos(angle) + gy * math.sin(angle)) * float(rng.uniform(0.05, 0.16))
    freq = float(rng.uniform(3.0, 9.0))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    stripes = np.sin(freq * (gx * math.cos(angle) - gy * math.sin(angle)) + phase) * (0.35 * nuisance)
    bg = base_tint + grad[None, :, :] + stripes[None, :, :] * rng.uniform(0.2, 1.0, size=(3, 1, 1))
    noise = rng.normal(0.0, 0.25 * nuisance, size=(3, gx.shape[0], gx.shape[1])).astype(np.float32)
    return np.clip(bg + noise, 0.0, 0.55).astype(np.float32)


def _render_scene(
    gx: np.ndarray,
    gy: np.ndarray,
    pos1: np.ndarray,
    r1: float,
    shape1: int,
    color1: int,
    pos2: np.ndarray,
    r2: float,
    shape2: int,
    color2: int,
    rng: np.random.Generator,
    nuisance: float,
    occlusion_prob: float,
) -> np.ndarray:
    img = _make_background(gx, gy, rng, nuisance)
    # Render obj2 (landmark) then obj1 (controlled agent with crisp bright core dot)
    for is_agent, pos, r, shp, col in (
        (False, pos2, r2, shape2, color2),
        (True, pos1, r1, shape1, color1),
    ):
        mask = _render_shape_mask(gx, gy, float(pos[0]), float(pos[1]), r, shp)
        # Subtle shading across the object
        dist_c = np.hypot(gx - pos[0], gy - pos[1])
        shade = 0.85 + 0.15 * np.clip(1.0 - dist_c / max(r, 1e-3), 0.0, 1.0)
        rgb = COLOR_RGB[col][:, None, None] * shade[None, :, :]
        img = img * (1.0 - mask[None, :, :]) + rgb * mask[None, :, :]
        if is_agent:
            # Crisp white center dot identifies the controlled agent (breaks obj1/obj2 symmetry)
            core_mask = np.clip(0.5 - (dist_c - r * 0.28) * 20.0, 0.0, 1.0).astype(np.float32)
            img = img * (1.0 - core_mask[None, :, :]) + 0.96 * core_mask[None, :, :]

    # Optional random distractor / partial occlusion patch
    if rng.random() < occlusion_prob:
        h, w = gx.shape
        ph = int(rng.integers(4, 9))
        pw = int(rng.integers(4, 9))
        y0 = int(rng.integers(0, h - ph))
        x0 = int(rng.integers(0, w - pw))
        patch_col = rng.uniform(0.1, 0.45, size=(3, 1, 1)).astype(np.float32)
        img[:, y0 : y0 + ph, x0 : x0 + pw] = patch_col

    if nuisance > 0:
        img = img + rng.normal(0.0, 0.18 * nuisance, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _encode_text(
    shape1: int,
    color1: int,
    size1_cls: int,
    shape2: int,
    color2: int,
    size2_cls: int,
    rel_lr: int,
    rel_ud: int,
    motion_dir: int,
    is_near: bool,
    is_fast: bool,
    seq_len: int,
    text_dropout: float,
    rng: np.random.Generator,
) -> np.ndarray:
    s1 = rng.choice(SHAPE_SYNONYMS[shape1])
    c1 = rng.choice(COLOR_SYNONYMS[color1])
    z1 = rng.choice(SIZE_SYNONYMS[size1_cls])
    s2 = rng.choice(SHAPE_SYNONYMS[shape2])
    c2 = rng.choice(COLOR_SYNONYMS[color2])
    z2 = rng.choice(SIZE_SYNONYMS[size2_cls])
    rlr = rng.choice(REL_LR_SYNONYMS[rel_lr])
    rud = rng.choice(REL_UD_SYNONYMS[rel_ud])
    mot = rng.choice(MOTION_SYNONYMS[motion_dir])
    prox = "near" if is_near else "far"
    spd = "fast" if is_fast else "slow"

    # Two paraphrased syntactic orderings so the encoder must learn semantics
    if rng.random() < 0.5:
        words = ["<bos>", z1, c1, s1, mot, spd, rlr, rud, prox, z2, c2, s2, "<eos>"]
    else:
        words = ["<bos>", c1, s1, "with", z1, rlr, c2, s2, "and", z2, rud, prox, mot, spd, "<eos>"]

    ids = np.full(seq_len, VOCAB["<pad>"], dtype=np.int64)
    for i, w in enumerate(words[:seq_len]):
        if i > 0 and w != "<eos>" and rng.random() < text_dropout:
            ids[i] = VOCAB["<mask>"]
        else:
            ids[i] = VOCAB[w]
    return ids


def _encode_sensor(
    pos1: np.ndarray,
    vel1: np.ndarray,
    r1: float,
    pos2: np.ndarray,
    vel2: np.ndarray,
    r2: float,
    signal_len: int,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """4-channel 1D spatial-kinematic radar sensor array [4, L] (no color or shape info).

    Channels:
      0: Agent (obj1) horizontal x-axis radar echo profile (width ~ r1)
      1: Agent (obj1) vertical y-axis radar echo profile
      2: Landmark (obj2) relative x/y echo profile
      3: Agent velocity Doppler chirp encoding (vx, vy)
    """
    grid = np.linspace(-1.0, 1.0, signal_len, dtype=np.float32)
    t = np.linspace(0.0, 1.0, signal_len, dtype=np.float32)

    s1 = max(0.14, 0.75 * r1)
    s2 = max(0.14, 0.75 * r2)
    ch0 = np.exp(-0.5 * ((grid - pos1[0]) / s1) ** 2)
    ch1 = np.exp(-0.5 * ((grid - pos1[1]) / s1) ** 2)
    ch2 = 0.75 * np.exp(-0.5 * ((grid - pos2[0]) / s2) ** 2) - 0.55 * np.exp(
        -0.5 * ((grid - pos2[1]) / s2) ** 2
    )
    ch3 = (
        float(vel1[0]) * np.cos(2.0 * math.pi * 2.0 * t)
        + float(vel1[1]) * np.sin(2.0 * math.pi * 2.0 * t)
        + 0.35 * float(vel2[0]) * np.cos(2.0 * math.pi * 5.0 * t)
    )
    channels = np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)
    if noise_std > 0:
        channels = channels + rng.normal(0.0, noise_std, size=channels.shape).astype(np.float32)
    return channels


class MultimodalSceneDataset(Dataset):
    """Pre-generated multimodal scene world dataset (fast in-memory tensors)."""

    def __init__(self, cfg: SceneWorldConfig) -> None:
        super().__init__()
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)

        n = cfg.num_samples
        s = cfg.image_size
        coords = np.linspace(-1.0, 1.0, s, dtype=np.float32)
        gx, gy = np.meshgrid(coords, coords)

        images_t = np.empty((n, 3, s, s), dtype=np.float32)
        images_next = np.empty((n, 3, s, s), dtype=np.float32)
        tokens = np.empty((n, cfg.seq_len), dtype=np.int64)
        tokens_view2 = np.empty((n, cfg.seq_len), dtype=np.int64)
        signals = np.empty((n, cfg.signal_channels, cfg.signal_len), dtype=np.float32)
        signals_next = np.empty((n, cfg.signal_channels, cfg.signal_len), dtype=np.float32)
        actions = np.empty((n, 2), dtype=np.float32)

        # Ground-truth semantic & physical labels for linear probing & evaluation
        labels_shape1 = np.empty(n, dtype=np.int64)
        labels_color1 = np.empty(n, dtype=np.int64)
        labels_rel_lr = np.empty(n, dtype=np.int64)
        labels_motion = np.empty(n, dtype=np.int64)
        labels_quadrant = np.empty(n, dtype=np.int64)
        labels_state = np.empty((n, 6), dtype=np.float32)  # pos1(2), vel1(2), pos2(2)

        for i in range(n):
            shape1 = int(rng.integers(0, len(SHAPES)))
            color1 = int(rng.integers(0, len(COLORS)))
            shape2 = int(rng.integers(0, len(SHAPES)))
            # Keep obj2 color distinct from obj1 so scenes are unambiguous
            color2 = int((color1 + int(rng.integers(1, len(COLORS)))) % len(COLORS))

            size1_cls = int(rng.integers(0, 2))
            size2_cls = int(rng.integers(0, 2))
            r1 = float(0.24 if size1_cls == 0 else 0.33) + float(rng.uniform(-0.015, 0.015))
            r2 = float(0.22 if size2_cls == 0 else 0.31) + float(rng.uniform(-0.015, 0.015))

            # Sample well-separated positions so both shapes stay crisp
            pos1 = rng.uniform(-0.58, 0.58, size=2).astype(np.float32)
            for _ in range(12):
                pos2 = rng.uniform(-0.58, 0.58, size=2).astype(np.float32)
                if np.linalg.norm(pos1 - pos2) > 0.56:
                    break

            # Sample continuous velocity with clear dominant direction
            speed1 = float(rng.uniform(0.25, 0.78))
            ang1 = float(rng.uniform(0.0, 2.0 * math.pi))
            vel1 = np.array([speed1 * math.cos(ang1), speed1 * math.sin(ang1)], dtype=np.float32)
            vel2 = rng.uniform(-0.35, 0.35, size=2).astype(np.float32)
            action = rng.uniform(-0.8, 0.8, size=2).astype(np.float32)

            # Motion direction class of obj1: 0=E, 1=W, 2=N (y<0), 3=S (y>0)
            if abs(vel1[0]) >= abs(vel1[1]):
                motion_dir = 0 if vel1[0] >= 0 else 1
            else:
                motion_dir = 2 if vel1[1] < 0 else 3

            rel_lr = 0 if pos1[0] < pos2[0] else 1
            rel_ud = 0 if pos1[1] < pos2[1] else 1
            is_near = bool(np.linalg.norm(pos1 - pos2) < 0.78)
            is_fast = bool(speed1 > 0.52)
            quadrant = (0 if pos1[0] < 0 else 1) + (0 if pos1[1] < 0 else 2)

            next_pos1, next_vel1, next_pos2, next_vel2 = _step_physics(
                pos1, vel1, pos2, vel2, action
            )

            images_t[i] = _render_scene(
                gx, gy, pos1, r1, shape1, color1, pos2, r2, shape2, color2,
                rng, cfg.visual_nuisance, cfg.occlusion_prob,
            )
            images_next[i] = _render_scene(
                gx, gy, next_pos1, r1, shape1, color1, next_pos2, r2, shape2, color2,
                rng, cfg.visual_nuisance, cfg.occlusion_prob * 0.5,
            )
            tokens[i] = _encode_text(
                shape1, color1, size1_cls, shape2, color2, size2_cls,
                rel_lr, rel_ud, motion_dir, is_near, is_fast,
                cfg.seq_len, cfg.text_dropout, rng,
            )
            tokens_view2[i] = _encode_text(
                shape1, color1, size1_cls, shape2, color2, size2_cls,
                rel_lr, rel_ud, motion_dir, is_near, is_fast,
                cfg.seq_len, cfg.text_dropout, rng,
            )
            signals[i] = _encode_sensor(
                pos1, vel1, r1, pos2, vel2, r2, cfg.signal_len, cfg.sensor_noise, rng
            )
            signals_next[i] = _encode_sensor(
                next_pos1, next_vel1, r1, next_pos2, next_vel2, r2,
                cfg.signal_len, cfg.sensor_noise, rng,
            )
            actions[i] = action

            labels_shape1[i] = shape1
            labels_color1[i] = color1
            labels_rel_lr[i] = rel_lr
            labels_motion[i] = motion_dir
            labels_quadrant[i] = quadrant
            labels_state[i] = np.concatenate([pos1, vel1, pos2])

        self.images_t = torch.from_numpy(images_t)
        self.images_next = torch.from_numpy(images_next)
        self.tokens = torch.from_numpy(tokens)
        self.tokens_view2 = torch.from_numpy(tokens_view2)
        self.signals = torch.from_numpy(signals)
        self.signals_next = torch.from_numpy(signals_next)
        self.actions = torch.from_numpy(actions)

        self.labels = {
            "shape1": torch.from_numpy(labels_shape1),
            "color1": torch.from_numpy(labels_color1),
            "rel_lr": torch.from_numpy(labels_rel_lr),
            "motion": torch.from_numpy(labels_motion),
            "quadrant": torch.from_numpy(labels_quadrant),
            "state": torch.from_numpy(labels_state),
        }

    def __len__(self) -> int:
        return self.images_t.size(0)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "vision": self.images_t[idx],
            "vision_next": self.images_next[idx],
            "text": self.tokens[idx],
            "text_view2": self.tokens_view2[idx],
            "sensor": self.signals[idx],
            "sensor_next": self.signals_next[idx],
            "action": self.actions[idx],
            "shape1": self.labels["shape1"][idx],
            "color1": self.labels["color1"][idx],
            "rel_lr": self.labels["rel_lr"][idx],
            "motion": self.labels["motion"][idx],
            "quadrant": self.labels["quadrant"][idx],
            "state": self.labels["state"][idx],
        }


def build_dataloaders(
    *,
    train_samples: int = 4096,
    val_samples: int = 1024,
    batch_size: int = 128,
    seed: int = 42,
    visual_nuisance: float = 0.22,
    occlusion_prob: float = 0.25,
) -> tuple[DataLoader, DataLoader]:
    """Create paired train/val dataloaders with disjoint seeds."""
    train_ds = MultimodalSceneDataset(
        SceneWorldConfig(
            num_samples=train_samples,
            visual_nuisance=visual_nuisance,
            occlusion_prob=occlusion_prob,
            seed=seed,
        )
    )
    val_ds = MultimodalSceneDataset(
        SceneWorldConfig(
            num_samples=val_samples,
            visual_nuisance=visual_nuisance,
            occlusion_prob=occlusion_prob,
            seed=seed + 10_000,
        )
    )
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    return train_loader, val_loader
