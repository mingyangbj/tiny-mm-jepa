#!/usr/bin/env python3
"""Render a polished 1080x1920 (9:16) vertical demo video for tiny-mm-jepa.

Designed with strict mobile full-screen safe zones for Xiaohongshu / Douyin /
WeChat Channels on tall 19.5:9–20:9 phones:
  - Top safe clearance   : y >= 216 px (below OS status bar + back/share buttons)
  - Bottom safe clearance: y <= 1525 px (above author avatar, title, caption & action bar)
  - Side safe clearance  : x in [84, 996] px (protected from 20:9 cover-crop)

Produces BOTH:
  - outputs/demo_video.mp4        (with synced Chinese TTS narration + subtitles)
  - outputs/demo_video_silent.mp4 (subtitle-only version for custom voiceover / BGM)
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mm_jepa.data import (
    COLOR_SYNONYMS,
    MOTION_SYNONYMS,
    REL_LR_SYNONYMS,
    SHAPE_SYNONYMS,
    _encode_sensor,
    _render_scene,
    _step_physics,
)

# Output video dimensions (9:16 vertical)
W, H = 1080, 1920
FPS = 30

# Logical safe content canvas (1080 x 1550) mapped cleanly into (x=84..996, y=216..1525)
CW, CH = 1080, 1550
SAFE_X = 84
SAFE_Y = 216
SAFE_W = W - 2 * SAFE_X  # 912
SAFE_H = int(round(CH * (SAFE_W / CW)))  # 1309 -> bottom at y=1525 (395px bottom clearance!)

# Clean modern dark-slate palette
BG_TOP = np.array([10, 15, 30], dtype=np.float32)
BG_BOT = np.array([18, 28, 48], dtype=np.float32)
CARD_BG = (22, 32, 54, 240)
CARD_BORDER = (48, 65, 98, 255)
TEXT_MAIN = (241, 245, 249, 255)
TEXT_MUTED = (148, 163, 184, 255)
ACCENT_GREEN = (16, 185, 129, 255)
ACCENT_BLUE = (56, 189, 248, 255)
ACCENT_AMBER = (245, 158, 11, 255)
ACCENT_RED = (244, 63, 94, 255)
ACCENT_PURPLE = (167, 139, 250, 255)


SCENES = [
    {
        "id": "intro",
        "tag": "01 / 实测结论",
        "subtitle_lines": [
            "我相信浙大孙俊涵的方向，因为我照着他开源的 SADL，",
            "真用代码跑通了防坍塌、跨模态互学和 12 倍小规模扩展！",
        ],
        "narration": (
            "我相信浙大孙俊涵的方向！因为我照着他之前开源的SADL代码，"
            "真在自己电脑上用代码跑通了JEPA防表征坍塌、三模态互学和十二倍小规模Scaling！"
            "虽然他最新的《真正的智能》还没开源，我做的只是轻量小实验，"
            "但实测结果非常惊艳，下面直接看数据和过程。"
        ),
    },
    {
        "id": "world",
        "tag": "02 / 轻量三模态实验环境",
        "subtitle_lines": [
            "视觉带背景噪声，文本不含坐标，雷达不含颜色形状；",
            "不做像素和 Token 重建，统一在隐空间互相预测。",
        ],
        "narration": (
            "为了验证跨模态互学，我搭了个玩具级三模态物理环境："
            "视觉带随机背景噪声和遮挡，文本只给同义词描述不含坐标，"
            "雷达传感器能看到位置速度却看不到颜色。"
            "三者不用像素重建，统一在隐空间互相预测。"
        ),
    },
    {
        "id": "collapse",
        "tag": "03 / 实测一：SADL 防表征坍塌",
        "subtitle_lines": [
            "仅用 SIGReg 时编码器近九成能量塌缩到共享均值；",
            "按作者方案加上 SADL（零额外参数），有效秩涨了 3.65 倍。",
        ],
        "narration": (
            "第一个实测很有意思：在激进学习率下，只用投影端SIGReg时，"
            "投影输出看似正常，但编码器里其实有将近九成能量塌缩到了共享均值上。"
            "照着作者的SADL加上供需单侧约束，零额外参数，有效秩直接涨了三点六倍，确实管用。"
        ),
    },
    {
        "id": "mutual",
        "tag": "04 / 实测二：跨模态互学与踩坑复盘",
        "subtitle_lines": [
            "补齐各模态去噪预测后，三模态互学把视觉空间精度",
            "从 69.7% 提升到 96.9%，连续坐标 R 方几乎翻倍。",
        ],
        "narration": (
            "第二个实测是跨模态互学。最初踩了个坑，传感器没加时序去噪时，"
            "会把输入噪声塞进隐空间拖累视觉；补上各自模态内去噪后，"
            "视觉的空间关系精度直接从百分之七十涨到九十七，坐标R方翻了将近一倍。"
        ),
    },
    {
        "id": "scaling",
        "tag": "05 / 小规模 Scaling 与谦虚说明",
        "subtitle_lines": [
            "只是合成小世界里的入门验证，远算不上「真正的智能」；",
            "代码和实验已开源，期待原作者新论文，欢迎指正交流。",
        ],
        "narration": (
            "最后测了下小规模扩展，从五十万到六百万参数都没坍塌。"
            "当然，这只是合成小世界里的入门验证，远远算不上真正的智能，"
            "离大模型还差得远。代码和实验我都开源了，一起期待孙俊涵同学的新论文，也欢迎大家批评指正。"
        ),
    },
    {
        "id": "github",
        "tag": "06 / 开源代码参考",
        "subtitle_lines": [
            "完整的实验代码与单元测试都已经整理开源，",
            "感兴趣的朋友可以参考交流，欢迎多提宝贵建议！",
        ],
        "narration": (
            "完整的实验代码和单元测试都已经整理开源了，"
            "感兴趣的朋友可以一起交流，欢迎在评论区多提宝贵建议！"
        ),
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]
        if bold
        else ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Light.ttc"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in FONT_CACHE:
        FONT_CACHE[key] = _load_font(size, bold=bold)
    return FONT_CACHE[key]


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_background() -> Image.Image:
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    grad = BG_TOP[None, None, :] * (1.0 - y) + BG_BOT[None, None, :] * y
    arr = np.broadcast_to(grad, (H, W, 3)).astype(np.uint8).copy()
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((-180, -80, 620, 720), fill=(16, 185, 129, 18))
    draw.ellipse((520, 1080, 1320, 1880), fill=(56, 189, 248, 16))
    return img


BASE_BG = make_background()


def compose_in_safe_zone(content_rgba: Image.Image) -> Image.Image:
    """Scale logical (CW x CH) UI layer cleanly into the mobile safe zone on BASE_BG."""
    frame = BASE_BG.copy()
    scaled = content_rgba.resize((SAFE_W, SAFE_H), Image.Resampling.LANCZOS)
    frame.paste(scaled, (SAFE_X, SAFE_Y), scaled)
    return frame


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, ...] = CARD_BG,
    outline: tuple[int, ...] = CARD_BORDER,
    radius: int = 24,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def new_scene_canvas(
    tag: str,
    subtitle_lines: list[str],
    global_progress: float,
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Create transparent (CW x CH) logical safe canvas with header, progress bar, and subtitles."""
    canvas = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Subtle rounded progress track at top of safe zone (always visible below phone header)
    draw.rounded_rectangle((28, 0, CW - 28, 8), radius=4, fill=(30, 41, 59, 200))
    fill_w = max(8, int((CW - 56) * global_progress))
    draw.rounded_rectangle((28, 0, 28 + fill_w, 8), radius=4, fill=ACCENT_GREEN)

    # Top pill tag
    f_tag = get_font(28, bold=True)
    tw = draw.textbbox((0, 0), tag, font=f_tag)[2]
    draw.rounded_rectangle(
        (28, 24, 28 + tw + 44, 80),
        radius=28,
        fill=(16, 185, 129, 34),
        outline=(16, 185, 129, 150),
        width=2,
    )
    draw.text((50, 38), tag, font=f_tag, fill=ACCENT_GREEN)

    # Top-right subtle badge (no external platform name to stay XHS-friendly)
    f_badge = get_font(25, bold=False)
    badge_txt = "tiny-mm-jepa · 学习复现"
    bw = draw.textbbox((0, 0), badge_txt, font=f_badge)[2]
    draw.text((CW - 28 - bw, 39), badge_txt, font=f_badge, fill=TEXT_MUTED)

    # Bottom subtitle box inside safe zone (ends well above XHS author/caption bar!)
    sub_box = (16, 1362, CW - 16, 1544)
    draw.rounded_rectangle(
        sub_box,
        radius=24,
        fill=(8, 12, 24, 222),
        outline=(71, 85, 105, 155),
        width=2,
    )
    f_sub = get_font(35, bold=True)
    y_cur = 1394
    for line in subtitle_lines:
        lw = draw.textbbox((0, 0), line, font=f_sub)[2]
        draw.text(((CW - lw) // 2, y_cur), line, font=f_sub, fill=TEXT_MAIN)
        y_cur += 58

    return canvas, draw


# ---------------------------------------------------------------------------
# Scene Renderers (all authored in logical 1080 x 1550 safe coordinates)
# ---------------------------------------------------------------------------

def render_scene_intro(p: float, global_p: float, meta: dict[str, Any]) -> Image.Image:
    """Instant full-visibility hook scene from frame 0 (no fade-in delay)."""
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    lines = [
        ("我相信浙大孙俊涵", ACCENT_GREEN, 78, True),
        ("因为我用代码跑通了", TEXT_MAIN, 64, True),
        ("SADL 防坍塌 + 跨模态互学", ACCENT_BLUE, 54, True),
        ("+ 12 倍小规模 Scaling", ACCENT_AMBER, 56, True),
    ]
    y = 114
    for text, color, sz, bold in lines:
        font = get_font(sz, bold=bold)
        tw = draw.textbbox((0, 0), text, font=font)[2]
        draw.text(((CW - tw) // 2, y), text, font=font, fill=color)
        y += sz + 26

    # 3 instant KPI cards with subtle border pulse
    pulse = 175 + int(60 * (0.5 + 0.5 * math.sin(p * 4.0 * math.pi)))
    kpis = [
        ("SADL 防坍塌", "有效秩 3.65×", "13.6 → 49.7", ACCENT_GREEN),
        ("三模态互学", "空间 +27.2%", "69.7% → 96.9%", ACCENT_BLUE),
        ("12× 小扩展", "全程零坍塌", "Pos R^2 = 0.95", ACCENT_AMBER),
    ]
    cw = 324
    gap = 26
    sx = 28
    ky = 492
    for hd, big, sub, col in kpis:
        draw_rounded_card(draw, (sx, ky, sx + cw, ky + 216), outline=(col[0], col[1], col[2], pulse), width=3)
        draw.text((sx + 24, ky + 24), hd, font=get_font(27, bold=True), fill=TEXT_MUTED)
        draw.text((sx + 24, ky + 72), big, font=get_font(38, bold=True), fill=col)
        draw.text((sx + 24, ky + 144), sub, font=get_font(27, bold=True), fill=TEXT_MAIN)
        sx += cw + gap

    # Honest boundary card
    cy = 744
    draw_rounded_card(draw, (28, cy, CW - 28, cy + 448), fill=(22, 32, 54, 244))
    draw.text((68, cy + 36), "先说明实验边界（谦虚复现 · 实事求是）", font=get_font(35, bold=True), fill=ACCENT_AMBER)
    bullets = [
        ("核心防坍塌：", "对照孙俊涵开源的 zju3dv/SADL 从零复现"),
        ("实测内容：", "防隐藏均值坍塌 + 三模态互学 + 12× Scaling"),
        ("诚实定位：", "《真正的智能》尚未开源，这是轻量合成小实验"),
        ("运行环境：", "本机 Apple Silicon MPS 跑通，代码已开源"),
    ]
    by = cy + 114
    f_pre = get_font(30, bold=True)
    f_bd = get_font(30, bold=False)
    for prefix, body in bullets:
        draw.ellipse((64, by + 10, 78, by + 24), fill=ACCENT_GREEN)
        draw.text((96, by), prefix, font=f_pre, fill=ACCENT_GREEN)
        pw = draw.textbbox((0, 0), prefix, font=f_pre)[2]
        draw.text((96 + pw, by), body, font=f_bd, fill=TEXT_MAIN)
        by += 78

    # Architecture pills
    py = 1234
    pills = [
        ("Vision ViT", ACCENT_BLUE),
        ("Text Transf.", ACCENT_PURPLE),
        ("4-Ch Radar", ACCENT_AMBER),
        ("SADL 防坍塌", ACCENT_GREEN),
    ]
    pw_each = 240
    p_gap = 20
    start_x = (CW - (4 * pw_each + 3 * p_gap)) // 2
    for idx, (lbl, col) in enumerate(pills):
        x0 = start_x + idx * (pw_each + p_gap)
        draw.rounded_rectangle(
            (x0, py, x0 + pw_each, py + 80),
            radius=20,
            fill=(col[0], col[1], col[2], 38),
            outline=(col[0], col[1], col[2], 200),
            width=2,
        )
        f_p = get_font(28, bold=True)
        tw = draw.textbbox((0, 0), lbl, font=f_p)[2]
        draw.text((x0 + (pw_each - tw) // 2, py + 23), lbl, font=f_p, fill=col)

    return compose_in_safe_zone(canvas)


def precompute_world_rollout(num_frames: int) -> list[dict[str, Any]]:
    """Simulate a smooth real physical trajectory using mm_jepa.data physics & renderer."""
    coords = np.linspace(-1.0, 1.0, 96, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)

    pos1 = np.array([-0.42, -0.20], dtype=np.float32)
    vel1 = np.array([0.48, 0.24], dtype=np.float32)
    pos2 = np.array([0.36, 0.28], dtype=np.float32)
    vel2 = np.array([-0.24, -0.30], dtype=np.float32)
    shape1, color1, r1 = 0, 0, 0.27
    shape2, color2, r2 = 1, 2, 0.26

    frames = []
    for f in range(num_frames):
        ang = 2.0 * math.pi * f / max(1, num_frames)
        action = np.array([0.55 * math.cos(ang * 2.0), 0.55 * math.sin(ang * 2.0)], dtype=np.float32)
        pos1, vel1, pos2, vel2 = _step_physics(pos1, vel1, pos2, vel2, action, dt=0.055)

        vis_rng = np.random.default_rng(100 + (f // 6))
        img_arr = _render_scene(
            gx, gy, pos1, r1, shape1, color1, pos2, r2, shape2, color2,
            vis_rng, nuisance=0.18, occlusion_prob=0.18,
        )
        sig = _encode_sensor(pos1, vel1, r1, pos2, vel2, r2, signal_len=32, noise_std=0.06, rng=vis_rng)

        rel_lr = 0 if pos1[0] < pos2[0] else 1
        if abs(vel1[0]) >= abs(vel1[1]):
            mot = 0 if vel1[0] >= 0 else 1
        else:
            mot = 2 if vel1[1] < 0 else 3
        syn_idx = (f // 28) % 3
        caption = (
            f"large {COLOR_SYNONYMS[color1][syn_idx]} {SHAPE_SYNONYMS[shape1][syn_idx]} "
            f"{MOTION_SYNONYMS[mot][syn_idx % 2]} "
            f"{REL_LR_SYNONYMS[rel_lr][syn_idx % 2]} "
            f"{COLOR_SYNONYMS[color2][syn_idx]} {SHAPE_SYNONYMS[shape2][syn_idx]}"
        )
        frames.append(
            {
                "img": (img_arr.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8),
                "pos1": pos1.copy(),
                "action": action.copy(),
                "signal": sig,
                "caption": caption,
            }
        )
    return frames


def render_scene_world(
    p: float,
    global_p: float,
    meta: dict[str, Any],
    rollout: list[dict[str, Any]],
) -> Image.Image:
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    f_title = get_font(46, bold=True)
    title = "三模态互补物理世界（无像素重建）"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((CW - tw) // 2, 98), title, font=f_title, fill=TEXT_MAIN)

    frame_idx = min(len(rollout) - 1, int(p * len(rollout)))
    sample = rollout[frame_idx]

    # Top card: Real animated Vision frame
    draw_rounded_card(draw, (28, 174, CW - 28, 694))
    draw.text((62, 198), "模态 1 · Vision（带背景扰动与局部遮挡）", font=get_font(31, bold=True), fill=ACCENT_BLUE)
    draw.text((62, 240), "可见颜色/形状/位置 · 不可直接观测瞬时速度", font=get_font(25), fill=TEXT_MUTED)

    vis_sz = 390
    vx0 = (CW - vis_sz) // 2
    vy0 = 282
    scene_pil = Image.fromarray(sample["img"]).resize((vis_sz, vis_sz), Image.Resampling.NEAREST)
    canvas.paste(scene_pil.convert("RGBA"), (vx0, vy0))
    draw.rectangle((vx0, vy0, vx0 + vis_sz, vy0 + vis_sz), outline=ACCENT_BLUE, width=3)

    cx = vx0 + int((sample["pos1"][0] + 1.0) * 0.5 * vis_sz)
    cy = vy0 + int((sample["pos1"][1] + 1.0) * 0.5 * vis_sz)
    ax = cx + int(sample["action"][0] * 60)
    ay = cy + int(sample["action"][1] * 60)
    draw.line((cx, cy, ax, ay), fill=ACCENT_GREEN, width=6)
    draw.ellipse((ax - 7, ay - 7, ax + 7, ay + 7), fill=ACCENT_GREEN)

    # Bottom-left card: Text modality
    draw_rounded_card(draw, (28, 720, 526, 1084))
    draw.text((58, 746), "模态 2 · Text 文本", font=get_font(31, bold=True), fill=ACCENT_PURPLE)
    draw.text((58, 788), "同义词切换 + 随机掩码", font=get_font(24), fill=TEXT_MUTED)
    draw.text((58, 820), "不含任何连续坐标", font=get_font(24), fill=ACCENT_AMBER)

    words = sample["caption"].split()
    f_tok = get_font(26, bold=True)
    tx, ty = 58, 872
    for w in words:
        ww = draw.textbbox((0, 0), w, font=f_tok)[2] + 22
        if tx + ww > 504:
            tx = 58
            ty += 52
        draw.rounded_rectangle(
            (tx, ty, tx + ww, ty + 40),
            radius=10,
            fill=(167, 139, 250, 45),
            outline=(167, 139, 250, 150),
            width=1,
        )
        draw.text((tx + 11, ty + 6), w, font=f_tok, fill=TEXT_MAIN)
        tx += ww + 10

    # Bottom-right card: 4-Channel Radar Sensor
    draw_rounded_card(draw, (554, 720, CW - 28, 1084))
    draw.text((582, 746), "模态 3 · 4通道雷达", font=get_font(31, bold=True), fill=ACCENT_AMBER)
    draw.text((582, 788), "连续位置 + 多普勒速度", font=get_font(24), fill=TEXT_MUTED)
    draw.text((582, 820), "不含颜色与形状信息", font=get_font(24), fill=ACCENT_AMBER)

    sig = sample["signal"]
    ch_colors = [ACCENT_BLUE, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_AMBER]
    ch_names = ["X回波", "Y回波", "目标", "速度"]
    for c in range(4):
        y_base = 882 + c * 52
        draw.text((582, y_base - 12), ch_names[c], font=get_font(21), fill=TEXT_MUTED)
        pts = []
        for i in range(sig.shape[1]):
            px = 660 + int(i / (sig.shape[1] - 1) * 356)
            py = y_base - int(np.clip(sig[c, i], -1.2, 1.2) * 16)
            pts.append((px, py))
        draw.line(pts, fill=ch_colors[c], width=4)

    # Unified JEPA flow strip
    draw_rounded_card(draw, (28, 1110, CW - 28, 1336), fill=(16, 185, 129, 24), outline=(16, 185, 129, 135))
    draw.text((64, 1134), "端到端 JEPA 训练机制（无 EMA、无像素/Token重建）", font=get_font(30, bold=True), fill=ACCENT_GREEN)
    draw.text((64, 1186), "① 模态内去噪：视觉/雷达做 t+a→t+1，文本做双视角预测", font=get_font(27), fill=TEXT_MAIN)
    draw.text((64, 1234), "② 跨模态互学：统一条件预测器预测全部 6 个方向 V <-> T <-> A", font=get_font(27), fill=TEXT_MAIN)
    draw.text((64, 1282), "③ 防表征坍塌：SIGReg 需求约束 + SADL 供需单侧桥接", font=get_font(27), fill=TEXT_MAIN)

    return compose_in_safe_zone(canvas)


def _draw_animated_line_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, tuple[int, ...], list[float]]],
    progress: float,
    y_min: float,
    y_max: float,
) -> None:
    x0, y0, x1, y1 = box
    draw_rounded_card(draw, box)
    draw.text((x0 + 28, y0 + 20), title, font=get_font(30, bold=True), fill=TEXT_MAIN)

    px0, py0, px1, py1 = x0 + 88, y0 + 80, x1 - 40, y1 - 42
    pw, ph = px1 - px0, py1 - py0

    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        py = int(py1 - frac * ph)
        draw.line((px0, py, px1, py), fill=(40, 54, 82, 255), width=1)
        lbl = f"{yv:.2f}" if y_max <= 1.2 else f"{int(round(yv))}"
        lw = draw.textbbox((0, 0), lbl, font=get_font(23))[2]
        draw.text((px0 - 12 - lw, py - 12), lbl, font=get_font(23), fill=TEXT_MUTED)

    draw.line((px0, py1, px1, py1), fill=(100, 116, 139, 255), width=2)

    reveal = ease_out(progress)
    for _lbl, col, ys in series:
        n = len(ys)
        if n < 2:
            continue
        max_f = reveal * (n - 1)
        pts = []
        for idx in range(n):
            if idx <= max_f:
                px = px0 + int((idx / (n - 1)) * pw)
                ny = max(0.0, min(1.0, (ys[idx] - y_min) / max(1e-6, y_max - y_min)))
                py = py1 - int(ny * ph)
                pts.append((px, py))
            else:
                prev = idx - 1
                frac = max_f - prev
                if frac > 0:
                    val = ys[prev] + frac * (ys[idx] - ys[prev])
                    px = px0 + int((max_f / (n - 1)) * pw)
                    ny = max(0.0, min(1.0, (val - y_min) / max(1e-6, y_max - y_min)))
                    py = py1 - int(ny * ph)
                    pts.append((px, py))
                break
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=6)
        if pts:
            lx, ly = pts[-1]
            draw.ellipse((lx - 7, ly - 7, lx + 7, ly + 7), fill=col)
            cur_val = ys[min(n - 1, int(round(max_f)))]
            v_str = f"{cur_val:.2f}" if y_max <= 1.2 else f"{cur_val:.1f}"
            draw.text((min(px1 - 68, lx + 12), max(py0, ly - 20)), v_str, font=get_font(25, bold=True), fill=col)


def render_scene_collapse(
    p: float,
    global_p: float,
    meta: dict[str, Any],
    results: dict[str, Any],
) -> Image.Image:
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    f_title = get_font(44, bold=True)
    title = "激进学习率下的表征坍塌 vs. SADL"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((CW - tw) // 2, 96), title, font=f_title, fill=TEXT_MAIN)

    legend = [
        ("Vanilla（无正则）", ACCENT_RED),
        ("仅 SIGReg", ACCENT_AMBER),
        ("SIGReg + SADL", ACCENT_GREEN),
    ]
    lx = 62
    for lbl, col in legend:
        draw.rounded_rectangle((lx, 160, lx + 24, 184), radius=6, fill=col)
        draw.text((lx + 34, 157), lbl, font=get_font(27, bold=True), fill=TEXT_MAIN)
        lx += 334

    col_res = results["collapse_ablation"]
    rank_series = [
        ("vanilla", ACCENT_RED, [ep["eff_rank_h"] for ep in col_res["vanilla"]["history"]]),
        ("sigreg_only", ACCENT_AMBER, [ep["eff_rank_h"] for ep in col_res["sigreg_only"]["history"]]),
        ("sigreg_sadl", ACCENT_GREEN, [ep["eff_rank_h"] for ep in col_res["sigreg_sadl"]["history"]]),
    ]
    var_series = [
        ("vanilla", ACCENT_RED, [ep["centered_frac_h"] for ep in col_res["vanilla"]["history"]]),
        ("sigreg_only", ACCENT_AMBER, [ep["centered_frac_h"] for ep in col_res["sigreg_only"]["history"]]),
        ("sigreg_sadl", ACCENT_GREEN, [ep["centered_frac_h"] for ep in col_res["sigreg_sadl"]["history"]]),
    ]

    chart_p = min(1.0, p / 0.55)
    _draw_animated_line_chart(draw, (28, 206, CW - 28, 566), "编码器有效秩 Rank(H) — 越高越丰富", rank_series, chart_p, 0.0, 56.0)
    _draw_animated_line_chart(draw, (28, 588, CW - 28, 948), "中心化能量占比 Var/E(H) — 暴露隐藏均值坍塌", var_series, chart_p, 0.0, 1.05)

    cards = [
        ("编码器有效秩", "13.6 → 49.7", "提升 3.65×", ACCENT_GREEN),
        ("隐藏均值占比", "89.3% → 0.9%", "彻底消除坍塌", ACCENT_BLUE),
        ("零额外参数", "k: 0.10 → 0.74", "供给容量 7.2×", ACCENT_AMBER),
    ]
    cw = 324
    gap = 26
    sx = 28
    cy = 974
    for hd, big, sub, col in cards:
        draw_rounded_card(draw, (sx, cy, sx + cw, cy + 206), outline=(col[0], col[1], col[2], 180))
        draw.text((sx + 24, cy + 22), hd, font=get_font(26), fill=TEXT_MUTED)
        draw.text((sx + 24, cy + 68), big, font=get_font(37, bold=True), fill=col)
        draw.text((sx + 24, cy + 136), sub, font=get_font(27, bold=True), fill=TEXT_MAIN)
        sx += cw + gap

    draw_rounded_card(draw, (28, 1204, CW - 28, 1336), fill=(15, 23, 42, 240))
    draw.text((62, 1226), "SADL 核心思路（源自 zju3dv/SADL）", font=get_font(27, bold=True), fill=ACCENT_GREEN)
    draw.text((62, 1272), "仅当编码器供给 k < 投影需求 q 时，施加单侧惩罚 [log q - log k]+^2", font=get_font(26), fill=TEXT_MAIN)

    return compose_in_safe_zone(canvas)


def render_scene_mutual(
    p: float,
    global_p: float,
    meta: dict[str, Any],
    results: dict[str, Any],
) -> Image.Image:
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    f_title = get_font(44, bold=True)
    title = "实测二：跨模态互学给视觉带来的提升"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((CW - tw) // 2, 96), title, font=f_title, fill=TEXT_MAIN)

    draw.rounded_rectangle((130, 162, 156, 188), radius=6, fill=(100, 116, 139, 255))
    draw.text((168, 159), "纯视觉 JEPA + SADL", font=get_font(28, bold=True), fill=TEXT_MUTED)
    draw.rounded_rectangle((540, 162, 566, 188), radius=6, fill=ACCENT_GREEN)
    draw.text((578, 159), "三模态互学 (V+T+A)", font=get_font(28, bold=True), fill=ACCENT_GREEN)

    # Bar comparison card
    draw_rounded_card(draw, (28, 210, CW - 28, 868))
    draw.text((64, 236), "冻结原始视觉编码器 H_V 线性探针实测（均开 SADL）", font=get_font(28, bold=True), fill=TEXT_MAIN)

    vo = results["mutual_learning"]["vision_only"]["probes_H"]["vision"]
    mm = results["mutual_learning"]["multimodal"]["probes_H"]["vision"]
    rows = [
        ("形状识别 Shape", vo["shape1"], mm["shape1"], True),
        ("颜色识别 Color", vo["color1"], mm["color1"], True),
        ("相对空间 Rel-LR", vo["rel_lr"], mm["rel_lr"], True),
        ("象限定位 Quad", vo["quadrant"], mm["quadrant"], True),
        ("分类均值 Mean", vo["mean_cls_acc"], mm["mean_cls_acc"], True),
        ("连续坐标 Pos R^2", vo["pos1_r2"], mm["pos1_r2"], False),
    ]

    bar_anim = ease_out(min(1.0, p / 0.45))
    bx0 = 338
    max_bw = 468
    ry = 294
    for lbl, v0, v1, is_pct in rows:
        draw.text((64, ry + 12), lbl, font=get_font(27, bold=True), fill=TEXT_MAIN)
        w0 = int(max(4, v0 * max_bw * bar_anim))
        draw.rounded_rectangle((bx0, ry, bx0 + w0, ry + 26), radius=7, fill=(100, 116, 139, 255))
        s0 = f"{v0*100:.1f}%" if is_pct else f"{v0:.2f}"
        draw.text((bx0 + w0 + 12, ry), s0, font=get_font(23), fill=TEXT_MUTED)

        w1 = int(max(4, v1 * max_bw * bar_anim))
        draw.rounded_rectangle((bx0, ry + 34, bx0 + w1, ry + 64), radius=7, fill=ACCENT_GREEN)
        s1 = f"{v1*100:.1f}%" if is_pct else f"{v1:.2f}"
        delta = f"+{(v1-v0)*100:.1f}%" if is_pct else f"+{v1-v0:.2f}"
        draw.text((bx0 + w1 + 12, ry + 36), f"{s1} ({delta})", font=get_font(25, bold=True), fill=ACCENT_GREEN)
        ry += 92

    # Honest pitfall note card
    ny = 894
    draw_rounded_card(draw, (28, ny, CW - 28, 1336), fill=(36, 28, 22, 240), outline=(245, 158, 11, 180))
    draw.text((64, ny + 28), "实测踩坑复盘（很真实的发现）", font=get_font(34, bold=True), fill=ACCENT_AMBER)
    notes = [
        ("踩坑现象：", "最初没给传感器加模态内时序预测，传感器直接把输入", TEXT_MAIN),
        ("", "高斯噪声塞进 60 维隐空间去满足 SIGReg（跨模态 R^2=-0.02）", TEXT_MUTED),
        ("", "结果不但没对齐，还把噪声梯度传给视觉拖了后腿。", TEXT_MUTED),
        ("定位修复：", "给每个模态都加上模态内去噪预测（视觉/雷达做时序", ACCENT_GREEN),
        ("", "t+a→t+1，文本做同义改写双视角），先剥离私有噪声，", ACCENT_GREEN),
        ("", "6 个跨模态方向立刻全部打通，视觉坐标 R^2 翻倍至 0.94！", ACCENT_GREEN),
    ]
    ly = ny + 92
    for tag_s, txt_s, col in notes:
        if tag_s:
            draw.text((64, ly), tag_s, font=get_font(28, bold=True), fill=ACCENT_AMBER if "踩坑" in tag_s else ACCENT_GREEN)
            tw_p = draw.textbbox((0, 0), tag_s, font=get_font(28, bold=True))[2]
            draw.text((64 + tw_p, ly), txt_s, font=get_font(27), fill=col)
        else:
            draw.text((64, ly), txt_s, font=get_font(27), fill=col)
        ly += 54

    return compose_in_safe_zone(canvas)


def render_scene_scaling(
    p: float,
    global_p: float,
    meta: dict[str, Any],
    results: dict[str, Any],
) -> Image.Image:
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    f_title = get_font(44, bold=True)
    title = "小规模 Scaling 实测 & 诚实总结"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((CW - tw) // 2, 96), title, font=f_title, fill=TEXT_MAIN)

    sc = results["scaling"]
    steps = [
        ("Small", "495K 参数", sc["small"], ACCENT_PURPLE),
        ("Medium", "2.16M 参数", sc["medium"], ACCENT_BLUE),
        ("Large", "5.91M 参数", sc["large"], ACCENT_GREEN),
    ]

    cw = 324
    gap = 26
    sx = 28
    for idx, (name, p_str, dat, col) in enumerate(steps):
        top_y = 252 - idx * 38
        bot_y = 708
        draw_rounded_card(draw, (sx, top_y, sx + cw, bot_y), outline=(col[0], col[1], col[2], 195))
        draw.text((sx + 24, top_y + 22), name, font=get_font(38, bold=True), fill=col)
        draw.text((sx + 24, top_y + 70), p_str, font=get_font(25), fill=TEXT_MUTED)

        g = dat["geometry"]["vision"]
        pr = dat["probes_H"]["vision"]
        ret = dat["retrieval"]
        stats = [
            ("有效秩 Rank", f"{g['eff_rank_h']:.1f}"),
            ("Var/E(H)", f"{g['centered_frac_h']:.3f}"),
            ("视觉探针", f"{pr['mean_cls_acc']*100:.1f}%"),
            ("坐标 Pos R^2", f"{pr['pos1_r2']:.2f}"),
            ("世界预测 R@5", f"{ret['vision_t+a->vision_t+1']['r@5']*100:.1f}%"),
        ]
        sy = top_y + 124
        for k_lbl, v_lbl in stats:
            draw.text((sx + 24, sy), k_lbl, font=get_font(23), fill=TEXT_MUTED)
            vw = draw.textbbox((0, 0), v_lbl, font=get_font(28, bold=True))[2]
            draw.text((sx + cw - 24 - vw, sy - 3), v_lbl, font=get_font(28, bold=True), fill=TEXT_MAIN)
            sy += 56
        sx += cw + gap

    cy = 738
    draw_rounded_card(draw, (28, cy, CW - 28, 1336), fill=(18, 28, 48, 242), outline=(16, 185, 129, 180))
    draw.text((68, cy + 32), "谦虚收尾 · 几点坦诚说明", font=get_font(38, bold=True), fill=ACCENT_GREEN)
    closing = [
        ("1. 这不是「真正的智能」", "只是在 32×32 合成物理小世界里做的玩具级验证，", "离真实视频、开放语言和大规模 Scaling 还差得远。"),
        ("2. 致敬原作者团队", "防坍塌核心完全基于浙大孙俊涵等开源的 SADL 论文，", "很期待作者后续正式放出新论文与开源代码。"),
        ("3. 全部代码与实验开源：tiny-mm-jepa", "含 6 项 SADL 数学单元测试与一键复现脚本（支持 Mac MPS），", "欢迎各位大佬在评论区批评指正、一起交流！"),
    ]
    ly = cy + 106
    for hd, l1, l2 in closing:
        draw.text((68, ly), hd, font=get_font(31, bold=True), fill=ACCENT_BLUE)
        draw.text((68, ly + 44), l1, font=get_font(27), fill=TEXT_MAIN)
        draw.text((68, ly + 84), l2, font=get_font(27), fill=TEXT_MUTED)
        ly += 156

    return compose_in_safe_zone(canvas)


def _prepare_mobile_mockup(screenshot_path: Path, target_w: int = 430) -> Image.Image:
    """Crop browser scrollbar and fit mobile repo screenshot cleanly into a phone frame."""
    raw = Image.open(screenshot_path).convert("RGB")
    rw, rh = raw.size
    crop_right = int(rw * 0.962)
    cropped = raw.crop((0, 0, crop_right, rh))
    cw, ch = cropped.size
    target_h = int(round(ch * (target_w / cw)))
    resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)

    radius = 34
    mask = Image.new("L", (target_w, target_h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, target_w - 1, target_h - 1), radius=radius, fill=255)

    bezel = 15
    phone_w = target_w + bezel * 2
    phone_h = target_h + bezel * 2 + 24
    canvas = Image.new("RGBA", (phone_w, phone_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(canvas, "RGBA")
    cdraw.rounded_rectangle(
        (0, 0, phone_w - 1, phone_h - 1),
        radius=radius + 14,
        fill=(15, 23, 42, 255),
        outline=(100, 116, 139, 215),
        width=4,
    )
    cdraw.rounded_rectangle(
        (phone_w // 2 - 42, 11, phone_w // 2 + 42, 20),
        radius=5,
        fill=(51, 65, 85, 220),
    )
    canvas.paste(resized, (bezel, bezel + 16), mask)

    hl_y0 = bezel + 16 + int(target_h * 0.065)
    hl_y1 = bezel + 16 + int(target_h * 0.245)
    cdraw.rounded_rectangle(
        (bezel + 8, hl_y0, bezel + target_w - 8, hl_y1),
        radius=15,
        outline=ACCENT_GREEN,
        width=4,
    )
    return canvas


def render_scene_github(
    p: float,
    global_p: float,
    meta: dict[str, Any],
    phone_mockup: Image.Image | None,
) -> Image.Image:
    canvas, draw = new_scene_canvas(meta["tag"], meta["subtitle_lines"], global_p)

    f_title = get_font(44, bold=True)
    title = "实验代码与复现记录已开源"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((CW - tw) // 2, 96), title, font=f_title, fill=TEXT_MAIN)

    url_txt = "开源项目：tiny-mm-jepa"
    f_url = get_font(34, bold=True)
    uw = draw.textbbox((0, 0), url_txt, font=f_url)[2]
    ux0 = (CW - uw - 68) // 2
    draw.rounded_rectangle(
        (ux0, 160, ux0 + uw + 68, 226),
        radius=20,
        fill=(16, 185, 129, 34),
        outline=(16, 185, 129, 200),
        width=2,
    )
    draw.text((ux0 + 34, 174), url_txt, font=f_url, fill=ACCENT_GREEN)

    a = ease_out(min(1.0, p / 0.18))
    if phone_mockup is not None:
        pw, ph = phone_mockup.size
        px = (CW - pw) // 2
        py = 250 + int((1.0 - a) * 36)
        draw.rounded_rectangle(
            (px + 10, py + 14, px + pw + 10, py + ph + 14),
            radius=48,
            fill=(0, 0, 0, int(120 * a)),
        )
        canvas.paste(phone_mockup, (px, py), phone_mockup)

    f_ft = get_font(27, bold=False)
    ft_txt = "MIT 协议开源 · 含 6 项 SADL 单元测试与一键复现脚本"
    fw = draw.textbbox((0, 0), ft_txt, font=f_ft)[2]
    draw.text(((CW - fw) // 2, 1300), ft_txt, font=f_ft, fill=TEXT_MUTED)

    return compose_in_safe_zone(canvas)


# ---------------------------------------------------------------------------
# Audio synthesis & FFmpeg assembly
# ---------------------------------------------------------------------------

def _synthesize_dashscope_wav(
    text: str,
    out_wav: Path,
    *,
    api_key: str,
    voice: str,
    model: str = "qwen-audio-3.1-tts-flash",
) -> None:
    """Synthesize speech via DashScope SpeechSynthesizer using env-supplied credentials."""
    payload = json.dumps(
        {
            "model": model,
            "input": {
                "voice": voice,
                "text": text,
                "format": "wav",
                "sample_rate": 24000,
                "language_hints": ["zh"],
                "seed": 42,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    audio_info = data["output"]["audio"]
    if audio_info.get("data"):
        raw_bytes = base64.b64decode(audio_info["data"], validate=True)
    else:
        parsed = urlsplit(audio_info["url"])
        if not parsed.hostname or not parsed.hostname.endswith(".aliyuncs.com"):
            raise ValueError(f"Unexpected audio download host: {parsed.hostname}")
        dl_url = urlunsplit(parsed._replace(scheme="https"))
        with urllib.request.urlopen(dl_url, timeout=30) as dl_resp:
            raw_bytes = dl_resp.read()
    out_wav.write_bytes(raw_bytes)


def synthesize_scene_audio(
    tmp_dir: Path,
    *,
    scenes: list[dict[str, Any]] = SCENES,
    tts_backend: str = "say",
    say_voice: str = "Tingting",
    dashscope_model: str = "qwen-audio-3.1-tts-flash",
) -> tuple[list[float], Path]:
    """Generate per-scene Chinese TTS narration and measure exact durations."""
    durations: list[float] = []
    padded_wavs: list[Path] = []

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    ds_voice = os.environ.get("DASHSCOPE_VOICE", "").strip()
    if tts_backend == "dashscope" and (not api_key or not ds_voice):
        raise RuntimeError(
            "DASHSCOPE_API_KEY and DASHSCOPE_VOICE environment variables are required "
            "when --tts-backend=dashscope"
        )

    for idx, sc in enumerate(scenes):
        wav_padded = tmp_dir / f"scene_{idx}_pad.wav"
        if tts_backend == "dashscope":
            raw_audio = tmp_dir / f"scene_{idx}.wav"
            _synthesize_dashscope_wav(
                sc["narration"],
                raw_audio,
                api_key=api_key,
                voice=ds_voice,
                model=dashscope_model,
            )
        else:
            raw_audio = tmp_dir / f"scene_{idx}.aiff"
            subprocess.run(
                ["say", "-v", say_voice, "-r", "195", "-o", str(raw_audio), sc["narration"]],
                check=True,
            )

        probe = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(raw_audio),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_dur = float(probe.stdout.strip())
        scene_dur = round(raw_dur + 0.85, 2)
        durations.append(scene_dur)

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_audio),
                "-af", f"adelay=300|300,apad=whole_dur={scene_dur},loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "44100", "-ac", "2",
                str(wav_padded),
            ],
            check=True,
        )
        padded_wavs.append(wav_padded)

    concat_list = tmp_dir / "audio_concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in padded_wavs),
        encoding="utf-8",
    )
    full_audio = tmp_dir / "full_narration.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(full_audio),
        ],
        check=True,
    )
    return durations, full_audio


def save_script_markdown(
    durations: list[float],
    output_path: Path,
    *,
    scenes: list[dict[str, Any]] = SCENES,
) -> None:
    lines = [
        "# 短视频口播与分镜脚本（小红书 / 抖音移动端安全区适配版）",
        "",
        f"- **规格**：1080×1920（9:16 竖屏，30fps，总时长约 {sum(durations):.1f} 秒）",
        "- **安全区**：顶部留空 `216px`、底部留空 `395px`、左右各留空 `84px`，完全避开手机状态栏、App 顶部按钮与底部作者文案区。",
        "- **推荐标题（均 <= 20 字）**：",
        "  - `我相信浙大孙俊涵！代码跑通JEPA实测`",
        "  - `实测JEPA跨模态互学+Scaling！`",
        "  - `期待JEPA！实测跨模态+Scaling`",
        "- **推荐简介（小红书合规版，不含站外导流词）**：",
        "  > 声明：这不是作者尚未公开的新论文《真正的智能》，只是因为非常期待，先对照孙俊涵同学已开源的 SADL 做了一个合成场景下的小规模原理验证和学习记录。代码与实验已整理开源（tiny-mm-jepa），欢迎评论区交流指正！",
        "",
        "---",
        "",
    ]
    t_cur = 0.0
    for sc, dur in zip(scenes, durations):
        lines.append(f"## {sc['tag']}（{t_cur:.1f}s – {t_cur + dur:.1f}s，{dur:.1f}s）")
        lines.append(f"- **屏幕字幕**：{' '.join(sc['subtitle_lines'])}")
        lines.append(f"- **口播文案**：{sc['narration']}")
        lines.append("")
        t_cur += dur
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080x1920 tiny-mm-jepa demo video")
    parser.add_argument("--tts-backend", choices=["say", "dashscope"], default="say")
    parser.add_argument("--say-voice", type=str, default="Tingting")
    parser.add_argument("--dashscope-model", type=str, default="qwen-audio-3.1-tts-flash")
    parser.add_argument(
        "--github-screenshot",
        type=str,
        default=str(ROOT / "outputs" / "github_mobile.png"),
        help="Optional mobile screenshot of the repo shown in the outro scene",
    )
    args = parser.parse_args()

    results_path = ROOT / "outputs" / "experiment_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Run scripts/run_experiments.py first to create {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))

    gh_path = Path(args.github_screenshot)
    phone_mockup = _prepare_mobile_mockup(gh_path, target_w=430) if gh_path.exists() else None
    active_scenes = SCENES if phone_mockup is not None else [s for s in SCENES if s["id"] != "github"]

    tmp_dir = ROOT / "outputs" / "_video_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/4 Synthesizing Chinese voiceover segments (backend={args.tts_backend})...")
    durations, full_audio = synthesize_scene_audio(
        tmp_dir,
        scenes=active_scenes,
        tts_backend=args.tts_backend,
        say_voice=args.say_voice,
        dashscope_model=args.dashscope_model,
    )
    total_dur = sum(durations)
    total_frames = sum(int(round(d * FPS)) for d in durations)
    print(f"    Scene durations: {durations} -> total {total_dur:.2f}s ({total_frames} frames)")

    script_md = ROOT / "outputs" / "video_script.md"
    save_script_markdown(durations, script_md, scenes=active_scenes)

    print("2/4 Precomputing real 2D physical rollout frames...")
    world_frames_count = int(round(durations[1] * FPS))
    rollout = precompute_world_rollout(world_frames_count)

    silent_mp4 = ROOT / "outputs" / "demo_video_silent.mp4"
    voiced_mp4 = ROOT / "outputs" / "demo_video.mp4"

    print("3/4 Rendering 1080x1920@30fps frames directly into FFmpeg...")
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(silent_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frame_counter = 0
    for sc, dur in zip(active_scenes, durations):
        n_sc = int(round(dur * FPS))
        for local_i in range(n_sc):
            p = local_i / max(1, n_sc - 1)
            global_p = frame_counter / max(1, total_frames - 1)
            if sc["id"] == "intro":
                frame = render_scene_intro(p, global_p, sc)
            elif sc["id"] == "world":
                frame = render_scene_world(p, global_p, sc, rollout)
            elif sc["id"] == "collapse":
                frame = render_scene_collapse(p, global_p, sc, results)
            elif sc["id"] == "mutual":
                frame = render_scene_mutual(p, global_p, sc, results)
            elif sc["id"] == "scaling":
                frame = render_scene_scaling(p, global_p, sc, results)
            else:
                frame = render_scene_github(p, global_p, sc, phone_mockup)
            proc.stdin.write(frame.tobytes())
            frame_counter += 1

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg video encode failed with exit code {ret}")

    print("4/4 Muxing voiceover audio track into final MP4...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(silent_mp4),
            "-i", str(full_audio),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(voiced_mp4),
        ],
        check=True,
    )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Done!\n  Voiced video : {voiced_mp4}\n  Silent video : {silent_mp4}\n  Script       : {script_md}")


if __name__ == "__main__":
    main()
