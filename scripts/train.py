#!/usr/bin/env python3
"""Train and evaluate Multimodal Mutual-Learning JEPA + SADL."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow running directly without pip install -e .
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mm_jepa.data import build_dataloaders
from mm_jepa.metrics import (
    evaluate_cross_modal_retrieval,
    evaluate_linear_probes,
    evaluate_representation_geometry,
    extract_features,
)
from mm_jepa.model import MultimodalJEPA, MultimodalJEPAConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_experiment(
    cfg: MultimodalJEPAConfig,
    *,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    warmup_epochs: int = 2,
    grad_clip: float = 1.0,
    seed: int = 42,
    device: torch.device | None = None,
    run_name: str = "mm_jepa_sadl",
    verbose: bool = True,
    save_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train one MultimodalJEPA configuration and return full history + final evaluation."""
    seed_everything(seed)
    dev = device or resolve_device("auto")
    model = MultimodalJEPA(cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running: dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            batch_dev = {k: v.to(dev) for k, v in batch.items()}
            lr_mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * lr_mult

            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.forward_loss(batch_dev)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v
            n_batches += 1
            global_step += 1

        avg_train = {k: v / max(1, n_batches) for k, v in running.items()}

        # Track validation geometry of raw vision encoder H and projector Z each epoch
        val_feats = extract_features(model, val_loader, dev)
        geom = evaluate_representation_geometry(val_feats, snr=cfg.sadl_snr, ridge=cfg.sadl_ridge)
        v_geom = geom["vision"] if "vision" in geom else next(iter(geom.values()))

        ep_record = {
            "epoch": float(epoch),
            "total_loss": avg_train["total_loss"],
            "world_loss": avg_train["world_loss"],
            "xmodal_loss": avg_train["xmodal_loss"],
            "reg_loss": avg_train["reg_loss"],
            "eff_rank_h": v_geom["eff_rank_h"],
            "eff_rank_z": v_geom["eff_rank_z"],
            "centered_frac_h": v_geom["centered_frac_h"],
            "centered_frac_z": v_geom["centered_frac_z"],
            "k_exc": v_geom["k_exc"],
            "k_tr": v_geom["k_tr"],
            "k_supply": v_geom["k_supply"],
            "q_exc": v_geom["q_exc"],
            "q_demand": avg_train.get("vision_q_demand", v_geom["q_exc"]),
            "avg_cos_h": v_geom["avg_cos_h"],
            "avg_cos_z": v_geom["avg_cos_z"],
        }
        history.append(ep_record)

        if verbose and (epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs):
            print(
                f"[{run_name}] ep {epoch:02d}/{epochs:02d} | "
                f"loss={ep_record['total_loss']:.3f} (world={ep_record['world_loss']:.3f}, "
                f"xmod={ep_record['xmodal_loss']:.3f}) | "
                f"rank(H)={ep_record['eff_rank_h']:.1f} rank(Z)={ep_record['eff_rank_z']:.1f} | "
                f"var/E(H)={ep_record['centered_frac_h']:.3f} | "
                f"k={ep_record['k_supply']:.3f} q={ep_record['q_demand']:.3f}"
            )

    elapsed = time.perf_counter() - t_start

    # Final thorough evaluation on frozen representations
    train_feats = extract_features(model, train_loader, dev)
    val_feats = extract_features(model, val_loader, dev)
    geometry = evaluate_representation_geometry(val_feats, snr=cfg.sadl_snr, ridge=cfg.sadl_ridge)
    probes_h = evaluate_linear_probes(train_feats, val_feats, site="H")
    probes_z = evaluate_linear_probes(train_feats, val_feats, site="Z")
    retrieval = evaluate_cross_modal_retrieval(val_feats)

    if save_checkpoint is not None:
        save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(cfg),
                "state_dict": model.state_dict(),
                "geometry": geometry,
                "probes_H": probes_h,
                "retrieval": retrieval,
            },
            save_checkpoint,
        )

    return {
        "run_name": run_name,
        "config": asdict(cfg),
        "params": model.count_parameters(),
        "device": str(dev),
        "elapsed_sec": round(elapsed, 2),
        "history": history,
        "geometry": geometry,
        "probes_H": probes_h,
        "probes_Z": probes_z,
        "retrieval": retrieval,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Multimodal Mutual-Learning JEPA + SADL")
    p.add_argument("--scale", choices=["small", "medium", "large"], default="medium")
    p.add_argument("--modalities", nargs="+", default=["vision", "text", "sensor"])
    p.add_argument("--demand-kind", choices=["sigreg", "vicreg"], default="sigreg")
    p.add_argument("--no-demand-reg", action="store_true", help="Disable SIGReg/VICReg (Vanilla JEPA)")
    p.add_argument("--no-sadl", action="store_true", help="Disable SADL encoder supply bridge")
    p.add_argument("--no-cross-modal", action="store_true", help="Disable cross-modal mutual prediction")
    p.add_argument("--no-temporal", action="store_true", help="Disable temporal world-model prediction")
    p.add_argument("--demand-weight", type=float, default=0.05)
    p.add_argument("--sadl-weight", type=float, default=0.08)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--train-samples", type=int, default=4096)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default="outputs/single_run")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dev = resolve_device(args.device)
    train_loader, val_loader = build_dataloaders(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    cfg = MultimodalJEPAConfig(
        scale=args.scale,
        active_modalities=tuple(args.modalities),
        enable_temporal=not args.no_temporal,
        enable_cross_modal=not args.no_cross_modal,
        enable_demand_reg=not args.no_demand_reg,
        enable_sadl=not args.no_sadl,
        demand_kind=args.demand_kind,
        demand_weight=args.demand_weight,
        sadl_weight=args.sadl_weight,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = train_experiment(
        cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        seed=args.seed,
        device=dev,
        run_name=f"{args.scale}_{args.demand_kind}",
        save_checkpoint=out_dir / "checkpoint.pt",
    )
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== Final Summary ===")
    for mod, g in result["geometry"].items():
        p = result["probes_H"][mod]
        print(
            f"  {mod:6s} | rank(H)={g['eff_rank_h']:5.1f} | var/E(H)={g['centered_frac_h']:.3f} | "
            f"k={g['k_supply']:.3f} | mean_probe_H={p['mean_cls_acc']*100:5.1f}% "
            f"(shape={p['shape1']*100:.0f}%, color={p['color1']*100:.0f}%, motion={p['motion']*100:.0f}%, posR2={p['pos1_r2']:.2f})"
        )
    if result["retrieval"]:
        print("  Retrieval (JEPA Predictor in latent space):")
        for pair, r in result["retrieval"].items():
            print(
                f"    {pair:24s} | R@1={r['r@1']*100:5.1f}% | R@5={r['r@5']*100:5.1f}% | "
                f"R@10={r['r@10']*100:5.1f}% | latent_R2={r['latent_r2']:.3f}"
            )


if __name__ == "__main__":
    main()
