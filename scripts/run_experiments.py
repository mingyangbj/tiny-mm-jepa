#!/usr/bin/env python3
"""Run the full 3-part experimental suite for Multimodal Mutual-Learning JEPA + SADL.

Experiments:
  1. Representation Collapse & SADL Anti-Collapse Ablation (aggressive LR, no warmup):
     - vanilla      : JEPA with no regularizer -> catastrophic full collapse
     - sigreg_only  : JEPA + SIGReg on Z only -> hidden encoder collapse behind BN projector
     - sigreg_sadl  : JEPA + SIGReg + SADL    -> full rank, high encoder supply & accuracy
     - vicreg_sadl  : JEPA + VICReg + SADL    -> verifies SADL works across demand regularizers
  2. Cross-Modal Mutual Learning (matched recipe with SADL):
     - vision_only  : Vision temporal JEPA + SADL alone
     - multimodal   : Vision + Text + Sensor mutual prediction JEPA + SADL
  3. JEPA + SADL Scaling Check:
     - small -> medium -> large model capacities with zero collapse.

Outputs JSON metrics and publication-quality SVG dashboards under outputs/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mm_jepa.data import build_dataloaders
from mm_jepa.model import MultimodalJEPAConfig
from mm_jepa.visualize import save_collapse_dashboard_svg, save_multimodal_scaling_svg
from train import resolve_device, train_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MM-JEPA + SADL experiment suite")
    parser.add_argument("--train-samples", type=int, default=3072)
    parser.add_argument("--val-samples", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs-collapse", type=int, default=12)
    parser.add_argument("--epochs-main", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running Multimodal Mutual-Learning JEPA + SADL suite on device={dev}")
    print(f"Generating 3-modality physical world dataset (train={args.train_samples}, val={args.val_samples})...")
    train_loader, val_loader = build_dataloaders(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # Experiment 1: Representation Collapse vs. SADL (Aggressive Recipe)
    # Mirrors SADL paper's aggressive recipe (high LR, no warmup, BN projector)
    # where projector-only SIGReg fails to stop hidden encoder collapse.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Representation Collapse vs. SADL (Aggressive LR, No Warmup)")
    print("=" * 72)

    collapse_configs = {
        "vanilla": MultimodalJEPAConfig(
            scale="small",
            enable_demand_reg=False,
            enable_sadl=False,
        ),
        "sigreg_only": MultimodalJEPAConfig(
            scale="small",
            enable_demand_reg=True,
            enable_sadl=False,
            demand_kind="sigreg",
            demand_weight=0.04,
        ),
        "sigreg_sadl": MultimodalJEPAConfig(
            scale="small",
            enable_demand_reg=True,
            enable_sadl=True,
            demand_kind="sigreg",
            demand_weight=0.04,
            sadl_weight=0.25,
        ),
        "vicreg_sadl": MultimodalJEPAConfig(
            scale="small",
            enable_demand_reg=True,
            enable_sadl=True,
            demand_kind="vicreg",
            demand_weight=0.4,
            sadl_weight=0.25,
        ),
    }

    collapse_results = {}
    for name, cfg in collapse_configs.items():
        collapse_results[name] = train_experiment(
            cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs_collapse,
            lr=4.5e-3,
            weight_decay=1e-2,
            warmup_epochs=0,
            grad_clip=2.0,
            seed=args.seed,
            device=dev,
            run_name=f"exp1_{name}",
        )

    # ------------------------------------------------------------------
    # Experiment 2: Cross-Modal Mutual Learning (Vision-Only vs V+T+A)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Cross-Modal Mutual Learning (Vision-Only vs Multimodal V+T+A)")
    print("=" * 72)

    mutual_configs = {
        "vision_only": MultimodalJEPAConfig(
            scale="medium",
            active_modalities=("vision",),
            enable_temporal=True,
            enable_cross_modal=False,
            enable_demand_reg=True,
            enable_sadl=True,
            demand_kind="sigreg",
            demand_weight=0.04,
            sadl_weight=0.15,
        ),
        "multimodal": MultimodalJEPAConfig(
            scale="medium",
            active_modalities=("vision", "text", "sensor"),
            enable_temporal=True,
            enable_cross_modal=True,
            enable_demand_reg=True,
            enable_sadl=True,
            demand_kind="sigreg",
            demand_weight=0.04,
            sadl_weight=0.15,
        ),
    }

    mutual_results = {}
    for name, cfg in mutual_configs.items():
        mutual_results[name] = train_experiment(
            cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs_main,
            lr=1.5e-3,
            weight_decay=1e-3,
            warmup_epochs=2,
            grad_clip=1.0,
            seed=args.seed,
            device=dev,
            run_name=f"exp2_{name}",
            save_checkpoint=out_dir / f"{name}_medium.pt" if name == "multimodal" else None,
        )

    # ------------------------------------------------------------------
    # Experiment 3: JEPA + SADL Scaling (Small -> Medium -> Large)
    # Reuse Exp2 multimodal as 'medium' to avoid redundant training.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("EXPERIMENT 3: JEPA + SADL Model Scaling (Small -> Medium -> Large)")
    print("=" * 72)

    scaling_results = {"medium": mutual_results["multimodal"]}
    for scale in ("small", "large"):
        cfg = MultimodalJEPAConfig(
            scale=scale,
            active_modalities=("vision", "text", "sensor"),
            enable_temporal=True,
            enable_cross_modal=True,
            enable_demand_reg=True,
            enable_sadl=True,
            demand_kind="sigreg",
            demand_weight=0.04,
            sadl_weight=0.15,
        )
        scaling_results[scale] = train_experiment(
            cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs_main,
            lr=1.5e-3 if scale == "small" else 1.0e-3,
            weight_decay=1e-3,
            warmup_epochs=2,
            grad_clip=1.0,
            seed=args.seed,
            device=dev,
            run_name=f"exp3_{scale}",
        )

    # Reorder scaling keys cleanly
    scaling_results = {k: scaling_results[k] for k in ("small", "medium", "large")}

    all_results = {
        "collapse_ablation": collapse_results,
        "mutual_learning": mutual_results,
        "scaling": scaling_results,
    }

    json_path = out_dir / "experiment_results.json"
    json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    svg1 = save_collapse_dashboard_svg(collapse_results, out_dir / "collapse_dynamics.svg")
    svg2 = save_multimodal_scaling_svg(mutual_results, scaling_results, out_dir / "multimodal_and_scaling.svg")

    print("\n" + "=" * 72)
    print("FINAL EXPERIMENT SUMMARY")
    print("=" * 72)

    print("\n[1] Collapse Ablation (Vision Encoder H):")
    print(f"  {'Run':14s} | {'Rank(H)':>7s} | {'Var/E(H)':>8s} | {'k_sup':>6s} | {'Cos(H)':>6s} | {'ProbeAcc':>8s} | {'PosR2':>6s} | {'V->A R@5':>8s}")
    for k, r in collapse_results.items():
        g = r["geometry"]["vision"]
        p = r["probes_H"]["vision"]
        ret = r["retrieval"].get("vision->sensor", {}).get("r@5", 0.0)
        print(
            f"  {k:14s} | {g['eff_rank_h']:7.1f} | {g['centered_frac_h']:8.3f} | "
            f"{g['k_supply']:6.3f} | {g['avg_cos_h']:6.3f} | {p['mean_cls_acc']*100:7.1f}% | "
            f"{p['pos1_r2']:6.2f} | {ret*100:7.1f}%"
        )

    print("\n[2] Cross-Modal Mutual Learning (Frozen Vision Encoder H):")
    print(f"  {'Run':14s} | {'Shape':>6s} | {'Color':>6s} | {'RelLR':>6s} | {'Quad':>6s} | {'Motion':>6s} | {'Mean':>6s} | {'PosR2':>6s}")
    for k, r in mutual_results.items():
        p = r["probes_H"]["vision"]
        print(
            f"  {k:14s} | {p['shape1']*100:5.1f}% | {p['color1']*100:5.1f}% | "
            f"{p['rel_lr']*100:5.1f}% | {p['quadrant']*100:5.1f}% | {p['motion']*100:5.1f}% | "
            f"{p['mean_cls_acc']*100:5.1f}% | {p['pos1_r2']:6.2f}"
        )

    print("\n[3] Model Scaling (Small -> Medium -> Large with SADL):")
    print(f"  {'Scale':8s} | {'Params':>8s} | {'Rank(H_V)':>9s} | {'Probe(V)':>8s} | {'PosR2':>6s} | {'V->A R@5':>8s} | {'V->T R@5':>8s} | {'Wld R@5':>8s}")
    for k, r in scaling_results.items():
        g = r["geometry"]["vision"]
        p = r["probes_H"]["vision"]
        ret = r["retrieval"]
        print(
            f"  {k:8s} | {r['params']:8d} | {g['eff_rank_h']:9.1f} | {p['mean_cls_acc']*100:7.1f}% | "
            f"{p['pos1_r2']:6.2f} | {ret['vision->sensor']['r@5']*100:7.1f}% | "
            f"{ret['vision->text']['r@5']*100:7.1f}% | {ret['vision_t+a->vision_t+1']['r@5']*100:7.1f}%"
        )

    print(f"\nSaved metrics -> {json_path}")
    print(f"Saved charts  -> {svg1} and {svg2}")


if __name__ == "__main__":
    main()
