"""Pure-Python SVG chart generator for JEPA + SADL experiment dashboards (zero matplotlib deps)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


PALETTE = {
    "vanilla": "#E11D48",         # crimson red
    "sigreg_only": "#F59E0B",     # amber
    "sigreg_sadl": "#10B981",     # emerald green
    "vicreg_sadl": "#3B82F6",     # blue
    "vision_only": "#64748B",     # slate
    "multimodal": "#10B981",      # emerald
    "small": "#6366F1",
    "medium": "#0EA5E9",
    "large": "#10B981",
}


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _line_panel(
    *,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    y_label: str,
    series: list[tuple[str, str, list[float]]],
    y_min: float | None = None,
    y_max: float | None = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 18, 34, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_vals = [v for _, _, ys in series for v in ys]
    lo = min(all_vals) if y_min is None else y_min
    hi = max(all_vals) if y_max is None else y_max
    if hi - lo < 1e-6:
        hi = lo + 1.0
    max_len = max((len(ys) for _, _, ys in series), default=1)

    elems = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{x0 + 16}" y="{y0 + 22}" font-size="13" font-weight="700" fill="#0F172A">{_esc(title)}</text>',
        f'<text x="{x0 + 14}" y="{y0 + pad_t + ph / 2}" font-size="10" fill="#64748B" '
        f'transform="rotate(-90 {x0 + 14} {y0 + pad_t + ph / 2})" text-anchor="middle">{_esc(y_label)}</text>',
    ]

    # Grid & Y ticks
    for i in range(5):
        frac = i / 4.0
        yv = lo + frac * (hi - lo)
        py = y0 + pad_t + ph * (1.0 - frac)
        elems.append(
            f'<line x1="{x0 + pad_l}" y1="{py:.1f}" x2="{x0 + pad_l + pw}" y2="{py:.1f}" '
            f'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lbl = f"{yv:.2f}" if hi <= 2.0 else f"{yv:.1f}"
        elems.append(
            f'<text x="{x0 + pad_l - 6}" y="{py + 3:.1f}" font-size="10" fill="#64748B" text-anchor="end">{lbl}</text>'
        )

    # X axis ticks
    elems.append(
        f'<line x1="{x0 + pad_l}" y1="{y0 + pad_t + ph}" x2="{x0 + pad_l + pw}" y2="{y0 + pad_t + ph}" '
        f'stroke="#CBD5E1" stroke-width="1"/>'
    )
    for ep_idx in sorted({0, max(0, max_len // 2), max(0, max_len - 1)}):
        px = x0 + pad_l + (pw * ep_idx / max(1, max_len - 1))
        elems.append(
            f'<text x="{px:.1f}" y="{y0 + pad_t + ph + 16}" font-size="10" fill="#64748B" text-anchor="middle">Ep {ep_idx + 1}</text>'
        )

    # Lines
    for label, color, ys in series:
        if not ys:
            continue
        pts = []
        for idx, val in enumerate(ys):
            px = x0 + pad_l + (pw * idx / max(1, len(ys) - 1))
            norm_y = (val - lo) / (hi - lo)
            py = y0 + pad_t + ph * (1.0 - max(0.0, min(1.0, norm_y)))
            pts.append(f"{px:.1f},{py:.1f}")
        elems.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" stroke-linecap="round" '
            f'stroke-linejoin="round" points="{" ".join(pts)}"/>'
        )
        # End dot
        last_x, last_y = pts[-1].split(",")
        elems.append(f'<circle cx="{last_x}" cy="{last_y}" r="3.5" fill="{color}"/>')

    return "\n".join(elems)


def _bar_panel(
    *,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    groups: list[str],
    series: list[tuple[str, str, list[float]]],
    y_max: float = 1.0,
    is_percent: bool = True,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 18, 36, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    elems = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{x0 + 16}" y="{y0 + 22}" font-size="13" font-weight="700" fill="#0F172A">{_esc(title)}</text>',
    ]

    for i in range(5):
        frac = i / 4.0
        yv = frac * y_max
        py = y0 + pad_t + ph * (1.0 - frac)
        elems.append(
            f'<line x1="{x0 + pad_l}" y1="{py:.1f}" x2="{x0 + pad_l + pw}" y2="{py:.1f}" '
            f'stroke="#F1F5F9" stroke-width="1"/>'
        )
        lbl = f"{int(round(yv * 100))}%" if is_percent else f"{yv:.1f}"
        elems.append(
            f'<text x="{x0 + pad_l - 6}" y="{py + 3:.1f}" font-size="10" fill="#64748B" text-anchor="end">{lbl}</text>'
        )

    n_groups = max(1, len(groups))
    n_series = max(1, len(series))
    group_w = pw / n_groups
    bar_w = min(32.0, (group_w * 0.74) / n_series)
    total_bars_w = bar_w * n_series

    for g_idx, g_name in enumerate(groups):
        gx_center = x0 + pad_l + (g_idx + 0.5) * group_w
        elems.append(
            f'<text x="{gx_center:.1f}" y="{y0 + pad_t + ph + 18}" font-size="10.5" fill="#334155" '
            f'text-anchor="middle">{_esc(g_name)}</text>'
        )
        start_x = gx_center - total_bars_w / 2.0
        for s_idx, (_label, color, vals) in enumerate(series):
            val = max(0.0, vals[g_idx]) if g_idx < len(vals) else 0.0
            frac = min(1.0, val / max(y_max, 1e-6))
            bh = frac * ph
            bx = start_x + s_idx * bar_w
            by = y0 + pad_t + ph - bh
            elems.append(
                f'<rect x="{bx + 1.5:.1f}" y="{by:.1f}" width="{max(4.0, bar_w - 3.0):.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{color}"/>'
            )
            txt = f"{val * 100:.0f}%" if is_percent else f"{val:.1f}"
            elems.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" font-size="9" font-weight="600" '
                f'fill="#334155" text-anchor="middle">{txt}</text>'
            )

    return "\n".join(elems)


def save_collapse_dashboard_svg(
    collapse_results: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save 4-panel SVG comparing Vanilla JEPA vs SIGReg-only vs SIGReg+SADL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    runs = [
        ("vanilla", "Vanilla JEPA (No Reg)", PALETTE["vanilla"]),
        ("sigreg_only", "JEPA + SIGReg Only", PALETTE["sigreg_only"]),
        ("sigreg_sadl", "JEPA + SIGReg + SADL", PALETTE["sigreg_sadl"]),
    ]
    present = [(k, lbl, col) for k, lbl, col in runs if k in collapse_results]

    rank_series = [
        (lbl, col, [ep["eff_rank_h"] for ep in collapse_results[k]["history"]])
        for k, lbl, col in present
    ]
    exc_series = [
        (lbl, col, [ep["centered_frac_h"] for ep in collapse_results[k]["history"]])
        for k, lbl, col in present
    ]
    supply_series = [
        (lbl, col, [ep["k_supply"] for ep in collapse_results[k]["history"]])
        for k, lbl, col in present
    ]

    probe_tasks = ["shape1", "color1", "rel_lr", "quadrant", "motion"]
    probe_labels = ["Shape", "Color", "Rel-LR", "Quadrant", "Motion"]
    probe_series = [
        (
            lbl,
            col,
            [collapse_results[k]["probes_H"]["vision"][t] for t in probe_tasks],
        )
        for k, lbl, col in present
    ]

    width, height = 980, 620
    legend_items = []
    lx = 24
    for _k, lbl, col in present:
        legend_items.append(
            f'<rect x="{lx}" y="44" width="12" height="12" rx="3" fill="{col}"/>'
            f'<text x="{lx + 18}" y="54" font-size="12" font-weight="600" fill="#1E293B">{_esc(lbl)}</text>'
        )
        lx += 210

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<style>text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}</style>
<rect width="{width}" height="{height}" fill="#F8FAFC"/>
<text x="24" y="30" font-size="18" font-weight="800" fill="#0F172A">JEPA Representation Collapse vs. SADL Demand-Supply Geometry</text>
{"".join(legend_items)}
{_line_panel(x0=20, y0=72, w=460, h=255, title="Encoder Effective Rank (H_vision)", y_label="Effective Rank", series=rank_series, y_min=0.0)}
{_line_panel(x0=500, y0=72, w=460, h=255, title="Encoder Centered Energy Fraction (Cov / E[H^2])", y_label="Var / Total Energy", series=exc_series, y_min=0.0, y_max=1.0)}
{_line_panel(x0=20, y0=345, w=460, h=255, title="Encoder Supply Capacity k = min(k_exc, k_tr)", y_label="Supply k", series=supply_series, y_min=0.0, y_max=1.0)}
{_bar_panel(x0=500, y0=345, w=460, h=255, title="Frozen Vision Encoder (H) Linear Probe Accuracy", groups=probe_labels, series=probe_series, y_max=1.0, is_percent=True)}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out


def save_multimodal_scaling_svg(
    mutual_results: dict[str, dict[str, Any]],
    scaling_results: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save 2-panel SVG summarizing Cross-Modal Mutual Learning and JEPA+SADL Scaling."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tasks = ["shape1", "color1", "rel_lr", "quadrant", "mean_cls_acc", "pos1_r2"]
    labels = ["Shape", "Color", "Rel-LR", "Quadrant", "Mean Cls", "Pos R2"]

    mutual_series = []
    if "vision_only" in mutual_results:
        mutual_series.append(
            (
                "Vision-Only JEPA+SADL",
                PALETTE["vision_only"],
                [mutual_results["vision_only"]["probes_H"]["vision"][t] for t in tasks],
            )
        )
    if "multimodal" in mutual_results:
        mutual_series.append(
            (
                "Multimodal Mutual JEPA+SADL (V+T+A)",
                PALETTE["multimodal"],
                [mutual_results["multimodal"]["probes_H"]["vision"][t] for t in tasks],
            )
        )

    scale_keys = [k for k in ("small", "medium", "large") if k in scaling_results]
    scale_labels = [
        f"{k.capitalize()} ({scaling_results[k]['params'] // 1000}k)"
        for k in scale_keys
    ]
    scale_series = [
        (
            "Vision Mean Probe",
            "#10B981",
            [scaling_results[k]["probes_H"]["vision"]["mean_cls_acc"] for k in scale_keys],
        ),
        (
            "Vision Pos R2",
            "#3B82F6",
            [scaling_results[k]["probes_H"]["vision"]["pos1_r2"] for k in scale_keys],
        ),
        (
            "V->Sensor R@5",
            "#8B5CF6",
            [scaling_results[k]["retrieval"].get("vision->sensor", {}).get("r@5", 0.0) for k in scale_keys],
        ),
    ]

    width, height = 980, 350
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<style>text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}</style>
<rect width="{width}" height="{height}" fill="#F8FAFC"/>
<text x="24" y="30" font-size="18" font-weight="800" fill="#0F172A">Cross-Modal Mutual Learning &amp; Model Scaling with MM-JEPA + SADL</text>
<rect x="24" y="44" width="12" height="12" rx="3" fill="{PALETTE["vision_only"]}"/>
<text x="42" y="54" font-size="11.5" font-weight="600" fill="#1E293B">Vision-Only JEPA+SADL</text>
<rect x="210" y="44" width="12" height="12" rx="3" fill="{PALETTE["multimodal"]}"/>
<text x="228" y="54" font-size="11.5" font-weight="600" fill="#1E293B">Multimodal Mutual JEPA+SADL (V+T+A)</text>
<rect x="500" y="44" width="12" height="12" rx="3" fill="#10B981"/>
<text x="518" y="54" font-size="11.5" font-weight="600" fill="#1E293B">Vision Probe</text>
<rect x="625" y="44" width="12" height="12" rx="3" fill="#3B82F6"/>
<text x="643" y="54" font-size="11.5" font-weight="600" fill="#1E293B">Pos R2</text>
<rect x="720" y="44" width="12" height="12" rx="3" fill="#8B5CF6"/>
<text x="738" y="54" font-size="11.5" font-weight="600" fill="#1E293B">V-&gt;Sensor R@5</text>
{_bar_panel(x0=20, y0=70, w=460, h=260, title="Cross-Modal Mutual Learning Gain on Vision Encoder (H)", groups=labels, series=mutual_series, y_max=1.0, is_percent=True)}
{_bar_panel(x0=500, y0=70, w=460, h=260, title="Scaling Stability (Small -> Medium -> Large) with SADL", groups=scale_labels, series=scale_series, y_max=1.0, is_percent=True)}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
