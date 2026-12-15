#!/usr/bin/env python3
"""Generate high-CTR 3:4 (Xiaohongshu) and 9:16 (Douyin/Channels) cover images
for tiny-mm-jepa using real experiment curves from outputs/experiment_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

BG_TOP = np.array([8, 13, 28], dtype=np.float32)
BG_BOT = np.array([16, 28, 52], dtype=np.float32)
CARD_BG = (20, 31, 56, 245)
CARD_BORDER = (56, 78, 118, 255)
TEXT_MAIN = (248, 250, 252, 255)
TEXT_MUTED = (148, 163, 184, 255)
GREEN = (16, 185, 129, 255)
GREEN_BRIGHT = (52, 211, 153, 255)
BLUE = (56, 189, 248, 255)
AMBER = (251, 191, 36, 255)
RED = (244, 63, 94, 255)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]
        if bold
        else ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Light.ttc"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_bg(w: int, h: int) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    grad = BG_TOP[None, None, :] * (1.0 - y) + BG_BOT[None, None, :] * y
    arr = np.broadcast_to(grad, (h, w, 3)).astype(np.uint8).copy()
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    # Rich ambient glow orbs for visual depth
    draw.ellipse((-int(w * 0.2), -int(h * 0.1), int(w * 0.72), int(h * 0.45)), fill=(16, 185, 129, 34))
    draw.ellipse((int(w * 0.38), int(h * 0.48), int(w * 1.28), int(h * 1.05)), fill=(56, 189, 248, 28))
    # Subtle tech grid lines
    step = 84
    for gx in range(0, w, step):
        draw.line((gx, 0, gx, h), fill=(148, 163, 184, 10), width=1)
    for gy in range(0, h, step):
        draw.line((0, gy, w, gy), fill=(148, 163, 184, 10), width=1)
    return img


def draw_curve_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    results: dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=32, fill=CARD_BG, outline=(52, 211, 153, 150), width=3)
    draw.text((x0 + 38, y0 + 30), "实测编码器有效秩 Rank(H) 曲线", font=load_font(38, bold=True), fill=TEXT_MAIN)

    # Compact inline legend
    leg = [
        ("无正则", RED),
        ("仅 SIGReg", AMBER),
        ("SIGReg + SADL", GREEN_BRIGHT),
    ]
    lx = x0 + 38
    ly = y0 + 88
    for lbl, col in leg:
        draw.rounded_rectangle((lx, ly + 4, lx + 26, ly + 28), radius=6, fill=col)
        draw.text((lx + 36, ly), lbl, font=load_font(28, bold=True), fill=TEXT_MUTED if col != GREEN_BRIGHT else GREEN_BRIGHT)
        lx += 225 if "SIGReg +" not in lbl else 260

    px0, py0, px1, py1 = x0 + 96, y0 + 150, x1 - 54, y1 - 54
    pw, ph = px1 - px0, py1 - py0
    y_max = 56.0

    for i in range(5):
        frac = i / 4.0
        yv = int(round(frac * y_max))
        py = int(py1 - frac * ph)
        draw.line((px0, py, px1, py), fill=(51, 65, 85, 160), width=2)
        lbl = str(yv)
        lw = draw.textbbox((0, 0), lbl, font=load_font(26))[2]
        draw.text((px0 - 16 - lw, py - 14), lbl, font=load_font(26), fill=TEXT_MUTED)

    draw.line((px0, py1, px1, py1), fill=(100, 116, 139, 255), width=3)

    col_res = results["collapse_ablation"]
    series = [
        (RED, [ep["eff_rank_h"] for ep in col_res["vanilla"]["history"]], "3.1", -36),
        (AMBER, [ep["eff_rank_h"] for ep in col_res["sigreg_only"]["history"]], "13.6", -40),
        (GREEN_BRIGHT, [ep["eff_rank_h"] for ep in col_res["sigreg_sadl"]["history"]], "49.7 (3.65×)", -54),
    ]

    # Precompute points for all 3 series
    all_pts = []
    for col, ys, end_lbl, y_off in series:
        n = len(ys)
        pts = [
            (
                px0 + int((idx / (n - 1)) * pw),
                py1 - int(max(0.0, min(1.0, val / y_max)) * ph),
            )
            for idx, val in enumerate(ys)
        ]
        all_pts.append((col, pts, end_lbl, y_off))

    # Draw subtle green shaded area FIRST so red & amber curves render crisply on top
    green_pts = all_pts[-1][1]
    area_layer = Image.new("RGBA", draw._image.size, (0, 0, 0, 0))
    adraw = ImageDraw.Draw(area_layer, "RGBA")
    adraw.polygon(green_pts + [(px1, py1), (px0, py1)], fill=(16, 185, 129, 42))
    draw._image.alpha_composite(area_layer)

    # Now draw all three lines + end dots + value labels cleanly on top
    for col, pts, end_lbl, y_off in all_pts:
        if col == GREEN_BRIGHT:
            glow = Image.new("RGBA", draw._image.size, (0, 0, 0, 0))
            ImageDraw.Draw(glow, "RGBA").line(pts, fill=(16, 185, 129, 95), width=18)
            draw._image.alpha_composite(glow)

        draw.line(pts, fill=col, width=9 if col == GREEN_BRIGHT else 7)
        ex, ey = pts[-1]
        r = 12 if col == GREEN_BRIGHT else 9
        draw.ellipse((ex - r, ey - r, ex + r, ey + r), fill=col)

        f_val = load_font(34 if col == GREEN_BRIGHT else 28, bold=True)
        vw = draw.textbbox((0, 0), end_lbl, font=f_val)[2]
        tx = min(px1 - vw, ex - vw - 8)
        ty = max(py0 - 12, min(py1 - 36, ey + y_off))
        draw.text((tx, ty), end_lbl, font=f_val, fill=col)


def render_cover(w: int, h: int, results: dict[str, Any], out_path: Path) -> None:
    """Render high-CTR cover in a unified 1242x1656 design adapted cleanly to 3:4 or 9:16."""
    # Design in crisp 1242 x 1656 logical grid, then center cleanly inside target canvas
    dw, dh = 1242, 1656
    layer = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")

    # 1. Top category pill
    pill = "JEPA × SADL  本机代码实测"
    f_pill = load_font(36, bold=True)
    pw = draw.textbbox((0, 0), pill, font=f_pill)[2]
    px0 = (dw - pw - 68) // 2
    draw.rounded_rectangle(
        (px0, 74, px0 + pw + 68, 148),
        radius=37,
        fill=(16, 185, 129, 38),
        outline=(52, 211, 153, 210),
        width=3,
    )
    draw.text((px0 + 34, 92), pill, font=f_pill, fill=GREEN_BRIGHT)

    # 2. Giant ultra-legible thumbnail headline
    h1 = "我相信浙大孙俊涵"
    f_h1 = load_font(126, bold=True)
    w1 = draw.textbbox((0, 0), h1, font=f_h1)[2]
    # Subtle drop shadow for punch
    draw.text(((dw - w1) // 2 + 4, 206 + 4), h1, font=f_h1, fill=(0, 0, 0, 140))
    draw.text(((dw - w1) // 2, 206), h1, font=f_h1, fill=GREEN_BRIGHT)

    h2 = "因为我用代码跑通了"
    f_h2 = load_font(94, bold=True)
    w2 = draw.textbbox((0, 0), h2, font=f_h2)[2]
    draw.text(((dw - w2) // 2 + 3, 368 + 3), h2, font=f_h2, fill=(0, 0, 0, 130))
    draw.text(((dw - w2) // 2, 368), h2, font=f_h2, fill=TEXT_MAIN)

    # 3. Bold keyword banner strip
    banner = "防坍塌  ×  跨模态互学  ×  12× Scaling"
    f_ban = load_font(44, bold=True)
    bw = draw.textbbox((0, 0), banner, font=f_ban)[2]
    bx0 = (dw - bw - 76) // 2
    draw.rounded_rectangle(
        (bx0, 504, bx0 + bw + 76, 592),
        radius=24,
        fill=(251, 191, 36, 32),
        outline=(251, 191, 36, 210),
        width=3,
    )
    draw.text((bx0 + 38, 524), banner, font=f_ban, fill=AMBER)

    # 4. Real experimental curve centerpiece
    draw_curve_card(draw, (64, 646, dw - 64, 1170), results)

    # 5. Two huge contrast KPI boxes
    kpis = [
        ("跨模态互学 · 视觉空间精度", "69.7% → 96.9%", "单靠隐空间互学暴涨 +27.2%", BLUE),
        ("12 倍小规模 Scaling 实测", "全程零坍塌", "50万 → 600万参数 · Pos R^2=0.95", AMBER),
    ]
    cw = 540
    gap = 34
    sx = 64
    ky = 1212
    for hd, big, sub, col in kpis:
        draw.rounded_rectangle((sx, ky, sx + cw, ky + 266), radius=28, fill=CARD_BG, outline=(col[0], col[1], col[2], 200), width=3)
        draw.text((sx + 32, ky + 28), hd, font=load_font(30, bold=True), fill=TEXT_MUTED)
        draw.text((sx + 32, ky + 88), big, font=load_font(62, bold=True), fill=col)
        draw.text((sx + 32, ky + 188), sub, font=load_font(28, bold=True), fill=TEXT_MAIN)
        sx += cw + gap

    # 6. Humble open-source footer
    ft = "对照开源 SADL 复现验证 · tiny-mm-jepa 代码已开源"
    f_ft = load_font(32, bold=True)
    fw = draw.textbbox((0, 0), ft, font=f_ft)[2]
    draw.text(((dw - fw) // 2, 1540), ft, font=f_ft, fill=TEXT_MUTED)

    bg = make_bg(w, h)
    if (w, h) == (dw, dh):
        bg.paste(layer, (0, 0), layer)
    else:
        # Fit into 9:16 with safe top/bottom clearance
        scale = min((w - 60) / dw, (h - 320) / dh)
        nw, nh = int(round(dw * scale)), int(round(dh * scale))
        resized = layer.resize((nw, nh), Image.Resampling.LANCZOS)
        bg.paste(resized, ((w - nw) // 2, (h - nh) // 2 - 20), resized)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bg.save(out_path, quality=95)
    print(f"Saved cover -> {out_path} ({w}x{h})")


def main() -> None:
    results = json.loads((ROOT / "outputs" / "experiment_results.json").read_text(encoding="utf-8"))
    render_cover(1242, 1656, results, ROOT / "outputs" / "cover_xhs_3x4.jpg")
    render_cover(1080, 1920, results, ROOT / "outputs" / "cover_9x16.jpg")


if __name__ == "__main__":
    main()
