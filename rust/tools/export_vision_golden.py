# -*- coding: utf-8 -*-
"""Export deterministic offline vision golden fixtures from untouched Python v2.17.2.

Zero modification to `tnt_calc/` or `tests/`. Writes compact PNG/JSON fixtures into
`g:/tnt/rust/golden/vision_golden.json` so `crates/tnt-vision` integration tests can
verify numerical & behavioral parity (including real `tnt_minimap_seg.onnx` outputs,
FFT template NCC, wind OCR, minimap box/bounds/dots/terrain, and HUD detectors).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tnt_calc import hud_detectors, loadout_inspector, minimap_seg, vision
from tnt_calc.physics import PhysicsParams


def make_synthetic_minimap() -> np.ndarray:
    """Create a realistic 198x320 float32 [0,1] minimap with bezel, floor, hanging roof,
    green 1-screen viewport box, and ringed blue & red player dots.
    """
    mm = np.full((198, 320, 3), [0.45, 0.72, 0.90], dtype=np.float32)
    # Dark outer bezel (left, right, top, bottom)
    mm[:, :8] = [0.06, 0.08, 0.11]
    mm[:, 312:] = [0.06, 0.08, 0.11]
    mm[:4, :] = [0.06, 0.08, 0.11]
    mm[194:, :] = [0.06, 0.08, 0.11]

    # Solid brown floor with jet-black cartoon outline
    mm[140:192, 10:310] = [0.38, 0.27, 0.16]
    mm[139:142, 10:310] = [0.04, 0.04, 0.04]
    # Mid obstacle pillar
    mm[98:142, 148:172] = [0.32, 0.24, 0.18]
    mm[97:100, 147:173] = [0.04, 0.04, 0.04]
    mm[97:142, 147:150] = [0.04, 0.04, 0.04]
    mm[97:142, 170:173] = [0.04, 0.04, 0.04]

    # Hanging dark roof canopy anchored near top
    mm[6:64, 80:240] = [0.26, 0.16, 0.11]
    mm[62:66, 80:240] = [0.04, 0.04, 0.04]
    mm[6:66, 79:82] = [0.04, 0.04, 0.04]
    mm[6:66, 238:241] = [0.04, 0.04, 0.04]

    # Crisp neon-green 1-screen viewport box (x=36..176, y=72..154, AR=140/82=1.707)
    box_col = np.array([0.12, 0.96, 0.22], dtype=np.float32)
    mm[72:74, 36:177] = box_col
    mm[153:155, 36:177] = box_col
    mm[72:155, 36:38] = box_col
    mm[72:155, 175:177] = box_col

    # Helper to draw a circular dot with a crisp jet-black outline ring
    yy, xx = np.ogrid[:198, :320]

    def draw_dot(cx: float, cy: float, color: List[float]) -> None:
        dist = np.hypot(xx - cx, yy - cy)
        mm[(dist >= 3.2) & (dist <= 5.2)] = [0.03, 0.03, 0.03]
        mm[dist < 3.2] = color

    draw_dot(74.0, 134.0, [0.16, 0.68, 0.98])   # Blue self dot
    draw_dot(248.0, 134.0, [0.96, 0.16, 0.16])  # Red enemy dot
    return mm


def make_synthetic_wind_roi(direction: int, digits: str) -> np.ndarray:
    """Create a 96x220 float32 [0,1] wind ROI with a crisp yellow arrow and white digits."""
    H, W = 96, 220
    img = np.full((H, W, 3), [0.24, 0.50, 0.80], dtype=np.float32)
    if direction == 0:
        return img

    # Draw yellow horizontal arrow centered at (110, 34), width=116, body height=28, barb height=42
    yel = np.array([0.98, 0.86, 0.12], dtype=np.float32)
    ax1, ax2 = 52, 168
    cy = 34
    for x in range(ax1, ax2 + 1):
        if direction > 0:
            # Right-pointing arrow: shaft on left [52..136], flare+tip on right [136..168]
            if x < 136:
                half_h = 13
            else:
                t = (x - 136) / max(1.0, float(ax2 - 136))
                half_h = int(round(21 * (1.0 - t)))
        else:
            # Left-pointing arrow: tip+flare on left [52..84], shaft on right [84..168]
            if x > 84:
                half_h = 13
            else:
                t = (84 - x) / max(1.0, float(84 - ax1))
                half_h = int(round(21 * (1.0 - t)))
        if half_h >= 1:
            img[cy - half_h : cy + half_h + 1, x] = yel

    # Render crisp white digits from WIND_DIGIT_BITMAPS at 1.5x-2x inside the arrow shaft with comfortable yellow margins
    from tnt_calc.vision_templates import WIND_DIGIT_BITMAPS

    cx_cursor = 72 if direction > 0 else 96
    y_top = cy - 9
    for ch in digits:
        if ch == ".":
            img[y_top + 15 : y_top + 18, cx_cursor : cx_cursor + 3] = [0.98, 0.98, 0.98]
            cx_cursor += 6
            continue
        bm = WIND_DIGIT_BITMAPS[ch]
        bh = len(bm)
        bw = len(bm[0])
        for r in range(bh):
            for c in range(bw):
                if bm[r][c] == "#":
                    yy = y_top + int(round(r * 1.5))
                    xx = cx_cursor + int(round(c * 1.5))
                    img[yy : yy + 2, xx : xx + 2] = [0.98, 0.98, 0.98]
        cx_cursor += int(round(bw * 1.5)) + 5

    return img


def main() -> None:
    out_dir = REPO_ROOT / "rust" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)

    mm = make_synthetic_minimap()
    bnds_ex, bezel_q = vision.detect_minimap_bounds_ex(mm)
    box_rect, box_color = vision.detect_viewport_box(mm)
    blues, reds = vision.detect_minimap_dots(mm, (box_rect[2] - box_rect[0]) if box_rect else 140.0, bounds=bnds_ex)

    # ONNX 6ch input + probabilities
    minimap_seg.reset_session_for_tests()
    x_in = minimap_seg.build_6ch_input_f32(mm[bnds_ex[1] : bnds_ex[3], bnds_ex[0] : bnds_ex[2]])
    # Warmup + time
    probs = minimap_seg.predict_minimap_probs(mm, bnds_ex)
    assert probs is not None, "Python ONNX Runtime should run on tnt_minimap_seg.onnx"
    t0 = time.perf_counter()
    for _ in range(10):
        probs = minimap_seg.predict_minimap_probs(mm, bnds_ex)
    onnx_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    solid_p, ceil_p = probs

    solid_classic, _, _, src_classic = vision.build_terrain_and_ceiling_masks(
        mm, box_rect, blues, reds, bounds=bnds_ex, use_onnx=False
    )
    solid_onnx, ceil_onnx, _, src_onnx = vision.build_terrain_and_ceiling_masks(
        mm, box_rect, blues, reds, bounds=bnds_ex, use_onnx=True
    )

    wind_zero = make_synthetic_wind_roi(0, "0.0")
    wind_r28 = make_synthetic_wind_roi(1, "2.8")
    wind_l48 = make_synthetic_wind_roi(-1, "4.8")
    w0 = vision.detect_wind(wind_zero)
    wr = vision.detect_wind(wind_r28)
    wl = vision.detect_wind(wind_l48)

    # Full analyze_rois + recommend_tiered_shots
    t1 = time.perf_counter()
    for _ in range(5):
        det = vision.analyze_rois(mm, wind_r28, units_per_screen=12.0, self_team="blue")
    rois_ms = (time.perf_counter() - t1) * 1000.0 / 5.0

    params = PhysicsParams()
    assert det.dx is not None and det.dy is not None and det.facing is not None
    wind_eff = float(det.wind_dir or 0) * float(det.wind_mag or 0.0) * float(det.facing)
    tiers = vision.recommend_tiered_shots(det.dx, det.dy, wind_eff, 20.0, 80.0, params, det=det)
    has_ceil, ceil_bot_y, ceil_cov = vision.detect_overhead_ceiling(det)

    # Real PNG template NCC check
    bag_canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    hdr_tpl = loadout_inspector.load_template_rgb("assets/templates/common/hdr_my_bag.png")
    assert hdr_tpl is not None
    th, tw, _ = hdr_tpl.shape
    bag_canvas[52 : 52 + th, 320 : 320 + tw] = hdr_tpl
    ncc_hit = loadout_inspector.match_template_ncc(
        bag_canvas, hdr_tpl, roi_norm=(0.13, 0.03, 0.32, 0.12)
    )

    # Clamp safe target cases
    clamp_cases = [
        [0.02, 0.50],
        [0.10, 0.38],
        [0.20, 0.65],
        [0.50, 0.80],
        [0.82, 0.65],
        [0.88, 0.63],
        [0.88, 0.68],
    ]
    clamp_expected = [list(hud_detectors.clamp_safe_target_xy(x, y)) for x, y in clamp_cases]

    payload: Dict[str, Any] = {
        "python_bench_ms": {
            "onnx_predict_ms": round(onnx_ms, 3),
            "analyze_rois_onnx_ms": round(rois_ms, 3),
        },
        "minimap": {
            "bounds": list(bnds_ex),
            "bezel_quality": round(float(bezel_q), 4),
            "box_rect": [round(float(v), 3) for v in box_rect] if box_rect else None,
            "box_color": box_color,
            "blue_dots": [{"x": round(d.x, 3), "y": round(d.y, 3), "score": round(d.score, 3), "ring": round(d.ring_ratio, 3)} for d in blues],
            "red_dots": [{"x": round(d.x, 3), "y": round(d.y, 3), "score": round(d.score, 3), "ring": round(d.ring_ratio, 3)} for d in reds],
            "onnx_input_ch5_mean": round(float(x_in[0, 5].mean()), 6),
            "onnx_input_ch5_max": round(float(x_in[0, 5].max()), 6),
            "onnx_solid_mean": round(float(solid_p.mean()), 6),
            "onnx_solid_floor_prob": round(float(solid_p[160, 100]), 6),
            "onnx_solid_sky_prob": round(float(solid_p[40, 40]), 6),
            "onnx_ceil_mean": round(float(ceil_p.mean()), 6),
            "onnx_ceil_roof_prob": round(float(ceil_p[30, 160]), 6),
            "classic_solid_count": int(solid_classic.sum()),
            "onnx_solid_count": int(solid_onnx.sum()),
            "onnx_ceil_count": int(ceil_onnx.sum()) if ceil_onnx is not None else 0,
            "src_classic": src_classic,
            "src_onnx": src_onnx,
            "overhead_ceiling": [bool(has_ceil), round(float(ceil_bot_y), 3), round(float(ceil_cov), 3)],
        },
        "wind": {
            "zero": [int(w0[0]), float(w0[1]), round(float(w0[2]), 3)],
            "right_2_8": [int(wr[0]), float(wr[1]), round(float(wr[2]), 3)],
            "left_4_8": [int(wl[0]), float(wl[1]), round(float(wl[2]), 3)],
        },
        "analyze_rois": {
            "dx": round(float(det.dx), 4),
            "dy": round(float(det.dy), 4),
            "facing": int(det.facing),
            "wind_dir": int(det.wind_dir or 0),
            "wind_mag": float(det.wind_mag or 0.0),
            "tiers": [
                {
                    "tier_name": t.tier_name,
                    "angle": round(float(t.solution.angle_deg), 2),
                    "force": round(float(t.solution.force), 3),
                    "blocked": bool(t.obstruction.blocked),
                    "ceiling_blocked": bool(t.obstruction.ceiling_blocked),
                    "is_dig_fallback": bool(t.is_dig_fallback),
                }
                for t in tiers
            ],
        },
        "ncc_hdr_my_bag": list(ncc_hit) if ncc_hit is not None else None,
        "clamp_cases": clamp_cases,
        "clamp_expected": clamp_expected,
    }

    out_path = out_dir / "vision_golden.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported vision golden to {out_path}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
