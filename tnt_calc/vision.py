# -*- coding: utf-8 -*-
"""Real-time passive screen-region computer vision for TNT minimap & wind HUD.

Zero external OCR/OpenCV/Pillow dependencies at runtime — pure NumPy operations
taking ~4 ms per frame on a typical Windows desktop crop.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
import math
import threading
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

# Eagerly resolve NumPy 2.x lazy submodules (`median` / `percentile`) at import time
# so the very first live battle frame never suffers a ~32 ms lazy-import stall.
_ = np.median(np.zeros(1, dtype=np.float32))

from .hud_detectors import TALL_MINIMAP_ROI, InWorldHpBar
from .physics import (
    PhysicsParams,
    ShotSolution,
    sample_trajectory,
    solve_angle_for_target_force,
    solve_force_for_angle,
)
from .vision_templates import WIND_DIGIT_BITMAPS

# Normalized ROI bounds inside the game battle viewport (resolution-independent)
MINIMAP_ROI = (0.00, 0.00, 0.28, 0.31)   # (x1, y1, x2, y2)
WIND_ROI = (0.43, 0.00, 0.57, 0.14)      # (x1, y1, x2, y2)
PASS_ROI = (0.44, 0.19, 0.56, 0.32)      # (x1, y1, x2, y2) top-center PASS button (own turn only)

# Full-screen scene states
SCENE_BATTLE = "battle"
SCENE_ROOM = "room"
SCENE_LOADING = "loading"
SCENE_LOBBY = "lobby"
SCENE_UNKNOWN = "unknown"

SCENE_LABELS: Dict[str, str] = {
    SCENE_BATTLE: "战斗中",
    SCENE_ROOM: "房间中",
    SCENE_LOADING: "匹配/加载中",
    SCENE_LOBBY: "大厅/非战斗",
    SCENE_UNKNOWN: "识别中",
}


@dataclass
class SceneClassification:
    """Full-screen (or ROI-fallback) game scene classification result."""

    scene: str = SCENE_UNKNOWN
    confidence: float = 0.0
    battle_score: float = 0.0
    battle_hits: int = 0
    room_score: float = 0.0
    loading_score: float = 0.0
    cues: Dict[str, float] = field(default_factory=dict)
    full_screen: bool = False

    @property
    def label(self) -> str:
        return SCENE_LABELS.get(self.scene, "识别中")


@dataclass
class DotCandidate:
    x: float
    y: float
    score: float
    ring_ratio: float


@dataclass
class ObstructionResult:
    """Collision check result for one firing trajectory against live minimap terrain."""

    blocked: bool = False
    hit_point: Optional[Tuple[float, float]] = None  # (mx, my) in original mm_rgb coords
    hit_progress: float = 1.0  # 0..1 fraction along trajectory
    solid_distance_units: float = 0.0  # estimated solid obstacle thickness crossed (in 距)
    out_of_bounds: bool = False
    ceiling_blocked: bool = False  # True when colliding with or trying to lob over an overhead roof/cave ceiling
    minimap_points: List[Tuple[float, float]] = field(default_factory=list)
    first_segment_units: float = 0.0  # thickness of the FIRST continuous solid barrier crossed (in 距)
    max_segment_units: float = 0.0    # thickness of the thickest single solid barrier crossed (in 距)
    segment_count: int = 0            # number of distinct solid walls/islands crossed
    first_hit_dist_units: float = 0.0 # straight-line distance from self to first impact point (in 距)


@dataclass
class TierRecommendation:
    """One actionable shot recommendation for a trajectory tier (高抛 / 半抛 / 低抛 / 最易打穿)."""

    tier_name: str
    solution: ShotSolution
    obstruction: ObstructionResult
    is_dig_fallback: bool = False
    out_of_sector: bool = False


@dataclass
class FrameDetection:
    """Structured recognition result from one battle viewport frame."""

    # Minimap results (in minimap crop pixel coords)
    box_rect: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)
    box_color: Optional[str] = None  # "green" | "magenta" | "orange" | None
    box_width: Optional[float] = None
    box_height: Optional[float] = None
    viewport_aspect: Optional[float] = None  # real game viewport width / height (e.g. 1280/720)
    minimap_bounds: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) inside mm_rgb
    bezel_quality: float = 0.0  # 0..1 crisp dark outer bezel confidence
    terrain_mask: Optional[np.ndarray] = None  # bool mask at canonical scale
    ceiling_mask: Optional[np.ndarray] = None  # bool mask of verified overhead ceilings (ONNX multi-semantic)
    terrain_source: str = ""  # "onnx_hybrid" | "classic" | ""
    terrain_scale: float = 1.0  # canonical_h / orig_mm_h
    blue_dots: List[DotCandidate] = field(default_factory=list)
    red_dots: List[DotCandidate] = field(default_factory=list)
    self_dot: Optional[DotCandidate] = None
    enemy_dot: Optional[DotCandidate] = None
    enemy_count: int = 0
    enemy_index: int = 0

    # Full-screen / ROI scene classification
    scene: str = SCENE_UNKNOWN
    scene_confidence: float = 0.0
    scene_cues: Dict[str, float] = field(default_factory=dict)

    # Auto-team detection cues
    pass_visible: Optional[bool] = None
    inferred_team: Optional[str] = None  # "blue" | "red" | None
    inferred_team_tier: int = 0          # 3=BattleInfo, 2=top-bar/PASS+box, 1=tentative, 0=none

    # Geometry in 屏距 (when both self & enemy + box_width available, or dual in-world HP bars)
    dx: Optional[float] = None
    dy: Optional[float] = None
    facing: Optional[int] = None

    # Wind results (screen direction: -1 left, 0 none, +1 right)
    wind_dir: Optional[int] = None
    wind_mag: Optional[float] = None
    wind_conf: float = 0.0
    wind_arrow_rect: Optional[Tuple[int, int, int, int]] = None  # inside wind crop

    # Enhanced full-screen HUD & cross-validation metadata (migrated from battle-tested auto-farm)
    used_tall_minimap: bool = False
    border_dot_rescued: bool = False
    dial_facing: Optional[int] = None            # +1 right, -1 left, None unknown (from angle dial red wedge)
    dial_angle_deg: Optional[float] = None       # Live aiming ray angle in degrees (-45..89)
    dial_sector_min: Optional[float] = None      # Live slope-tilted red reachable sector lower bound
    dial_sector_max: Optional[float] = None      # Live slope-tilted red reachable sector upper bound
    dial_confidence: float = 0.0
    turn_countdown_active: Optional[bool] = None
    chat_open: bool = False
    battle_info_rows_count: int = 0
    alive_blue: Optional[int] = None
    alive_red: Optional[int] = None
    inworld_fusion_source: str = ""              # "" | "inworld_both" | "inworld_hybrid" | "inworld_anchor"
    inworld_self_norm: Optional[Tuple[float, float]] = None
    inworld_enemy_norm: Optional[Tuple[float, float]] = None
    power_fill: float = 0.0
    power_mark: Optional[float] = None
    sub_scene: str = ""                          # "" | "matching" | "vs_loading" | "score_table" | "card_flip"


def _blur3(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr, 1, mode="constant")
    k = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32) / 16.0
    out = np.zeros_like(arr)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * p[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return out


def _build_templates() -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for d, rows in WIND_DIGIT_BITMAPS.items():
        arr = np.array([[1.0 if ch == "#" else 0.0 for ch in r] for r in rows], dtype=np.float32)
        out[d] = _blur3(np.pad(arr, 1, mode="constant"))
    return out


_DIGIT_TEMPLATES: Dict[str, np.ndarray] = _build_templates()


def _build_template_groups() -> List[Tuple[int, int, List[str], np.ndarray, np.ndarray]]:
    """Pre-group and zero-mean unit-normalize digit templates by `(th, tw)` for single-pass vectorized NCC."""
    by_shape: Dict[Tuple[int, int], List[str]] = {}
    for d, tmpl in _DIGIT_TEMPLATES.items():
        by_shape.setdefault(tmpl.shape, []).append(d)
    groups: List[Tuple[int, int, List[str], np.ndarray, np.ndarray]] = []
    for (th, tw), digits in by_shape.items():
        tmpl_ar = np.array([(tw - 2) / max(1.0, float(th - 2)) for _ in digits], dtype=np.float32)
        rows = []
        for d in digits:
            b = _DIGIT_TEMPLATES[d] - float(_DIGIT_TEMPLATES[d].mean())
            nb = float(np.linalg.norm(b))
            rows.append((b / nb if nb > 1e-6 else np.zeros_like(b)).reshape(-1))
        groups.append((th, tw, digits, np.stack(rows, axis=0), tmpl_ar))
    return groups


_DIGIT_TEMPLATE_GROUPS = _build_template_groups()


def _max3(rgb: np.ndarray) -> np.ndarray:
    """Fast 3-channel elementwise max (~5.7x faster than `rgb.max(axis=2)` on float32 slices)."""
    return np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def _min3(rgb: np.ndarray) -> np.ndarray:
    """Fast 3-channel elementwise min (~5.7x faster than `rgb.min(axis=2)` on float32 slices)."""
    return np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def _rgb_to_sv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized float32 RGB [0,1] -> (S, V) when hue H is unused."""
    mx = _max3(rgb)
    mn = _min3(rgb)
    eps = np.float32(1e-6)
    s = np.where(mx > eps, (mx - mn) / np.maximum(mx, eps), np.float32(0.0))
    return s, mx


def rgb_to_hsv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Branchless float32 vectorized RGB [0,1] -> HSV (H in [0,360), S, V in [0,1], ~2.1x faster)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    eps = np.float32(1e-6)
    inv_df = np.float32(60.0) / np.maximum(df, eps)
    hr = (g - b) * inv_df
    hr = np.where(hr < np.float32(0.0), hr + np.float32(360.0), hr)
    hg = (b - r) * inv_df + np.float32(120.0)
    hb = (r - g) * inv_df + np.float32(240.0)
    h = np.where(df > eps, np.where(mx == r, hr, np.where(mx == g, hg, hb)), np.float32(0.0))
    s = np.where(mx > eps, df / np.maximum(mx, eps), np.float32(0.0))
    return h, s, mx


@lru_cache(maxsize=256)
def _bilinear_axis_params(in_len: int, out_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached 1D separable bilinear indices & weights for repeated canonical ROI resizes."""
    xs = np.linspace(0.0, max(0.0, in_len - 1.0), out_len, dtype=np.float32)
    i0 = np.floor(xs).astype(np.int32)
    i1 = np.minimum(i0 + 1, in_len - 1)
    w = (xs - i0).astype(np.float32)
    return (i0, i1, w)


def _resize_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable 1D pure-NumPy bilinear resize for 2D float patches (bit-identical, cached axis params)."""
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.copy()
    y0, y1, wy1 = _bilinear_axis_params(in_h, out_h)
    wy = wy1[:, None]
    r0 = arr[y0]
    row_interp = r0 + (arr[y1] - r0) * wy
    x0, x1, wx1 = _bilinear_axis_params(in_w, out_w)
    wx = wx1[None, :]
    c0 = row_interp[:, x0]
    return c0 + (row_interp[:, x1] - c0) * wx


def _horizontal_shear_bilinear(arr: np.ndarray, shear_k: float) -> np.ndarray:
    """Pure-NumPy horizontal de-shear: x_src = x_dst - shear_k * (y - cy)."""
    h, w = arr.shape
    cy = 0.5 * (h - 1)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    x_src = xs - shear_k * (ys - cy)
    x0 = np.floor(x_src).astype(np.int32)
    x1 = x0 + 1
    wx = x_src - x0
    valid0 = (x0 >= 0) & (x0 < w)
    valid1 = (x1 >= 0) & (x1 < w)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    row_idx = np.arange(h, dtype=np.int32)[:, None]
    v0 = np.where(valid0, arr[row_idx, x0c], 0.0)
    v1 = np.where(valid1, arr[row_idx, x1c], 0.0)
    return v0 * (1.0 - wx) + v1 * wx


def _detect_colored_box(
    ch: np.ndarray,
    valid_mask: np.ndarray,
    ridge_thresh: float,
    min_cov: float,
    min_s0: float,
    min_s1: float,
    allow_occluded: bool = True,
) -> Optional[Tuple[Tuple[float, float, float, float], float]]:
    """Fast O(1)-per-candidate prefix-sum detector for a crisp rectangular viewport box in channel `ch`."""
    H, W = ch.shape
    pad = max(2, min(4, W // 85))

    # Interior symmetric ridge + one-sided contrast near crop borders (handles y=0/x=0 corner snaps)
    v_ridge = np.zeros_like(ch)
    v_ridge[:, pad : W - pad] = np.maximum(
        0.0, ch[:, pad : W - pad] - 0.5 * (ch[:, : W - 2 * pad] + ch[:, 2 * pad :])
    )
    v_ridge[:, :pad] = np.maximum(0.0, ch[:, :pad] - ch[:, pad : 2 * pad])
    v_ridge[:, W - pad :] = np.maximum(0.0, ch[:, W - pad :] - ch[:, W - 2 * pad : W - pad])

    h_ridge = np.zeros_like(ch)
    h_ridge[pad : H - pad, :] = np.maximum(
        0.0, ch[pad : H - pad, :] - 0.5 * (ch[: H - 2 * pad, :] + ch[2 * pad :, :])
    )
    h_ridge[:pad, :] = np.maximum(0.0, ch[:pad, :] - ch[pad : 2 * pad, :])
    h_ridge[H - pad :, :] = np.maximum(0.0, ch[H - pad :, :] - ch[H - 2 * pad : H - pad, :])

    vm = (v_ridge > ridge_thresh) & valid_mask
    hm = (h_ridge > ridge_thresh) & valid_mask
    if int(vm.sum()) < 24 or int(hm.sum()) < 24:
        return None

    col_s = np.convolve(vm.sum(axis=0).astype(np.float32), [1.0, 1.0, 1.0], mode="same")
    row_s = np.convolve(hm.sum(axis=1).astype(np.float32), [1.0, 1.0, 1.0], mode="same")

    def top_peaks(scores: np.ndarray, min_val: float, min_dist: int) -> List[Tuple[float, float]]:
        peaks: List[Tuple[float, float]] = []
        for idx in np.argsort(scores)[::-1]:
            if scores[idx] < min_val:
                break
            ii = int(idx)
            if all(abs(ii - p[0]) >= min_dist for p in peaks):
                lo, hi = max(0, ii - 2), min(len(scores), ii + 3)
                w = scores[lo:hi]
                pos = float(np.sum(np.arange(lo, hi) * w) / max(1e-6, float(np.sum(w))))
                peaks.append((pos, float(scores[ii])))
            if len(peaks) >= 12:
                break
        return sorted(peaks, key=lambda p: p[0])

    vl = top_peaks(col_s, max(8.0, H * 0.09), max(5, W // 45))
    hl = top_peaks(row_s, max(12.0, W * 0.09), max(5, H // 35))
    synth_h_ys: set[int] = set()
    if allow_occluded and len(vl) >= 2 and len(hl) >= 1:
        # Rescue 3-sided boxes whose top/bottom border is dimmed by blending onto the dark minimap bezel
        # (e.g. bright yellow viewport box touching y=3..4 top bezel in airship/sky maps).
        if not any(p[0] <= 10.0 for p in hl):
            if any(vm[:10, max(0, int(round(p[0])) - 2) : min(W, int(round(p[0])) + 3)].any() for p in vl):
                hl = [(4.0, 0.0)] + hl
                synth_h_ys.add(4)
        if not any(p[0] >= float(H) - 11.0 for p in hl):
            if any(vm[max(0, H - 10) :, max(0, int(round(p[0])) - 2) : min(W, int(round(p[0])) + 3)].any() for p in vl):
                sy_bot = H - 4
                hl = hl + [(float(sy_bot), 0.0)]
                synth_h_ys.add(sy_bot)
    if len(vl) < 2 or len(hl) < 2:
        return None

    v_xs = [int(round(p[0])) for p in vl]
    h_ys = [int(round(p[0])) for p in hl]
    v_cs = [
        np.concatenate(([0], np.cumsum(vm[:, max(0, ix - 2) : min(W, ix + 3)].any(axis=1), dtype=np.int32)))
        for ix in v_xs
    ]
    h_cs = [
        np.concatenate(([0], np.cumsum(hm[max(0, iy - 2) : min(H, iy + 3), :].any(axis=0), dtype=np.int32)))
        for iy in h_ys
    ]
    v_rcs = [
        np.concatenate(([0.0], np.cumsum(v_ridge[:, max(0, ix - 2) : min(W, ix + 3)].max(axis=1), dtype=np.float64)))
        for ix in v_xs
    ]
    h_rcs = [
        np.concatenate(([0.0], np.cumsum(h_ridge[max(0, iy - 2) : min(H, iy + 3), :].max(axis=0), dtype=np.float64)))
        for iy in h_ys
    ]
    ch_int: Optional[np.ndarray] = None

    best_rect: Optional[Tuple[float, float, float, float]] = None
    best_sc = -1.0
    for i in range(len(vl)):
        x1 = vl[i][0]
        ix1 = v_xs[i]
        vcs_i = v_cs[i]
        vrcs_i = v_rcs[i]
        for j in range(i + 1, len(vl)):
            x2 = vl[j][0]
            bw = x2 - x1
            if not (W * 0.21 <= bw <= W * 0.94):
                continue
            ix2 = v_xs[j]
            vcs_j = v_cs[j]
            vrcs_j = v_rcs[j]
            dx_len = max(1, ix2 - ix1 + 1)
            for a in range(len(hl)):
                y1 = hl[a][0]
                iy1 = h_ys[a]
                hcs_a = h_cs[a]
                hrcs_a = h_rcs[a]
                for c in range(a + 1, len(hl)):
                    y2 = hl[c][0]
                    bh = y2 - y1
                    if bh < H * 0.10:
                        continue
                    ar = bw / bh
                    if not (1.10 <= ar <= 2.45):
                        continue
                    iy2 = h_ys[c]
                    dy_len = max(1, iy2 - iy1 + 1)
                    top = float(hcs_a[ix2 + 1] - hcs_a[ix1]) / dx_len
                    bot = float(h_cs[c][ix2 + 1] - h_cs[c][ix1]) / dx_len
                    lft = float(vcs_i[iy2 + 1] - vcs_i[iy1]) / dy_len
                    rgt = float(vcs_j[iy2 + 1] - vcs_j[iy1]) / dy_len
                    is_synth_top = iy1 in synth_h_ys
                    is_synth_bot = iy2 in synth_h_ys
                    if is_synth_top and is_synth_bot:
                        continue
                    if is_synth_top or is_synth_bot:
                        # Bezel-clipped 3-sided rescue: require all 3 real sides crisp & strong!
                        real_3 = (bot, lft, rgt) if is_synth_top else (top, lft, rgt)
                        if min(real_3) < 0.72 or (sum(real_3) / 3.0) < 0.80 or not (1.35 <= ar <= 2.15):
                            continue
                        mean_r3 = (
                            (
                                (h_rcs[c][ix2 + 1] - h_rcs[c][ix1]) / dx_len
                                if is_synth_top
                                else (hrcs_a[ix2 + 1] - hrcs_a[ix1]) / dx_len
                            )
                            + (vrcs_i[iy2 + 1] - vrcs_i[iy1]) / dy_len
                            + (vrcs_j[iy2 + 1] - vrcs_j[iy1]) / dy_len
                        ) / 3.0
                        cov3 = sum(real_3) / 3.0
                        sc = 0.88 * cov3 + 0.45 * min(1.0, mean_r3 * 3.0)
                        if sc > best_sc:
                            best_sc = sc
                            best_rect = (x1, y1, x2, y2)
                        continue
                    cov = 0.25 * (top + bot + lft + rgt)
                    if cov < min_cov - 0.04:
                        continue
                    sides = sorted((top, bot, lft, rgt))
                    if sides[1] < min_s1 - 0.04:
                        continue
                    in_y1, in_y2 = min(H - 1, iy1 + 3), max(iy1 + 4, iy2 - 2)
                    in_x1, in_x2 = min(W - 1, ix1 + 3), max(ix1 + 4, ix2 - 2)
                    if in_y2 > in_y1 and in_x2 > in_x1:
                        if ch_int is None:
                            ch_int = (
                                np.pad(ch.astype(np.float64), ((1, 0), (1, 0)), mode="constant")
                                .cumsum(axis=0)
                                .cumsum(axis=1)
                            )
                        area = float((in_y2 - in_y1) * (in_x2 - in_x1))
                        in_val = float(
                            ch_int[in_y2, in_x2] - ch_int[in_y1, in_x2] - ch_int[in_y2, in_x1] + ch_int[in_y1, in_x1]
                        ) / area
                    else:
                        in_val = 0.0

                    strong_4 = sides[0] > min_s0 and sides[1] > min_s1 and cov > min_cov
                    occluded_1 = (
                        allow_occluded
                        and sides[0] > 0.06
                        and sides[1] > min_s1 - 0.04
                        and sides[2] > 0.50
                        and cov > min_cov - 0.04
                        and in_val > 0.020
                    )
                    if not (strong_4 or occluded_1):
                        continue
                    # Weight by actual border ridge intensity so bright pink/green viewport boxes always beat
                    # weak purple-sky-to-bezel edges on dark purple night/space maps!
                    mean_r = 0.25 * (
                        (hrcs_a[ix2 + 1] - hrcs_a[ix1]) / dx_len
                        + (h_rcs[c][ix2 + 1] - h_rcs[c][ix1]) / dx_len
                        + (vrcs_i[iy2 + 1] - vrcs_i[iy1]) / dy_len
                        + (vrcs_j[iy2 + 1] - vrcs_j[iy1]) / dy_len
                    )
                    sc = cov + 0.50 * min(1.0, mean_r * 3.0) + 0.08 * max(0.0, min(1.0, in_val * 4.0))
                    # Penalize uncropped interior boxes with extreme non-16:9 aspect ratios (e.g. flat 2.44x
                    # golden '福' tiles or tall 1.19x sky patches) so genuine 16:9 viewport boxes always win!
                    touches_tb = (y1 <= 8.0) or (y2 >= float(H) - 8.0)
                    touches_lr = (x1 <= 8.0) or (x2 >= float(W) - 8.0)
                    if not touches_tb and ar > 2.08:
                        sc -= 0.24 * min(1.0, (ar - 2.08) / 0.35)
                    if not touches_lr and ar < 1.32:
                        sc -= 0.24 * min(1.0, (1.32 - ar) / 0.22)
                    if sc > best_sc:
                        best_sc = sc
                        best_rect = (x1, y1, x2, y2)

    if best_rect is None:
        return None
    return (best_rect, best_sc)


def detect_viewport_box(
    mm_rgb: np.ndarray,
    *,
    hint_color: Optional[str] = None,
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[str]]:
    """Detect the 1-screen viewport box on the minimap across ALL rainbow border hues.

    TNT Q-Seven cycles the 1-screen viewport box across the full rainbow:
      - 'green'   (neon lime / emerald)
      - 'yellow'  (bright yellow / gold)
      - 'orange'  (vivid orange / salmon-peach)
      - 'cyan'    (bright aqua / cyan)
      - 'magenta' (classic pink / magenta)
    Short-circuits immediately on any crisp high-score box (>= 1.28) for minimal latency.
    When `hint_color` is provided (from previous frame), checks that primary channel first.
    """
    H, W, _ = mm_rgb.shape
    if H < 30 or W < 40:
        return (None, None)
    r, g, b = mm_rgb[..., 0], mm_rgb[..., 1], mm_rgb[..., 2]

    cands: List[Tuple[float, Tuple[float, float, float, float], str]] = []
    tried_primary: set[str] = set()

    def _try_color(
        name: str,
        ch: np.ndarray,
        valid: np.ndarray,
        *,
        ridge_thresh: float,
        min_cov: float,
        min_s0: float,
        min_s1: float,
        bias: float = 0.0,
    ) -> Optional[Tuple[Tuple[float, float, float, float], str]]:
        if int(valid.sum()) < 60:
            return None
        hit = _detect_colored_box(
            ch,
            valid,
            ridge_thresh=ridge_thresh,
            min_cov=min_cov,
            min_s0=min_s0,
            min_s1=min_s1,
            allow_occluded=True,
        )
        if hit is not None:
            rect, sc = hit
            cands.append((sc + bias, rect, name))
            r_ar = (rect[2] - rect[0]) / max(1.0, rect[3] - rect[1])
            if sc >= 1.28 and (1.32 <= r_ar <= 2.05):
                return (rect, name)
        return None

    rg_min: Optional[np.ndarray] = None
    gb_min: Optional[np.ndarray] = None

    def _run_primary(name: str) -> Optional[Tuple[Tuple[float, float, float, float], str]]:
        nonlocal rg_min, gb_min
        if name in tried_primary:
            return None
        tried_primary.add(name)
        if name == "green":
            green_valid = (g >= 0.62) & ((g - b) >= 0.14) & ((g - r) >= 0.08)
            return _try_color(
                "green",
                g - 0.5 * (r + b),
                green_valid,
                ridge_thresh=0.068,
                min_cov=0.50,
                min_s0=0.18,
                min_s1=0.36,
                bias=0.04,
            )
        if name == "yellow":
            if rg_min is None:
                rg_min = np.minimum(r, g)
            yellow_valid = (r >= 0.78) & (g >= 0.72) & ((rg_min - b) >= 0.34)
            return _try_color(
                "yellow",
                rg_min - b,
                yellow_valid,
                ridge_thresh=0.10,
                min_cov=0.52,
                min_s0=0.20,
                min_s1=0.38,
                bias=0.03,
            )
        if name == "cyan":
            if gb_min is None:
                gb_min = np.minimum(g, b)
            cyan_valid = (g >= 0.72) & (b >= 0.75) & ((gb_min - r) >= 0.26)
            return _try_color(
                "cyan",
                gb_min - r,
                cyan_valid,
                ridge_thresh=0.09,
                min_cov=0.52,
                min_s0=0.20,
                min_s1=0.38,
                bias=0.02,
            )
        if name == "orange":
            orange_valid = (
                (r >= 0.74)
                & (g >= 0.20)
                & (g <= 0.82)
                & (b <= 0.56)
                & ((r - g) >= 0.14)
                & ((r - b) >= 0.28)
            )
            return _try_color(
                "orange",
                0.65 * r + 0.35 * g - b,
                orange_valid,
                ridge_thresh=0.09,
                min_cov=0.52,
                min_s0=0.20,
                min_s1=0.38,
                bias=0.0,
            )
        if name == "red":
            red_valid = (r >= 0.56) & (g <= 0.42) & (b <= 0.42) & ((r - np.maximum(g, b)) >= 0.24)
            if int(red_valid.sum()) >= 60:
                hit_r = _detect_colored_box(
                    r - 0.5 * (g + b),
                    red_valid,
                    ridge_thresh=0.075,
                    min_cov=0.46,
                    min_s0=0.18,
                    min_s1=0.36,
                    allow_occluded=True,
                )
                if hit_r is not None:
                    r_rect, r_sc = hit_r
                    r_bw = r_rect[2] - r_rect[0]
                    r_bh = r_rect[3] - r_rect[1]
                    r_asp = r_bw / max(1.0, r_bh)
                    touches_tb = (r_rect[1] <= 8.0) or (r_rect[3] >= float(H) - 8.0)
                    if touches_tb or (1.25 <= r_asp <= 2.10 and r_bh >= 42.0):
                        cands.append((r_sc + 0.01, r_rect, "red"))
                        if r_sc >= 1.28:
                            return (r_rect, "red")
            return None
        if name == "magenta":
            m_ch = 0.5 * (r + b) - g
            mag_valid = (m_ch >= 0.040) & ((r - g) >= 0.025) & ((b - g) >= 0.025)
            return _try_color(
                "magenta",
                m_ch,
                mag_valid,
                ridge_thresh=0.048,
                min_cov=0.42,
                min_s0=0.14,
                min_s1=0.30,
                bias=0.0,
            )
        return None

    primary_order = ("green", "yellow", "cyan", "orange", "red", "magenta")
    if hint_color in primary_order:
        early = _run_primary(hint_color)
        if early is not None:
            return early
    for col_name in primary_order:
        early = _run_primary(col_name)
        if early is not None:
            return early

    if rg_min is None:
        rg_min = np.minimum(r, g)
    if gb_min is None:
        gb_min = np.minimum(g, b)

    # 6. Fallback pass when primary passes found nothing OR only matched a weak/undersized terrain sub-box
    # (e.g. Snow Clocktower 220645 roof sub-box or Great Wave 223242 wave crest sub-box masking a crisp pastel box).
    run_fallbacks = (not cands) or (
        max(c[0] for c in cands) < 1.18
        or max((c[1][2] - c[1][0]) for c in cands) < W * 0.26
    )
    if run_fallbacks:
        dim_green_valid = (g >= 0.26) & ((g - b) >= 0.12) & ((g - r) >= 0.10)
        _try_color(
            "green",
            g - 0.5 * (r + b),
            dim_green_valid,
            ridge_thresh=0.060,
            min_cov=0.45,
            min_s0=0.16,
            min_s1=0.32,
            bias=0.02,
        )
        pale_yellow_valid = (r >= 0.52) & (g >= 0.50) & ((rg_min - b) >= 0.16) & ((r - b) >= 0.18)
        _try_color(
            "yellow",
            rg_min - b,
            pale_yellow_valid,
            ridge_thresh=0.065,
            min_cov=0.45,
            min_s0=0.16,
            min_s1=0.32,
            bias=0.02,
        )
        pale_orange_valid = (
            (r >= 0.66)
            & (g >= 0.35)
            & (g <= 0.80)
            & (b <= 0.68)
            & ((r - b) >= 0.14)
            & ((r - g) >= 0.06)
        )
        _try_color(
            "orange",
            0.65 * r + 0.35 * g - b,
            pale_orange_valid,
            ridge_thresh=0.055,
            min_cov=0.45,
            min_s0=0.16,
            min_s1=0.32,
            bias=0.0,
        )
        mint_cyan_valid = (g >= 0.72) & (b >= 0.65) & ((gb_min - r) >= 0.16)
        _try_color(
            "cyan",
            gb_min - r,
            mint_cyan_valid,
            ridge_thresh=0.065,
            min_cov=0.44,
            min_s0=0.16,
            min_s1=0.32,
            bias=0.0,
        )
        # Pastel ivory / cream-lime / snow-yellow / seafoam-mint viewport borders (e.g. 224033, 232123, 220645, 223242)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        pastel_warm_valid = (
            (np.maximum(r, g) >= 0.74)
            & (g >= 0.68)
            & (b >= 0.50)
            & ((np.maximum(r, g) - b) >= 0.08)
        )
        _try_color(
            "yellow",
            lum,
            pastel_warm_valid,
            ridge_thresh=0.072,
            min_cov=0.48,
            min_s0=0.16,
            min_s1=0.34,
            bias=-0.06,
        )
        pastel_mint_valid = (g >= 0.68) & (b >= 0.55) & ((g - r) >= 0.06)
        _try_color(
            "cyan",
            lum,
            pastel_mint_valid,
            ridge_thresh=0.070,
            min_cov=0.46,
            min_s0=0.16,
            min_s1=0.32,
            bias=-0.08,
        )
        # Semi-transparent salmon-coral / pastel-rose viewport border over cyan/blue skies
        # (e.g. Floating Tree 194102: left/top [0.706,0.620,0.627] -> bottom/right [0.886,0.565,0.482])
        pastel_rose_valid = (
            (r >= 0.65)
            & (g >= 0.46)
            & (g <= 0.76)
            & (b >= 0.38)
            & (b <= 0.70)
            & ((r - g) >= 0.055)
            & ((r - b) >= 0.055)
        )
        _try_color(
            "orange",
            0.70 * r + 0.30 * g - 0.35 * b,
            pastel_rose_valid,
            ridge_thresh=0.065,
            min_cov=0.48,
            min_s0=0.16,
            min_s1=0.34,
            bias=-0.04,
        )

    if not cands:
        return (None, None)
    _, best_rect, best_col = max(cands, key=lambda t: t[0])
    return (best_rect, best_col)


def detect_magenta_box(mm_rgb: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Backwards-compatible wrapper returning only the detected 1-screen viewport box rect."""
    return detect_viewport_box(mm_rgb)[0]


def detect_pass_button(pass_rgb: np.ndarray) -> bool:
    """Detect whether the own-turn 'PASS' button is visible at top-center (x=44..56%, y=19..32%).

    Uses two complementary pure-NumPy paths (<0.8 ms):
      1. Classic opaque light-gray rounded pill with dark 'PASS' text (bright sky / 3:2 aspect).
      2. Background-independent translucent glass rounded-rectangle border + high-contrast
         'PASS' text (works over warm golden statues, dark caves, forests, and LDPlayer keycaps).
    """
    H, W, _ = pass_rgb.shape
    if H < 18 or W < 24:
        return False
    if H > 90:
        sc = 72.0 / float(H)
        work = _resize_rgb(pass_rgb, 72, max(24, int(round(W * sc))))
    else:
        work = pass_rgb
    wh, ww, _ = work.shape

    # Path 1: Classic opaque gray pill + dark text
    mx = _max3(work)
    mn = _min3(work)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    gray = (sat < 0.18) & (mx >= 0.54) & (mx <= 0.87)
    if float(gray.mean()) >= 0.08:
        comps = _connected_components(gray)
        if comps:
            x1, y1, x2, y2, xs, ys = max(comps, key=lambda c: len(c[4]))
            bw, bh = x2 - x1 + 1, y2 - y1 + 1
            cx = float(xs.mean())
            fill = len(xs) / max(1.0, float(bw * bh))
            if (
                bw >= ww * 0.35
                and bh >= wh * 0.18
                and bw >= bh * 1.45
                and (ww * 0.25 <= cx <= ww * 0.75)
                and fill >= 0.35
            ):
                ix1, ix2 = min(ww - 1, x1 + max(2, bw // 10)), max(x1 + 2, x2 - max(2, bw // 10))
                iy1, iy2 = min(wh - 1, y1 + max(1, bh // 6)), max(y1 + 1, y2 - max(1, bh // 6))
                if ix2 > ix1 and iy2 > iy1:
                    interior_v = mx[iy1 : iy2 + 1, ix1 : ix2 + 1]
                    med_v = float(np.median(interior_v))
                    text_thresh = min(0.58, max(0.46, med_v - 0.12))
                    dark_text_ratio = float((interior_v < text_thresh).mean())
                    if 0.05 <= dark_text_ratio <= 0.50:
                        return True

    # Path 2: Background-independent translucent glass rounded-rectangle border + crisp 'PASS' lettering
    pa_c = _resize_rgb(pass_rgb, 72, 128)
    lum = 0.299 * pa_c[..., 0] + 0.587 * pa_c[..., 1] + 0.114 * pa_c[..., 2]
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))

    top_band = gy[8:26, 34:94].mean(axis=1)
    ty = 8 + int(np.argmax(top_band))
    if float(top_band.max()) < 0.08:
        return False

    # Constrain bottom border search strictly to plausible PASS pill height [ty+18 .. ty+36]
    # so lower pet-trigger banners (`宠物已出战` at y≈57) never hijack `by`!
    by_lo = min(55, max(34, ty + 18))
    by_hi = min(58, max(by_lo + 1, ty + 37))
    bot_band = gy[by_lo:by_hi, 34:94].mean(axis=1)
    by = by_lo + int(np.argmax(bot_band))
    bh_c = by - ty
    if bh_c < 18 or bh_c > 38:
        return False

    lft_band = gx[ty + 3 : by - 2, 18:38].mean(axis=0)
    rgt_band = gx[ty + 3 : by - 2, 90:112].mean(axis=0)
    lx = 18 + int(np.argmax(lft_band))
    rx = 90 + int(np.argmax(rgt_band))
    bw_c = rx - lx
    if bw_c < 52 or bw_c > 84:
        return False

    top_cov = float((gy[max(0, ty - 1) : ty + 2, lx + 4 : rx - 3].max(axis=0) > 0.065).mean())
    bot_cov = float((gy[max(0, by - 1) : by + 2, lx + 4 : rx - 3].max(axis=0) > 0.065).mean())
    lft_cov = float((gx[ty + 3 : by - 2, max(0, lx - 1) : lx + 2].max(axis=1) > 0.065).mean())
    rgt_cov = float((gx[ty + 3 : by - 2, max(0, rx - 1) : rx + 2].max(axis=1) > 0.065).mean())
    edge_mean = 0.25 * (top_cov + bot_cov + lft_cov + rgt_cov)

    inner = pa_c[ty + 4 : by - 3, lx + 6 : rx - 5]
    if inner.size == 0 or inner.shape[1] < 16:
        return False

    # 2a. Full unoccluded 4-border check
    if top_cov >= 0.78 and lft_cov >= 0.72 and rgt_cov >= 0.72 and edge_mean >= 0.78:
        ilum = 0.299 * inner[..., 0] + 0.587 * inner[..., 1] + 0.114 * inner[..., 2]
        in_gx = np.abs(np.diff(ilum, axis=1))
        text_contrast = float(np.percentile(ilum, 95) - np.percentile(ilum, 10))
        sharp_strokes = float((in_gx > 0.12).mean())
        if text_contrast >= 0.30 and sharp_strokes >= 0.06:
            return True

    # 2b. 1-side occluded pill rescue (e.g. high-platform character/HP bar overlapping left/right edge
    #     on Paper-Airplane map, or pet toast overlapping bottom edge): require 3 crisp borders + glyph contrast
    #     on the unoccluded half.
    sides_hi = sorted((top_cov, bot_cov, lft_cov, rgt_cov), reverse=True)
    if top_cov >= 0.72 and sides_hi[0] >= 0.78 and sides_hi[1] >= 0.75 and sides_hi[2] >= 0.72:
        mid_w = inner.shape[1] // 2
        if lft_cov + 0.04 < rgt_cov:
            sub_in = inner[:, mid_w:]
        elif rgt_cov + 0.04 < lft_cov:
            sub_in = inner[:, :mid_w]
        else:
            sub_in = inner
        ilum_sub = 0.299 * sub_in[..., 0] + 0.587 * sub_in[..., 1] + 0.114 * sub_in[..., 2]
        in_gx_sub = np.abs(np.diff(ilum_sub, axis=1))
        text_contrast_sub = float(np.percentile(ilum_sub, 95) - np.percentile(ilum_sub, 10))
        sharp_strokes_sub = float((in_gx_sub > 0.095).mean())
        if text_contrast_sub >= 0.28 and sharp_strokes_sub >= 0.045:
            return True

    return False


def infer_self_team(
    mm_work: np.ndarray,
    box_work: Optional[Tuple[float, float, float, float]],
    box_color: Optional[str],
    blues_w: List[DotCandidate],
    reds_w: List[DotCandidate],
    pass_visible: Optional[bool] = None,
) -> Tuple[Optional[str], int]:
    """Infer whether the player is on the 'blue' or 'red' team from live minimap & turn cues.

    Returns (team, tier):
      - tier 2 (high confidence, match-locking): neon-green active viewport box OR visible PASS button
        with player dot inside the viewport box.
      - tier 1 (tentative early guess before first turn): magenta enemy-turn viewport box with PASS absent
        and strictly one team's dot inside -> player is the opposite team outside the box.
      - tier 0: ambiguous / insufficient cues.
    """
    if box_work is None or (not blues_w and not reds_w):
        return (None, 0)
    # Tier-1 (enemy-turn inference) requires both teams visible; Tier-2 (own PASS visible) only needs own dot in box
    if pass_visible is not True and (not blues_w or not reds_w):
        return (None, 0)

    bx1, by1, bx2, by2 = box_work
    pad = 4.0

    def in_box(d: DotCandidate) -> bool:
        return (bx1 - pad) <= d.x <= (bx2 + pad) and (by1 - pad) <= d.y <= (by2 + pad)

    blue_in = [d for d in blues_w if in_box(d)]
    red_in = [d for d in reds_w if in_box(d)]

    active_in_box: Optional[str] = None
    unambiguous_single = (len(blue_in) > 0) != (len(red_in) > 0)
    if len(blue_in) > 0 and len(red_in) == 0:
        active_in_box = "blue"
    elif len(red_in) > 0 and len(blue_in) == 0:
        active_in_box = "red"
    elif len(blue_in) > 0 and len(red_in) > 0:
        # Close-range fight (both teams inside the 1-screen box):
        # 1) Check floating pure-white turn indicator arrow directly above dot
        H, W, _ = mm_work.shape
        s_mm, v_mm = _rgb_to_sv(mm_work)
        white = (s_mm < 0.18) & (v_mm > 0.88)

        def has_white_arrow(d: DotCandidate) -> bool:
            ix, iy = int(round(d.x)), int(round(d.y))
            wy1, wy2 = max(0, iy - 22), max(0, iy - 5)
            wx1, wx2 = max(0, ix - 14), min(W, ix + 15)
            if wy2 <= wy1 or wx2 <= wx1:
                return False
            w_cnt = int(white[wy1:wy2, wx1:wx2].sum())
            # Genuine floating turn arrow is a compact ~10-25px triangle (rejects giant white bears/clouds!)
            return 4 <= w_cnt <= 45

        b_arr = any(has_white_arrow(d) for d in blue_in)
        r_arr = any(has_white_arrow(d) for d in red_in)
        if b_arr and not r_arr:
            active_in_box = "blue"
        elif r_arr and not b_arr:
            active_in_box = "red"
        else:
            # 2) Check which dot is decisively closer to the viewport box center
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            bw = max(1.0, bx2 - bx1)
            bd = min(float(np.hypot(d.x - bcx, d.y - bcy)) for d in blue_in)
            rd = min(float(np.hypot(d.x - bcx, d.y - bcy)) for d in red_in)
            if bd < rd * 0.45 and bd < bw * 0.18:
                active_in_box = "blue"
            elif rd < bd * 0.45 and rd < bw * 0.18:
                active_in_box = "red"

    if active_in_box is None:
        return (None, 0)

    # Tier 2: Own active turn confirmed via visible PASS button (works across ALL rainbow box colors!).
    # Note: TNT Q-Seven cycles box hues (green/yellow/cyan/orange/magenta) on BOTH own and enemy turns,
    # so only trust green-box alone when caller did NOT provide pass_visible (legacy ROI-only mode).
    if pass_visible is True:
        return (active_in_box, 2)
    if pass_visible is None and box_color == "green":
        return (active_in_box, 2)

    # Tier 1: Enemy turn tentative guess (PASS explicitly absent + strictly one team inside box)
    if pass_visible is False and unambiguous_single:
        return ("red" if active_in_box == "blue" else "blue", 1)

    return (None, 0)


def _connected_components(mask: np.ndarray) -> List[Tuple[int, int, int, int, np.ndarray, np.ndarray]]:
    """Fast 8-connected DFS components returning (x1, y1, x2, y2, xs, ys) for each blob."""
    ys_nz = np.flatnonzero(mask.any(axis=1))
    if ys_nz.size == 0:
        return []
    y0 = int(ys_nz[0])
    y1 = int(ys_nz[-1]) + 1
    sub_rows = mask[y0:y1]
    xs_nz = np.flatnonzero(sub_rows.any(axis=0))
    if xs_nz.size == 0:
        return []
    x0 = int(xs_nz[0])
    x1 = int(xs_nz[-1]) + 1
    sub = sub_rows[:, x0:x1]
    sh, sw = sub.shape
    # 1-px zero-padded flat bytearray on tight active bbox + unrolled 8-neighbor DFS (~2.5-8x faster on sparse masks)
    S = sw + 2
    padded = np.zeros((sh + 2, S), dtype=np.uint8)
    padded[1:-1, 1:-1] = sub
    flat = bytearray(padded.tobytes())
    seeds = np.flatnonzero(padded).tolist()

    o_ul = -S - 1
    o_u = -S
    o_ur = -S + 1
    o_dl = S - 1
    o_d = S
    o_dr = S + 1

    comps: List[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
    for idx0 in seeds:
        if not flat[idx0]:
            continue
        flat[idx0] = 0
        stack = [idx0]
        comp_idxs: List[int] = [idx0]
        pop = stack.pop
        push = stack.append
        c_push = comp_idxs.append
        while stack:
            idx = pop()
            ni = idx + o_ul
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + o_u
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + o_ur
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx - 1
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + 1
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + o_dl
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + o_d
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)
            ni = idx + o_dr
            if flat[ni]:
                flat[ni] = 0; push(ni); c_push(ni)

        n_c = len(comp_idxs)
        if n_c == 1:
            cy, cx = divmod(idx0, S)
            x_v, y_v = cx - 1 + x0, cy - 1 + y0
            comps.append(
                (x_v, y_v, x_v, y_v, np.array([x_v], dtype=np.float32), np.array([y_v], dtype=np.float32))
            )
            continue
        arr_i = np.fromiter(comp_idxs, dtype=np.int32, count=n_c)
        ys_i, xs_i = np.divmod(arr_i, S)
        xs_i += x0 - 1
        ys_i += y0 - 1
        comps.append(
            (
                int(xs_i.min()),
                int(ys_i.min()),
                int(xs_i.max()),
                int(ys_i.max()),
                xs_i.astype(np.float32),
                ys_i.astype(np.float32),
            )
        )
    return comps


def _strip_large_blobs(
    mask: np.ndarray,
    core_radius: int = 4,
    smooth_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast edge-barrier geodesic pre-filter (<1.5 ms) removing giant sky/lava blobs without touching ringed dots.

    A 9x9 erosion completely erases compact player dots (~6-8px across) while preserving
    large sky/background interiors; geodesic dilation grows only inside smooth
    connected background pixels (`smooth_mask`) so it cannot leak through an anti-aliased dark ring.
    """
    if not np.any(mask):
        return mask
    giant = _erode_sep(mask, core_radius)
    if not np.any(giant):
        return mask
    grow_domain = mask if smooth_mask is None else (mask & smooth_mask)
    for _ in range(core_radius + 3):
        nxt = giant | (grow_domain & _dilate_sep(giant, 1))
        if np.array_equal(nxt, giant):
            break
        giant = nxt
    return mask & (~giant)


def detect_minimap_dots(
    mm_rgb: np.ndarray,
    box_w: float,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    mm_native: Optional[np.ndarray] = None,
) -> Tuple[List[DotCandidate], List[DotCandidate]]:
    """Detect circular blue & red player markers with black outline rings on the minimap."""
    H, W, _ = mm_rgb.shape
    h, s, v = rgb_to_hsv(mm_rgb)
    r_ch, g_ch, b_ch = mm_rgb[..., 0], mm_rgb[..., 1], mm_rgb[..., 2]

    nat_v: Optional[np.ndarray] = None
    nat_sy = 1.0
    nat_sx = 1.0
    if mm_native is not None and mm_native.shape[0] > H + 12:
        nat_v = _max3(mm_native)
        nat_sy = float(mm_native.shape[0]) / float(H)
        nat_sx = float(mm_native.shape[1]) / float(W)

    # Sharp-edge barrier (ring edges have grad >= 0.30) prevents sky pre-filtering from ever leaking into a ringed dot
    gx = _max3(np.abs(np.diff(mm_rgb, axis=1, prepend=mm_rgb[:, :1, :])))
    gy = _max3(np.abs(np.diff(mm_rgb, axis=0, prepend=mm_rgb[:1, :, :])))
    smooth_bg = np.hypot(gx, gy) < 0.28

    # Player dots on the minimap have fixed UI size proportional to minimap height H
    # (independent of map zoom / box_w across different maps; capped min_px catches small pulsing dots on wide maps)
    r_est = max(2.2, min(6.5, H * 0.017))
    min_px = min(12, max(4, int(0.14 * np.pi * r_est * r_est)))
    max_px = max(62, int(2.5 * np.pi * r_est * r_est))
    max_dim = max(11, int(round(3.4 * r_est)))

    # Empirically bounded player-dot hue bands (verified across 275+ real battle frames + all 5 box tints):
    # - Blue player dots stay in sky-blue [178..222°], rejecting electric royal-blue bullets (232..245°) & purple lanterns.
    # - Red player dots stay in coral/crimson [<=20° or >=341°], rejecting hot-pink damage popups ("超爆击" 336°) & pink birds.
    blue_raw = (h >= 178.0) & (h <= 222.0) & (s >= 0.34) & (v >= 0.36) & ((b_ch - r_ch) >= 0.16)
    red_raw = (
        ((h <= 20.0) | (h >= 341.0))
        & (s >= 0.42)
        & (v >= 0.38)
        & ((r_ch - b_ch) >= 0.21)
        & ((r_ch - g_ch) >= 0.24)
    )

    # Restrict strictly to minimap outer bezel so 16:9 avatar portraits outside the bezel never pollute dots
    if bounds is not None:
        bx1, by1, bx2, by2 = bounds
        interior_m = np.zeros((H, W), dtype=bool)
        interior_m[max(0, by1) : min(H, by2 + 1), max(0, bx1) : min(W, bx2 + 1)] = True
        blue_raw &= interior_m
        red_raw &= interior_m
    else:
        bx1, by1, bx2, by2 = (0, 0, W - 1, H - 1)

    core_rad = max(4, int(round(4.0 * H / 198.0)))
    blue_mask = _strip_large_blobs(blue_raw, core_radius=core_rad, smooth_mask=smooth_bg)
    red_mask = _strip_large_blobs(red_raw, core_radius=core_rad, smooth_mask=smooth_bg)

    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    def _eval_component(
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        xs: np.ndarray,
        ys: np.ndarray,
        is_red: bool = False,
        from_split: bool = False,
    ) -> Optional[DotCandidate]:
        n = len(xs)
        bw = float(x2 - x1 + 1)
        bh = float(y2 - y1 + 1)
        if not (min_px <= n <= max_px) or max(bw, bh) > max_dim:
            return None
        aspect = min(bw, bh) / max(bw, bh)
        if aspect < 0.56:
            return None
        fill_ratio = n / max(1.0, bw * bh)
        if fill_ratio < 0.46:
            return None
        cx = float(xs.mean())
        cy = float(ys.mean())

        xs_i = xs.astype(np.int32)
        ys_i = ys.astype(np.int32)
        center_v = float(v[min(H - 1, int(round(cy))), min(W - 1, int(round(cx)))])
        core_v = max(center_v, float(np.percentile(v[ys_i, xs_i], 80)))
        core_s = float(np.percentile(s[ys_i, xs_i], 75))
        if center_v < 0.44 or core_v < 0.47 or core_s < 0.40:
            return None

        scale = max(1.0, H / 198.0)
        rad = 0.25 * (bw + bh) + 0.6 * scale
        ring_vs = np.ones(16, dtype=np.float32)
        for dr in (0.0, 0.7 * scale, 1.4 * scale):
            rx = np.rint(cx + (rad + dr) * cos_a).astype(np.int32)
            ry = np.rint(cy + (rad + dr) * sin_a).astype(np.int32)
            ok = (rx >= 0) & (rx < W) & (ry >= 0) & (ry < H)
            if np.any(ok):
                ring_vs[ok] = np.minimum(ring_vs[ok], v[ry[ok], rx[ok]])
        ring_ratio = float((ring_vs < 0.46).mean())
        rr_black = float((ring_vs < 0.26).mean())
        mean_ring_v = float(ring_vs.mean())
        contrast = core_v - mean_ring_v

        # Sample crisp unblurred jet-black outline ring (v < 0.20) on native resolution when available:
        # true TNT player dots have solid jet-black rings (~0.55..1.00), while astronaut gloves/visors,
        # glowing tree mouths, and blue cloud swirls stay soft/bright (~0.00..0.38).
        if nat_v is not None:
            nh, nw = nat_v.shape
            ncx = cx * nat_sx
            ncy = cy * nat_sy
            nrad = rad * 0.5 * (nat_sx + nat_sy)
            nat_ring_vs = np.ones(16, dtype=np.float32)
            for dr_n in (-0.8, 0.0, 0.9, 1.8):
                nrx = np.rint(ncx + (nrad + dr_n) * cos_a).astype(np.int32)
                nry = np.rint(ncy + (nrad + dr_n) * sin_a).astype(np.int32)
                ok_n = (nrx >= 0) & (nrx < nw) & (nry >= 0) & (nry < nh)
                if np.any(ok_n):
                    nat_ring_vs[ok_n] = np.minimum(nat_ring_vs[ok_n], nat_v[nry[ok_n], nrx[ok_n]])
            rr_jet = float((nat_ring_vs < 0.20).mean())
        else:
            rr_jet = float((ring_vs < 0.20).mean())

        # Sub-blobs recovered from bridge-splitting MUST have a genuine jet-black outline ring
        # (rescues cloud-touching real dots while rejecting glowing cyan tree mouths & helmet glares!)
        if from_split and rr_jet < 0.44:
            return None

        # Dimmer pulsing dots (0.45..0.54) or tiny 4-5px wide-map dots must exhibit a crisp true-black outline ring!
        min_rrb_dim = 0.60 if core_v >= 0.68 else 0.72
        if (center_v < 0.52 or core_v < 0.54) and (rr_black < min_rrb_dim or fill_ratio < 0.58):
            return None
        if n < 6 and (rr_black < 0.56 or fill_ratio < 0.55 or aspect < 0.66):
            return None

        ox = np.rint(cx + (rad + 3.0 * scale) * cos_a[::2]).astype(np.int32)
        oy = np.rint(cy + (rad + 3.0 * scale) * sin_a[::2]).astype(np.int32)
        ok_o = (ox >= 0) & (ox < W) & (oy >= 0) & (oy < H)
        outer_bright = float(v[oy[ok_o], ox[ok_o]].mean()) if np.any(ok_o) else 0.0
        ring_dip = outer_bright - mean_ring_v

        # Reject sky wedges pressed flush against the outer minimap bezel (unless crisp ringed dot)
        near_bezel = (x1 <= bx1 + 2) or (x2 >= bx2 - 2) or (y1 <= by1 + 2) or (y2 >= by2 - 2)
        if near_bezel and (fill_ratio < 0.58 or ring_ratio < 0.65 or (core_v < 0.65 and rr_black < 0.75)):
            return None

        # Reject in-world segmented red/blue HP bars bleeding across the bottom edge of translucent minimaps
        # (e.g. character perched near top-left airship: periodic dark-divided red bars along y >= by2 - 14).
        if y2 >= by2 - 14 and (by2 - by1) >= 80:
            comb_x1 = max(bx1, int(round(cx)) - 34)
            comb_x2 = min(bx2 + 1, int(round(cx)) + 35)
            comb_y1 = max(by1, y1 - 1)
            comb_y2 = min(H, y2 + 2)
            if (comb_x2 - comb_x1) >= 36 and (comb_y2 - comb_y1) >= 3:
                c_patch_v = v[comb_y1:comb_y2, comb_x1:comb_x2]
                if is_red:
                    c_patch_col = (
                        (r_ch[comb_y1:comb_y2, comb_x1:comb_x2] - g_ch[comb_y1:comb_y2, comb_x1:comb_x2] > 0.18)
                        & (r_ch[comb_y1:comb_y2, comb_x1:comb_x2] > 0.22)
                    )
                else:
                    c_patch_col = (
                        (b_ch[comb_y1:comb_y2, comb_x1:comb_x2] - r_ch[comb_y1:comb_y2, comb_x1:comb_x2] > 0.18)
                        & (b_ch[comb_y1:comb_y2, comb_x1:comb_x2] > 0.28)
                    )
                col_is_t = c_patch_col.mean(axis=0) > 0.35
                col_is_d = (c_patch_v < 0.18).mean(axis=0) > 0.45
                trans_comb = int(np.sum(col_is_t[1:] != col_is_t[:-1]))
                dark_cols = int(col_is_d.sum())
                # Isolated circular player dot has only 2 color transitions; segmented HP bar has >= 6!
                if trans_comb >= 6 and dark_cols >= 6:
                    return None

        # Accept vivid circular markers across bright sky, dark craters/caves, or magenta-border overlap
        bright_bg_ok = ring_ratio >= 0.28 and contrast >= 0.16 and ring_dip >= 0.04
        dark_crater_ok = (
            outer_bright < 0.46
            and core_v >= 0.48
            and contrast >= 0.22
            and ring_ratio >= 0.50
            and (rr_black >= 0.68 or ring_dip >= 0.04)
            and fill_ratio >= 0.56
        )
        box_overlap_ok = (
            ring_ratio >= 0.25
            and contrast >= 0.20
            and core_v >= 0.64
            and core_s >= 0.50
            and fill_ratio >= 0.64
            and aspect >= 0.72
        )
        if not (bright_bg_ok or dark_crater_ok or box_overlap_ok):
            return None

        # Reject ringless low-contrast background specks (e.g. blue cloud swirls with rr_jet=0.00..0.06)
        if rr_jet < 0.18 and rr_black < 0.35 and ring_dip < 0.12:
            return None

        # Core hue-purity bonus: true TNT player dots sit tightly around sky-blue (192..212°) and pure red
        # (350..10°), whereas orange-brown clock/crate holes (14..20°) and teal/purple accents sit at the edges.
        core_h_vals = h[ys_i, xs_i]
        rad_h = np.deg2rad(core_h_vals)
        mean_h = float((np.rad2deg(np.arctan2(np.sin(rad_h).mean(), np.cos(rad_h).mean())) + 360.0) % 360.0)
        hue_bonus = 0.0
        if is_red:
            signed_h = mean_h - 360.0 if mean_h > 180.0 else mean_h
            if -10.0 <= signed_h <= 10.0:
                hue_bonus = 0.75
            elif signed_h > 13.5:
                hue_bonus = -0.95
        else:
            if 192.0 <= mean_h <= 212.0:
                hue_bonus = 0.65

        score = (
            ring_ratio * 2.0
            + rr_black * 1.6
            + rr_jet * 2.2
            + aspect * 0.8
            + fill_ratio * 1.1
            + max(0.0, contrast) * 1.5
            + max(0.0, ring_dip) * 1.3
            + core_v * 0.8
            + core_s * 0.5
            + hue_bonus
        )
        return DotCandidate(x=cx, y=cy, score=score, ring_ratio=ring_ratio)

    def score_mask(mask: np.ndarray, is_red: bool = False) -> List[DotCandidate]:
        cands: List[DotCandidate] = []
        for x1, y1, x2, y2, xs, ys in _connected_components(mask):
            n = len(xs)
            bw = float(x2 - x1 + 1)
            bh = float(y2 - y1 + 1)
            if n > max_px or max(bw, bh) > max_dim:
                # Sever 1px bridges where a player dot sits right against same-colored clouds/umbrellas
                split_scale = max(1.0, H / 198.0)
                if n <= int(round(320 * split_scale * split_scale)) and max(bw, bh) <= int(round(48 * split_scale)):
                    sub_m = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=bool)
                    sub_m[ys.astype(np.int32) - y1, xs.astype(np.int32) - x1] = True
                    sub_v = v[y1 : y2 + 1, x1 : x2 + 1]
                    sub_m &= sub_v >= 0.52
                    if is_red:
                        sub_rg = r_ch[y1 : y2 + 1, x1 : x2 + 1] - g_ch[y1 : y2 + 1, x1 : x2 + 1]
                        sub_m &= sub_rg >= 0.28
                    for sx1, sy1, sx2, sy2, sxs, sys_ in _connected_components(sub_m):
                        cand = _eval_component(
                            x1 + sx1,
                            y1 + sy1,
                            x1 + sx2,
                            y1 + sy2,
                            sxs + x1,
                            sys_ + y1,
                            is_red=is_red,
                            from_split=True,
                        )
                        if cand is not None:
                            cands.append(cand)
                continue
            cand = _eval_component(x1, y1, x2, y2, xs, ys, is_red=is_red, from_split=False)
            if cand is not None:
                cands.append(cand)

        cands.sort(key=lambda c: -c.score)
        if cands:
            # Standalone floor 4.5 rejects weak ringless cloud/scenery decoys (~3.7..4.4) while preserving magenta-tinted dots
            thresh = max(4.5, cands[0].score * 0.78)
            cands = [c for c in cands if c.score >= thresh]
        return cands

    return score_mask(blue_mask, is_red=False), score_mask(red_mask, is_red=True)


def detect_border_merged_dot(
    mm_rgb: np.ndarray,
    box_rect: Tuple[float, float, float, float],
    team: str,
    *,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    roi_h_frac: float = 0.31,
    existing_dots: Optional[List[DotCandidate]] = None,
) -> Optional[DotCandidate]:
    """Rescue a red/blue minimap dot whose core merged with a same-colored viewport box border.

    Generalizes the battle-proven border-stripping fallback to both teams and both inside/edge-adjacent
    positions along the 4 viewport box lines while staying strictly inside `bounds` and requiring
    a crisp partial black outline ring (zero false positives on empty boxes).
    """
    if mm_rgb is None or mm_rgb.ndim != 3 or team not in ("red", "blue"):
        return None
    mh, mw, _ = mm_rgb.shape
    if mh < 40 or mw < 50:
        return None
    bx1, by1, bx2, by2 = box_rect
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 20.0 or bh < 12.0:
        return None

    est_full_h = float(mh) / max(0.20, float(roi_h_frac))
    scale = max(0.55, est_full_h / 900.0)
    pad = max(5, int(round(5.0 * scale)))

    min_x, min_y, max_x, max_y = (0, 0, mw, mh)
    if bounds is not None:
        min_x = max(0, int(bounds[0]))
        min_y = max(0, int(bounds[1]))
        max_x = min(mw, int(bounds[2]) + 1)
        max_y = min(mh, int(bounds[3]) + 1)

    x1 = max(min_x, int(bx1) - pad)
    x2 = min(max_x, int(bx2) + pad + 1)
    y1 = max(min_y, int(by1) - pad)
    y2 = min(max_y, int(by2) + pad + 1)
    if (y2 - y1) < 12 or (x2 - x1) < 12:
        return None

    crop = mm_rgb[y1:y2, x1:x2]
    ch, cw, _ = crop.shape
    r = crop[:, :, 0]
    g = crop[:, :, 1]
    b = crop[:, :, 2]

    if team == "red":
        team_m = (r > 145.0 / 255.0) & ((r - g) > 55.0 / 255.0) & ((r - b) > 55.0 / 255.0)
    else:
        team_m = (b > 130.0 / 255.0) & ((b - r) > 45.0 / 255.0) & (g > 70.0 / 255.0)
    dark_m = (r < 62.0 / 255.0) & (g < 62.0 / 255.0) & (b < 62.0 / 255.0)

    # Strip the 2px viewport box border lines so red/orange/blue/cyan box borders never merge with or mimic the dot
    yy_g, xx_g = np.mgrid[y1:y2, x1:x2]
    b_tol = 1.6 * scale
    on_border = (
        (np.abs(xx_g - bx1) <= b_tol)
        | (np.abs(xx_g - bx2) <= b_tol)
        | (np.abs(yy_g - by1) <= b_tol)
        | (np.abs(yy_g - by2) <= b_tol)
    )
    core_m = team_m & (~on_border)
    cr = max(1, int(round(2.0 * scale)))
    margin = max(3, int(round(4.0 * scale)))
    if ch <= 2 * margin or cw <= 2 * margin:
        return None

    # Vectorized box-sum for core_fill over the entire crop (<0.15 ms)
    c_ii = np.pad(core_m.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    box_side = 2 * cr + 1
    core_sums = (
        c_ii[box_side:, box_side:]
        - c_ii[:-box_side, box_side:]
        - c_ii[box_side:, :-box_side]
        + c_ii[:-box_side, :-box_side]
    )
    core_fill_map = np.zeros((ch, cw), dtype=np.float32)
    core_fill_map[cr : ch - cr, cr : cw - cr] = core_sums / float(box_side * box_side)

    cand_mask = core_m & (core_fill_map >= 0.48)
    cand_mask[:margin, :] = False
    cand_mask[ch - margin :, :] = False
    cand_mask[:, :margin] = False
    cand_mask[:, cw - margin :] = False
    cys, cxs = np.where(cand_mask)
    if len(cxs) == 0:
        return None

    # Filter out candidates too close to already-detected dots of the same team
    if existing_dots:
        dup_r = max(9.0, 10.0 * scale)
        gx_all = x1 + cxs.astype(np.float32)
        gy_all = y1 + cys.astype(np.float32)
        keep = np.ones(len(cxs), dtype=bool)
        for d in existing_dots:
            keep &= np.hypot(gx_all - d.x, gy_all - d.y) >= dup_r
        cys, cxs = cys[keep], cxs[keep]
        if len(cxs) == 0:
            return None

    # Fully vectorized 16-angle black outline ring sampling (<0.5 ms even on 2000+ pixels!)
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    r1 = 4.8 * scale
    r2 = 5.6 * scale
    rdx1 = np.round(r1 * np.cos(angles)).astype(np.int32)[None, :]
    rdy1 = np.round(r1 * np.sin(angles)).astype(np.int32)[None, :]
    rdx2 = np.round(r2 * np.cos(angles)).astype(np.int32)[None, :]
    rdy2 = np.round(r2 * np.sin(angles)).astype(np.int32)[None, :]

    cy_col = cys[:, None].astype(np.int32)
    cx_col = cxs[:, None].astype(np.int32)
    nx1 = cx_col + rdx1
    ny1 = cy_col + rdy1
    nx2 = cx_col + rdx2
    ny2 = cy_col + rdy2
    ok1 = (nx1 >= 0) & (nx1 < cw) & (ny1 >= 0) & (ny1 < ch)
    ok2 = (nx2 >= 0) & (nx2 < cw) & (ny2 >= 0) & (ny2 < ch)
    h1 = np.where(ok1, dark_m[np.clip(ny1, 0, ch - 1), np.clip(nx1, 0, cw - 1)], False)
    h2 = np.where(ok2, dark_m[np.clip(ny2, 0, ch - 1), np.clip(nx2, 0, cw - 1)], False)
    dark_hits = (h1 | h2).sum(axis=1)

    valid = dark_hits >= 5
    if not np.any(valid):
        return None
    v_cys = cys[valid]
    v_cxs = cxs[valid]
    v_hits = dark_hits[valid].astype(np.float32)
    v_scores = core_fill_map[v_cys, v_cxs] * 1.2 + (v_hits / 16.0) * 2.0
    best_i = int(np.argmax(v_scores))
    best_score = float(v_scores[best_i])
    if best_score < 1.35:
        return None
    best_ring = float(v_hits[best_i]) / 16.0
    return DotCandidate(
        x=float(x1 + int(v_cxs[best_i])),
        y=float(y1 + int(v_cys[best_i])),
        score=4.8 + best_score,
        ring_ratio=best_ring,
    )


def detect_wind(wind_rgb: np.ndarray) -> Tuple[int, float, float, Optional[Tuple[int, int, int, int]]]:
    """Detect wind direction (-1 left, 0 none, +1 right), value (0.0..10.0), and confidence."""
    H, W, _ = wind_rgb.shape
    if H < 14 or W < 20:
        return (0, 0.0, 0.0, None)

    r_ch, g_ch, b_ch = wind_rgb[..., 0], wind_rgb[..., 1], wind_rgb[..., 2]
    # Keep y up to 0.86*H (16:9 top-edge arrows live in y<0.50*H; 3:2 letterboxed screenshots sit around 0.45..0.82*H)
    y_bot = min(H - 1, max(14, int(round(H * 0.86))))
    x_lo = int(round(W * 0.12))
    x_hi = int(round(W * 0.88))

    yel = np.zeros((H, W), dtype=bool)
    yel[1:y_bot, x_lo:x_hi] = (
        (r_ch[1:y_bot, x_lo:x_hi] > 0.50)
        & (g_ch[1:y_bot, x_lo:x_hi] > 0.35)
        & ((r_ch[1:y_bot, x_lo:x_hi] - b_ch[1:y_bot, x_lo:x_hi]) > 0.16)
        & ((g_ch[1:y_bot, x_lo:x_hi] - b_ch[1:y_bot, x_lo:x_hi]) > 0.10)
    )
    if int(yel.sum()) < 25:
        return (0, 0.0, 0.9, None)  # No yellow arrow => zero wind

    # Vivid lemon-yellow / bright-gold arrow core cleanly rejects duller golden-brown backgrounds (statues/books/roofs)
    bright_y = np.zeros((H, W), dtype=bool)
    bright_y[1:y_bot, x_lo:x_hi] = (
        (r_ch[1:y_bot, x_lo:x_hi] > 0.84)
        & (g_ch[1:y_bot, x_lo:x_hi] > 0.58)
        & ((r_ch[1:y_bot, x_lo:x_hi] - b_ch[1:y_bot, x_lo:x_hi]) > 0.34)
        & ((g_ch[1:y_bot, x_lo:x_hi] - b_ch[1:y_bot, x_lo:x_hi]) > 0.18)
    )

    cx_target = 0.50 * W
    cy_target = 0.35 * H
    min_bw = max(16, int(round(H * 0.38)))
    min_bh = max(10, int(round(H * 0.22)))
    max_bh = int(round(H * 0.54))

    def _pick_arrow(mask: np.ndarray, relaxed_bh: bool = False):
        best_c = None
        best_sc = -1.0
        for c in _connected_components(mask):
            cx1, cy1, cx2, cy2, cxs, cys = c
            cbw, cbh = cx2 - cx1 + 1, cy2 - cy1 + 1
            if len(cxs) < 90 or cbw < min_bw or cbh < min_bh:
                continue
            if not relaxed_bh and cbh > max_bh:
                continue
            cx = float(cxs.mean())
            cy = float(cys.mean())
            dist_pen = max(0.05, 1.0 - abs(cx - cx_target) / (W * 0.45)) * max(
                0.15, 1.0 - abs(cy - cy_target) / (H * 0.65)
            )
            w_pen = 1.0 if cbw <= H * 0.90 else max(0.35, (H * 0.90) / cbw)
            sc = len(cxs) * dist_pen * w_pen
            if sc > best_sc:
                best_sc = sc
                best_c = c
        return best_c

    best_c = _pick_arrow(bright_y)
    if best_c is None:
        best_c = _pick_arrow(bright_y, relaxed_bh=True)
    if best_c is None:
        best_c = _pick_arrow(yel)
    if best_c is None:
        best_c = _pick_arrow(yel, relaxed_bh=True)
    if best_c is None:
        return (0, 0.0, 0.0, None)

    x1, y1, x2, y2, _, _ = best_c
    bw, bh = x2 - x1 + 1, y2 - y1 + 1

    # Surgical digit-anchored clamp whenever a bright golden background merges with the arrow (>0.84*H wide or >0.45*H tall)
    if bw > int(H * 0.84) or bh > int(H * 0.45):
        sub_rgb0 = wind_rgb[y1 : y2 + 1, x1 : x2 + 1]
        sr0, sg0, sb0 = sub_rgb0[..., 0], sub_rgb0[..., 1], sub_rgb0[..., 2]
        yd0 = np.maximum(0.0, np.maximum(sr0, sg0) - sb0)
        gx_lo = max(0, int(W * 0.33) - x1)
        gx_hi = min(bw, int(W * 0.72) - x1)
        w_ink = np.zeros((bh, bw), dtype=bool)
        if gx_hi > gx_lo:
            gy_hi = min(bh, int(H * 0.50) - y1) if y1 < int(H * 0.25) else bh
            if gy_hi > 8:
                w_ink[:gy_hi, gx_lo:gx_hi] = (sb0[:gy_hi, gx_lo:gx_hi] > 0.74) & (yd0[:gy_hi, gx_lo:gx_hi] < 0.22)
        w_comps = [
            c
            for c in _connected_components(w_ink)
            if 10 <= len(c[4]) <= int(H * H * 0.08) and 6 <= (c[3] - c[1] + 1) <= int(H * 0.30)
        ]
        if w_comps:
            med_y = float(np.median([0.5 * (c[1] + c[3]) for c in w_comps]))
            w_good = [c for c in w_comps if abs(0.5 * (c[1] + c[3]) - med_y) <= 8.0]
            if w_good:
                d_x1 = min(c[0] for c in w_good)
                d_x2 = max(c[2] for c in w_good)
                d_y1 = min(c[1] for c in w_good)
                d_y2 = max(c[3] for c in w_good)
                pad_x = int(round(H * 0.25))
                pad_y = int(round(H * 0.13))
                x1, x2 = max(x1, x1 + d_x1 - pad_x), min(x2, x1 + d_x2 + pad_x)
                y1, y2 = max(y1, y1 + d_y1 - pad_y), min(y2, y1 + d_y2 + pad_y)
                bw, bh = x2 - x1 + 1, y2 - y1 + 1

    if bw < 16 or bh < 10:
        return (0, 0.0, 0.0, None)

    # Black-outline firewall & thin-neck pinch cutter: keep ONLY the arrow body connected to the white digits!
    sub_y = bright_y[y1 : y2 + 1, x1 : x2 + 1].copy()
    if int(sub_y.sum()) < 60:
        sub_y = yel[y1 : y2 + 1, x1 : x2 + 1].copy()
    else:
        sub_rgb_c = wind_rgb[y1 : y2 + 1, x1 : x2 + 1]
        sr_c, sg_c, sb_c = sub_rgb_c[..., 0], sub_rgb_c[..., 1], sub_rgb_c[..., 2]
        yd_c = np.maximum(0.0, np.maximum(sr_c, sg_c) - sb_c)
        w_in = (sb_c > 0.72) & (yd_c < 0.25)
        arrow_union = sub_y | w_in
        col_c = arrow_union.sum(axis=0)
        _, wx_u = np.where(w_in)
        if len(wx_u) >= 12:
            ux1, ux2 = int(wx_u.min()), int(wx_u.max())
            max_arm = int(H * 0.27)
            lx_cut = ux1
            while lx_cut > 0 and (ux1 - lx_cut) < max_arm:
                if col_c[lx_cut - 1] <= 3:
                    break
                lx_cut -= 1
            rx_cut = ux2
            while rx_cut < bw - 1 and (rx_cut - ux2) < max_arm:
                if col_c[rx_cut + 1] <= 3:
                    break
                rx_cut += 1
            if rx_cut - lx_cut >= 24:
                sub_y[:, :lx_cut] = False
                sub_y[:, rx_cut + 1 :] = False
                arrow_union = sub_y | w_in
        u_comps = _connected_components(arrow_union)
        if len(u_comps) > 1:
            best_u = max(
                u_comps,
                key=lambda c: (int(w_in[c[5].astype(np.int32), c[4].astype(np.int32)].sum()), len(c[4])),
            )
            keep_u = np.zeros_like(sub_y)
            keep_u[best_u[5].astype(np.int32), best_u[4].astype(np.int32)] = True
            if int((sub_y & keep_u).sum()) >= 80:
                sub_y = sub_y & keep_u

    # Tighten bounding box to the isolated arrow support
    col_has = np.where(sub_y.sum(axis=0) >= 2)[0]
    row_has = np.where(sub_y.sum(axis=1) >= 2)[0]
    if len(col_has) >= 16 and len(row_has) >= 10:
        dx_c1, dx_c2 = int(col_has[0]), int(col_has[-1])
        dy_r1, dy_r2 = int(row_has[0]), int(row_has[-1])
        x1, x2 = x1 + dx_c1, x1 + dx_c2
        y1, y2 = y1 + dy_r1, y1 + dy_r2
        sub_y = sub_y[dy_r1 : dy_r2 + 1, dx_c1 : dx_c2 + 1]
        bw, bh = x2 - x1 + 1, y2 - y1 + 1

    if bw < 16 or bh < 10:
        return (0, 0.0, 0.0, None)

    # Build filled horizontal interior of the yellow arrow
    margin_x = max(2, bw // 30)
    interior = np.zeros_like(sub_y, dtype=bool)
    for r_i in range(bh):
        cols = np.where(sub_y[r_i])[0]
        if len(cols) >= 2:
            interior[r_i, cols[0] + margin_x : max(cols[0] + margin_x, cols[-1] - margin_x + 1)] = True

    sub_rgb = wind_rgb[y1 : y2 + 1, x1 : x2 + 1]
    sub_r = sub_rgb[..., 0]
    sub_g = sub_rgb[..., 1]
    sub_b = sub_rgb[..., 2]
    b_vals = sub_b[interior]
    if len(b_vals) < 20:
        return (0, 0.0, 0.0, (x1, y1, x2, y2))

    b_hi = float(np.percentile(b_vals, 97))
    b_lo = float(np.percentile(b_vals, 40))
    if b_hi - b_lo < 0.15:
        return (0, 0.0, 0.0, (x1, y1, x2, y2))

    # Detect TNT Q-Seven animated bright-yellow scrolling stripes (moderate-high B >= 0.42 & strong R-B >= 0.26)
    rg_max = np.maximum(sub_r, sub_g)
    yel_diff = np.maximum(0.0, rg_max - sub_b)
    stripe_mask = interior & (sub_b >= 0.42) & (sub_b <= 0.74) & (yel_diff >= 0.26)
    has_stripes = float(stripe_mask.sum()) / max(1.0, float(interior.sum())) >= 0.14

    if has_stripes:
        b_ramp = np.clip((sub_b - 0.64 * b_hi) / max(0.08, 0.16 * b_hi), 0.0, 1.0)
        w_ramp = np.clip((0.29 * b_hi - yel_diff) / max(0.05, 0.10 * b_hi), 0.0, 1.0)
        b_norm = np.where(interior, np.minimum(b_ramp, w_ramp), 0.0)
    else:
        b_in = np.where(interior, sub_b, 0.0)
        b_norm = np.clip((b_in - (b_lo + 0.35 * (b_hi - b_lo))) / max(0.12, 0.65 * (b_hi - b_lo)), 0.0, 1.0)

    # Multi-cue arrowhead direction: vertical barb flare + tip taper + digit-relative barb symmetry
    third = max(3, bw // 3)
    col_sp = np.array(
        [int(np.ptp(np.where(sub_y[:, c])[0])) if np.any(sub_y[:, c]) else 0 for c in range(bw)],
        dtype=np.int32,
    )
    l_max = int(col_sp[:third].max()) if third > 0 else 0
    r_max = int(col_sp[-third:].max()) if third > 0 else 0
    ly = np.where(sub_y[:, :third])[0]
    ry = np.where(sub_y[:, -third:])[0]
    lh = int(np.ptp(ly)) if len(ly) else 0
    rh = int(np.ptp(ry)) if len(ry) else 0
    edge_k = max(3, bw // 8)
    l_edge = float(col_sp[:edge_k].mean())
    r_edge = float(col_sp[-edge_k:].mean())
    dir_score = float((r_max - l_max) + (rh - lh)) + 0.5 * (l_edge - r_edge)

    d_ys, d_xs = np.where(b_norm > 0.45)
    if len(d_xs) >= 15:
        dx1_l, dx2_l = int(d_xs.min()), int(d_xs.max())
        dy1_l, dy2_l = int(d_ys.min()), int(d_ys.max())
        mid_x = int(0.5 * (dx1_l + dx2_l))
        l_pad = dx1_l
        r_pad = (bw - 1) - dx2_l
        dir_score += 0.35 * float(r_pad - l_pad)
        barb_l = int(sub_y[: max(0, dy1_l - 2), :mid_x].sum()) + int(sub_y[min(bh, dy2_l + 3) :, :mid_x].sum())
        barb_r = int(sub_y[: max(0, dy1_l - 2), mid_x:].sum()) + int(sub_y[min(bh, dy2_l + 3) :, mid_x:].sum())
        if barb_l + barb_r >= 8:
            dir_score += 5.0 * float(barb_r - barb_l) / float(barb_l + barb_r)

    if dir_score >= 1.2:
        direction = +1  # → right wind
    elif dir_score <= -1.2:
        direction = -1  # ← left wind
    else:
        direction = 0

    def _match_digit_glyph(raw_digit: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        ch, cw = raw_digit.shape
        patch = np.pad(raw_digit, 1, mode="constant")
        obs_ar = cw / max(1.0, float(ch))
        scores_d: Dict[str, float] = {}
        best_d, best_sc = "0", -1e9
        # Resize patch only once per unique template shape (3 shapes total instead of 10)
        # and score all templates of that shape via a single matrix-vector dot product!
        th0 = int(_DIGIT_TEMPLATE_GROUPS[0][0])
        ys = np.linspace(0.0, max(0.0, patch.shape[0] - 1.0), th0, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        y1 = np.minimum(y0 + 1, patch.shape[0] - 1)
        wy = (ys - y0)[:, None]
        row_interp_14 = patch[y0] * (1.0 - wy) + patch[y1] * wy
        in_w = patch.shape[1]
        for th, tw, digits, b_unit_mat, tmpl_ar_vec in _DIGIT_TEMPLATE_GROUPS:
            if th == th0:
                xs = np.linspace(0.0, max(0.0, in_w - 1.0), tw, dtype=np.float32)
                x0 = np.floor(xs).astype(np.int32)
                x1 = np.minimum(x0 + 1, in_w - 1)
                wx = (xs - x0)[None, :]
                obs = row_interp_14[:, x0] * (1.0 - wx) + row_interp_14[:, x1] * wx
            else:
                obs = _resize_bilinear(patch, th, tw)
            a = (obs - float(obs.mean())).reshape(-1)
            na = float(np.linalg.norm(a))
            nccs = (b_unit_mat @ (a / na)) if na > 1e-6 else np.zeros(len(digits), dtype=np.float32)
            scs = nccs - 0.65 * np.abs(obs_ar - tmpl_ar_vec)
            for d, sc_val in zip(digits, scs.tolist()):
                sc = float(sc_val)
                scores_d[d] = sc
                if sc > best_sc:
                    best_sc = sc
                    best_d = d

        # Structural topology disambiguation for bold/striped TNT digits
        if ch >= 8 and cw >= 5:
            ll = raw_digit[int(ch * 0.56) : int(ch * 0.85), : max(2, int(cw * 0.36))]
            ul = raw_digit[int(ch * 0.16) : int(ch * 0.46), : max(2, int(cw * 0.36))]
            ur = raw_digit[int(ch * 0.16) : int(ch * 0.44), max(0, cw - max(2, int(cw * 0.36))) :]
            lr = raw_digit[int(ch * 0.52) : int(ch * 0.78), max(0, cw - max(2, int(cw * 0.36))) :]
            mid_c = raw_digit[int(ch * 0.36) : int(ch * 0.64), int(cw * 0.30) : int(cw * 0.70)]
            d_max = max(0.35, float(raw_digit.max()))
            ll_min = float(ll.max(axis=1).min()) / d_max if ll.size else 0.0
            ul_min = float(ul.max(axis=1).min()) / d_max if ul.size else 0.0
            ur_min = float(ur.max(axis=1).min()) / d_max if ur.size else 0.0
            lr_min = float(lr.max(axis=1).min()) / d_max if lr.size else 0.0
            mid_bar = float(mid_c.max(axis=0).min()) / d_max if mid_c.size else 0.0

            if best_d in ("0", "8") and abs(scores_d["0"] - scores_d["8"]) < 0.25:
                if mid_bar < 0.40 and ll_min >= 0.55:
                    best_d = "0"
                    best_sc = max(scores_d["0"], scores_d["8"] - 0.01)
                elif best_d == "8" and (scores_d["8"] - scores_d["0"]) < 0.12 and ch >= 12 and cw >= 9:
                    # TNT Q-Seven '0' has a top-left->bottom-right diagonal slash ('\'), creating
                    # strong diagonal asymmetry (tl-tr)+(br-bl) >= +0.18 vs <= +0.05 for true '8'.
                    tl_m = float(raw_digit[int(ch * 0.20) : int(ch * 0.42), int(cw * 0.22) : int(cw * 0.50)].mean()) / d_max
                    tr_m = float(raw_digit[int(ch * 0.20) : int(ch * 0.42), int(cw * 0.50) : int(cw * 0.78)].mean()) / d_max
                    bl_m = float(raw_digit[int(ch * 0.58) : int(ch * 0.80), int(cw * 0.22) : int(cw * 0.50)].mean()) / d_max
                    br_m = float(raw_digit[int(ch * 0.58) : int(ch * 0.80), int(cw * 0.50) : int(cw * 0.78)].mean()) / d_max
                    if (tl_m - tr_m) + (br_m - bl_m) >= 0.09 and (
                        tl_m >= tr_m + 0.05 or br_m >= bl_m + 0.12
                    ):
                        best_d = "0"
                        best_sc = max(scores_d["0"], scores_d["8"] - 0.01)
            if best_d in ("0", "9") and abs(scores_d["0"] - scores_d["9"]) < 0.28:
                if ll_min < 0.42 and mid_bar >= 0.55:
                    best_d = "9"
                    best_sc = max(scores_d["9"], scores_d["0"] - 0.01)
                elif ll_min >= 0.62 and mid_bar < 0.40:
                    best_d = "0"
                    best_sc = max(scores_d["0"], scores_d["9"] - 0.01)
            if best_d in ("6", "8") and abs(scores_d["6"] - scores_d["8"]) < 0.28:
                if ur_min < 0.35:
                    best_d = "6"
                    best_sc = max(scores_d["6"], scores_d["8"] - 0.01)
                elif ur_min >= 0.65:
                    best_d = "8"
                    best_sc = max(scores_d["8"], scores_d["6"] - 0.01)
            if best_d in ("2", "8") and abs(scores_d["2"] - scores_d["8"]) < 0.28:
                if lr_min < 0.42 and ll_min >= 0.48:
                    best_d = "2"
                    best_sc = max(scores_d["2"], scores_d["8"] - 0.01)
            if best_d in ("2", "3") and abs(scores_d["2"] - scores_d["3"]) < 0.28:
                if ll_min >= 0.48 and lr_min <= 0.38:
                    best_d = "2"
                    best_sc = max(scores_d["2"], scores_d["3"] - 0.01)
                elif lr_min >= 0.50 and ll_min <= 0.35:
                    best_d = "3"
                    best_sc = max(scores_d["3"], scores_d["2"] - 0.01)
            if best_d in ("5", "6") and abs(scores_d["5"] - scores_d["6"]) < 0.22:
                if ll_min < 0.55:
                    best_d = "5"
                    best_sc = max(scores_d["5"], scores_d["6"] - 0.01)
                elif ll_min >= 0.72:
                    best_d = "6"
                    best_sc = max(scores_d["6"], scores_d["5"] - 0.01)
            if best_d in ("8", "9") and abs(scores_d["8"] - scores_d["9"]) < 0.22:
                if ul_min < 0.30 and ll_min < 0.35 and (scores_d[best_d] - scores_d["3"]) < 0.22:
                    best_d = "3"
                    best_sc = max(scores_d["3"], scores_d["9"] - 0.01)
                elif ll_min < 0.48 and ul_min >= 0.45:
                    best_d = "9"
                    best_sc = max(scores_d["9"], scores_d["8"] - 0.01)
                elif ll_min >= 0.72 and ul_min >= 0.45:
                    best_d = "8"
                    best_sc = max(scores_d["8"], scores_d["9"] - 0.01)
            if best_d in ("3", "9") and abs(scores_d["3"] - scores_d["9"]) < 0.24:
                if ul_min >= 0.55:
                    best_d = "9"
                    best_sc = max(scores_d["9"], scores_d["3"] - 0.01)
                elif ul_min < 0.32:
                    best_d = "3"
                    best_sc = max(scores_d["3"], scores_d["9"] - 0.01)
        return (best_d, best_sc, scores_d)

    # Evaluate symmetric shear angles (handles forward-italic, upright TNT Q-Seven, and 3-digit '10.0')
    shear_candidates = (-0.28, -0.20, -0.08, 0.0, 0.08, 0.20, 0.28)
    best_overall: Optional[Tuple[float, float, float]] = None  # (score, wind_val, min_conf)

    for shear_k in shear_candidates:
        u_arr = _horizontal_shear_bilinear(b_norm, shear_k)
        row_proj = u_arr.sum(axis=1)
        active_rows = np.where(row_proj > max(1.2, bw * 0.02))[0]
        if len(active_rows) < 5:
            continue
        ry1, ry2 = int(active_rows[0]), int(active_rows[-1])
        band = u_arr[ry1 : ry2 + 1, :]
        bm = band > 0.35
        comps = _connected_components(bm)
        bh_b = band.shape[0]
        min_digit_px = max(8, int(bh_b * bh_b * 0.04))
        tall = [c for c in comps if (c[3] - c[1] + 1) >= max(5, int(bh_b * 0.55)) and len(c[4]) >= min_digit_px]
        tall.sort(key=lambda c: c[0])

        # Support 3-digit gale-force wind '10.0' (slim leading '1' + '0' + '0')
        if len(tall) == 3:
            g0 = band[tall[0][1] : tall[0][3] + 1, tall[0][0] : tall[0][2] + 1]
            g1 = band[tall[1][1] : tall[1][3] + 1, tall[1][0] : tall[1][2] + 1]
            g2 = band[tall[2][1] : tall[2][3] + 1, tall[2][0] : tall[2][2] + 1]
            d0, s0, sc0 = _match_digit_glyph(g0)
            d1, s1, sc1 = _match_digit_glyph(g1)
            d2, s2, sc2 = _match_digit_glyph(g2)
            g0_ar = g0.shape[1] / max(1.0, float(g0.shape[0]))
            if (d0 == "1" or (g0_ar <= 0.62 and sc0.get("1", -1.0) >= 0.45)) and d1 in ("0", "8") and d2 in ("0", "8"):
                c0 = max(s0, sc0.get("1", s0))
                c1 = max(s1, sc1.get("0", s1))
                c2 = max(s2, sc2.get("0", s2))
                min_c = float(min(c0, c1, c2))
                mean_c = (c0 + c1 + c2) / 3.0
                rank_sc = min_c + 0.3 * mean_c + 0.05
                if best_overall is None or rank_sc > best_overall[0]:
                    best_overall = (rank_sc, 10.0, min_c)
                continue

        if len(tall) > 2:
            tall = sorted(sorted(tall, key=lambda c: -len(c[4]))[:2], key=lambda c: c[0])
        if len(tall) != 2:
            continue

        digits_out: List[str] = []
        confs_out: List[float] = []
        for idx_d, (bx1, by1, bx2, by2, _, _) in enumerate(tall):
            cw, ch = bx2 - bx1 + 1, by2 - by1 + 1
            if idx_d == 0 and cw > ch * 0.98:
                top_slice = band[by1 : by1 + max(1, int(ch * 0.68)), bx1 : bx2 + 1]
                top_cols = np.where(top_slice.max(axis=0) > 0.35)[0]
                if len(top_cols):
                    bx2 = bx1 + int(top_cols[-1])
                    cw = bx2 - bx1 + 1
            elif idx_d == 1 and cw > ch * 0.98:
                top_slice = band[by1 : by1 + max(1, int(ch * 0.65)), bx1 : bx2 + 1]
                top_cols = np.where(top_slice.max(axis=0) > 0.35)[0]
                if len(top_cols):
                    bx1 = bx1 + int(top_cols[0])
                    cw = bx2 - bx1 + 1

            best_d, best_sc, _ = _match_digit_glyph(band[by1 : by2 + 1, bx1 : bx2 + 1])
            digits_out.append(best_d)
            confs_out.append(best_sc)

        min_c = float(min(confs_out))
        mean_c = 0.5 * (confs_out[0] + confs_out[1])
        val = float(f"{digits_out[0]}.{digits_out[1]}")
        rank_sc = min_c + 0.3 * mean_c
        if best_overall is None or rank_sc > best_overall[0]:
            best_overall = (rank_sc, val, min_c)

    if best_overall is None:
        return (direction, 0.0, 0.0, (x1, y1, x2, y2))

    _, val, min_conf = best_overall
    if val < 0.05:
        direction = 0
    return (direction, val, float(min_conf), (x1, y1, x2, y2))


# Canonical analysis heights (preserves aspect ratio & guarantees identical accuracy
# and <5 ms runtime across 720p / 1080p / 1440p / 4K and 100%-200% Windows DPI)
_CANON_MM_H = 198
_CANON_WIND_H = 96


def _resize_rgb(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy anti-aliased RGB resize (2x2 box decimation + cached separable bilinear)."""
    cur = rgb
    while cur.shape[0] >= out_h * 2 and cur.shape[1] >= out_w * 2:
        h2 = (cur.shape[0] // 2) * 2
        w2 = (cur.shape[1] // 2) * 2
        cur = 0.25 * (
            cur[0:h2:2, 0:w2:2]
            + cur[1:h2:2, 0:w2:2]
            + cur[0:h2:2, 1:w2:2]
            + cur[1:h2:2, 1:w2:2]
        )
    in_h, in_w, _ = cur.shape
    if in_h == out_h and in_w == out_w:
        return cur
    y0, y1, wy1 = _bilinear_axis_params(in_h, out_h)
    r0 = cur[y0]
    row_interp = r0 + (cur[y1] - r0) * wy1[:, None, None]
    x0, x1, wx1 = _bilinear_axis_params(in_w, out_w)
    c0 = row_interp[:, x0, :]
    return c0 + (row_interp[:, x1, :] - c0) * wx1[None, :, None]


def _dilate_sep(mask: np.ndarray, r: int) -> np.ndarray:
    """Fast separable 1D box dilation (pure NumPy, <1 ms on canonical minimap)."""
    if r <= 0:
        return mask
    h, w = mask.shape
    px = np.pad(mask, ((0, 0), (r, r)), mode="constant")
    tmp = np.zeros_like(mask)
    for dx in range(2 * r + 1):
        tmp |= px[:, dx : dx + w]
    py = np.pad(tmp, ((r, r), (0, 0)), mode="constant")
    out = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        out |= py[dy : dy + h, :]
    return out


def _erode_sep(mask: np.ndarray, r: int) -> np.ndarray:
    """Fast separable 1D box erosion."""
    if r <= 0:
        return mask
    return ~_dilate_sep(~mask, r)


def detect_minimap_bounds_ex(
    mm_rgb: np.ndarray,
    box_rect: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Tuple[int, int, int, int], float]:
    """Locate inner minimap frame (x1, y1, x2, y2) inside mm_rgb AND return bezel_quality in [0, 1].

    Designed to run on crisp native-resolution mm_rgb (preserving 1px dark outer borders!) and
    completely decoupled from box_rect when stripping 16:9 left pillarboxes or locating top/right borders.
    """
    H, W, _ = mm_rgb.shape
    v = _max3(mm_rgb)
    bx1, by1, bx2, by2 = box_rect if box_rect else (0.0, 0.0, 0.0, 0.0)
    has_box = box_rect is not None

    # 1. Left bezel: detect uniform dark 16:9 pillarbox bar by matching column 0..2 median RGB
    # (independent of box_rect so missing/moving viewport boxes NEVER leave the pillarbox unstripped!)
    x1 = 2
    left_lim = max(8, int(W * 0.22))
    ref_bar = np.median(mm_rgb[:, :3, :], axis=(0, 1))
    has_left_bar = False
    if float(ref_bar.max()) < 0.38:
        col_same = (_max3(np.abs(mm_rgb[:, :left_lim, :] - ref_bar)) < 0.09).mean(axis=0)
        if col_same[0] > 0.80:
            non_bar = np.where(col_same < 0.65)[0]
            if len(non_bar) and 4 <= int(non_bar[0]) <= left_lim - 2:
                cand_x1 = max(2, int(non_bar[0]) + 1)
                if not has_box or cand_x1 <= int(bx1) + 4:
                    x1 = cand_x1
                    has_left_bar = True

    # Check if there is a crisp dark vertical bezel right at x1 (just after pillarbox or at x=0..6)
    left_bezel_score = 0.0
    if has_left_bar:
        left_bezel_score = 0.85
    else:
        col_dark_l = (v[max(2, int(H * 0.12)) : int(H * 0.80), : min(W, 8)] < 0.36).mean(axis=0)
        if len(col_dark_l) and float(col_dark_l.max()) >= 0.65:
            left_bezel_score = 0.85

    # 2. Top bezel: search strictly inside top 14% of mm_rgb (NEVER fall down to box y1 which chops off upper sky!)
    span_x2 = max(x1 + 30, min(W, int(max(bx2 if has_box else 0.0, x1 + (W - x1) * 0.72))))
    top_search_h = max(8, int(H * 0.14))
    row_dark_top = (v[:top_search_h, x1:span_x2] < 0.38).mean(axis=1)
    # Reject uniform dark loading scrims where ALL top rows are dark (bezel must have bright sky/map below it)
    top_cands = np.where(row_dark_top > 0.50)[0]
    top_bezel_score = 0.0
    if len(top_cands) and len(top_cands) <= max(6, int(top_search_h * 0.45)):
        y1 = int(top_cands[-1]) + 1
        top_bezel_score = 0.90
    else:
        # Flush-top minimap (1px border clipped at y=0 or very dark top sky)
        y1 = 1
        if len(top_cands) and float(row_dark_top[0]) > 0.50:
            top_bezel_score = 0.40

    # 3. Bottom bezel: measure dark horizontal border across BOTH left & right halves so the (+)(-) zoom bar
    # below the left side of the minimap never pulls y2 downward, while interior shadows never cut early.
    r_span_x1 = min(span_x2 - 15, x1 + int((span_x2 - x1) * 0.45))
    row_dark_strict = (v[:, x1:span_x2] < 0.32).mean(axis=1)
    row_dark_right = (v[:, r_span_x1:span_x2] < 0.34).mean(axis=1)
    row_dark_full = np.minimum(row_dark_strict, row_dark_right)

    bot_min_y = max(int(H * 0.42), int(by2) + 1 if has_box else int(H * 0.42))
    bot_max_y = H - 1
    full_cands = np.where((np.arange(H) >= bot_min_y) & (np.arange(H) <= bot_max_y) & (row_dark_full > 0.62))[0]

    bot_bezel_score = 0.0
    if len(full_cands):
        # On short minimaps (e.g. castle / roof / mechanical pods), the (+)(-) zoom bar sits below
        # the minimap's own bottom bezel. Prefer the crisp dark border directly ABOVE the zoom bar!
        cand_y = int(full_cands[-1])
        # Group full_cands into contiguous y-clusters separated by >= 8px
        clusters: List[List[int]] = []
        for cy_i in full_cands:
            cy = int(cy_i)
            if not clusters or cy - clusters[-1][-1] >= 8:
                clusters.append([cy])
            else:
                clusters[-1].append(cy)
        if len(clusters) >= 2:
            # Inspect earlier crisp bezel clusters (>= 0.78 dark peak) followed by the steel-blue zoom bar
            for cl in clusters[:-1]:
                peak_y = max(cl, key=lambda y: float(row_dark_full[y]))
                cy_end = cl[-1]
                if float(row_dark_full[peak_y]) >= 0.78 and cy_end + 12 < H:
                    sub_z = mm_rgb[cy_end + 4 : min(H, cy_end + 48), x1 : min(W, x1 + int((span_x2 - x1) * 0.68))]
                    if sub_z.size > 0:
                        zh, zs, zv = rgb_to_hsv(sub_z)
                        steel = float(((zh >= 185.0) & (zh <= 228.0) & (zs >= 0.24) & (zv >= 0.20) & (zv <= 0.68)).mean())
                        if steel >= 0.14:
                            cand_y = peak_y
                            break
        # Verify it's not an entire uniform dark curtain across bot_min_y..bot_max_y
        bot_band_dark = float((row_dark_full[bot_min_y : bot_max_y + 1] > 0.62).mean())
        y2 = cand_y - 1
        if bot_band_dark < 0.45:
            # Crisp thin horizontal bezel line! Check sharp contrast against row just below or above
            below_v = float(v[min(H - 1, cand_y + 3) : min(H, cand_y + 8), r_span_x1:span_x2].mean()) if cand_y + 3 < H else 0.4
            above_v = float(v[max(0, cand_y - 6) : max(1, cand_y - 1), x1:span_x2].mean())
            line_v = float(v[cand_y, x1:span_x2].mean())
            if max(below_v, above_v) - line_v >= 0.08:
                bot_bezel_score = min(1.0, float(row_dark_full[cand_y]))
            else:
                bot_bezel_score = 0.35
        else:
            # Uniform dark region (e.g. dimmed scene or loading scrim); check edge jump right below cand_y
            if cand_y + 4 < H:
                below_v = float(v[cand_y + 2 : min(H, cand_y + 7), r_span_x1:span_x2].mean())
                line_v = float(v[cand_y, x1:span_x2].mean())
                if below_v - line_v >= 0.14:
                    bot_bezel_score = 0.70
    else:
        row_dark = (v[:, x1:span_x2] < 0.40).mean(axis=1)
        bot_zone = np.where((np.arange(H) >= bot_min_y) & (np.arange(H) <= bot_max_y) & (row_dark > 0.50))[0]
        if len(bot_zone):
            y2 = int(bot_zone[-1]) - 1
            bot_bezel_score = 0.45
        else:
            gy = np.abs(np.diff(v, axis=0, prepend=v[:1, :]))
            row_edge = gy[:, x1:span_x2].mean(axis=1)
            # Never snap fallback edge onto the viewport box's own bottom border (by2 ± 4px)
            if has_box:
                row_edge[max(0, int(by2) - 4) : min(H, int(by2) + 5)] = 0.0
            edge_cands = np.where((np.arange(H) >= max(bot_min_y, int(H * 0.52))) & (np.arange(H) <= bot_max_y) & (row_edge > 0.12))[0]
            y2 = int(edge_cands[-1]) - 1 if len(edge_cands) else H - 2

    # 4. Right bezel: crisp 1-2px dark vertical frame line (>= 64% of minimap height, rightmost crisp line
    # inside plausible minimap aspect ratio [0.52..2.35] — supports BOTH wide maps and tall narrow vertical maps!)
    # Over bright blue sky, the semi-transparent bezel line reaches v ~ 0.38..0.44, so allow v < 0.44 with sharp contrast.
    mm_h = max(20, y2 - y1)
    y_mid1 = y1 + max(2, int(mm_h * 0.06))
    y_mid2 = max(y_mid1 + 10, y2 - max(2, int(mm_h * 0.06)))
    col_dark_36 = (v[y_mid1:y_mid2, :] < 0.36).mean(axis=0)
    col_dark_44 = (v[y_mid1:y_mid2, :] < 0.44).mean(axis=0)
    min_rgt = int(max((bx2 + 1) if has_box else 0.0, x1 + mm_h * 0.52))
    max_rgt = min(W - 1, x1 + int(round(mm_h * 2.35)))
    rgt_cands = np.where((np.arange(W) >= min_rgt) & (np.arange(W) <= max_rgt) & (col_dark_36 > 0.64))[0]
    col_dark = col_dark_36
    if not len(rgt_cands):
        rgt_cands = np.where((np.arange(W) >= min_rgt) & (np.arange(W) <= max_rgt) & (col_dark_44 > 0.78))[0]
        col_dark = col_dark_44

    rgt_bezel_score = 0.0
    if len(rgt_cands):
        # Prefer rightmost dark vertical line that has a bright/contrasting side (sky/UI to its right or left)
        best_rx = None
        best_r_sc = -1.0
        for rc in rgt_cands:
            ix = int(rc)
            c_v = float(v[y_mid1:y_mid2, ix].mean())
            lft_v = float(v[y_mid1:y_mid2, max(0, ix - 5) : max(1, ix - 1)].mean())
            rgt_v = float(v[y_mid1:y_mid2, min(W - 1, ix + 2) : min(W, ix + 7)].mean()) if ix + 2 < W else lft_v
            contrast = max(lft_v, rgt_v) - c_v
            # A real minimap outer border is thin & darker than adjacent sky/battle backdrop
            if contrast >= 0.06:
                sc = float(col_dark[ix]) + 0.5 * min(0.5, contrast) + 0.0005 * ix
                if sc > best_r_sc:
                    best_r_sc = sc
                    best_rx = ix
        if best_rx is not None:
            x2 = best_rx - 2
            rgt_bezel_score = min(1.0, float(col_dark[best_rx]))
        else:
            # Uniform dark interior/dimmed scene: still check if rightmost candidate drops into brighter exterior
            rc_last = int(rgt_cands[-1])
            x2 = rc_last - 2
            rgt_band_dark = float((col_dark[min_rgt : max_rgt + 1] > 0.64).mean()) if max_rgt >= min_rgt else 1.0
            rgt_bezel_score = 0.65 if rgt_band_dark < 0.35 else 0.15
    else:
        x2 = min(W - 2, max(int(bx2 + 4) if has_box else 0, x1 + int(round(mm_h * 1.76))))

    bounds = (x1, y1, max(x1 + 30, min(W - 2, x2)), max(y1 + 30, min(H - 2, y2)))
    # Combined bezel quality: bottom + right crisp dark lines are the strongest minimap-frame invariant
    bezel_quality = float(
        np.clip(0.45 * bot_bezel_score + 0.40 * rgt_bezel_score + 0.10 * left_bezel_score + 0.05 * top_bezel_score, 0.0, 1.0)
    )
    return bounds, bezel_quality


def detect_minimap_bounds(
    mm_rgb: np.ndarray,
    box_rect: Optional[Tuple[float, float, float, float]],
) -> Tuple[int, int, int, int]:
    """Locate inner minimap frame (x1, y1, x2, y2) inside the minimap ROI."""
    return detect_minimap_bounds_ex(mm_rgb, box_rect)[0]


def build_terrain_mask(
    mm_rgb: np.ndarray,
    box_rect: Optional[Tuple[float, float, float, float]],
    blue_dots: List[DotCandidate],
    red_dots: List[DotCandidate],
    bounds: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Segment solid foreground terrain & floating structures from background sky/foliage.

    In TNT minimaps, playable solid terrain & buildings feature sharp cartoon dark outlines
    and high local color gradients (>= 0.21), whereas sky, clouds, vines, and distant foliage
    remain soft/low-gradient (<= 0.12). Runs in <2 ms at canonical resolution.
    """
    H, W, _ = mm_rgb.shape
    x1, y1, x2, y2 = bounds if bounds is not None else detect_minimap_bounds(mm_rgb, box_rect)

    gx = _max3(np.abs(np.diff(mm_rgb, axis=1, prepend=mm_rgb[:, :1, :])))
    gy = _max3(np.abs(np.diff(mm_rgb, axis=0, prepend=mm_rgb[:1, :, :])))
    grad = np.hypot(gx, gy)

    # Suppress magenta 1-screen viewport box edges (±2px)
    if box_rect is not None:
        bx1, by1, bx2, by2 = [int(round(val)) for val in box_rect]
        grad[max(0, by1 - 2) : min(H, by1 + 3), max(0, bx1 - 2) : min(W, bx2 + 3)] = 0.0
        grad[max(0, by2 - 2) : min(H, by2 + 3), max(0, bx1 - 2) : min(W, bx2 + 3)] = 0.0
        grad[max(0, by1 - 2) : min(H, by2 + 3), max(0, bx1 - 2) : min(W, bx1 + 3)] = 0.0
        grad[max(0, by1 - 2) : min(H, by2 + 3), max(0, bx2 - 2) : min(W, bx2 + 3)] = 0.0

    # Restrict strictly to minimap interior (inset top by 5px, sides by 3px, bottom by 2px so dark bezel
    # shadows NEVER trigger phantom ceiling/wall/floor hits!) & exclude top-left HUD angle badge (e.g. "50"/"59")
    valid = np.zeros((H, W), dtype=bool)
    sc_h = max(0.5, float(H) / float(_CANON_MM_H))
    top_pad = max(4, int(round(5.0 * sc_h)))
    side_pad = max(2, int(round(3.0 * sc_h)))
    bot_pad = max(1, int(round(2.0 * sc_h)))
    y_valid_bot = max(min(H, y1 + top_pad), min(H, y2 - bot_pad + 1))
    valid[min(H, y1 + top_pad) : y_valid_bot, min(W, x1 + side_pad) : max(x1 + side_pad, x2 - side_pad + 1)] = True
    mm_w = max(1, x2 - x1)
    mm_h = max(1, y2 - y1)
    valid[y1 : y1 + int(mm_h * 0.28), x1 : x1 + int(mm_w * 0.18)] = False
    grad = np.where(valid, grad, 0.0)

    # Suppress player indicator dots themselves via a circular mask covering even large pulsing dot rings
    # (`r≈7.6px` at canonical scale) so morphological closing NEVER grows a phantom radius-9px stone dome
    # hovering above our own character's head while walls & crater lips stay intact!
    s_mm, v_mm = _rgb_to_sv(mm_rgb)
    pure_white = (s_mm < 0.18) & (v_mm > 0.88)
    pure_white_dil = _dilate_sep(pure_white, 2)
    dot_r = max(7.0, 7.6 * sc_h)
    yy_g, xx_g = np.ogrid[:H, :W]
    for d in list(blue_dots) + list(red_dots):
        ix_f, iy_f = float(d.x), float(d.y)
        disk = ((xx_g - ix_f) ** 2 + (yy_g - iy_f) ** 2) <= (dot_r * dot_r)
        grad[disk] = 0.0
        ix, iy = int(round(ix_f)), int(round(iy_f))
        wy1, wy2 = max(0, iy - 22), max(0, iy - 4)
        wx1, wx2 = max(0, ix - 14), min(W, ix + 15)
        if wy2 > wy1 and wx2 > wx1:
            sub = grad[wy1:wy2, wx1:wx2]
            grad[wy1:wy2, wx1:wx2] = np.where(pure_white_dil[wy1:wy2, wx1:wx2], 0.0, sub)

    # Solid playable terrain & floating structures are in crisp pixel-art focus (either jet-black
    # cartoon outline min_v3 < 0.23 with grad > 0.165 for dark floating zeppelins/islands,
    # min_v3 < 0.28 with grad > 0.21, OR sharp 1px-vs-4px edge ratio g1/g3 >= 0.52 with local range >= 0.28),
    # cleanly rejecting Gaussian-blurred parallax background roofs/cornices (g1/g3 ~ 0.40..0.47)!
    vp = np.pad(v_mm, 1, mode="edge")
    vp_nbs = [
        vp[:-2, :-2], vp[:-2, 1:-1], vp[:-2, 2:],
        vp[1:-1, :-2], vp[1:-1, 1:-1], vp[1:-1, 2:],
        vp[2:, :-2], vp[2:, 1:-1], vp[2:, 2:],
    ]
    min_v3 = np.minimum.reduce(vp_nbs)
    max_v3 = np.maximum.reduce(vp_nbs)
    pad_m = np.pad(mm_rgb, ((2, 2), (2, 2), (0, 0)), mode="edge")
    gx3 = _max3(np.abs(pad_m[2:-2, 4:, :] - pad_m[2:-2, :-4, :]))
    gy3 = _max3(np.abs(pad_m[4:, 2:-2, :] - pad_m[:-4, 2:-2, :]))
    sharp = grad / np.maximum(0.05, np.hypot(gx3, gy3))
    raw_edge = (
        ((grad > 0.165) & (min_v3 < 0.23))
        | ((grad > 0.21) & (min_v3 < 0.28))
        | ((grad > 0.21) & (sharp >= 0.52) & ((max_v3 - min_v3) >= 0.28))
        | (grad > 0.38)
    )
    ep = np.pad(raw_edge.astype(np.uint8), 1, mode="constant")
    nb = (
        ep[:-2, :-2] + ep[:-2, 1:-1] + ep[:-2, 2:]
        + ep[1:-1, :-2] + ep[1:-1, 1:-1] + ep[1:-1, 2:]
        + ep[2:, :-2] + ep[2:, 1:-1] + ep[2:, 2:]
    )
    strong = raw_edge & (nb >= 3)

    # Morphological closing fills interiors of bone pipes, floating platforms, and cliffs
    closed = _erode_sep(_dilate_sep(strong, 3), 2)
    # Remove tiny noise blobs via 1px opening
    clean = _dilate_sep(_erode_sep(closed, 1), 1) & valid

    # Post-closing isolated pickup/chest filter: remove tiny compact isolated blobs (floating supply
    # chests / item dots ~4x4..9x9) while preserving every genuine floating zeppelin / bone pipe /
    # platform / building (e.g. >=14px wide or dark-toned terrain).
    max_iso_dim = max(7, int(round(12.0 * sc_h)))
    max_iso_area = max(36, int(round(88.0 * sc_h * sc_h)))
    max_chest_dim = max(9, int(round(13.5 * sc_h)))
    max_chest_area = max(64, int(round(135.0 * sc_h * sc_h)))
    if np.any(clean):
        for bx1_c, by1_c, bx2_c, by2_c, bxs_c, bys_c in _connected_components(clean):
            cw = bx2_c - bx1_c + 1
            ch = by2_c - by1_c + 1
            area_c = len(bxs_c)
            is_tiny = (area_c <= max_iso_area) and (cw <= max_iso_dim) and (ch <= max_iso_dim)
            is_bright_chest = (
                (not is_tiny)
                and (area_c <= max_chest_area)
                and (cw <= max_chest_dim)
                and (ch <= max_chest_dim)
                and float(np.percentile(v_mm[bys_c.astype(np.int32), bxs_c.astype(np.int32)], 88)) >= 0.86
            )
            if is_tiny or is_bright_chest:
                clean[bys_c.astype(np.int32), bxs_c.astype(np.int32)] = False

    # Sky-flood-fill solid interior sealing: fills hollow interiors inside enclosed pillars, bridges,
    # hills, airplane fuselages, and floating islands without marking open air under floating platforms!
    y_top_seed = min(H - 1, y1 + top_pad)
    x_l_seed = min(W - 1, x1 + side_pad)
    x_r_seed = max(x_l_seed, min(W - 1, x2 - side_pad))
    y_bot_lim = max(y_top_seed, min(H - 1, y_valid_bot - 1))
    valid_px = int(valid.sum())
    if valid_px > 0 and np.any(clean):
        # Fast 1-px sentinelled flat-bytearray flood-fill (~8-9x faster than 2D NumPy scalar indexing, bit-identical!)
        # Grid values inside ROI box [y_top_seed..y_bot_lim, x_l_seed..x_r_seed]:
        #   0 = unvisited open air, 1 = barrier / outside ROI sentinel, 2 = visited sky air
        barrier = _dilate_sep(clean, 1)
        rh = y_bot_lim - y_top_seed + 1
        rw = x_r_seed - x_l_seed + 1
        S_ff = rw + 2
        grid = np.ones((rh + 2, S_ff), dtype=np.uint8)
        grid[1:-1, 1:-1] = barrier[y_top_seed : y_bot_lim + 1, x_l_seed : x_r_seed + 1].astype(np.uint8)
        flat_g = bytearray(grid.tobytes())

        stack_ff: List[int] = []
        push_ff = stack_ff.append
        pop_ff = stack_ff.pop

        # Seed top edge (row 1 of padded grid)
        row1_base = S_ff + 1
        for ox in range(rw):
            p_idx = row1_base + ox
            if flat_g[p_idx] == 0:
                flat_g[p_idx] = 2
                push_ff(p_idx)
        # Seed upper 78% of left & right edges
        side_rows = min(rh, int((y_bot_lim - y_top_seed) * 0.78) + 1)
        for oy in range(side_rows):
            base_r = (oy + 1) * S_ff
            pl = base_r + 1
            if flat_g[pl] == 0:
                flat_g[pl] = 2
                push_ff(pl)
            pr = base_r + rw
            if flat_g[pr] == 0:
                flat_g[pr] = 2
                push_ff(pr)

        while stack_ff:
            idx = pop_ff()
            ni = idx - S_ff
            if flat_g[ni] == 0:
                flat_g[ni] = 2
                push_ff(ni)
            ni = idx + S_ff
            if flat_g[ni] == 0:
                flat_g[ni] = 2
                push_ff(ni)
            ni = idx - 1
            if flat_g[ni] == 0:
                flat_g[ni] = 2
                push_ff(ni)
            ni = idx + 1
            if flat_g[ni] == 0:
                flat_g[ni] = 2
                push_ff(ni)

        air = np.zeros((H, W), dtype=bool)
        air_sub = (np.frombuffer(flat_g, dtype=np.uint8).reshape(rh + 2, S_ff)[1:-1, 1:-1]) == 2
        air[y_top_seed : y_bot_lim + 1, x_l_seed : x_r_seed + 1] = air_sub
        filled = valid & (~air)
        if float(filled.sum()) / float(valid_px) <= 0.78:
            # Keep tight disks centered on player dots clear so dots sitting inside blasted craters stay free
            inner_r_sq = (dot_r * 0.9) ** 2
            for d in list(blue_dots) + list(red_dots):
                disk = ((xx_g - float(d.x)) ** 2 + (yy_g - float(d.y)) ** 2) <= inner_r_sq
                filled[disk] = False
            clean = clean | filled

    # Clear residual post-closing white halo strictly in the upper hemisphere around each detected player dot
    # (prevents `hit_progress=0.018` self-collision domes above our head while keeping footing solid!)
    halo_r_sq = (max(7.2, 8.0 * sc_h)) ** 2
    foot_margin = 1.0 * sc_h
    for d in list(blue_dots) + list(red_dots):
        ix_f, iy_f = float(d.x), float(d.y)
        upper_halo = (((xx_g - ix_f) ** 2 + (yy_g - iy_f) ** 2) <= halo_r_sq) & (yy_g <= (iy_f + foot_margin))
        clean[upper_halo] = False

    return clean, (x1, y1, x2, y2)


def build_terrain_and_ceiling_masks(
    mm_rgb: np.ndarray,
    box_rect: Optional[Tuple[float, float, float, float]],
    blue_dots: List[DotCandidate],
    red_dots: List[DotCandidate],
    bounds: Optional[Tuple[int, int, int, int]] = None,
    *,
    use_onnx: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int, int, int], str]:
    """Build foreground solid terrain mask + verified overhead-ceiling mask at canonical scale.

    Uses the bundled lightweight ONNX segmentation model (`tnt_minimap_seg.onnx`, ~13ms CPU) fused
    with crisp pixel-art classic edges for razor-thin bridges/platforms, with automatic seamless
    fallback to pure `build_terrain_mask()` if ONNX Runtime or the model file is unavailable.

    Returns `(solid_mask, ceiling_mask_or_None, bounds, source_tag)`.
    """
    classic_mask, bnds = build_terrain_mask(mm_rgb, box_rect, blue_dots, red_dots, bounds=bounds)
    if not use_onnx:
        return (classic_mask, None, bnds, "classic")

    try:
        from .minimap_seg import predict_minimap_probs

        probs = predict_minimap_probs(mm_rgb, bnds)
    except Exception:
        probs = None

    if probs is None:
        return (classic_mask, None, bnds, "classic")

    solid_prob, ceil_prob = probs
    H, W = classic_mask.shape
    x1, y1, x2, y2 = bnds
    sc_h = max(0.5, float(H) / float(_CANON_MM_H))
    mm_w = max(1, x2 - x1)
    mm_h = max(1, y2 - y1)

    # Restrict strictly inside bezel interior (inset 2px) so outer dark frame never triggers false walls
    valid = np.zeros((H, W), dtype=bool)
    iy1 = min(H, y1 + max(2, int(round(2.5 * sc_h))))
    iy2 = max(iy1, min(H, y2 - max(1, int(round(1.5 * sc_h))) + 1))
    ix1 = min(W, x1 + max(1, int(round(2.0 * sc_h))))
    ix2 = max(ix1, min(W, x2 - max(1, int(round(2.0 * sc_h))) + 1))
    valid[iy1:iy2, ix1:ix2] = True

    # Crisp ONNX solid mask (`>= 0.58` preserves narrow middle corridors while capturing dark roofs,
    # curved red cloth domes, solid stone arches, and continuous ground right underneath player dots!)
    onnx_solid = (solid_prob >= 0.58) & valid

    # Universal anti-blur parallax background guard: reject any ONNX-only protrusion sticking out into
    # open sky (`~dil2(classic_mask)`) whose sky-facing boundary is Gaussian-blurred (`sh_med < 0.46`),
    # soft (`g1_med < 0.085`), and washed-out gray/hazy (`vmin10 > 0.28`) — strips unseen blurred
    # background houses/rooftops while keeping 100% of crisp pixel-art terrain, bridges & dark roofs!
    extra_onnx = onnx_solid & (~_dilate_sep(classic_mask, 2))
    if extra_onnx.any():
        mm_f = mm_rgb if mm_rgb.dtype == np.float32 else mm_rgb.astype(np.float32)
        if float(mm_f.max()) > 1.5:
            mm_f = mm_f * (1.0 / 255.0)
        p2 = np.pad(mm_f[:, :, :3], ((2, 2), (2, 2), (0, 0)), mode="edge")
        g1 = np.hypot(
            _max3(np.abs(p2[2:-2, 3:-1, :] - p2[2:-2, 1:-3, :])),
            _max3(np.abs(p2[3:-1, 2:-2, :] - p2[1:-3, 2:-2, :])),
        )
        g3 = np.hypot(
            _max3(np.abs(p2[2:-2, 4:, :] - p2[2:-2, :-4, :])),
            _max3(np.abs(p2[4:, 2:-2, :] - p2[:-4, 2:-2, :])),
        )
        sharp_map = g1 / np.maximum(0.05, g3)
        s_mm, v_mm = _rgb_to_sv(mm_f[:, :, :3])
        not_onnx_dil = _dilate_sep(~onnx_solid, 1)
        cm_dil4 = _dilate_sep(classic_mask, 4)
        for _cx1, _cy1, _cx2, _cy2, cxs, cys in _connected_components(extra_onnx):
            if len(cxs) < 80:
                continue
            iy, ix = cys.astype(np.int32), cxs.astype(np.int32)
            if float(ceil_prob[iy, ix].max()) >= 0.45:
                continue
            sub_m = np.zeros((H, W), dtype=bool)
            sub_m[iy, ix] = True
            sky_edge = sub_m & not_onnx_dil & (~cm_dil4)
            if int(sky_edge.sum()) < 24:
                continue
            is_blurred_edge = (
                float(np.median(sharp_map[sky_edge])) < 0.46
                and float(np.median(g1[sky_edge])) < 0.085
                and float(np.percentile(v_mm[sky_edge], 10)) > 0.28
            )
            inner_m = sub_m & (~_dilate_sep(~sub_m, 2))
            in_g1_med = float(np.median(g1[inner_m])) if inner_m.any() else float(np.median(g1[iy, ix]))
            is_hazy_parallax = (
                in_g1_med < 0.068
                and float(np.median(s_mm[iy, ix])) < 0.22
                and float(np.percentile(v_mm[iy, ix], 10)) > 0.28
                and float(np.mean(cys)) < float(y1) + 0.65 * float(mm_h)
            )
            if is_blurred_edge or is_hazy_parallax:
                onnx_solid[iy, ix] = False

    # Probability-gated fusion: trust ONNX wherever it is confident open sky (`solid_prob < 0.25`)
    # so crisp 1080p background clouds/bricks/waves/gears never inject fake rock walls, while still
    # letting `classic_mask` rescue thin pixel-art ropes/bridges where ONNX is borderline (`p >= 0.25`)!
    fused = (onnx_solid | (classic_mask & (solid_prob >= 0.25))) & valid

    # Clear player-dot upper-hemisphere body bubble so a living player is never buried underground by
    # overlapping background railings/cannons or pulsing dot halos, while keeping solid footing BELOW feet intact!
    yy_g, xx_g = np.ogrid[:H, :W]
    halo_r_sq = (max(6.8, 7.5 * sc_h)) ** 2
    foot_margin = 0.5 * sc_h
    for d in list(blue_dots) + list(red_dots):
        ix_f, iy_f = float(d.x), float(d.y)
        upper_halo = (((xx_g - ix_f) ** 2 + (yy_g - iy_f) ** 2) <= halo_r_sq) & (yy_g <= (iy_f + foot_margin))
        fused[upper_halo] = False

    # Post-filter ONNX ceiling channel with strict top-anchor + non-spire + under-corridor geometry
    # so dark hanging roofs/caves are captured reliably while Eiffel Tower & floating bricks stay 0.000 FP!
    raw_ceil = (ceil_prob >= 0.50) & fused
    ceil_clean = np.zeros((H, W), dtype=bool)
    if raw_ceil.any():
        y_anchor_max = y1 + max(10, int(round(0.15 * mm_h)))
        y_floor_cut = y1 + int(round(0.76 * mm_h))
        for cx1, cy1, cx2, cy2, cxs, cys in _connected_components(raw_ceil):
            cw = cx2 - cx1 + 1
            ch = cy2 - cy1 + 1
            if len(cxs) < max(60, int(round(75.0 * sc_h * sc_h))):
                continue
            if cy1 > y_anchor_max or cy2 >= y_floor_cut:
                continue
            if cw < max(16, int(round(0.16 * mm_w))) or ch < max(12, int(round(0.12 * mm_h))):
                continue
            top_cut = cy1 + max(3, ch // 3)
            bot_cut = cy2 - max(3, ch // 3)
            top_xs = cxs[cys <= top_cut]
            bot_xs = cxs[cys >= bot_cut]
            if len(top_xs) == 0 or len(bot_xs) == 0:
                continue
            top_w = float(top_xs.max() - top_xs.min() + 1)
            bot_w = float(bot_xs.max() - bot_xs.min() + 1)
            if top_w < max(float(cw) * 0.48, float(mm_w) * 0.14, bot_w * 0.72):
                continue
            # Require real open-air corridor beneath the canopy (rejects solid bottom-up towers!)
            gap_y1 = min(H - 1, cy2 + 2)
            gap_y2 = min(H, max(gap_y1 + 1, min(y2, cy2 + max(12, int(round(0.16 * mm_h))))))
            if gap_y2 > gap_y1 + 3:
                bx_lo = max(x1, int(bot_xs.min()))
                bx_hi = min(x2, int(bot_xs.max()) + 1)
                if bx_hi > bx_lo + 4:
                    under = fused[gap_y1:gap_y2, bx_lo:bx_hi]
                    if float((~under).mean(axis=1).max()) < 0.45:
                        continue
            ceil_clean[cys.astype(np.int32), cxs.astype(np.int32)] = True

    return (fused, ceil_clean, bnds, "onnx_hybrid")


def _vertical_ppu(det: FrameDetection, params: PhysicsParams) -> float:
    """Pixels per vertical 距 on the minimap, compensating for vertical minimap squashing."""
    assert det.box_width is not None
    ppu_x = det.box_width / max(1.0, params.units_per_screen)
    if (
        det.box_height is not None
        and det.box_height > 12.0
        and det.viewport_aspect is not None
        and 1.1 <= det.viewport_aspect <= 2.6
    ):
        vert_units_per_screen = params.units_per_screen / det.viewport_aspect
        ppu_y = det.box_height / max(1.0, vert_units_per_screen)
        # Guard against noisy box_h outliers; real minimap squash stays within 0.55x..1.5x of ppu_x
        if 0.55 * ppu_x <= ppu_y <= 1.50 * ppu_x:
            return ppu_y
    return ppu_x


def detect_overhead_ceiling(
    det: Optional[FrameDetection],
) -> Tuple[bool, float, float]:
    """Detect whether the minimap has a true overhanging roof/ceiling canopy (e.g. Pirate Ship
    hanging skull roof, caves, indoor ceilings) anchored near the top of the map above the path
    between `self_dot` and `enemy_dot` with an open corridor underneath.

    Distinguishes true top-anchored hanging ceilings (broad top canopy + open air beneath) from
    open-sky floating islands (not anchored to top) and bottom-up pointed towers like the Eiffel
    Tower spire (narrow needle tip at top, solid down to the floor) so open-sky high lobs are
    never falsely blocked while roofed maps never waste turns firing 79° high lobs into the roof!

    Returns `(has_ceiling, ceiling_bottom_y_orig, roof_coverage_ratio)`.
    """
    if (
        det is None
        or det.terrain_mask is None
        or det.minimap_bounds is None
        or det.self_dot is None
        or det.enemy_dot is None
    ):
        return (False, 0.0, 0.0)

    mask = det.terrain_mask
    mh, mw = mask.shape
    scale = float(det.terrain_scale or 1.0)
    bx1, by1, bx2, by2 = det.minimap_bounds
    mm_h = max(1.0, float(by2 - by1))
    mm_w = max(1.0, float(bx2 - bx1))

    sx, sy = float(det.self_dot.x), float(det.self_dot.y)
    ex, ey = float(det.enemy_dot.x), float(det.enemy_dot.y)
    span_x1 = int(round(min(sx, ex) * scale))
    span_x2 = int(round(max(sx, ex) * scale))
    if span_x2 - span_x1 < 12:
        mid_x = int(round(0.5 * (sx + ex) * scale))
        half = max(12, int(round(0.12 * mm_w * scale)))
        span_x1, span_x2 = max(0, mid_x - half), min(mw - 1, mid_x + half)
    span_x1 = max(int(round(bx1 * scale)), span_x1)
    span_x2 = min(int(round(bx2 * scale)), span_x2)
    if span_x2 <= span_x1 + 4:
        return (False, 0.0, 0.0)

    y_top_c = int(round(by1 * scale))
    y_roof_anchor_max = y_top_c + max(10, int(round(0.18 * mm_h * scale)))
    y_players_min = int(round(min(sy, ey) * scale))
    y_upper_max = min(mh - 1, y_players_min - max(6, int(round(0.06 * mm_h * scale))))
    if y_upper_max <= y_roof_anchor_max:
        return (False, 0.0, 0.0)

    # Primary path when ONNX multi-semantic segmentation ran: trust the verified neural `ceiling_mask`
    # directly (avoids translucent main-viewport beams on Eiffel Tower triggering geometric false positives!)
    if det.terrain_source == "onnx_hybrid" and det.ceiling_mask is not None and det.ceiling_mask.shape == mask.shape:
        if det.ceiling_mask.any():
            c_band = det.ceiling_mask[y_top_c : y_upper_max + 1, span_x1 : span_x2 + 1]
            if c_band.size > 0 and c_band.any():
                c_cols = c_band.any(axis=0)
                c_cov = float(c_cols.mean())
                c_ys = np.where(c_band)[0]
                c_bot = y_top_c + int(c_ys.max())
                if c_cov >= 0.22 and c_bot > y_top_c + int(round(0.15 * mm_h * scale)):
                    return (True, float(c_bot) / max(1e-3, scale), round(c_cov, 3))
        return (False, 0.0, 0.0)
    elif det.ceiling_mask is not None and det.ceiling_mask.shape == mask.shape and det.ceiling_mask.any():
        c_band = det.ceiling_mask[y_top_c : y_upper_max + 1, span_x1 : span_x2 + 1]
        if c_band.size > 0 and c_band.any():
            c_cols = c_band.any(axis=0)
            c_cov = float(c_cols.mean())
            c_ys = np.where(c_band)[0]
            c_bot = y_top_c + int(c_ys.max())
            if c_cov >= 0.22 and c_bot > y_top_c + int(round(0.15 * mm_h * scale)):
                return (True, float(c_bot) / max(1e-3, scale), round(c_cov, 3))

    upper_band = mask[y_top_c : y_upper_max + 1, span_x1 : span_x2 + 1]
    if upper_band.size == 0 or not upper_band.any():
        return (False, 0.0, 0.0)

    span_w = max(1, span_x2 - span_x1 + 1)
    roof_cols = np.zeros(span_w, dtype=bool)
    max_roof_bot = 0
    for cx1, cy1, cx2, cy2, cxs, cys in _connected_components(upper_band):
        comp_w = cx2 - cx1 + 1
        comp_h = cy2 - cy1 + 1
        anchored_top = (y_top_c + cy1) <= y_roof_anchor_max
        thick_canopy = (
            comp_h >= max(14, int(round(0.14 * mm_h * scale)))
            and comp_w >= max(16, int(round(0.16 * mm_w * scale)))
        )
        if not (anchored_top and thick_canopy):
            continue
        # Reject bottom-up pointed spires / towers (like Eiffel Tower) whose top third tapers narrower than
        # their lower third (`top_w < 0.78 * bot_w`) or narrower than 50% of component width / 14% of map
        # width — true hanging roofs / cave ceilings are broad near the top attachment!
        top_cut = cy1 + max(4, comp_h // 3)
        top_xs = cxs[cys <= top_cut]
        if len(top_xs) == 0:
            continue
        top_w = float(top_xs.max() - top_xs.min() + 1)
        bot_cut = cy2 - max(4, comp_h // 3)
        bot_xs = cxs[cys >= bot_cut]
        bot_w = float(bot_xs.max() - bot_xs.min() + 1) if len(bot_xs) else float(comp_w)
        if top_w < max(float(comp_w) * 0.50, mm_w * scale * 0.14, bot_w * 0.78):
            continue
        # Verify open corridor air exists directly below the hanging ceiling canopy (not solid to the floor)
        bot_abs = y_top_c + cy2
        gap_y1 = min(mh - 1, bot_abs + 2)
        gap_y2 = min(mh, max(gap_y1 + 1, y_players_min - 2))
        if gap_y2 > gap_y1:
            under = mask[gap_y1:gap_y2, span_x1 + cx1 : span_x1 + cx2 + 1]
            # Check if there is at least a thin horizontal air strip underneath the canopy
            row_air_frac = (~under).mean(axis=1)
            if float(row_air_frac.max()) < 0.45:
                continue
        roof_cols[cx1 : cx2 + 1] = True
        max_roof_bot = max(max_roof_bot, bot_abs)

    cov = float(roof_cols.mean())
    has_ceil = cov >= 0.25 and max_roof_bot > y_top_c + int(round(0.18 * mm_h * scale))
    return (has_ceil, float(max_roof_bot) / max(1e-3, scale), round(cov, 3))


def check_trajectory_obstruction(
    det: FrameDetection,
    solution: ShotSolution,
    dx: float,
    dy: float,
    wind_eff: float,
    params: PhysicsParams,
    num_points: int = 140,
    shell_radius_px: int = 0,
    overhead_ceiling: Optional[Tuple[bool, float, float]] = None,
) -> ObstructionResult:
    """Project a firing solution onto the live minimap and measure terrain/building collisions."""
    if (
        det.self_dot is None
        or det.enemy_dot is None
        or det.box_width is None
        or det.box_width <= 20.0
        or det.facing is None
    ):
        return ObstructionResult(blocked=False)

    ppu_x = det.box_width / max(1.0, params.units_per_screen)
    ppu_y = _vertical_ppu(det, params)
    # Launch & target hitbox sit at character chest/muzzle height (~2.6% of 1-screen above feet dot)
    lift = max(2.2, det.box_width * 0.026)
    sx, sy = det.self_dot.x, det.self_dot.y - lift
    ex, ey = det.enemy_dot.x, det.enemy_dot.y - lift

    traj = sample_trajectory(solution, dx, dy, wind_eff, params, num_points=num_points)
    mm_pts: List[Tuple[float, float]] = [
        (sx + wx * det.facing * ppu_x, sy - wy * ppu_y) for wx, wy in traj
    ]

    if det.terrain_mask is None or det.minimap_bounds is None:
        return ObstructionResult(blocked=False, minimap_points=mm_pts)

    t_mask = _dilate_sep(det.terrain_mask, shell_radius_px) if shell_radius_px > 0 else det.terrain_mask
    mh, mw = t_mask.shape
    bx1, by1, bx2, by2 = det.minimap_bounds
    has_ceil, ceil_bot_y, _ = (
        overhead_ceiling if overhead_ceiling is not None else detect_overhead_ceiling(det)
    )
    # Tight muzzle clearance (~4.2..5.5px, just outside our own 5px dot outline) catches near-front walls
    # & crater lips (>=0.32距), while enemy body clearance (~4.8..6.2px, ~0.42距) clears the enemy's own
    # 5px dot outline WITHOUT blinding vertical walls / pillar shoulders standing 7..13px in front!
    self_clr_sq = max(4.2, det.box_width * 0.028) ** 2
    target_clr_sq = max(4.8, det.box_width * 0.036) ** 2
    scale = det.terrain_scale
    total = max(1, len(mm_pts) - 1)

    first_hit: Optional[Tuple[float, float]] = None
    first_prog: float = 1.0
    first_hit_dist_u: float = 0.0
    solid_dist_u: float = 0.0
    first_seg_u: float = 0.0
    max_seg_u: float = 0.0
    seg_count: int = 0
    in_solid: bool = False
    cur_seg_u: float = 0.0
    gap_air_u: float = 0.0
    oob = False
    ceil_hit = False
    launch_skip_idx = max(12, len(mm_pts) // 8)

    def _close_seg() -> None:
        nonlocal in_solid, cur_seg_u, gap_air_u, seg_count, first_seg_u, max_seg_u
        if in_solid and cur_seg_u > 0.0:
            seg_count += 1
            if seg_count == 1:
                first_seg_u = cur_seg_u
            if cur_seg_u > max_seg_u:
                max_seg_u = cur_seg_u
        in_solid = False
        cur_seg_u = 0.0
        gap_air_u = 0.0

    inv_ppu_x = 1.0 / max(1e-3, ppu_x)
    inv_ppu_y = 1.0 / max(1e-3, ppu_y)
    hypot = math.hypot
    prev_mx, prev_my = mm_pts[0] if mm_pts else (sx, sy)

    for idx, (mx, my) in enumerate(mm_pts):
        # Only skip muzzle clearance during initial launch (`idx < launch_skip_idx` and not descending
        # below our own feet) so steep ultra-close floating-island lobs NEVER ignore falling right back
        # onto our own platform and self-blasting into the pit!
        if idx < launch_skip_idx and my <= sy + 2.5 and (mx - sx) ** 2 + (my - sy) ** 2 < self_clr_sq:
            if in_solid:
                step_du = hypot((mx - prev_mx) * inv_ppu_x, (my - prev_my) * inv_ppu_y) if idx > 0 else 0.15
                gap_air_u += max(0.05, step_du)
                if gap_air_u > 0.22:
                    _close_seg()
            prev_mx, prev_my = mx, my
            continue
        if (mx - ex) ** 2 + (my - ey) ** 2 < target_clr_sq:
            if in_solid:
                _close_seg()
            prev_mx, prev_my = mx, my
            continue
        # High arcs flying above the top of the minimap travel in open sky ONLY when no overhead ceiling
        # roof spans the top of the map; on cave / Pirate Ship / indoor roof maps, exiting `my < by1` is
        # physically impossible (smashes into the ceiling roof)!
        if my < by1:
            if has_ceil:
                if first_hit is None:
                    first_hit = (mx, float(by1))
                    first_prog = idx / total
                    first_hit_dist_u = hypot((mx - sx) * inv_ppu_x, (float(by1) - sy) * inv_ppu_y)
                oob = True
                ceil_hit = True
                solid_dist_u += 0.25
                in_solid = True
                cur_seg_u += 0.25
                gap_air_u = 0.0
            elif in_solid:
                _close_seg()
            prev_mx, prev_my = mx, my
            continue
        if my > by2 or mx < bx1 or mx > bx2:
            if first_hit is None:
                first_hit = (mx, my)
                first_prog = idx / total
                first_hit_dist_u = hypot((mx - sx) * inv_ppu_x, (my - sy) * inv_ppu_y)
            oob = True
            solid_dist_u += 0.25
            in_solid = True
            cur_seg_u += 0.25
            gap_air_u = 0.0
            prev_mx, prev_my = mx, my
            continue
        ix = int(round(mx * scale))
        iy = int(round(my * scale))
        if 0 <= iy < mh and 0 <= ix < mw and bool(t_mask[iy, ix]):
            step_du = hypot((mx - prev_mx) * inv_ppu_x, (my - prev_my) * inv_ppu_y) if idx > 0 else 0.15
            if first_hit is None:
                first_hit = (mx, my)
                first_prog = idx / total
                first_hit_dist_u = hypot((mx - sx) * inv_ppu_x, (my - sy) * inv_ppu_y)
            if has_ceil and my <= ceil_bot_y + 4.0:
                ceil_hit = True
            d_add = max(0.08, step_du)
            solid_dist_u += d_add
            in_solid = True
            cur_seg_u += d_add
            gap_air_u = 0.0
        elif in_solid:
            step_du = hypot((mx - prev_mx) * inv_ppu_x, (my - prev_my) * inv_ppu_y) if idx > 0 else 0.15
            gap_air_u += max(0.05, step_du)
            if gap_air_u > 0.22:
                _close_seg()
        prev_mx, prev_my = mx, my

    _close_seg()

    return ObstructionResult(
        blocked=(first_hit is not None),
        hit_point=first_hit,
        hit_progress=first_prog,
        solid_distance_units=solid_dist_u,
        out_of_bounds=oob,
        ceiling_blocked=ceil_hit,
        minimap_points=mm_pts,
        first_segment_units=first_seg_u,
        max_segment_units=max_seg_u,
        segment_count=seg_count,
        first_hit_dist_units=first_hit_dist_u,
    )


def recommend_tiered_shots(
    dx: float,
    dy: float,
    wind_eff: float,
    angle_min: float,
    angle_max: float,
    params: PhysicsParams,
    det: Optional[FrameDetection] = None,
    *,
    sector_min: Optional[float] = None,
    sector_max: Optional[float] = None,
) -> List[TierRecommendation]:
    """Always recommend all reachable tiers (高抛 / 半抛 / 低抛) with obstruction metadata.

    For each tier:
      - Picks the best unobstructed angle if any exists in that tier (preferring angles inside the
        character's live terrain-tilted weapon red sector `[sector_min, sector_max]` when known,
        and steering clear of 1° razor-thin cliff lips whenever a clean margin exists).
      - If every angle in that tier hits terrain, STILL returns the easiest-to-dig-through angle
        within that tier (blocked=True) so all angles remain visible for comparison.
    When ALL returned tiers are blocked, highlights the single easiest-to-dig-through tier
    with `is_dig_fallback=True` (scanning full [angle_min..angle_max] to guarantee global optimality).
    """
    a_lo = max(1, int(round(angle_min)))
    a_hi = min(89, int(round(angle_max)))
    if a_lo > a_hi or dx <= 1e-4:
        return []

    has_sector = (
        sector_min is not None
        and sector_max is not None
        and (sector_max - sector_min) >= 6.0
    )
    sec_lo = int(np.ceil(sector_min - 0.5)) if has_sector and sector_min is not None else a_lo
    sec_hi = int(np.floor(sector_max + 0.5)) if has_sector and sector_max is not None else a_hi

    def _in_sector(ang: int) -> bool:
        return (not has_sector) or (sec_lo <= ang <= sec_hi)

    has_terrain = (
        det is not None
        and det.terrain_mask is not None
        and det.self_dot is not None
        and det.enemy_dot is not None
        and det.box_width is not None
    )

    sol_cache: Dict[int, Optional[ShotSolution]] = {}
    obs_cache: Dict[int, ObstructionResult] = {}
    ceil_info = detect_overhead_ceiling(det) if (has_terrain and det is not None) else (False, 0.0, 0.0)

    def eval_angle(ang: int, label: str = "") -> Optional[Tuple[ShotSolution, ObstructionResult]]:
        if ang < a_lo or ang > a_hi:
            return None
        if ang not in sol_cache:
            sol_cache[ang] = solve_force_for_angle(dx, dy, wind_eff, float(ang), params, max_force=100.0, label=label)
        sol = sol_cache[ang]
        if sol is None:
            return None
        if ang not in obs_cache:
            if has_terrain and det is not None:
                obs_cache[ang] = check_trajectory_obstruction(
                    det, sol, dx, dy, wind_eff, params, overhead_ceiling=ceil_info
                )
            else:
                obs_cache[ang] = ObstructionResult(blocked=False)
        return (sol, obs_cache[ang])

    def dig_cost(ang: int, obs: ObstructionResult, pref: float) -> float:
        sec_pen = 0.0 if _in_sector(ang) else 0.85
        ceil_pen = 24.0 if obs.ceiling_blocked else 0.0
        multi_wall = max(0, int(obs.segment_count) - 1) * 0.35
        self_blast = 0.65 if (0.0 < obs.first_hit_dist_units < 1.05 and obs.first_segment_units >= 0.70) else 0.0
        crust_bonus = -0.22 if (obs.hit_progress >= 0.78 and obs.solid_distance_units <= 1.25 and not obs.ceiling_blocked) else 0.0
        return (
            (500.0 if obs.out_of_bounds else 0.0)
            + ceil_pen
            + obs.solid_distance_units
            + 0.45 * obs.first_segment_units
            + multi_wall
            + self_blast
            + crust_bonus
            + sec_pen
            + 0.004 * abs(float(ang) - pref)
        )

    def pick_tier(
        tier_name: str,
        order: List[int],
        pref_angle: float,
        used: set[int],
    ) -> Optional[TierRecommendation]:
        # Prioritize angles strictly inside the live weapon red sector first, then outside-sector fallbacks
        ordered = (
            [a for a in order if _in_sector(a)] + [a for a in order if not _in_sector(a)]
            if has_sector
            else order
        )
        best_blocked: Optional[Tuple[float, ShotSolution, ObstructionResult, bool]] = None
        first_clear_fallback: Optional[Tuple[ShotSolution, ObstructionResult, bool]] = None
        saw_blocked = False
        for ang in ordered:
            if ang in used:
                continue
            res = eval_angle(ang, tier_name)
            if res is None:
                continue
            sol, obs = res
            oos = not _in_sector(ang)
            if not obs.blocked:
                # Shell-clearance margin: if we already saw blocked angles in this tier, prefer an angle
                # whose immediate neighbors (±1°) aren't scraping a cliff lip so live shots don't clip!
                if saw_blocked and has_terrain:
                    n_lo = eval_angle(ang - 1, tier_name)
                    n_hi = eval_angle(ang + 1, tier_name)
                    lip_graze = (n_lo is not None and n_lo[1].blocked) or (n_hi is not None and n_hi[1].blocked)
                    if lip_graze:
                        if first_clear_fallback is None:
                            first_clear_fallback = (sol, obs, oos)
                        continue
                sol_copy = ShotSolution(**{**sol.__dict__, "label": tier_name, "tag": tier_name})
                used.add(int(round(sol_copy.angle_deg)))
                return TierRecommendation(tier_name, sol_copy, obs, out_of_sector=oos)
            saw_blocked = True
            cost = dig_cost(ang, obs, pref_angle)
            if best_blocked is None or cost < best_blocked[0]:
                sol_copy = ShotSolution(**{**sol.__dict__, "label": tier_name, "tag": tier_name})
                best_blocked = (cost, sol_copy, obs, oos)
        if first_clear_fallback is not None:
            sol, obs, oos = first_clear_fallback
            sol_copy = ShotSolution(**{**sol.__dict__, "label": tier_name, "tag": tier_name})
            used.add(int(round(sol_copy.angle_deg)))
            return TierRecommendation(tier_name, sol_copy, obs, out_of_sector=oos)
        if best_blocked is not None:
            used.add(int(round(best_blocked[1].angle_deg)))
            return TierRecommendation(tier_name, best_blocked[1], best_blocked[2], out_of_sector=best_blocked[3])
        return None

    recs: List[TierRecommendation] = []
    used_angles: set[int] = set()

    # 1. 高抛 (High Throw, target ~95力 within [max(a_lo, 66), a_hi])
    hi_lo = max(a_lo, 66)
    if hi_lo <= a_hi:
        ideal_hi = solve_angle_for_target_force(dx, dy, wind_eff, 95.0, float(hi_lo), float(a_hi), params, prefer_high=True)
        seed_hi = int(round(ideal_hi.angle_deg)) if ideal_hi is not None else min(a_hi, max(hi_lo, int(round(90.0 - dx))))
        hi_order = sorted(range(hi_lo, a_hi + 1), key=lambda a: abs(a - seed_hi))
        rec_hi = pick_tier("高抛", hi_order, float(seed_hi), used_angles)
        if rec_hi is not None:
            recs.append(rec_hi)

    # 2. 半抛 (Mid Throw, target ~60力 within [max(a_lo, 46), min(a_hi, 65)])
    mid_lo = max(a_lo, 46)
    mid_hi = min(a_hi, 65)
    if mid_lo <= mid_hi:
        ideal_mid = solve_angle_for_target_force(dx, dy, wind_eff, 60.0, float(mid_lo), float(mid_hi), params, prefer_high=True)
        seed_mid = int(round(ideal_mid.angle_deg)) if ideal_mid is not None else min(mid_hi, max(mid_lo, 55))
        mid_order = sorted(range(mid_lo, mid_hi + 1), key=lambda a: abs(a - seed_mid))
        rec_mid = pick_tier("半抛", mid_order, float(seed_mid), used_angles)
        if rec_mid is not None:
            recs.append(rec_mid)

    # 3. 低抛 (Low / Anti-Wind Throw within [max(a_lo, 15), min(a_hi, 45)], falling down to a_lo if needed)
    low_lo = max(a_lo, 15)
    low_hi = min(a_hi, 45)
    if low_lo <= low_hi:
        low_order = sorted(range(low_lo, low_hi + 1), key=lambda a: (abs(a - 32), a))
        if a_lo < low_lo:
            low_order.extend(range(low_lo - 1, a_lo - 1, -1))
        rec_low = pick_tier("低抛", low_order, 32.0, used_angles)
        if rec_low is not None:
            recs.append(rec_low)
    elif a_lo <= low_hi:
        low_order = list(range(low_hi, a_lo - 1, -1))
        rec_low = pick_tier("低抛", low_order, 32.0, used_angles)
        if rec_low is not None:
            recs.append(rec_low)

    if not recs:
        return []

    # 4. ALL-BLOCKED MARKING: every returned tier hits terrain -> mark the single easiest-to-dig-through tier!
    if all(r.obstruction.blocked for r in recs):
        # Also verify ultra-low angles (<15°) in case a flat direct dig-through is strictly thinner
        best_idx = min(
            range(len(recs)),
            key=lambda i: dig_cost(int(round(recs[i].solution.angle_deg)), recs[i].obstruction, 48.0),
        )
        best_cost = dig_cost(int(round(recs[best_idx].solution.angle_deg)), recs[best_idx].obstruction, 48.0)
        if a_lo < 15:
            for ang in range(a_lo, min(15, a_hi + 1)):
                res = eval_angle(ang, "低抛")
                if res is None:
                    continue
                sol, obs = res
                c = dig_cost(ang, obs, 48.0)
                if c + 0.05 < best_cost:
                    best_cost = c
                    sol_copy = ShotSolution(**{**sol.__dict__, "label": "低抛", "tag": "低抛"})
                    low_idx = next((i for i, r in enumerate(recs) if r.tier_name == "低抛"), None)
                    if low_idx is not None:
                        recs[low_idx] = TierRecommendation(
                            "低抛", sol_copy, obs, out_of_sector=(not _in_sector(ang))
                        )
                        best_idx = low_idx
                    else:
                        recs.append(
                            TierRecommendation("低抛", sol_copy, obs, out_of_sector=(not _in_sector(ang)))
                        )
                        best_idx = len(recs) - 1
        win = recs[best_idx]
        recs[best_idx] = TierRecommendation(
            tier_name=win.tier_name,
            solution=win.solution,
            obstruction=win.obstruction,
            is_dig_fallback=True,
            out_of_sector=win.out_of_sector,
        )

    return recs


# ---- Full-Screen & ROI Scene Classification (战斗中 / 房间中 / 匹配加载中 / 大厅) ----


def _active_stage_x_bounds(rgb: np.ndarray) -> Tuple[int, int]:
    """Strip uniform dark left/right 16:9 pillarbox sidebars (<9% width) to get active stage x-range."""
    H, W, _ = rgb.shape
    if W < 80 or H < 40:
        return (0, W)
    max_bar = max(4, int(W * 0.09))
    x1, x2 = 0, W
    ref_l = np.median(rgb[:, : min(3, W), :], axis=(0, 1))
    if float(ref_l.max()) < 0.38:
        same_l = (_max3(np.abs(rgb[:, :max_bar, :] - ref_l)) < 0.09).mean(axis=0)
        if same_l[0] > 0.80:
            nb = np.where(same_l < 0.65)[0]
            if len(nb) and int(nb[0]) >= 3:
                x1 = int(nb[0])
    ref_r = np.median(rgb[:, max(0, W - 3) :, :], axis=(0, 1))
    if float(ref_r.max()) < 0.38:
        same_r = (_max3(np.abs(rgb[:, W - max_bar :, :] - ref_r)) < 0.09).mean(axis=0)
        if same_r[-1] > 0.80:
            nb = np.where(same_r < 0.65)[0]
            if len(nb) and int(nb[-1]) <= max_bar - 4:
                x2 = W - max_bar + int(nb[-1]) + 1
    if x2 - x1 < int(W * 0.65):
        return (0, W)
    return (x1, x2)


def _detect_power_bar_cue(
    stage_rgb: np.ndarray,
    *,
    stage_hsv: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Detect bottom-center 0..100 horizontal power ruler bar (unique to battle HUD)."""
    H, W, _ = stage_rgb.shape
    y1, y2 = int(H * 0.82), min(H, int(H * 0.97))
    x1, x2 = int(W * 0.21), min(W, int(W * 0.79))
    pb = stage_rgb[y1:y2, x1:x2]
    if pb.shape[0] < 8 or pb.shape[1] < 32:
        return 0.0, {"pb_cyan": 0.0}
    if stage_hsv is not None:
        h = stage_hsv[0][y1:y2, x1:x2]
        s = stage_hsv[1][y1:y2, x1:x2]
        v = stage_hsv[2][y1:y2, x1:x2]
    else:
        h, s, v = rgb_to_hsv(pb)
    cyan = (h >= 172.0) & (h <= 232.0) & (s >= 0.22) & (v >= 0.26)
    row_cyan = cyan.mean(axis=1)
    max_row = float(row_cyan.max())
    n_rows = int((row_cyan >= 0.42).sum())
    # Check horizontal tick contrast inside the ruler rows
    pb_gray = (pb[..., 0] + pb[..., 1] + pb[..., 2]) * (1.0 / 3.0)
    gx_mean = float(np.abs(np.diff(pb_gray, axis=1)).mean())
    # Reject solid cyan/teal UI modal panels (e.g. '我的背包' bottom panel: trk_cyan=0.44..0.98, trk_gx<=0.028)
    # whereas a real battle power bar interior at y=0.915..0.958 is dark/red/gold ticks (trk_cyan<=0.06, trk_gx>=0.045).
    ty1, ty2 = int(H * 0.915), min(H, int(H * 0.958))
    tx1, tx2 = int(W * 0.26), min(W, int(W * 0.72))
    trk_cyan = 0.0
    trk_gx = 1.0
    if ty2 - ty1 >= 3 and tx2 - tx1 >= 24:
        ry1, ry2 = ty1 - y1, ty2 - y1
        rx1, rx2 = tx1 - x1, tx2 - x1
        trk_cyan = float(cyan[ry1:ry2, rx1:rx2].mean())
        trk_gray = pb_gray[ry1:ry2, rx1:rx2]
        trk_gx = float(np.abs(np.diff(trk_gray, axis=1)).mean())
    if n_rows >= 8 and trk_cyan >= 0.34 and trk_gx < 0.034:
        return 0.0, {"pb_cyan": round(max_row, 3), "pb_rows": float(n_rows), "pb_solid_ui": 1.0}
    score = 0.0
    if max_row >= 0.55 and n_rows >= 2:
        score = 2.2
    elif max_row >= 0.40 and n_rows >= 2 and gx_mean >= 0.014:
        score = 1.6
    elif max_row >= 0.34 and n_rows >= 1 and gx_mean >= 0.018:
        score = 0.8
    return score, {"pb_cyan": round(max_row, 3), "pb_rows": float(n_rows)}


def _detect_angle_dial_cue(
    stage_rgb: np.ndarray,
    *,
    stage_hsv: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Detect bottom-left circular cyan angle dial + red/green firing sector (unique to battle HUD)."""
    H, W, _ = stage_rgb.shape
    y1, y2 = int(H * 0.58), min(H, int(H * 0.97))
    x1, x2 = 0, min(W, int(W * 0.25))
    ad = stage_rgb[y1:y2, x1:x2]
    if ad.shape[0] < 24 or ad.shape[1] < 24:
        return 0.0, {"ad_oct": 0.0, "ad_red": 0.0}
    if stage_hsv is not None:
        h = stage_hsv[0][y1:y2, x1:x2]
        s = stage_hsv[1][y1:y2, x1:x2]
        v = stage_hsv[2][y1:y2, x1:x2]
    else:
        h, s, v = rgb_to_hsv(ad)
    cyan = (h >= 175.0) & (h <= 226.0) & (s >= 0.32) & (v >= 0.36)
    red = ((h <= 20.0) | (h >= 340.0)) & (s >= 0.50) & (v >= 0.40)
    cyan_ratio = float(cyan.mean())
    red_ratio = float(red.mean())

    octants = 0
    ys, xs = np.where(cyan)
    if len(xs) >= 35 and 0.018 <= cyan_ratio <= 0.42:
        cy = float(ys.mean())
        cx = float(xs.mean())
        dy = ys - cy
        dx = xs - cx
        rad = np.hypot(dx, dy)
        r_med = float(np.median(rad))
        if r_med >= min(ad.shape[0], ad.shape[1]) * 0.16:
            # Verify cyan pixels form a circular ring across >= 5 of 8 angular octants
            ring_m = (rad >= r_med * 0.55) & (rad <= r_med * 1.45)
            if int(ring_m.sum()) >= 24:
                ang = np.arctan2(dy[ring_m], dx[ring_m])
                bins = np.floor(((ang + np.pi) / (2.0 * np.pi)) * 8.0).astype(np.int32) % 8
                octants = int(len(np.unique(bins)))

    score = 0.0
    if octants >= 6 and red_ratio >= 0.010:
        score = 1.6
    elif octants >= 5 and (red_ratio >= 0.008 or cyan_ratio >= 0.045):
        score = 1.1
    return score, {"ad_oct": float(octants), "ad_red": round(red_ratio, 3)}


def _detect_minimap_frame_cue(
    mm_rgb: np.ndarray,
    box_rect: Optional[Tuple[float, float, float, float]],
    bounds: Optional[Tuple[int, int, int, int]],
    bezel_quality: float,
    zoom_bar_rgb: Optional[np.ndarray] = None,
    zoom_bar_tall_rgb: Optional[np.ndarray] = None,
    *,
    zoom_bar_hsv: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    zoom_bar_tall_hsv: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Score top-left minimap outer bezel + zoom bar + in-bounds viewport box."""
    score = 0.0
    if bezel_quality >= 0.65:
        score += 1.25
    elif bezel_quality >= 0.45:
        score += 0.65

    zb_steel = 0.0
    if zoom_bar_rgb is not None and zoom_bar_rgb.shape[0] >= 6 and zoom_bar_rgb.shape[1] >= 20:
        zh, zs, zv = zoom_bar_hsv if zoom_bar_hsv is not None else rgb_to_hsv(zoom_bar_rgb)
        steel = (zh >= 185.0) & (zh <= 228.0) & (zs >= 0.24) & (zs <= 0.80) & (zv >= 0.20) & (zv <= 0.68)
        zb_steel = float(steel.mean())
        # Tall-minimap maps (e.g. Chinese Knot, Lotus Lantern) shift the [+][-][回] zoom bar down to y=0.33..0.44
        if (
            zb_steel < 0.26
            and zoom_bar_tall_rgb is not None
            and zoom_bar_tall_rgb.shape[0] >= 6
            and zoom_bar_tall_rgb.shape[1] >= 16
        ):
            th, ts, tv = zoom_bar_tall_hsv if zoom_bar_tall_hsv is not None else rgb_to_hsv(zoom_bar_tall_rgb)
            steel_t = (th >= 185.0) & (th <= 228.0) & (ts >= 0.24) & (ts <= 0.80) & (tv >= 0.20) & (tv <= 0.68)
            zb_steel = max(zb_steel, float(steel_t.mean()))
        if zb_steel >= 0.26:
            score += 0.55
        elif zb_steel >= 0.16:
            score += 0.25
    elif bounds is not None:
        # Even in ROI-only mode, check the bottom strip right beneath y2 inside mm_rgb for the (+)(-) zoom bar top edge!
        H, W, _ = mm_rgb.shape
        x1, _, x2, y2 = bounds
        if y2 + 4 < H and x2 > x1 + 20:
            sub_z = mm_rgb[y2 + 3 : H, x1 : min(W, x1 + int((x2 - x1) * 0.72))]
            if sub_z.shape[0] >= 4 and sub_z.shape[1] >= 16:
                zh, zs, zv = rgb_to_hsv(sub_z)
                steel = (zh >= 185.0) & (zh <= 228.0) & (zs >= 0.24) & (zs <= 0.80) & (zv >= 0.20) & (zv <= 0.68)
                zb_steel = float(steel.mean())
                if zb_steel >= 0.24:
                    score += 0.45

    if box_rect is not None and bezel_quality >= 0.40:
        score += 0.45
    return min(2.0, score), {"bezel": round(bezel_quality, 3), "zb_steel": round(zb_steel, 3)}


def _detect_wind_hud_cue(
    wind_rgb: np.ndarray,
    wind_rect: Optional[Tuple[int, int, int, int]],
    wind_conf: float,
    *,
    wind_sv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Detect top-center yellow wind arrow and/or gray translucent '上回合' pill below it."""
    H, W, _ = wind_rgb.shape
    if H < 14 or W < 20:
        return 0.0, {"w_arrow": 0.0, "w_pill": 0.0}

    arrow_ok = 0.0
    if wind_rect is not None:
        ax1, ay1, ax2, ay2 = wind_rect
        aw, ah = ax2 - ax1 + 1, ay2 - ay1 + 1
        acx = 0.5 * (ax1 + ax2) / max(1.0, float(W))
        ar = aw / max(1.0, float(ah))
        if 1.15 <= ar <= 4.0 and 0.22 <= acx <= 0.78 and ah <= H * 0.52 and aw >= W * 0.18:
            if wind_conf >= 0.35:
                arrow_ok = 1.15
            else:
                # Even during VFX / brief blur, verify bright white digits exist inside the centered yellow arrow
                sub_a = wind_rgb[max(0, ay1) : min(H, ay2 + 1), max(0, ax1) : min(W, ax2 + 1)]
                if sub_a.size > 0:
                    w_px = float(((sub_a[..., 2] > 0.68) & (sub_a[..., 0] > 0.72)).mean())
                    if w_px >= 0.06:
                        arrow_ok = 0.85

    # Check gray translucent '上回合 -> x.x' pill in the lower half of WIND_ROI
    pill_ok = 0.0
    py1 = max(int(H * 0.38), (wind_rect[3] + 2) if wind_rect is not None else int(H * 0.42))
    py2 = min(H, int(H * 0.88))
    if py2 - py1 >= 6:
        px1, px2 = int(W * 0.10), int(W * 0.90)
        if wind_sv is not None:
            ps = wind_sv[0][py1:py2, px1:px2]
            pv = wind_sv[1][py1:py2, px1:px2]
        else:
            ps, pv = _rgb_to_sv(wind_rgb[py1:py2, px1:px2])
        # Gray pill body: low saturation, medium brightness (0.28..0.72), containing crisp bright white text
        gray_p = (ps < 0.22) & (pv >= 0.26) & (pv <= 0.74)
        white_txt = (ps < 0.20) & (pv >= 0.78)
        g_ratio = float(gray_p.mean())
        w_ratio = float(white_txt.mean())
        # Reject uniform dark scrims (no bright white text) and pure bright clouds (no gray pill body)
        if 0.14 <= g_ratio <= 0.85 and 0.03 <= w_ratio <= 0.45:
            # Verify text sits horizontally inside a compact pill band
            row_w = white_txt.mean(axis=1)
            if float(row_w.max()) >= 0.08:
                pill_ok = 0.75

    score = min(1.6, arrow_ok + pill_ok)
    return score, {"w_arrow": round(arrow_ok, 2), "w_pill": round(pill_ok, 2)}


def _detect_room_cue(
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    stage_rgb: Optional[np.ndarray] = None,
    *,
    stage_hsv: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    wind_sv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Detect TNT waiting-room layout: tall blue player seat cards + dark charcoal empty slot headers."""
    score = 0.0
    mh, mw, _ = mm_rgb.shape
    mm_blue_card = 0.0
    mm_dark_slot = 0.0
    if mh >= 40 and mw >= 60:
        # Strip left pillarbox if any
        mx1 = 0
        ref_l = np.median(mm_rgb[:, :3, :], axis=(0, 1))
        if float(ref_l.max()) < 0.38:
            same = (_max3(np.abs(mm_rgb[:, : int(mw * 0.20), :] - ref_l)) < 0.09).mean(axis=0)
            nb = np.where(same < 0.65)[0]
            if len(nb) and int(nb[0]) >= 4:
                mx1 = int(nb[0])
        act = mm_rgb[::2, mx1:] if mh > 180 else mm_rgb[:, mx1:]
        ah, aw, _ = act.shape
        if ah >= 20 and aw >= 50:
            h, s, v = rgb_to_hsv(act)
            # 1) Translucent medium-blue player seat card extending vertically into the bottom edge of mm_rgb
            blue_ui = (h >= 195.0) & (h <= 232.0) & (s >= 0.34) & (v >= 0.22) & (v <= 0.78)
            bot_blue = float(blue_ui[int(ah * 0.60) :, int(aw * 0.15) : int(aw * 0.82)].mean())
            # Tall vertical straight blue frame lines running along the left/right edges of the seat card
            col_blue = blue_ui[int(ah * 0.14) : int(ah * 0.96), int(aw * 0.10) : int(aw * 0.88)].mean(axis=0)
            tall_blue_cols = int((col_blue >= 0.55).sum())
            if bot_blue >= 0.14 and tall_blue_cols >= 3:
                mm_blue_card = 1.15
                score += mm_blue_card
            # 2) Dark charcoal empty slot panel on the right side of mm_rgb (adjacent seat #2)
            rs = s[int(ah * 0.10) : int(ah * 0.90), int(aw * 0.78) :]
            rv = v[int(ah * 0.10) : int(ah * 0.90), int(aw * 0.78) :]
            if rs.size > 0:
                charcoal_r = float(((rs < 0.18) & (rv >= 0.14) & (rv <= 0.44)).mean())
                if charcoal_r >= 0.55:
                    mm_dark_slot = 0.55
                    score += mm_dark_slot

    # 3) Top-center wind ROI occupied by dark charcoal room slot header + circular 'O' lock icon
    wi_room = 0.0
    wh, ww, _ = wind_rgb.shape
    if wh >= 16 and ww >= 24:
        ws, wv = wind_sv if wind_sv is not None else _rgb_to_sv(wind_rgb)
        charcoal_w = float(((ws < 0.20) & (wv >= 0.14) & (wv <= 0.46)).mean())
        # Crisp dark slot header horizontal bars (top/mid) + bright gray/white ring pixels
        ring_w = float(((ws < 0.18) & (wv >= 0.52) & (wv <= 0.92)).mean())
        if charcoal_w >= 0.48 and 0.015 <= ring_w <= 0.24:
            # Verify vertical slot divider or rounded-rect header edge exists (rejects flat loading curtain!)
            col_v_grad = np.abs(np.diff(wv, axis=1)).mean(axis=0)
            if float(col_v_grad.max()) >= 0.045:
                wi_room = 0.85
                score += wi_room

    # 4) Full-screen room check: upper-half horizontal row of repeating tall vertical seat-card panels
    fs_room = 0.0
    if stage_rgb is not None and stage_rgb.shape[0] >= 80 and stage_rgb.shape[1] >= 120:
        SH, SW, _ = stage_rgb.shape
        uy1, uy2 = int(SH * 0.06), int(SH * 0.52)
        ux1, ux2 = int(SW * 0.06), int(SW * 0.94)
        if stage_hsv is not None:
            uh = stage_hsv[0][uy1:uy2, ux1:ux2]
            us = stage_hsv[1][uy1:uy2, ux1:ux2]
            uv = stage_hsv[2][uy1:uy2, ux1:ux2]
        else:
            uh, us, uv = rgb_to_hsv(stage_rgb[uy1:uy2, ux1:ux2])
        # Count distinct tall vertical straight card-border columns across the upper half
        gx_u = np.abs(np.diff(uv, axis=1))
        col_edge = (gx_u > 0.055).mean(axis=0)
        # Find separated vertical peaks (spacing >= 8% of width -> separate room seat cards)
        min_gap = max(6, int((ux2 - ux1) * 0.07))
        peaks: List[int] = []
        for idx in np.argsort(col_edge)[::-1]:
            if col_edge[idx] < 0.42:
                break
            ii = int(idx)
            if all(abs(ii - p) >= min_gap for p in peaks):
                peaks.append(ii)
            if len(peaks) >= 8:
                break
        charcoal_u = float(((us < 0.22) & (uv >= 0.14) & (uv <= 0.46)).mean())
        blue_u = float(((uh >= 195.0) & (uh <= 232.0) & (us >= 0.34) & (uv >= 0.24) & (uv <= 0.78)).mean())
        if len(peaks) >= 3 and (charcoal_u >= 0.28 or blue_u >= 0.10):
            fs_room = 1.05
            score += fs_room

    return min(3.0, score), {
        "rm_blue": round(mm_blue_card, 2),
        "rm_slot": round(mm_dark_slot, 2),
        "rm_wi": round(wi_room, 2),
        "rm_fs": round(fs_room, 2),
    }


def _detect_loading_cue(
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    stage_rgb: Optional[np.ndarray] = None,
    *,
    mm_sv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    wind_sv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    stage_sv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Detect matching / loading dark translucent scrim or black screen transition."""
    score = 0.0
    ms, mv = mm_sv if mm_sv is not None else _rgb_to_sv(mm_rgb)
    ws, wv = wind_sv if wind_sv is not None else _rgb_to_sv(wind_rgb)
    # Uniform dark-gray / muted-slate loading & matching overlay curtain (low variance, no bright UI)
    mm_scrim = float(((ms < 0.36) & (mv >= 0.14) & (mv <= 0.52)).mean())
    wi_scrim = float(((ws < 0.40) & (wv >= 0.14) & (wv <= 0.52)).mean())
    wi_std = float(wv.std())

    # Near-black screen fade between room and battle
    if float(mv.mean()) < 0.12 and float(wv.mean()) < 0.12:
        score = 2.2
    elif mm_scrim >= 0.46 and wi_scrim >= 0.50 and wi_std < 0.105:
        score = 1.85
    elif stage_rgb is not None and stage_rgb.size > 0:
        ss, sv = stage_sv if stage_sv is not None else _rgb_to_sv(stage_rgb)
        fs_scrim = float(((ss < 0.38) & (sv >= 0.14) & (sv <= 0.50)).mean())
        if float(sv.mean()) < 0.13:
            score = 2.2
        elif fs_scrim >= 0.50 and wi_scrim >= 0.55 and wi_std < 0.12:
            score = 1.65

    return score, {"ld_mm": round(mm_scrim, 2), "ld_wi": round(wi_scrim, 2), "ld_std": round(wi_std, 3)}


def classify_rois_scene(
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    *,
    box_rect: Optional[Tuple[float, float, float, float]] = None,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    bezel_quality: float = 0.0,
    wind_rect: Optional[Tuple[int, int, int, int]] = None,
    wind_conf: float = 0.0,
) -> SceneClassification:
    """Classify game scene from top-left minimap + top-center wind ROIs (fallback when full frame unavailable)."""
    wind_sv = _rgb_to_sv(wind_rgb) if (wind_rgb.shape[0] >= 14 and wind_rgb.shape[1] >= 20) else None
    mm_sv = _rgb_to_sv(mm_rgb)
    mm_sc, mm_cues = _detect_minimap_frame_cue(mm_rgb, box_rect, bounds, bezel_quality, zoom_bar_rgb=None)
    wi_sc, wi_cues = _detect_wind_hud_cue(wind_rgb, wind_rect, wind_conf, wind_sv=wind_sv)
    rm_sc, rm_cues = _detect_room_cue(mm_rgb, wind_rgb, stage_rgb=None, wind_sv=wind_sv)
    ld_sc, ld_cues = _detect_loading_cue(mm_rgb, wind_rgb, stage_rgb=None, mm_sv=mm_sv, wind_sv=wind_sv)

    battle_hits = int(mm_sc >= 1.0) + int(wi_sc >= 0.70)
    battle_score = mm_sc + wi_sc
    cues: Dict[str, float] = {}
    cues.update(mm_cues)
    cues.update(wi_cues)
    cues.update(rm_cues)
    cues.update(ld_cues)

    # Battle requires crisp minimap bezel + wind HUD (or ultra-crisp bezel>=0.65 + in-bounds box/zoom bar without room UI)
    if (battle_hits >= 2 and battle_score >= 1.9) or (mm_sc >= 1.65 and rm_sc < 1.0):
        conf = float(np.clip(battle_score / 3.2, 0.55, 0.99))
        return SceneClassification(
            scene=SCENE_BATTLE,
            confidence=conf,
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=False,
        )
    if rm_sc >= 1.35 and rm_sc >= ld_sc:
        return SceneClassification(
            scene=SCENE_ROOM,
            confidence=float(np.clip(rm_sc / 2.4, 0.55, 0.96)),
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=False,
        )
    if ld_sc >= 1.30:
        return SceneClassification(
            scene=SCENE_LOADING,
            confidence=float(np.clip(ld_sc / 2.2, 0.55, 0.95)),
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=False,
        )
    return SceneClassification(
        scene=SCENE_LOBBY,
        confidence=0.60,
        battle_score=round(battle_score, 2),
        battle_hits=battle_hits,
        room_score=round(rm_sc, 2),
        loading_score=round(ld_sc, 2),
        cues=cues,
        full_screen=False,
    )


def _quick_wind_arrow_presence(wind_rgb: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Ultra-fast (<0.8 ms) wind arrow locator for scene gating without running multi-shear digit OCR."""
    H, W, _ = wind_rgb.shape
    if H < 14 or W < 20:
        return (None, 0.0)
    # Downsample slightly for fast scene check
    step = 2 if H >= 80 else 1
    small = wind_rgb[::step, ::step, :]
    sh, sw, _ = small.shape
    h, s, v = rgb_to_hsv(small)
    y_lim = max(8, int(round(sh * 0.72)))
    x_lo = int(round(sw * 0.12))
    x_hi = int(round(sw * 0.88))
    yel = (h[:y_lim, x_lo:x_hi] >= 32.0) & (h[:y_lim, x_lo:x_hi] <= 68.0) & (s[:y_lim, x_lo:x_hi] >= 0.44) & (v[:y_lim, x_lo:x_hi] >= 0.56)
    ys, xs = np.where(yel)
    if len(xs) < max(12, int(25 / (step * step))):
        return (None, 0.0)
    x1 = (int(xs.min()) + x_lo) * step
    x2 = (int(xs.max()) + x_lo) * step
    y1 = int(ys.min()) * step
    y2 = min(H - 1, int(ys.max()) * step)
    return ((x1, y1, x2, y2), 0.55)


def classify_game_scene(
    game_rgb: np.ndarray,
    *,
    mm_rgb: Optional[np.ndarray] = None,
    wind_rgb: Optional[np.ndarray] = None,
    box_rect: Optional[Tuple[float, float, float, float]] = None,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    bezel_quality: Optional[float] = None,
    wind_rect: Optional[Tuple[int, int, int, int]] = None,
    wind_conf: float = 0.0,
) -> SceneClassification:
    """Classify the current game state ('battle' / 'room' / 'loading' / 'lobby') using the ENTIRE game viewport.

    Combines 4 independent full-screen battle HUD landmarks (bottom power ruler bar, bottom-left angle dial,
    top-left minimap bezel + zoom bar, top-center wind arrow + '上回合' pill) plus waiting-room card grid
    and matching/loading overlay detectors. Pure NumPy, <4 ms per frame.
    """
    H, W, _ = game_rgb.shape
    if H < 60 or W < 100:
        return SceneClassification(scene=SCENE_UNKNOWN, confidence=0.0, full_screen=True)

    # Lightweight downsampled full-screen view (~216..270px tall) for fast full-viewport HUD/room analysis.
    # Ceiling H > 320 prevents double-downsampling already-shrunk 1080p inputs (e.g. 270x480 -> 135x240)
    # which would alias away thin 1-2px power-bar borders on high-contrast red/gold maps like Chinese Knot!
    if H > 320:
        step = max(2, int(round(H / 225.0)))
        small = game_rgb[::step, ::step, :]
    else:
        small = game_rgb

    sx1, sx2 = _active_stage_x_bounds(small)
    stage = small[:, sx1:sx2, :]

    if mm_rgb is None:
        mm_rgb = game_rgb[
            int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
            int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
        ]
    if wind_rgb is None:
        wind_rgb = game_rgb[
            int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
            int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
        ]
    if bounds is None or bezel_quality is None:
        bounds, bezel_quality = detect_minimap_bounds_ex(mm_rgb, box_rect)
    if wind_rect is None:
        wind_rect, wind_conf = _quick_wind_arrow_presence(wind_rgb)

    # Zoom bar strip directly under top-left minimap (standard y=26..37% + tall-minimap y=33..44%)
    sh, sw, _ = stage.shape
    zb_y1, zb_y2, zb_x2 = int(sh * 0.26), int(sh * 0.37), int(sw * 0.25)
    zbt_y1, zbt_y2, zbt_x2 = int(sh * 0.33), int(sh * 0.44), int(sw * 0.21)
    zoom_bar = stage[zb_y1:zb_y2, :zb_x2]
    zoom_bar_tall = stage[zbt_y1:zbt_y2, :zbt_x2]

    # Single-pass shared HSV / SV conversion for this frame (eliminates 6-8 redundant conversions/frame!)
    stage_hsv = rgb_to_hsv(stage)
    zoom_bar_hsv = (
        stage_hsv[0][zb_y1:zb_y2, :zb_x2],
        stage_hsv[1][zb_y1:zb_y2, :zb_x2],
        stage_hsv[2][zb_y1:zb_y2, :zb_x2],
    )
    zoom_bar_tall_hsv = (
        stage_hsv[0][zbt_y1:zbt_y2, :zbt_x2],
        stage_hsv[1][zbt_y1:zbt_y2, :zbt_x2],
        stage_hsv[2][zbt_y1:zbt_y2, :zbt_x2],
    )
    wind_sv = _rgb_to_sv(wind_rgb) if (wind_rgb.shape[0] >= 14 and wind_rgb.shape[1] >= 20) else None
    mm_sv = _rgb_to_sv(mm_rgb)

    pb_sc, pb_cues = _detect_power_bar_cue(stage, stage_hsv=stage_hsv)
    ad_sc, ad_cues = _detect_angle_dial_cue(stage, stage_hsv=stage_hsv)
    mm_sc, mm_cues = _detect_minimap_frame_cue(
        mm_rgb,
        box_rect,
        bounds,
        float(bezel_quality),
        zoom_bar_rgb=zoom_bar,
        zoom_bar_tall_rgb=zoom_bar_tall,
        zoom_bar_hsv=zoom_bar_hsv,
        zoom_bar_tall_hsv=zoom_bar_tall_hsv,
    )
    wi_sc, wi_cues = _detect_wind_hud_cue(wind_rgb, wind_rect, wind_conf, wind_sv=wind_sv)
    rm_sc, rm_cues = _detect_room_cue(mm_rgb, wind_rgb, stage_rgb=stage, stage_hsv=stage_hsv, wind_sv=wind_sv)
    ld_sc, ld_cues = _detect_loading_cue(
        mm_rgb,
        wind_rgb,
        stage_rgb=stage,
        mm_sv=mm_sv,
        wind_sv=wind_sv,
        stage_sv=(stage_hsv[1], stage_hsv[2]),
    )

    battle_hits = int(pb_sc >= 1.4) + int(ad_sc >= 1.0) + int(mm_sc >= 1.0) + int(wi_sc >= 0.70)
    battle_score = pb_sc + ad_sc + mm_sc + wi_sc

    cues: Dict[str, float] = {}
    cues.update(pb_cues)
    cues.update(ad_cues)
    cues.update(mm_cues)
    cues.update(wi_cues)
    cues.update(rm_cues)
    cues.update(ld_cues)

    # Strong waiting-room card grid without a real battle power bar must never be hijacked into 'battle'
    # by blue chat text, backpack popups, or fleeting gold icons brushing the wind/dial ROIs!
    if (rm_sc >= 2.40 and pb_sc < 1.0) or (
        rm_sc >= 2.10 and pb_sc < 1.0 and wi_sc < 0.70
    ) or (
        rm_sc >= 2.10 and wi_sc < 0.50 and mm_cues.get("zb_steel", 0.0) < 0.20
    ) or (
        rm_sc >= 1.35 and pb_sc < 1.0 and wi_sc < 0.50 and mm_cues.get("zb_steel", 0.0) < 0.18
    ):
        return SceneClassification(
            scene=SCENE_ROOM,
            confidence=float(np.clip(rm_sc / 2.6, 0.72, 0.98)),
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=True,
        )

    if (battle_hits >= 2 and battle_score >= 2.7) or (pb_sc >= 2.0 and battle_score >= 2.4):
        conf = float(np.clip(battle_score / 6.2, 0.65, 0.99))
        return SceneClassification(
            scene=SCENE_BATTLE,
            confidence=conf,
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=True,
        )
    if rm_sc >= 1.35 and rm_sc >= ld_sc:
        return SceneClassification(
            scene=SCENE_ROOM,
            confidence=float(np.clip(rm_sc / 2.6, 0.60, 0.97)),
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=True,
        )
    if ld_sc >= 1.30:
        return SceneClassification(
            scene=SCENE_LOADING,
            confidence=float(np.clip(ld_sc / 2.2, 0.60, 0.96)),
            battle_score=round(battle_score, 2),
            battle_hits=battle_hits,
            room_score=round(rm_sc, 2),
            loading_score=round(ld_sc, 2),
            cues=cues,
            full_screen=True,
        )
    return SceneClassification(
        scene=SCENE_LOBBY,
        confidence=0.70,
        battle_score=round(battle_score, 2),
        battle_hits=battle_hits,
        room_score=round(rm_sc, 2),
        loading_score=round(ld_sc, 2),
        cues=cues,
        full_screen=True,
    )


class SceneTracker:
    """Hysteresis state machine keeping full-screen scene transitions responsive yet flicker-free."""

    ROOM_EXIT_FRAMES = 4      # ~0.6s of confirmed waiting room exits battle immediately
    NON_BATTLE_HOLD_S = 5.0   # brief cutscene / super-move blackout grace while in battle

    def __init__(self) -> None:
        self.scene: str = SCENE_UNKNOWN
        self.in_battle: bool = False
        self._battle_streak: int = 0
        self._room_streak: int = 0
        self._cand_scene: str = SCENE_UNKNOWN
        self._cand_streak: int = 0
        self._last_battle_ts: float = 0.0

    def reset(self) -> None:
        self.scene = SCENE_UNKNOWN
        self.in_battle = False
        self._battle_streak = 0
        self._room_streak = 0
        self._cand_scene = SCENE_UNKNOWN
        self._cand_streak = 0
        self._last_battle_ts = 0.0

    def update(self, raw: SceneClassification, now: float) -> Tuple[str, bool, bool]:
        """Advance scene state machine.

        Returns (stable_scene, in_battle, just_exited_battle).
        """
        was_battle = self.in_battle
        if raw.scene == SCENE_BATTLE:
            self._battle_streak += 1
            self._room_streak = 0
            self._last_battle_ts = now
            # Instant entry on high-confidence battle frame (e.g. >=3 full-screen landmarks with no room cue);
            # otherwise require 2 consecutive battle frames (~0.3s) to prevent 1-frame transition glitches.
            instant_ok = (
                (
                    raw.full_screen
                    and raw.room_score < 1.8
                    and ((raw.battle_hits >= 3 and raw.battle_score >= 3.6) or raw.battle_score >= 4.2)
                )
                or (not raw.full_screen and raw.battle_hits >= 2 and raw.battle_score >= 2.2)
            )
            if self.in_battle or instant_ok or self._battle_streak >= 2:
                self.in_battle = True
                self.scene = SCENE_BATTLE
            return (self.scene, self.in_battle, False)

        self._battle_streak = 0
        if raw.scene == SCENE_ROOM:
            self._room_streak += 1
        else:
            self._room_streak = 0

        if self.in_battle:
            # Fast exit when player clearly returned to the waiting room (~0.6s)
            if self._room_streak >= self.ROOM_EXIT_FRAMES:
                self.in_battle = False
                self.scene = SCENE_ROOM
                self._cand_scene = SCENE_ROOM
                self._cand_streak = self._room_streak
                return (self.scene, False, True)
            # Otherwise hold battle briefly through super-move cutscenes / lag spikes
            if self._last_battle_ts > 0.0 and (now - self._last_battle_ts) < self.NON_BATTLE_HOLD_S:
                return (SCENE_BATTLE, True, False)
            self.in_battle = False
            self.scene = raw.scene
            self._cand_scene = raw.scene
            self._cand_streak = 1
            return (self.scene, False, was_battle)

        # Outside battle: switch immediately on first observation, then 2-frame debounce between room/loading/lobby
        if self.scene == SCENE_UNKNOWN:
            self.scene = raw.scene
            self._cand_scene = raw.scene
            self._cand_streak = 1
        elif raw.scene == self._cand_scene:
            self._cand_streak += 1
            if self._cand_streak >= 2:
                self.scene = raw.scene
        else:
            self._cand_scene = raw.scene
            self._cand_streak = 1
        return (self.scene, False, False)

    def force_exit_battle(self, scene: str, now: float) -> Tuple[str, bool, bool]:
        """Immediately exit battle state when post-match settlement (score table / card flip) is confirmed."""
        was_battle = self.in_battle
        self.in_battle = False
        self.scene = scene
        self._battle_streak = 0
        self._room_streak = 0
        self._cand_scene = scene
        self._cand_streak = 2
        self._last_battle_ts = 0.0
        return (self.scene, False, was_battle)


class MinimapTerrainCache:
    """Thread-safe cross-frame cache for minimap terrain/ceiling segmentation & viewport box hint.

    Static minimap terrain barely changes across consecutive live frames (only when projectiles
    blast new craters or a new match loads). Comparing a lightweight ~32x54 interior thumbnail
    (masking out moving player dots & viewport box borders) allows skipping both `build_terrain_mask`
    and ONNX inference on unchanged frames (~4-6x faster `analyze_rois`), while forcing an immediate
    recompute whenever terrain pixels change or after `max_reuse_frames` consecutive reuses.
    """

    def __init__(self, *, max_reuse_frames: int = 6, stride: int = 5) -> None:
        self._lock = threading.Lock()
        self._max_reuse = max(1, int(max_reuse_frames))
        self._stride = max(2, int(stride))
        self.last_box_color: Optional[str] = None
        self._shape: Optional[Tuple[int, int]] = None
        self._bounds: Optional[Tuple[int, int, int, int]] = None
        self._thumb: Optional[np.ndarray] = None
        self._box_work: Optional[Tuple[float, float, float, float]] = None
        self._dots_xy: List[Tuple[float, float]] = []
        self._solid_mask: Optional[np.ndarray] = None
        self._ceil_mask: Optional[np.ndarray] = None
        self._source: str = ""
        self._reuse_count: int = 0
        self.hits: int = 0
        self.misses: int = 0

    def reset(self) -> None:
        with self._lock:
            self.last_box_color = None
            self._shape = None
            self._bounds = None
            self._thumb = None
            self._box_work = None
            self._dots_xy = []
            self._solid_mask = None
            self._ceil_mask = None
            self._source = ""
            self._reuse_count = 0

    def _build_ignore_mask(
        self,
        th: int,
        tw: int,
        x1: int,
        y1: int,
        box_work: Optional[Tuple[float, float, float, float]],
        dots_xy: List[Tuple[float, float]],
    ) -> np.ndarray:
        ig = np.zeros((th, tw), dtype=bool)
        st = self._stride
        if box_work is not None:
            bx1 = int(round((box_work[0] - x1) / st))
            by1 = int(round((box_work[1] - y1) / st))
            bx2 = int(round((box_work[2] - x1) / st))
            by2 = int(round((box_work[3] - y1) / st))
            pad = 1
            for r_y in (by1, by2):
                ry_lo, ry_hi = max(0, r_y - pad), min(th, r_y + pad + 1)
                rx_lo, rx_hi = max(0, bx1 - pad), min(tw, bx2 + pad + 1)
                if ry_hi > ry_lo and rx_hi > rx_lo:
                    ig[ry_lo:ry_hi, rx_lo:rx_hi] = True
            for c_x in (bx1, bx2):
                ry_lo, ry_hi = max(0, by1 - pad), min(th, by2 + pad + 1)
                rx_lo, rx_hi = max(0, c_x - pad), min(tw, c_x + pad + 1)
                if ry_hi > ry_lo and rx_hi > rx_lo:
                    ig[ry_lo:ry_hi, rx_lo:rx_hi] = True
        for dx, dy in dots_xy:
            cx = int(round((dx - x1) / st))
            cy = int(round((dy - y1) / st))
            r_ig = 2
            ig[max(0, cy - r_ig) : min(th, cy + r_ig + 1), max(0, cx - r_ig) : min(tw, cx + r_ig + 1)] = True
        return ig

    def get_or_build(
        self,
        mm_work: np.ndarray,
        box_work: Optional[Tuple[float, float, float, float]],
        blues_w: List[DotCandidate],
        reds_w: List[DotCandidate],
        bounds: Tuple[int, int, int, int],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int, int, int], str]:
        H, W = mm_work.shape[:2]
        x1, y1, x2, y2 = bounds
        st = self._stride
        thumb = mm_work[y1 : y2 + 1 : st, x1 : x2 + 1 : st, :3]
        cur_dots = [(float(d.x), float(d.y)) for d in blues_w] + [(float(d.x), float(d.y)) for d in reds_w]

        with self._lock:
            can_check = (
                self._solid_mask is not None
                and self._thumb is not None
                and self._shape == (H, W)
                and self._bounds == bounds
                and self._thumb.shape == thumb.shape
                and self._reuse_count < self._max_reuse
            )
            if can_check and self._thumb is not None and self._solid_mask is not None:
                th, tw = thumb.shape[:2]
                ignore = self._build_ignore_mask(th, tw, x1, y1, box_work, cur_dots)
                ignore |= self._build_ignore_mask(th, tw, x1, y1, self._box_work, self._dots_xy)
                valid_cmp = ~ignore
                n_valid = int(valid_cmp.sum())
                if n_valid >= 60:
                    diff = _max3(np.abs(thumb - self._thumb))
                    diff_v = diff[valid_cmp]
                    mean_d = float(diff_v.mean())
                    changed_frac = float((diff_v > 0.13).mean())
                    if mean_d < 0.020 and changed_frac < 0.012:
                        self._reuse_count += 1
                        self.hits += 1
                        solid_out = self._solid_mask.copy()
                        ceil_out = self._ceil_mask
                        src_out = self._source
                        # Re-clear upper-hemisphere body bubbles around live dot positions
                        if cur_dots:
                            sc_h = max(0.5, float(H) / float(_CANON_MM_H))
                            halo_r_sq = (max(6.8, 7.5 * sc_h)) ** 2
                            foot_margin = 0.5 * sc_h
                            yy_g, xx_g = np.ogrid[:H, :W]
                            for ix_f, iy_f in cur_dots:
                                upper_halo = (
                                    ((xx_g - ix_f) ** 2 + (yy_g - iy_f) ** 2) <= halo_r_sq
                                ) & (yy_g <= (iy_f + foot_margin))
                                solid_out[upper_halo] = False
                        return (solid_out, ceil_out, bounds, src_out)

        t_mask, c_mask, out_bnds, t_src = build_terrain_and_ceiling_masks(
            mm_work, box_work, blues_w, reds_w, bounds=bounds
        )
        with self._lock:
            self._shape = (H, W)
            self._bounds = bounds
            self._thumb = thumb.copy()
            self._box_work = box_work
            self._dots_xy = cur_dots
            self._solid_mask = t_mask
            self._ceil_mask = c_mask
            self._source = t_src
            self._reuse_count = 0
            self.misses += 1
        return (t_mask, c_mask, out_bnds, t_src)


def analyze_rois(
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    units_per_screen: float = 12.0,
    self_team: str = "blue",
    enemy_index: int = 0,
    fallback_box_w: Optional[float] = None,
    viewport_aspect: Optional[float] = None,
    pass_rgb: Optional[np.ndarray] = None,
    scene_cls: Optional[SceneClassification] = None,
    roi_h_frac: float = 0.31,
    alive_counts: Optional[Tuple[int, int]] = None,
    inworld_blue: Optional[InWorldHpBar] = None,
    inworld_red: Optional[InWorldHpBar] = None,
    terrain_cache: Optional[MinimapTerrainCache] = None,
    skip_terrain: bool = False,
) -> FrameDetection:
    """Analyze pre-cropped minimap and wind RGB float32 [0,1] patches directly (ultra-fast)."""
    det = FrameDetection(viewport_aspect=viewport_aspect)

    # 1. Run viewport box & outer bezel detection at CRISP native resolution (up to H=380, covering 1080p std=334 & tall=365)
    # so 1-pixel viewport box lines (yellow-green/mint/orange/magenta/dark-sky green) and 1-pixel minimap bezels
    # are NEVER blurred away by fractional bilinear downscaling!
    mm_h, mm_w, _ = mm_rgb.shape
    if mm_h > 380 and mm_w >= 50:
        box_scale = 340.0 / float(mm_h)
        mm_box = _resize_rgb(mm_rgb, 340, max(50, int(round(mm_w * box_scale))))
    else:
        box_scale = 1.0
        mm_box = mm_rgb
    inv_box = 1.0 / box_scale

    hint_col = terrain_cache.last_box_color if terrain_cache is not None else None
    box_hi, box_color = detect_viewport_box(mm_box, hint_color=hint_col)
    if terrain_cache is not None and box_color is not None:
        terrain_cache.last_box_color = box_color
    box_orig: Optional[Tuple[float, float, float, float]] = None
    if box_hi is not None:
        box_orig = (box_hi[0] * inv_box, box_hi[1] * inv_box, box_hi[2] * inv_box, box_hi[3] * inv_box)

    b_orig: Optional[Tuple[int, int, int, int]] = None
    bezel_q = 0.0
    if mm_h >= 40 and mm_w >= 50:
        b_orig, bezel_q = detect_minimap_bounds_ex(mm_rgb, box_orig)
        det.minimap_bounds = b_orig
        det.bezel_quality = bezel_q

    # Sanity-check box against detected minimap interior bounds (rejects stray UI boxes outside minimap
    # AND full-minimap bezel-hugging cyan/lum sky artifacts covering >=94% width & >=90% height!)
    if box_orig is not None and b_orig is not None:
        mx1, my1, mx2, my2 = b_orig
        mm_inner_w = max(1.0, float(mx2 - mx1))
        mm_inner_h = max(1.0, float(my2 - my1))
        bw_o = box_orig[2] - box_orig[0]
        bh_o = box_orig[3] - box_orig[1]
        is_full_map_cyan_artifact = (
            box_color == "cyan" and bw_o >= mm_inner_w * 0.93 and bh_o >= mm_inner_h * 0.90
        )
        if (
            bw_o < mm_inner_w * 0.22
            or box_orig[0] < mx1 - 10
            or box_orig[2] > mx2 + 12
            or box_orig[3] > my2 + 12
            or is_full_map_cyan_artifact
        ):
            box_orig = None
            box_color = None

    # Normalize minimap ROI to canonical height for dot & terrain kernels (100% DPI-invariant dot radii)
    if mm_h >= 40 and mm_w >= 50 and abs(mm_h - _CANON_MM_H) > 12:
        mm_scale = _CANON_MM_H / float(mm_h)
        mm_work = _resize_rgb(mm_rgb, _CANON_MM_H, max(40, int(round(mm_w * mm_scale))))
    else:
        mm_scale = 1.0
        mm_work = mm_rgb
    inv_mm = 1.0 / mm_scale

    box_work: Optional[Tuple[float, float, float, float]] = None
    det.box_color = box_color
    if box_orig is not None:
        det.box_rect = box_orig
        det.box_width = box_orig[2] - box_orig[0]
        det.box_height = box_orig[3] - box_orig[1]
        box_work = (box_orig[0] * mm_scale, box_orig[1] * mm_scale, box_orig[2] * mm_scale, box_orig[3] * mm_scale)
        box_w_work = box_work[2] - box_work[0]
    elif fallback_box_w is not None and fallback_box_w > 20.0:
        det.box_width = fallback_box_w
        box_w_work = fallback_box_w * mm_scale
    else:
        box_w_work = max(40.0, mm_work.shape[1] * 0.45)

    b_work: Optional[Tuple[int, int, int, int]] = None
    if b_orig is not None:
        wh_m, ww_m, _ = mm_work.shape
        b_work = (
            max(0, min(ww_m - 2, int(round(b_orig[0] * mm_scale)))),
            max(0, min(wh_m - 2, int(round(b_orig[1] * mm_scale)))),
            max(1, min(ww_m - 1, int(round(b_orig[2] * mm_scale)))),
            max(1, min(wh_m - 1, int(round(b_orig[3] * mm_scale)))),
        )

    b_box: Optional[Tuple[int, int, int, int]] = None
    if b_orig is not None:
        bh_m, bw_m, _ = mm_box.shape
        b_box = (
            max(0, min(bw_m - 2, int(round(b_orig[0] * box_scale)))),
            max(0, min(bh_m - 2, int(round(b_orig[1] * box_scale)))),
            max(1, min(bw_m - 1, int(round(b_orig[2] * box_scale)))),
            max(1, min(bh_m - 1, int(round(b_orig[3] * box_scale)))),
        )
    box_w_hi = (box_hi[2] - box_hi[0]) if box_hi is not None else (box_w_work * inv_mm * box_scale)
    # Run dot detection at crisp native resolution (mm_box, up to H=380) so 1.5px jet-black player dot rings
    # never blur into same-colored lava, rose hearts, snow roofs, or ice spires under 0.59x downscaling!
    blues_hi, reds_hi = detect_minimap_dots(mm_box, box_w_hi, bounds=b_box, mm_native=mm_rgb)
    blues = [DotCandidate(x=d.x * inv_box, y=d.y * inv_box, score=d.score, ring_ratio=d.ring_ratio) for d in blues_hi]
    reds = [DotCandidate(x=d.x * inv_box, y=d.y * inv_box, score=d.score, ring_ratio=d.ring_ratio) for d in reds_hi]
    blues_w = [DotCandidate(x=d.x * mm_scale, y=d.y * mm_scale, score=d.score, ring_ratio=d.ring_ratio) for d in blues]
    reds_w = [DotCandidate(x=d.x * mm_scale, y=d.y * mm_scale, score=d.score, ring_ratio=d.ring_ratio) for d in reds]

    # Rescue extreme-edge dots merged into same-colored viewport box borders (both teams!)
    if box_orig is not None:
        want_b = alive_counts[0] if alive_counts is not None else 1
        want_r = alive_counts[1] if alive_counts is not None else 1
        if len(blues) < max(1, want_b):
            rescued_b = detect_border_merged_dot(
                mm_rgb, box_orig, "blue", bounds=b_orig, roi_h_frac=roi_h_frac, existing_dots=blues
            )
            if rescued_b is not None:
                blues.append(rescued_b)
                blues_w.append(
                    DotCandidate(
                        x=rescued_b.x * mm_scale,
                        y=rescued_b.y * mm_scale,
                        score=rescued_b.score,
                        ring_ratio=rescued_b.ring_ratio,
                    )
                )
                det.border_dot_rescued = True
        if len(reds) < max(1, want_r):
            rescued_r = detect_border_merged_dot(
                mm_rgb, box_orig, "red", bounds=b_orig, roi_h_frac=roi_h_frac, existing_dots=reds
            )
            if rescued_r is not None:
                reds.append(rescued_r)
                reds_w.append(
                    DotCandidate(
                        x=rescued_r.x * mm_scale,
                        y=rescued_r.y * mm_scale,
                        score=rescued_r.score,
                        ring_ratio=rescued_r.ring_ratio,
                    )
                )
                det.border_dot_rescued = True

    if pass_rgb is not None:
        det.pass_visible = detect_pass_button(pass_rgb)

    # Camera-box anchor tiebreak: when the active turn camera (box_orig) exclusively frames strictly ONE
    # candidate of a team (with ZERO opposite-team dots inside), prioritize that real turn-anchored player
    # ahead of any distant static background decoys (e.g. astronaut glove / graveyard tree)!
    # Guard 1: When PASS is visible (our own turn!), camera is centered on `self_team` — NEVER boost an
    #          enemy-team blue/red background speck inside our own camera box just because our own dot blinked!
    # Guard 2: Even outside PASS, require a genuine dark-ringed candidate (`ring_ratio >= 0.62`) close in score
    #          to the team's best dot (`score >= best - 1.2`) so weak sky/crater specks never hijack a real dot!
    if box_orig is not None:
        bx1_o, by1_o, bx2_o, by2_o = box_orig
        bw_o = max(1.0, bx2_o - bx1_o)
        bh_o = max(1.0, by2_o - by1_o)
        pad_o = 6.0

        def _in_box_o(d: DotCandidate) -> bool:
            return (bx1_o - pad_o) <= d.x <= (bx2_o + pad_o) and (by1_o - pad_o) <= d.y <= (by2_o + pad_o)

        b_in_o = [d for d in blues if _in_box_o(d)]
        r_in_o = [d for d in reds if _in_box_o(d)]
        own_turn_pass = bool(det.pass_visible is True)
        if (
            len(b_in_o) == 1
            and len(r_in_o) == 0
            and len(blues) > 1
            and (not own_turn_pass or self_team == "blue")
        ):
            anchor_b = b_in_o[0]
            top_b_sc = max(d.score for d in blues)
            if anchor_b.ring_ratio >= 0.62 and anchor_b.score >= top_b_sc - 1.2:
                blues.sort(key=lambda d: -(d.score + (1.4 if d is anchor_b else 0.0)))
        elif (
            len(r_in_o) == 1
            and len(b_in_o) == 0
            and len(reds) > 1
            and (not own_turn_pass or self_team == "red")
        ):
            anchor_r = r_in_o[0]
            top_r_sc = max(d.score for d in reds)
            if anchor_r.ring_ratio >= 0.62 and anchor_r.score >= top_r_sc - 1.2:
                reds.sort(key=lambda d: -(d.score + (1.4 if d is anchor_r else 0.0)))

        # Cross-validate / rescue minimap dots against live in-world segmented HP bars projected into box_orig!
        anchor_rad = max(14.0, bw_o * 0.14)
        for iw_bar, team_dots in ((inworld_blue, blues), (inworld_red, reds)):
            if iw_bar is None:
                continue
            # Character feet/dot sit slightly below torso body_ry (+0.055 in screen height)
            proj_x = bx1_o + iw_bar.body_rx * bw_o
            proj_y = by1_o + min(1.0, iw_bar.body_ry + 0.055) * bh_o
            if team_dots:
                near_idx = min(
                    range(len(team_dots)),
                    key=lambda i: float(np.hypot(team_dots[i].x - proj_x, team_dots[i].y - proj_y)),
                )
                near_dist = float(np.hypot(team_dots[near_idx].x - proj_x, team_dots[near_idx].y - proj_y))
                if near_dist <= anchor_rad:
                    anchor_d = team_dots[near_idx]
                    team_dots.sort(key=lambda d: -(d.score + (3.0 if d is anchor_d else 0.0)))
                    if not det.inworld_fusion_source:
                        det.inworld_fusion_source = "inworld_anchor"
            else:
                # Minimap dot temporarily occluded by particle/border -> synthesize dot from live in-world HP bar!
                team_dots.append(DotCandidate(x=proj_x, y=proj_y, score=6.4, ring_ratio=0.75))
                if not det.inworld_fusion_source:
                    det.inworld_fusion_source = "inworld_anchor"

    # BattleInfo alive-count ceiling: suppress excess background decoy dots when the BattleInfo panel
    # confirms the exact number of living players per team (e.g. 1v1 -> max 1 blue + 1 red dot).
    if alive_counts is not None:
        ab, ar = alive_counts
        det.alive_blue = ab
        det.alive_red = ar
        if ab >= 1 and len(blues) > ab:
            blues = blues[:ab]
        if ar >= 1 and len(reds) > ar:
            reds = reds[:ar]

    det.blue_dots = blues
    det.red_dots = reds

    det.inferred_team, det.inferred_team_tier = infer_self_team(
        mm_work, box_work, box_color, blues_w, reds_w, pass_visible=det.pass_visible
    )

    # Build foreground terrain/building + overhead-ceiling masks at canonical scale (ONNX hybrid + classic fallback)
    if b_work is not None and not skip_terrain:
        if terrain_cache is not None:
            t_mask, c_mask, _, t_src = terrain_cache.get_or_build(
                mm_work, box_work, blues_w, reds_w, bounds=b_work
            )
        else:
            t_mask, c_mask, _, t_src = build_terrain_and_ceiling_masks(
                mm_work, box_work, blues_w, reds_w, bounds=b_work
            )
        det.terrain_mask = t_mask
        det.ceiling_mask = c_mask
        det.terrain_source = t_src
        det.terrain_scale = mm_scale

    self_list = blues if self_team == "blue" else reds
    enemy_list = reds if self_team == "blue" else blues
    # Preserve camera-anchored & in-world-anchored priority order
    enemy_list_sorted = list(enemy_list)
    det.enemy_count = len(enemy_list_sorted)

    if self_list:
        det.self_dot = self_list[0]
    if enemy_list_sorted:
        idx = enemy_index % len(enemy_list_sorted)
        det.enemy_index = idx
        det.enemy_dot = enemy_list_sorted[idx]

    if det.self_dot is not None and det.enemy_dot is not None and det.box_width and det.box_width > 20.0:
        dx_px = det.enemy_dot.x - det.self_dot.x
        dy_px = det.self_dot.y - det.enemy_dot.y  # upward positive
        det.facing = 1 if dx_px >= 0.0 else -1
        ppu_x = det.box_width / max(1.0, units_per_screen)
        det.dx = abs(dx_px) / ppu_x
        # Use box_height + real viewport aspect ratio when available so vertically squashed
        # tall-map minimaps still measure exact true elevation difference dy!
        ppu_y = ppu_x
        if (
            det.box_height is not None
            and det.box_height > 12.0
            and viewport_aspect is not None
            and 1.1 <= viewport_aspect <= 2.6
        ):
            cand_ppu_y = det.box_height / max(1.0, units_per_screen / viewport_aspect)
            if 0.55 * ppu_x <= cand_ppu_y <= 1.50 * ppu_x:
                ppu_y = cand_ppu_y
        det.dy = dy_px / ppu_y

    # Same-screen dual in-world HP bar precision fusion (1600x900 native ~0.07-unit accuracy,
    # works even when minimap is hidden/occluded, with Round-6 HUD-clipped horizontal guard!).
    iw_self = inworld_blue if self_team == "blue" else inworld_red
    iw_enemy = inworld_red if self_team == "blue" else inworld_blue
    if iw_self is not None:
        det.inworld_self_norm = (iw_self.body_rx, iw_self.body_ry)
    if iw_enemy is not None:
        det.inworld_enemy_norm = (iw_enemy.body_rx, iw_enemy.body_ry)
    if iw_self is not None and iw_enemy is not None:
        va = viewport_aspect if (viewport_aspect is not None and 1.1 <= viewport_aspect <= 2.6) else (16.0 / 9.0)
        dx_iw = abs(iw_enemy.body_rx - iw_self.body_rx) * max(1.0, units_per_screen)
        dy_iw = (iw_self.body_ry - iw_enemy.body_ry) * (max(1.0, units_per_screen) / va)
        facing_iw = 1 if (iw_enemy.body_rx >= iw_self.body_rx) else -1
        hud_clipped = (iw_self.span_ratio < 0.72) or (iw_enemy.span_ratio < 0.72)
        if dx_iw >= 0.15:
            if hud_clipped and det.dx is not None and abs(dx_iw - det.dx) > 0.45:
                # Universal HUD-clipped HP-bar X guard: keep unoccluded minimap X, fuse precision in-world Y!
                det.dy = dy_iw
                det.inworld_fusion_source = "inworld_hybrid"
            else:
                det.dx = dx_iw
                det.dy = dy_iw
                det.facing = facing_iw
                det.inworld_fusion_source = "inworld_both"

    # Preserve crisp native wind ROI resolution up to H=180 (720p/900p/976p/1080p) so fractional
    # downscaling never smears the hollow cavity of '0' into '8' or the lower-left gap of '5' into '6'!
    # Only downscale ultra-high-DPI 1440p/4K captures (>180px tall).
    wh, ww, _ = wind_rgb.shape
    if wh > 180 and ww >= 30:
        w_scale = 144.0 / float(wh)
        wind_work = _resize_rgb(wind_rgb, 144, max(30, int(round(ww * w_scale))))
    else:
        w_scale = 1.0
        wind_work = wind_rgb
    inv_w = 1.0 / w_scale

    wdir, wval, wconf, wrect = detect_wind(wind_work)
    det.wind_dir = wdir
    det.wind_mag = wval
    det.wind_conf = wconf
    if wrect is not None:
        det.wind_arrow_rect = (
            int(round(wrect[0] * inv_w)),
            int(round(wrect[1] * inv_w)),
            int(round(wrect[2] * inv_w)),
            int(round(wrect[3] * inv_w)),
        )

    if scene_cls is None:
        scene_cls = classify_rois_scene(
            mm_rgb,
            wind_rgb,
            box_rect=det.box_rect,
            bounds=det.minimap_bounds,
            bezel_quality=det.bezel_quality,
            wind_rect=det.wind_arrow_rect,
            wind_conf=det.wind_conf,
        )
    det.scene = scene_cls.scene
    det.scene_confidence = scene_cls.confidence
    det.scene_cues = dict(scene_cls.cues)
    return det


def populate_detection_terrain(
    det: FrameDetection,
    mm_rgb: np.ndarray,
    *,
    terrain_cache: Optional[MinimapTerrainCache] = None,
) -> FrameDetection:
    """Populate terrain & ceiling masks on an existing `FrameDetection` computed with `skip_terrain=True`.

    Enables two-stage tall-minimap probing: first verify that `TALL_MINIMAP_ROI` actually improves box/dot
    scoring with `skip_terrain=True`, and only build/query the ONNX terrain mask when the tall crop wins.
    """
    b_orig = det.minimap_bounds
    if b_orig is None or det.terrain_mask is not None:
        return det
    mm_h, mm_w, _ = mm_rgb.shape
    if mm_h < 40 or mm_w < 50:
        return det

    if abs(mm_h - _CANON_MM_H) > 12:
        mm_scale = _CANON_MM_H / float(mm_h)
        mm_work = _resize_rgb(mm_rgb, _CANON_MM_H, max(40, int(round(mm_w * mm_scale))))
    else:
        mm_scale = 1.0
        mm_work = mm_rgb

    wh_m, ww_m, _ = mm_work.shape
    b_work = (
        max(0, min(ww_m - 2, int(round(b_orig[0] * mm_scale)))),
        max(0, min(wh_m - 2, int(round(b_orig[1] * mm_scale)))),
        max(1, min(ww_m - 1, int(round(b_orig[2] * mm_scale)))),
        max(1, min(wh_m - 1, int(round(b_orig[3] * mm_scale)))),
    )
    box_work = (
        (
            det.box_rect[0] * mm_scale,
            det.box_rect[1] * mm_scale,
            det.box_rect[2] * mm_scale,
            det.box_rect[3] * mm_scale,
        )
        if det.box_rect is not None
        else None
    )
    blues_w = [
        DotCandidate(x=d.x * mm_scale, y=d.y * mm_scale, score=d.score, ring_ratio=d.ring_ratio)
        for d in det.blue_dots
    ]
    reds_w = [
        DotCandidate(x=d.x * mm_scale, y=d.y * mm_scale, score=d.score, ring_ratio=d.ring_ratio)
        for d in det.red_dots
    ]
    if terrain_cache is not None:
        t_mask, c_mask, _, t_src = terrain_cache.get_or_build(
            mm_work, box_work, blues_w, reds_w, bounds=b_work
        )
    else:
        t_mask, c_mask, _, t_src = build_terrain_and_ceiling_masks(
            mm_work, box_work, blues_w, reds_w, bounds=b_work
        )
    det.terrain_mask = t_mask
    det.ceiling_mask = c_mask
    det.terrain_source = t_src
    det.terrain_scale = mm_scale
    return det


def apply_inworld_hp_fusion(
    det: FrameDetection,
    *,
    inworld_blue: Optional[InWorldHpBar] = None,
    inworld_red: Optional[InWorldHpBar] = None,
    self_team: str = "blue",
    enemy_index: int = 0,
    units_per_screen: float = 12.0,
    alive_counts: Optional[Tuple[int, int]] = None,
) -> FrameDetection:
    """Fuse detected in-world segmented HP bars with an existing FrameDetection in O(1) (<0.1 ms).

    Performs:
      1. Back-projection of visible HP bars into `box_rect` to anchor real dots ahead of decoys
         or synthesize missing occluded dots.
      2. Same-screen dual-bar precision dx/dy/facing fusion (with Round-6 HUD-clipped X guard).
    """
    if inworld_blue is None and inworld_red is None:
        return det

    # Cross-team overlap deduplication (guards direct callers passing overlapping blue & red HP bars)
    if inworld_blue is not None and inworld_red is not None:
        if float(np.hypot(inworld_blue.body_rx - inworld_red.body_rx, inworld_blue.body_ry - inworld_red.body_ry)) < 0.055:
            if inworld_blue.score >= inworld_red.score:
                inworld_red = None
            else:
                inworld_blue = None

    blues = list(det.blue_dots)
    reds = list(det.red_dots)
    iw_enemy_raw = inworld_red if self_team == "blue" else inworld_blue
    if det.box_rect is not None:
        bx1_o, by1_o, bx2_o, by2_o = det.box_rect
        bw_o = max(1.0, bx2_o - bx1_o)
        bh_o = max(1.0, by2_o - by1_o)
        box_ar = bw_o / bh_o
        box_aspect_valid = 1.22 <= box_ar <= 2.15
        anchor_rad = max(14.0, bw_o * 0.14)
        for iw_bar, team_dots in ((inworld_blue, blues), (inworld_red, reds)):
            if iw_bar is None:
                continue
            is_enemy_bar = iw_bar is iw_enemy_raw
            # Require stronger score for enemy in-world bar when inserting synthetic dots (rejects faint blue/red pets & scenery!)
            min_synth_score = 3.35 if is_enemy_bar else 3.20
            proj_x = bx1_o + iw_bar.body_rx * bw_o
            proj_y = by1_o + min(1.0, iw_bar.body_ry + 0.055) * bh_o
            if team_dots:
                near_idx = min(
                    range(len(team_dots)),
                    key=lambda i: float(np.hypot(team_dots[i].x - proj_x, team_dots[i].y - proj_y)),
                )
                near_dist = float(np.hypot(team_dots[near_idx].x - proj_x, team_dots[near_idx].y - proj_y))
                if near_dist <= anchor_rad:
                    anchor_d = team_dots[near_idx]
                    team_dots.sort(key=lambda d: -(d.score + (3.0 if d is anchor_d else 0.0)))
                    if not det.inworld_fusion_source:
                        det.inworld_fusion_source = "inworld_anchor"
                elif iw_bar.score >= min_synth_score and box_aspect_valid:
                    # Only prepend a synthesized in-world dot ahead of existing minimap dots when `box_rect`
                    # has a valid 16:9 viewport aspect AND no strong real ringed dot (`score>=6.5, rr>=0.60`
                    # inside `box_rect`, or unmistakable crisp player dot `score>=7.8, rr>=0.85` anywhere on map)
                    # already exists — protects against blinking off-viewport specks WITHOUT letting a
                    # distorted sky/福 box overwrite a real player dot and flip facing!
                    top_d = team_dots[0]
                    top_in_box = (bx1_o - 8.0) <= top_d.x <= (bx2_o + 8.0) and (by1_o - 8.0) <= top_d.y <= (by2_o + 8.0)
                    top_is_strong_real = (
                        (top_in_box and (top_d.score >= 6.5) and (top_d.ring_ratio >= 0.60))
                        or ((top_d.score >= 7.8) and (top_d.ring_ratio >= 0.85))
                    )
                    if not top_is_strong_real:
                        team_dots.insert(0, DotCandidate(x=proj_x, y=proj_y, score=9.5, ring_ratio=0.75))
                        if not det.inworld_fusion_source:
                            det.inworld_fusion_source = "inworld_anchor"
            elif box_aspect_valid and (not is_enemy_bar or iw_bar.score >= min_synth_score):
                team_dots.append(DotCandidate(x=proj_x, y=proj_y, score=6.4, ring_ratio=0.75))
                if not det.inworld_fusion_source:
                    det.inworld_fusion_source = "inworld_anchor"

    if alive_counts is not None:
        ab, ar = alive_counts
        if ab >= 1 and len(blues) > ab:
            blues = blues[:ab]
        if ar >= 1 and len(reds) > ar:
            reds = reds[:ar]

    det.blue_dots = blues
    det.red_dots = reds
    self_list = blues if self_team == "blue" else reds
    enemy_list = reds if self_team == "blue" else blues
    det.enemy_count = len(enemy_list)
    det.self_dot = self_list[0] if self_list else None
    if enemy_list:
        idx = enemy_index % len(enemy_list)
        det.enemy_index = idx
        det.enemy_dot = enemy_list[idx]
    else:
        det.enemy_index = 0
        det.enemy_dot = None

    if det.self_dot is not None and det.enemy_dot is not None and det.box_width and det.box_width > 20.0:
        dx_px = det.enemy_dot.x - det.self_dot.x
        dy_px = det.self_dot.y - det.enemy_dot.y
        det.facing = 1 if dx_px >= 0.0 else -1
        ppu_x = det.box_width / max(1.0, units_per_screen)
        det.dx = abs(dx_px) / ppu_x
        ppu_y = ppu_x
        if (
            det.box_height is not None
            and det.box_height > 12.0
            and det.viewport_aspect is not None
            and 1.1 <= det.viewport_aspect <= 2.6
        ):
            cand_ppu_y = det.box_height / max(1.0, units_per_screen / det.viewport_aspect)
            if 0.55 * ppu_x <= cand_ppu_y <= 1.50 * ppu_x:
                ppu_y = cand_ppu_y
        det.dy = dy_px / ppu_y

    iw_self = inworld_blue if self_team == "blue" else inworld_red
    iw_enemy = inworld_red if self_team == "blue" else inworld_blue
    # Guard against off-screen enemies falsely triggering an in-world enemy bar on our viewport
    enemy_clearly_offscreen = False
    if det.enemy_dot is not None and det.box_rect is not None:
        bx1_c, by1_c, bx2_c, by2_c = det.box_rect
        bw_c = max(1.0, bx2_c - bx1_c)
        if (
            det.enemy_dot.ring_ratio >= 0.75
            and det.enemy_dot.score >= 7.5
            and (det.enemy_dot.x < bx1_c - 0.22 * bw_c or det.enemy_dot.x > bx2_c + 0.22 * bw_c)
        ):
            enemy_clearly_offscreen = True
    if enemy_clearly_offscreen or (iw_enemy is not None and iw_enemy.score < 3.35 and (det.dx is None or det.dx >= 4.5)):
        iw_enemy = None

    det.inworld_self_norm = (iw_self.body_rx, iw_self.body_ry) if iw_self is not None else None
    det.inworld_enemy_norm = (iw_enemy.body_rx, iw_enemy.body_ry) if iw_enemy is not None else None
    if iw_self is not None and iw_enemy is not None:
        va = (
            det.viewport_aspect
            if (det.viewport_aspect is not None and 1.1 <= det.viewport_aspect <= 2.6)
            else (16.0 / 9.0)
        )
        dx_iw = abs(iw_enemy.body_rx - iw_self.body_rx) * max(1.0, units_per_screen)
        dy_iw = (iw_self.body_ry - iw_enemy.body_ry) * (max(1.0, units_per_screen) / va)
        facing_iw = 1 if (iw_enemy.body_rx >= iw_self.body_rx) else -1
        hud_clipped = (iw_self.span_ratio < 0.72) or (iw_enemy.span_ratio < 0.72)
        # Never let a weak in-world enemy bar collapse a strong minimap distance (>= 5.5u) to close range (< 3.0u)
        strong_mm_far = (
            det.dx is not None
            and det.dx >= 5.5
            and det.enemy_dot is not None
            and det.enemy_dot.ring_ratio >= 0.75
            and det.enemy_dot.score >= 7.5
            and dx_iw < 3.0
            and (iw_self.score < 3.5 or iw_enemy.score < 3.5)
        )
        if dx_iw >= 0.15 and not strong_mm_far:
            if hud_clipped and det.dx is not None and abs(dx_iw - det.dx) > 0.45:
                det.dy = dy_iw
                det.inworld_fusion_source = "inworld_hybrid"
            else:
                det.dx = dx_iw
                det.dy = dy_iw
                det.facing = facing_iw
                det.inworld_fusion_source = "inworld_both"
    return det


def reassign_team_on_detection(
    det: FrameDetection,
    self_team: str,
    enemy_index: int = 0,
    units_per_screen: float = 12.0,
) -> FrameDetection:
    """Re-bind self_dot, enemy_dot, facing, dx, dy on an existing FrameDetection when team auto-flips."""
    self_list = det.blue_dots if self_team == "blue" else det.red_dots
    enemy_list = det.red_dots if self_team == "blue" else det.blue_dots
    enemy_sorted = sorted(enemy_list, key=lambda d: -d.score)
    det.enemy_count = len(enemy_sorted)
    det.self_dot = self_list[0] if self_list else None
    if enemy_sorted:
        idx = enemy_index % len(enemy_sorted)
        det.enemy_index = idx
        det.enemy_dot = enemy_sorted[idx]
    else:
        det.enemy_index = 0
        det.enemy_dot = None

    if det.self_dot is not None and det.enemy_dot is not None and det.box_width and det.box_width > 20.0:
        dx_px = det.enemy_dot.x - det.self_dot.x
        dy_px = det.self_dot.y - det.enemy_dot.y
        det.facing = 1 if dx_px >= 0.0 else -1
        ppu_x = det.box_width / max(1.0, units_per_screen)
        det.dx = abs(dx_px) / ppu_x
        ppu_y = ppu_x
        if (
            det.box_height is not None
            and det.box_height > 12.0
            and det.viewport_aspect is not None
            and 1.1 <= det.viewport_aspect <= 2.6
        ):
            cand_ppu_y = det.box_height / max(1.0, units_per_screen / det.viewport_aspect)
            if 0.55 * ppu_x <= cand_ppu_y <= 1.50 * ppu_x:
                ppu_y = cand_ppu_y
        det.dy = dy_px / ppu_y
    else:
        det.dx = None
        det.dy = None
        det.facing = None
    return det


def analyze_battle_frame(
    game_rgb: np.ndarray,
    units_per_screen: float = 12.0,
    self_team: str = "blue",
    enemy_index: int = 0,
    fallback_box_w: Optional[float] = None,
    enforce_scene_gate: bool = True,
) -> Tuple[FrameDetection, np.ndarray, np.ndarray]:
    """Analyze a full game viewport RGB float32 [0,1] image with full-screen scene gating.

    Classifies the entire game frame ('battle' / 'room' / 'loading' / 'lobby') first.
    When `enforce_scene_gate=True` and the frame is NOT in battle, returns an empty non-battle
    FrameDetection carrying the classified scene so lobby/room/loading screens NEVER output bogus shots.

    Returns (FrameDetection, minimap_crop_rgb, wind_crop_rgb).
    """
    H, W, _ = game_rgb.shape
    mx1, my1, mx2, my2 = (
        int(W * MINIMAP_ROI[0]),
        int(H * MINIMAP_ROI[1]),
        int(W * MINIMAP_ROI[2]),
        int(H * MINIMAP_ROI[3]),
    )
    wx1, wy1, wx2, wy2 = (
        int(W * WIND_ROI[0]),
        int(H * WIND_ROI[1]),
        int(W * WIND_ROI[2]),
        int(H * WIND_ROI[3]),
    )
    px1, py1, px2, py2 = (
        int(W * PASS_ROI[0]),
        int(H * PASS_ROI[1]),
        int(W * PASS_ROI[2]),
        int(H * PASS_ROI[3]),
    )
    mm_rgb = game_rgb[my1:my2, mx1:mx2]
    wind_rgb = game_rgb[wy1:wy2, wx1:wx2]
    pass_rgb = game_rgb[py1:py2, px1:px2]

    scene_cls = classify_game_scene(game_rgb, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
    if enforce_scene_gate and scene_cls.scene != SCENE_BATTLE:
        det = FrameDetection(
            viewport_aspect=W / max(1.0, float(H)),
            scene=scene_cls.scene,
            scene_confidence=scene_cls.confidence,
            scene_cues=dict(scene_cls.cues),
        )
        return det, mm_rgb, wind_rgb

    det = analyze_rois(
        mm_rgb,
        wind_rgb,
        units_per_screen=units_per_screen,
        self_team=self_team,
        enemy_index=enemy_index,
        fallback_box_w=fallback_box_w,
        viewport_aspect=W / max(1.0, float(H)),
        pass_rgb=pass_rgb,
        scene_cls=scene_cls,
        roi_h_frac=MINIMAP_ROI[3] - MINIMAP_ROI[1],
    )
    # Conditional tall-minimap fallback (e.g. Lotus Lantern / CastleWalls extending to y≈0.335):
    # invoked when box_rect is missing OR the minimap bottom edge is flush with the 0.31 crop cut AND
    # any player dot is missing, weak (`ring_ratio < 0.65` / `score < 7.0`), or suspiciously close (`dx < 2.2`)!
    mm_h_std = mm_rgb.shape[0]
    bottom_flush = det.minimap_bounds is None or det.minimap_bounds[3] >= mm_h_std - 10
    weak_or_missing_dot = (
        det.self_dot is None
        or det.enemy_dot is None
        or det.self_dot.ring_ratio < 0.65
        or det.enemy_dot.ring_ratio < 0.65
        or det.self_dot.score < 7.0
        or det.enemy_dot.score < 7.0
        or (det.dx is not None and det.dx < 2.2 and det.inworld_fusion_source != "inworld_both")
    )
    maybe_tall_cropped = det.box_rect is None or (bottom_flush and weak_or_missing_dot)
    if maybe_tall_cropped:
        ty1, ty2 = int(H * TALL_MINIMAP_ROI[1]), int(H * TALL_MINIMAP_ROI[3])
        tx1, tx2 = int(W * TALL_MINIMAP_ROI[0]), int(W * TALL_MINIMAP_ROI[2])
        mm_tall = game_rgb[ty1:ty2, tx1:tx2]
        det_tall = analyze_rois(
            mm_tall,
            wind_rgb,
            units_per_screen=units_per_screen,
            self_team=self_team,
            enemy_index=enemy_index,
            fallback_box_w=fallback_box_w,
            viewport_aspect=W / max(1.0, float(H)),
            pass_rgb=pass_rgb,
            scene_cls=scene_cls,
            roi_h_frac=TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
        )

        def _dot_q(d_obj: Optional[DotCandidate]) -> float:
            if d_obj is None:
                return 0.0
            return 1.0 + 0.6 * float(d_obj.ring_ratio) + 0.05 * min(12.0, float(d_obj.score))

        std_score = (2.0 if det.box_rect is not None else 0.0) + _dot_q(det.self_dot) + _dot_q(det.enemy_dot)
        tall_bezel_bonus = 0.35 if (det_tall.minimap_bounds is not None and det_tall.minimap_bounds[3] < mm_tall.shape[0] - 6) else 0.0
        tall_score = (2.0 if det_tall.box_rect is not None else 0.0) + _dot_q(det_tall.self_dot) + _dot_q(det_tall.enemy_dot) + tall_bezel_bonus
        if tall_score > std_score + 0.15:
            det_tall.used_tall_minimap = True
            det = det_tall
            mm_rgb = mm_tall
    return det, mm_rgb, wind_rgb


class TemporalSmoother:
    """Stabilizes live detections against single-frame animations, dot pulses, popup specks, or shimmer flicker."""

    DOT_HOLD_FRAMES = 14        # ~3.0s at 240ms polling against turn-pulse / projectile occlusion
    DOT_NEAR_PX = 28.0          # spatial lock radius for continuous walking/micro-movement
    DOT_TELEPORT_PX = 34.0      # jump threshold requiring multi-frame confirmation (rejects 1-frame background specks!)
    DOT_TELEPORT_CONFIRM = 5    # consecutive frames within 16px required before accepting a >34px teleport (~1.2s)

    def __init__(self) -> None:
        self.last_box_w: Optional[float] = None
        self.last_box_h: Optional[float] = None
        self._zoom_shrink_streak: int = 0
        self._box_expand_streak: int = 0
        self._box_stable_frames: int = 0
        self.last_self_dot: Optional[DotCandidate] = None
        self.last_enemy_dot: Optional[DotCandidate] = None
        self._self_peak_score: float = 0.0
        self._enemy_peak_score: float = 0.0
        self._self_miss: int = 0
        self._enemy_miss: int = 0
        self._self_jump_cand: Optional[DotCandidate] = None
        self._self_jump_streak: int = 0
        self._enemy_jump_cand: Optional[DotCandidate] = None
        self._enemy_jump_streak: int = 0
        self._wind_hist: Deque[Tuple[int, float]] = deque(maxlen=6)
        self.stable_wind: Optional[Tuple[int, float]] = None
        self._dx_hist: Deque[float] = deque(maxlen=3)
        self._dy_hist: Deque[float] = deque(maxlen=3)
        self._terrain_hist: Deque[np.ndarray] = deque(maxlen=3)

    def reset_dots(self) -> None:
        self.last_self_dot = None
        self.last_enemy_dot = None
        self._self_peak_score = 0.0
        self._enemy_peak_score = 0.0
        self._self_miss = 0
        self._enemy_miss = 0
        self._self_jump_cand = None
        self._self_jump_streak = 0
        self._enemy_jump_cand = None
        self._enemy_jump_streak = 0
        self._dx_hist.clear()
        self._dy_hist.clear()

    def reset(self) -> None:
        self.last_box_w = None
        self.last_box_h = None
        self._zoom_shrink_streak = 0
        self._box_expand_streak = 0
        self._box_stable_frames = 0
        self.reset_dots()
        self._wind_hist.clear()
        self.stable_wind = None
        self._terrain_hist.clear()

    def _track_dot(
        self,
        cur_dot: Optional[DotCandidate],
        all_cands: List[DotCandidate],
        prev_dot: Optional[DotCandidate],
        peak_score: float,
        miss_cnt: int,
        jump_cand: Optional[DotCandidate],
        jump_streak: int,
        battle_cue: bool,
    ) -> Tuple[Optional[DotCandidate], Optional[DotCandidate], float, int, Optional[DotCandidate], int, bool]:
        """Track a player dot with spatial continuity & peak-score memory (rejects 1-frame dim-then-teleport)."""
        # 1. If we already hold a tracked dot, prefer any candidate within DOT_NEAR_PX of it
        # so a momentarily-blinking real dot is NEVER hijacked by a distant static background speck!
        if prev_dot is not None and all_cands:
            near = [
                c for c in all_cands if float(np.hypot(c.x - prev_dot.x, c.y - prev_dot.y)) <= self.DOT_NEAR_PX
            ]
            if near:
                best_near = max(near, key=lambda c: c.score - 0.04 * float(np.hypot(c.x - prev_dot.x, c.y - prev_dot.y)))
                changed = cur_dot is None or abs(best_near.x - cur_dot.x) > 0.5 or abs(best_near.y - cur_dot.y) > 0.5
                new_peak = max(best_near.score, peak_score * 0.94)
                return (best_near, best_near, new_peak, 0, None, 0, changed)

        # 2. Candidate exists, check whether it's an impossible teleport away from a strong locked dot
        eff_prev_score = max(prev_dot.score, peak_score * 0.88) if prev_dot is not None else 0.0
        if cur_dot is not None:
            if (
                prev_dot is not None
                and eff_prev_score >= 5.0
                and float(np.hypot(cur_dot.x - prev_dot.x, cur_dot.y - prev_dot.y)) > self.DOT_TELEPORT_PX
            ):
                # Never let a weak background speck (< 5.6) hijack a strong confirmed player dot (>= 6.2)
                if eff_prev_score >= 6.2 and cur_dot.score < 5.6 and battle_cue and miss_cnt < self.DOT_HOLD_FRAMES:
                    return (prev_dot, prev_dot, peak_score, miss_cnt + 1, None, 0, True)
                if jump_cand is not None and float(np.hypot(cur_dot.x - jump_cand.x, cur_dot.y - jump_cand.y)) <= 16.0:
                    jump_streak += 1
                    jump_cand = cur_dot
                else:
                    jump_cand = cur_dot
                    jump_streak = 1
                if jump_streak >= self.DOT_TELEPORT_CONFIRM:
                    return (cur_dot, cur_dot, cur_dot.score, 0, None, 0, False)
                # Reject brief jump and hold our confirmed tracked position!
                if battle_cue and miss_cnt < self.DOT_HOLD_FRAMES:
                    return (prev_dot, prev_dot, peak_score, miss_cnt + 1, jump_cand, jump_streak, True)
            return (cur_dot, cur_dot, cur_dot.score, 0, None, 0, False)

        # 3. Missing on this frame: hold previous dot across short blinks
        if battle_cue and prev_dot is not None and miss_cnt < self.DOT_HOLD_FRAMES:
            return (prev_dot, prev_dot, peak_score, miss_cnt + 1, jump_cand, jump_streak, True)
        new_miss = miss_cnt + 1
        new_prev = None if new_miss >= self.DOT_HOLD_FRAMES else prev_dot
        new_peak = 0.0 if new_prev is None else peak_score
        return (None, new_prev, new_peak, new_miss, None, 0, False)

    @staticmethod
    def _recompute_geometry(det: FrameDetection, units_per_screen: float) -> None:
        if (
            det.self_dot is not None
            and det.enemy_dot is not None
            and det.box_width is not None
            and det.box_width > 20.0
        ):
            dx_px = det.enemy_dot.x - det.self_dot.x
            dy_px = det.self_dot.y - det.enemy_dot.y
            det.facing = 1 if dx_px >= 0.0 else -1
            ppu_x = det.box_width / max(1.0, units_per_screen)
            ppu_y = ppu_x
            if (
                det.box_height is not None
                and det.box_height > 12.0
                and det.viewport_aspect is not None
                and 1.1 <= det.viewport_aspect <= 2.6
            ):
                cand_ppu_y = det.box_height / max(1.0, units_per_screen / det.viewport_aspect)
                if 0.55 * ppu_x <= cand_ppu_y <= 1.50 * ppu_x:
                    ppu_y = cand_ppu_y
            det.dx = abs(dx_px) / ppu_x
            det.dy = dy_px / ppu_y

    def update(self, det: FrameDetection, units_per_screen: float = 12.0) -> FrameDetection:
        geom_dirty = False
        # Smooth 1-screen box width & height with SYMMETRIC scale protection:
        # 1. Temporary skill-closeup shrink (< 0.85x) held up to 20 frames.
        # 2. Sudden rogue full-map expansion (> 1.18x, e.g. fake cyan sky border) requires 5 consecutive
        #    confirmations once a stable scale (>= 2 frames) is established — never hijacks scale in 1 frame!
        if det.box_rect is not None and det.box_width is not None:
            is_zoomed_shrink = (
                self.last_box_w is not None
                and (
                    (det.box_color == "orange" and det.box_width < self.last_box_w * 0.90)
                    or det.box_width < self.last_box_w * 0.85
                )
            )
            is_rogue_expand = (
                self.last_box_w is not None
                and self._box_stable_frames >= 2
                and det.box_width > self.last_box_w * 1.18
            )
            if is_zoomed_shrink and self._zoom_shrink_streak < 20:
                self._zoom_shrink_streak += 1
                self._box_expand_streak = 0
                det.box_width = self.last_box_w
                if self.last_box_h is not None:
                    det.box_height = self.last_box_h
                geom_dirty = True
            elif is_rogue_expand and self._box_expand_streak < 5:
                self._box_expand_streak += 1
                self._zoom_shrink_streak = 0
                det.box_width = self.last_box_w
                if self.last_box_h is not None:
                    det.box_height = self.last_box_h
                geom_dirty = True
            else:
                self._zoom_shrink_streak = 0
                self._box_expand_streak = 0
                if self.last_box_w is None or abs(det.box_width - self.last_box_w) > self.last_box_w * 0.12:
                    self.last_box_w = det.box_width
                    self.last_box_h = det.box_height
                    self._box_stable_frames = 1
                    self._dx_hist.clear()
                    self._dy_hist.clear()
                else:
                    self._box_stable_frames += 1
                    self.last_box_w = 0.65 * self.last_box_w + 0.35 * det.box_width
                    if det.box_height is not None:
                        self.last_box_h = (
                            det.box_height
                            if self.last_box_h is None
                            else 0.65 * self.last_box_h + 0.35 * det.box_height
                        )
                det.box_width = self.last_box_w
                if self.last_box_h is not None:
                    det.box_height = self.last_box_h
        elif det.box_width is not None and det.box_height is None and self.last_box_h is not None:
            det.box_height = self.last_box_h

        # Stabilize minimap terrain mask with a fast 2-of-3 temporal majority vote (<0.2 ms):
        # eliminates transient moving pet claws / '43%' buff popups drifting behind the translucent minimap
        # while still reflecting real crater destruction within 2 ticks (~0.48 s).
        if det.terrain_mask is not None:
            if self._terrain_hist and self._terrain_hist[-1].shape != det.terrain_mask.shape:
                self._terrain_hist.clear()
            self._terrain_hist.append(det.terrain_mask)
            if len(self._terrain_hist) >= 3:
                acc = (
                    self._terrain_hist[0].astype(np.uint8)
                    + self._terrain_hist[1].astype(np.uint8)
                    + self._terrain_hist[2].astype(np.uint8)
                )
                det.terrain_mask = acc >= 2

        # Identify which candidate pool belongs to self vs enemy for spatial continuity tracking
        self_pool: List[DotCandidate] = []
        enemy_pool: List[DotCandidate] = []
        if det.self_dot is not None and det.self_dot in det.blue_dots:
            self_pool, enemy_pool = det.blue_dots, det.red_dots
        elif det.self_dot is not None and det.self_dot in det.red_dots:
            self_pool, enemy_pool = det.red_dots, det.blue_dots
        elif det.enemy_dot is not None and det.enemy_dot in det.blue_dots:
            self_pool, enemy_pool = det.red_dots, det.blue_dots
        elif det.enemy_dot is not None and det.enemy_dot in det.red_dots:
            self_pool, enemy_pool = det.blue_dots, det.red_dots

        battle_cue = (det.box_rect is not None) or (det.self_dot is not None) or (det.enemy_dot is not None)
        (
            det.self_dot,
            self.last_self_dot,
            self._self_peak_score,
            self._self_miss,
            self._self_jump_cand,
            self._self_jump_streak,
            ch_s,
        ) = self._track_dot(
            det.self_dot,
            self_pool,
            self.last_self_dot,
            self._self_peak_score,
            self._self_miss,
            self._self_jump_cand,
            self._self_jump_streak,
            battle_cue,
        )
        (
            det.enemy_dot,
            self.last_enemy_dot,
            self._enemy_peak_score,
            self._enemy_miss,
            self._enemy_jump_cand,
            self._enemy_jump_streak,
            ch_e,
        ) = self._track_dot(
            det.enemy_dot,
            enemy_pool,
            self.last_enemy_dot,
            self._enemy_peak_score,
            self._enemy_miss,
            self._enemy_jump_cand,
            self._enemy_jump_streak,
            battle_cue,
        )
        if (geom_dirty or ch_s or ch_e or det.dx is None) and det.inworld_fusion_source != "inworld_both":
            self._recompute_geometry(det, units_per_screen)

        # Median-filter dx/dy for tiny 1px jitter, but snap immediately on real movement (> 0.6 距)
        if det.dx is not None and det.dy is not None:
            if self._dx_hist and (
                abs(det.dx - self._dx_hist[-1]) > 0.6 or abs(det.dy - self._dy_hist[-1]) > 0.6
            ):
                self._dx_hist.clear()
                self._dy_hist.clear()
            self._dx_hist.append(det.dx)
            self._dy_hist.append(det.dy)
            det.dx = float(np.median(list(self._dx_hist)))
            det.dy = float(np.median(list(self._dy_hist)))

        # Wind filter: first reading locks immediately; genuine direction reversals switch after 2 agreeing
        # frames; same-direction changes require 3 agreeing frames (or 4 for 0<->8 light-shimmer sweeps).
        # Reject physically impossible (dir==0, mag>=0.05) frames where golden background tied arrow direction!
        in_battle_frame = (det.box_rect is not None) or (det.self_dot is not None and det.enemy_dot is not None)
        valid_wind_dir = (
            det.wind_dir is not None
            and det.wind_mag is not None
            and (det.wind_dir != 0 or det.wind_mag < 0.05)
        )
        if (
            in_battle_frame
            and valid_wind_dir
            and (det.wind_conf >= 0.25 or det.wind_dir == 0)
        ):
            cur = (det.wind_dir, round(det.wind_mag, 1))
            self._wind_hist.append(cur)
            if self.stable_wind is None:
                self.stable_wind = cur
            elif cur != self.stable_wind:
                if cur[0] == 0 and self.stable_wind[0] != 0:
                    # Require 4 agreeing zero-wind frames before dropping non-zero wind to 0.0
                    # (shields against brief turn-banner / popup occlusions over the wind arrow!)
                    need = 4
                elif cur[0] != self.stable_wind[0]:
                    need = 2
                else:
                    s_old = f"{self.stable_wind[1]:.1f}"
                    s_new = f"{cur[1]:.1f}"
                    # Single-digit shimmer pairs (0<->8, 0<->9, 2<->3, 3<->9, 5<->6, 8<->9) require 4 agreeing frames
                    shimmer_pairs = ({"0", "8"}, {"0", "9"}, {"2", "3"}, {"3", "9"}, {"5", "6"}, {"8", "9"})
                    is_shimmer_pair = len(s_old) == len(s_new) and all(
                        (a == b) or ({a, b} in shimmer_pairs) for a, b in zip(s_old, s_new)
                    )
                    need = 4 if is_shimmer_pair else 3
                if list(self._wind_hist).count(cur) >= need:
                    self.stable_wind = cur

        if self.stable_wind is not None:
            det.wind_dir, det.wind_mag = self.stable_wind
        return det
