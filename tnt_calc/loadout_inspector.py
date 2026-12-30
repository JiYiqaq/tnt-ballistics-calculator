# -*- coding: utf-8 -*-
"""Pre-battle bag/equipment/talisman/weapon visual inspector and auto-equipper.

Handles all three user-mandated pre-farm verifications inside `我的背包` (zero OpenCV/Pillow dependency):
1. `forbidden_blood_chalice`: verifies/equips `禁忌血杯` (扣血宝物) in bottom-left talisman slot `(0.194, 0.695)`.
2. `handheld_weapon`: taps weapon slot `(0.312, 0.695)` to verify `武器类型: 手持类` (required for 神枪手);
   if empty or non-handheld (e.g. 投掷类), scans `武器` tab and equips the first handheld weapon.
3. Server-specific drop equipments (`monocle_lens` = `探索镜片` on all servers; `azure_star` = `蔚蓝之星` on Q7;
   plus arbitrary custom template rules registered for future private servers).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from .adb_driver import AdbDriver
from .auto_match_recorder import record_prebattle_event
from .profiles import get_app_dir, get_resource_path, get_user_data_dir
from .server_registry import EquipmentRule, ServerManifest

# Calibrated 1920x1080 normalized centers of the 6x6 item grid inside `我的背包`
BAG_GRID_COLS: Tuple[float, ...] = (0.5109, 0.5698, 0.6289, 0.6880, 0.7471, 0.8063)
BAG_GRID_ROWS: Tuple[float, ...] = (0.2661, 0.3710, 0.4759, 0.5808, 0.6857, 0.7907)

# `我的背包` tabs, paper-doll slots, pagination, and safe controls
BAG_HEADER_DISMISS_XY: Tuple[float, float] = (0.350, 0.072)  # Top title bar: never covered by tooltip buttons!
BAG_CLOSE_X_XY: Tuple[float, float] = (0.816, 0.071)
BAG_TAB_ALL_XY: Tuple[float, float] = (0.518, 0.130)
BAG_TAB_WEAPON_XY: Tuple[float, float] = (0.571, 0.130)
BAG_TAB_TALISMAN_XY: Tuple[float, float] = (0.624, 0.130)
BAG_TAB_COSTUME_XY: Tuple[float, float] = (0.676, 0.130)
BAG_PAGE_PREV_XY: Tuple[float, float] = (0.597, 0.910)
BAG_PAGE_NEXT_XY: Tuple[float, float] = (0.723, 0.910)

SLOT_HEAD_XY: Tuple[float, float] = (0.194, 0.273)      # 头部（挂机脱下）
SLOT_TOP_XY: Tuple[float, float] = (0.194, 0.377)       # 上身（挂机脱下）
SLOT_BOTTOM_XY: Tuple[float, float] = (0.194, 0.481)    # 下身（挂机脱下）
SLOT_RING_XY: Tuple[float, float] = (0.194, 0.585)      # 戒指（挂机脱下）
SLOT_TALISMAN_XY: Tuple[float, float] = (0.194, 0.695)  # 宝物：禁忌血杯
SLOT_WEAPON_XY: Tuple[float, float] = (0.312, 0.695)    # 武器：手持类
SLOT_FACE_XY: Tuple[float, float] = (0.431, 0.273)      # 五官：仅留蔚蓝之星，否则脱下
SLOT_EYEWEAR_XY: Tuple[float, float] = (0.431, 0.377)   # 面饰：仅留探索镜片，否则脱下
SLOT_WINGS_XY: Tuple[float, float] = (0.431, 0.481)     # 翅膀（挂机脱下）
SLOT_NECKLACE_XY: Tuple[float, float] = (0.431, 0.585)  # 项链（挂机脱下）

STRIP_ALWAYS_SLOTS: Tuple[Tuple[str, Tuple[float, float]], ...] = (
    ("头部", SLOT_HEAD_XY),
    ("上身", SLOT_TOP_XY),
    ("下身", SLOT_BOTTOM_XY),
    ("戒指", SLOT_RING_XY),
    ("翅膀", SLOT_WINGS_XY),
    ("项链", SLOT_NECKLACE_XY),
)

_TEMPLATE_CACHE: Dict[str, np.ndarray] = {}


@dataclass
class LoadoutCheckItemResult:
    key: str
    label: str
    satisfied: bool
    action_taken: str  # "already_equipped" | "auto_equipped" | "missing_in_bag" | "bag_open_failed"


@dataclass
class LoadoutInspectionReport:
    results: List[LoadoutCheckItemResult] = field(default_factory=list)
    bag_opened: bool = False
    blocked_on_login: bool = False
    stripped_slots: List[str] = field(default_factory=list)

    @property
    def all_satisfied(self) -> bool:
        return all(r.satisfied for r in self.results)

    @property
    def missing_labels(self) -> List[str]:
        return [r.label for r in self.results if not r.satisfied]


def load_template_rgb(rel_or_abs: str) -> Optional[np.ndarray]:
    """Load an RGB888 uint8 `(H, W, 3)` template PNG from disk/bundle with in-memory caching."""
    if not rel_or_abs:
        return None
    if rel_or_abs in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[rel_or_abs]

    p = Path(rel_or_abs)
    candidates = (
        [p]
        if p.is_absolute()
        else [get_user_data_dir() / rel_or_abs, get_app_dir() / rel_or_abs, get_resource_path(rel_or_abs)]
    )
    chosen: Optional[Path] = None
    for c in candidates:
        if c.is_file():
            chosen = c
            break
    if chosen is None:
        return None

    qi = QImage(str(chosen))
    if qi.isNull():
        return None
    qi = qi.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
    arr = np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()
    _TEMPLATE_CACHE[rel_or_abs] = arr
    return arr


def _resize_rgb(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Pure-NumPy anti-aliased RGB uint8 resize (thread-safe: zero Qt/QImage calls)."""
    h, w, _ = arr.shape
    tw = max(4, int(new_w))
    th = max(4, int(new_h))
    if tw == w and th == h:
        return arr
    from .vision import _resize_rgb as _np_resize_rgb

    f32 = arr.astype(np.float32, copy=False)
    resized = _np_resize_rgb(f32, th, tw)
    return np.ascontiguousarray(np.clip(np.rint(resized), 0.0, 255.0).astype(np.uint8))


def _next_fast_fft_len(n: int) -> int:
    """Return smallest 5-smooth integer `>= n` (`2^a * 3^b * 5^c`) for fast `rfft2`."""
    if n <= 1:
        return 1
    best = n * 2
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            rem = (n + p35 - 1) // p35
            p2 = 1 << (rem - 1).bit_length() if rem > 1 else 1
            cand = p35 * p2
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def match_template_ncc(
    frame_u8: np.ndarray,
    tpl_u8: Optional[np.ndarray],
    *,
    roi_norm: Optional[Tuple[float, float, float, float]] = None,
    ref_height: int = 1080,
) -> Optional[Tuple[float, float, float]]:
    """Exact resolution-adaptive multi-channel Normalized Cross-Correlation (`NCC`) via FFT + 2D integral image.

    Runs in ~1–4 ms per ROI with O(H*W) memory (zero 5D sliding-window allocation).
    Returns `(center_rx, center_ry, ncc_score)` in `[0..1]`, or `None` if ROI is smaller than template.
    """
    if frame_u8 is None or tpl_u8 is None or frame_u8.ndim != 3 or tpl_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None

    scale = H / float(ref_height)
    if abs(scale - 1.0) > 0.03:
        tw = max(6, int(round(tpl_u8.shape[1] * scale)))
        th = max(6, int(round(tpl_u8.shape[0] * scale)))
        tpl = _resize_rgb(tpl_u8, tw, th)
    else:
        tpl = tpl_u8

    th, tw, _ = tpl.shape
    if roi_norm is not None:
        x1 = max(0, int(round(roi_norm[0] * W)))
        y1 = max(0, int(round(roi_norm[1] * H)))
        x2 = min(W, int(round(roi_norm[2] * W)))
        y2 = min(H, int(round(roi_norm[3] * H)))
    else:
        x1, y1, x2, y2 = 0, 0, W, H

    sub = frame_u8[y1:y2, x1:x2]
    sh, sw, _ = sub.shape
    if sh < th or sw < tw:
        return None

    t64 = tpl.astype(np.float64)
    t_zm = (t64 - t64.mean()).astype(np.float32)
    t_norm = float(np.sqrt(np.sum(t_zm.astype(np.float64) ** 2)))
    if t_norm < 1e-3:
        return (round((x1 + tw * 0.5) / W, 4), round((y1 + th * 0.5) / H, 4), 0.0)

    sub_f32 = sub.astype(np.float32)
    oh, ow = sh - th + 1, sw - tw + 1
    n_elem = float(th * tw * 3)

    # 1. Exact numerator via 2D real FFT cross-correlation across RGB channels
    fh = _next_fast_fft_len(sh)
    fw = _next_fast_fft_len(sw)
    f_sub = np.fft.rfft2(sub_f32, s=(fh, fw), axes=(0, 1))
    f_tpl = np.fft.rfft2(t_zm[::-1, ::-1, :], s=(fh, fw), axes=(0, 1))
    conv = np.fft.irfft2(np.sum(f_sub * f_tpl, axis=2), s=(fh, fw))
    num = conv[th - 1 : th - 1 + oh, tw - 1 : tw - 1 + ow].astype(np.float64)

    # 2. Exact denominator via float64 2D Summed-Area Tables (integral images)
    sub_f64 = sub.astype(np.float64)
    pix_sum = sub_f64.sum(axis=2)
    pix_sq = (sub_f64 * sub_f64).sum(axis=2)

    ii_s = np.pad(pix_sum, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ii_sq = np.pad(pix_sq, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    win_sum = ii_s[th : th + oh, tw : tw + ow] - ii_s[:oh, tw : tw + ow] - ii_s[th : th + oh, :ow] + ii_s[:oh, :ow]
    win_sq = ii_sq[th : th + oh, tw : tw + ow] - ii_sq[:oh, tw : tw + ow] - ii_sq[th : th + oh, :ow] + ii_sq[:oh, :ow]
    w_var_sum = win_sq - (win_sum * win_sum) / n_elem

    # Reject flat / uniform background patches (std < 5.0 gray levels)
    min_var_sum = 25.0 * n_elem
    valid = w_var_sum >= min_var_sum
    if not np.any(valid):
        return (round((x1 + tw * 0.5) / W, 4), round((y1 + th * 0.5) / H, 4), 0.0)

    scores = np.where(valid, num / (np.sqrt(np.maximum(w_var_sum, min_var_sum)) * t_norm), -1.0)
    idx = int(np.argmax(scores))
    best_y, best_x = divmod(idx, ow)
    best_sc = float(scores[best_y, best_x])

    cx_norm = (x1 + best_x + tw * 0.5) / float(W)
    cy_norm = (y1 + best_y + th * 0.5) / float(H)
    return (round(cx_norm, 4), round(cy_norm, 4), round(best_sc, 4))


def detect_startup_crash_report_screen(frame_u8: np.ndarray) -> Optional[Tuple[float, float]]:
    """Detect Q-Seven's post-crash `ExitReportActivity` (`TNT · 启动检查`) screen.

    When `TNT Q-Seven` exits abnormally (native crash), relaunching `ExitReportActivity` pauses
    on a dark-navy (`#101C2C`) diagnostic log screen with 3 symmetrical bottom gray Material
    buttons: `[保存报告] [复制报告] [继续进入游戏]`.

    Uses a dynamic vertical scan (`y ∈ [0.83, 1.00]`) so the detector adapts cleanly across
    720p/1080p/1440p resolutions and 160–480 Android DPI settings, returning the normalized
    `(cx, cy)` center of the rightmost `继续进入游戏` button (or `None` if not on this screen).
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None

    def _is_navy(roi: np.ndarray) -> np.ndarray:
        r = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        b = roi[:, :, 2].astype(np.int16)
        return (r >= 4) & (r <= 42) & (g >= 14) & (g <= 54) & (b >= 26) & (b <= 76) & ((b - r) >= 10)

    # Fast-reject (<0.1ms on regular game screens): clean dark-navy top-right + uniform dark-navy upper body
    top_right = frame_u8[int(H * 0.02) : int(H * 0.25) : 2, int(W * 0.60) : int(W * 0.96) : 2]
    if float(_is_navy(top_right).mean()) < 0.80:
        return None
    upper = frame_u8[int(H * 0.04) : int(H * 0.84) : 4, ::4]
    if float(_is_navy(upper).mean()) < 0.58:
        return None

    # Locate the horizontal 3-button neutral-gray strip dynamically inside the bottom 17% of the screen
    band_y0 = int(H * 0.83)
    band = frame_u8[band_y0:H, :]
    br = band[:, :, 0].astype(np.int16)
    bg = band[:, :, 1].astype(np.int16)
    bb = band[:, :, 2].astype(np.int16)
    gray_m = (
        (br >= 58) & (br <= 138)
        & (bg >= 58) & (bg <= 138)
        & (bb >= 58) & (bb <= 144)
        & (np.abs(br - bb) <= 22)
        & (np.abs(br - bg) <= 18)
    )
    white_m = (br >= 165) & (bg >= 165) & (bb >= 165) & (np.abs(br - bb) <= 26)
    gw_m = gray_m | white_m

    row_frac = gw_m[:, int(W * 0.03) : int(W * 0.97)].mean(axis=1)
    best_r0, best_r1 = -1, -1
    cur_r0 = -1
    for i, val in enumerate(row_frac):
        if val >= 0.78:
            if cur_r0 < 0:
                cur_r0 = i
        elif cur_r0 >= 0:
            if (i - 1 - cur_r0) > (best_r1 - best_r0):
                best_r0, best_r1 = cur_r0, i - 1
            cur_r0 = -1
    if cur_r0 >= 0 and (len(row_frac) - 1 - cur_r0) > (best_r1 - best_r0):
        best_r0, best_r1 = cur_r0, len(row_frac) - 1
    if best_r0 < 0:
        return None

    btn_h = best_r1 - best_r0 + 1
    if btn_h < max(6, int(H * 0.025)) or btn_h > int(H * 0.125):
        return None

    y0 = band_y0 + best_r0
    y1 = band_y0 + best_r1 + 1
    pad = max(1, btn_h // 8)
    iy0, iy1 = best_r0 + pad, best_r1 + 1 - pad
    if iy1 <= iy0:
        iy0, iy1 = best_r0, best_r1 + 1

    # Verify all 3 equal-width gray buttons ([保存报告] | [复制报告] | [继续进入游戏])
    for bx0, bx1 in ((0.030, 0.322), (0.355, 0.645), (0.678, 0.970)):
        c0, c1 = int(W * bx0), int(W * bx1)
        if float(gray_m[iy0:iy1, c0:c1].mean()) < 0.68 or float(gw_m[iy0:iy1, c0:c1].mean()) < 0.84:
            return None

    # Verify the two narrow dark-navy gaps between buttons (~1/3 and ~2/3 across screen)
    min_gap_cols = max(2, int(W * 0.002))
    for gx0, gx1 in ((0.326, 0.350), (0.650, 0.674)):
        g_roi = band[iy0:iy1, int(W * gx0) : int(W * gx1)]
        col_navy = _is_navy(g_roi).mean(axis=0)
        if int((col_navy >= 0.65).sum()) < min_gap_cols:
            return None

    # Verify dark-navy padding strip underneath the 3 buttons
    if y1 + 3 < H:
        bm0 = min(H - 2, y1 + max(2, int(H * 0.004)))
        bm1 = min(H, y1 + max(4, int(H * 0.028)))
        if bm1 > bm0:
            bot_margin = frame_u8[bm0:bm1, int(W * 0.05) : int(W * 0.95)]
            if float(_is_navy(bot_margin).mean()) < 0.75:
                return None

    # Return exact detected center of the rightmost '继续进入游戏' button
    right_x0 = int(W * 0.66)
    right_col_gw = gw_m[iy0:iy1, right_x0:].mean(axis=0)
    r_xs = np.where(right_col_gw >= 0.60)[0]
    if len(r_xs) >= 10:
        cx_norm = (right_x0 + float(r_xs[0] + r_xs[-1]) * 0.5) / float(W)
    else:
        cx_norm = 0.824
    cy_norm = ((y0 + y1) * 0.5) / float(H)
    cx_norm = float(np.clip(cx_norm, 0.74, 0.90))
    cy_norm = float(np.clip(cy_norm, 0.85, 0.97))
    return (round(cx_norm, 4), round(cy_norm, 4))


def detect_login_or_splash_screen(frame_u8: np.ndarray) -> str:
    """Detect `'exit_report'`, `'login_form'`, `'splash_gate'`, or `'none'` across TNT servers."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return "none"
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return "none"

    # 0. Post-crash startup check screen ('TNT · 启动检查' -> '继续进入游戏')
    if detect_startup_crash_report_screen(frame_u8) is not None:
        return "exit_report"

    # 1. Login Form: centered login button at (0.36..0.64, 0.644..0.708)
    btn = frame_u8[int(H * 0.646) : int(H * 0.706), int(W * 0.365) : int(W * 0.635)]
    br, bg, bb = btn[:, :, 0].astype(np.int16), btn[:, :, 1].astype(np.int16), btn[:, :, 2].astype(np.int16)
    # Q-Seven warm gold button: R ~ 190..242, G ~ 150..215, B ~ 85..155, R > B + 55
    gold_btn = float(((br > 175) & (bg > 135) & (bb > 65) & (bb < 175) & ((br - bb) > 50)).mean())
    # Not-TNT lime-green button: G ~ 170..225, R ~ 110..165, B < 75, G > B + 110
    green_btn = float(((bg > 165) & (br > 95) & (br < 175) & (bb < 85) & ((bg - bb) > 100)).mean())

    if gold_btn >= 0.55:
        card_top = frame_u8[int(H * 0.34) : int(H * 0.45), int(W * 0.36) : int(W * 0.64)]
        dark_card = float(((card_top[:, :, 0] < 30) & (card_top[:, :, 1] < 38) & (card_top[:, :, 2] < 48)).mean())
        if dark_card >= 0.60:
            return "login_form"

    if green_btn >= 0.55:
        ubox = frame_u8[int(H * 0.475) : int(H * 0.532), int(W * 0.37) : int(W * 0.63)]
        light_box = float(((ubox[:, :, 0] > 155) & (ubox[:, :, 1] > 170) & (ubox[:, :, 2] > 190)).mean())
        if light_box >= 0.50:
            return "login_form"

    # 2. Splash Gate ('开始游戏' bottom-center button at x=0.415..0.613, y=0.805..0.935)
    sp = frame_u8[int(H * 0.805) : int(H * 0.935), int(W * 0.415) : int(W * 0.613)]
    sr, sg, sb = sp[:, :, 0].astype(np.int16), sp[:, :, 1].astype(np.int16), sp[:, :, 2].astype(np.int16)
    # Not-TNT bright cyan-blue metallic button with yellow '开始游戏' lettering
    cyan_btn = float(((sb > 185) & (sg > 115) & ((sb - sr) > 70)).mean())
    yellow_txt = float(((sr > 205) & (sg > 165) & (sb < 95)).mean())
    if cyan_btn >= 0.26 and yellow_txt >= 0.015:
        return "splash_gate"

    # Q-Seven dark navy button framed by thin golden border + warm cream-gold '开始游戏' lettering
    # Live 1080p calibration: `sp_dark≈0.76`, `sp_gold_warm≈0.091` (vs LDPlayer desktop `0.016`, loading `0.000`).
    # Keep `sp_gold_rim` fallback (`>= 0.018`) for synthetic thin-border test frames.
    sp_dark = float(((sr < 32) & (sg < 42) & (sb < 55)).mean())
    sp_gold_warm = float(((sr > 140) & (sg > 120) & (sb < 195) & ((sr - sb) > 25)).mean())
    sp_gold_rim = float(((sr > 155) & (sg > 125) & (sb < 120) & ((sr - sb) > 45)).mean())
    mid_check = frame_u8[int(H * 0.64) : int(H * 0.72), int(W * 0.38) : int(W * 0.62)]
    no_login_btn = float(mid_check.mean()) < 48.0
    if (
        sp_dark >= 0.62
        and ((0.030 <= sp_gold_warm <= 0.25) or (0.018 <= sp_gold_rim <= 0.16))
        and no_login_btn
    ):
        return "splash_gate"

    return "none"


def is_bag_open(frame_u8: np.ndarray) -> bool:
    """Return True if `我的背包` modal is currently open."""
    tpl = load_template_rgb("assets/templates/common/hdr_my_bag.png")
    hit = match_template_ncc(frame_u8, tpl, roi_norm=(0.13, 0.03, 0.32, 0.12))
    return hit is not None and hit[2] >= 0.70


def is_bag_content_ready(frame_u8: np.ndarray) -> bool:
    """Return True once `我的背包`'s interior (category tabs, paper-doll slots, and 6x6 grid) has rendered.

    TNT renders the outer `我的背包` title header (`hdr_my_bag`) immediately over a blank translucent
    dark-navy loading shell (`max <= 85`, zero bright pixels) while fetching character equipment and
    inventory asynchronously from the server (`~0.4–1.5s`, slower right after cold login). Checking
    only `is_bag_open()` causes `_strip_non_essential_costumes()` to see all 6 costume slots as empty!
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return False
    # Real TNT loaded bag always renders the bright cyan category tab strip (`全部/武器/宝物/装扮/其他`, ~0.66)
    tabs = frame_u8[int(H * 0.110) : int(H * 0.155), int(W * 0.490) : int(W * 0.760)]
    if float((tabs.max(axis=2) >= 135).mean()) >= 0.20:
        return True
    # Fallback for minimal synthetic unit-test bag canvases that render slots/items without the top tab bar
    inner = frame_u8[int(H * 0.220) : int(H * 0.850), int(W * 0.170) : int(W * 0.840)]
    return float((inner.max(axis=2) >= 135).mean()) >= 0.002


def find_dock_bag_button(frame_u8: np.ndarray) -> Optional[Tuple[float, float]]:
    """Locate the `背包` icon anywhere along the bottom dock across Main City, Game Hall, and Waiting Room.

    TNT uses two distinct artwork sprites depending on scene:
    - `dock_bag_btn.png`: HD remastered leather backpack on Main City's 10-icon stone dock (`x≈0.615`).
    - `room_dock_bag_btn.png`: Classic canvas rucksack on Waiting Room / Hall 7-icon dock (`x≈0.758`).
    """
    best_hit: Optional[Tuple[float, float, float]] = None
    for rel in (
        "assets/templates/common/dock_bag_btn.png",
        "assets/templates/common/room_dock_bag_btn.png",
    ):
        tpl = load_template_rgb(rel)
        hit = match_template_ncc(frame_u8, tpl, roi_norm=(0.42, 0.87, 0.96, 0.998))
        if hit is not None and hit[2] >= 0.66 and (best_hit is None or hit[2] > best_hit[2]):
            best_hit = hit
    return (best_hit[0], best_hit[1]) if best_hit is not None else None


def _is_room_or_hall_dock_screen(frame_u8: np.ndarray) -> bool:
    """Detect Waiting Room / Room-List / Game-Hall screens that use the right-shifted 7-icon dock."""
    from .hud_detectors import detect_room_matching_countdown, detect_start_game_button
    from .vision import MINIMAP_ROI, SCENE_ROOM, WIND_ROI, classify_game_scene

    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    if detect_login_or_splash_screen(frame_u8) != "none":
        return False
    if detect_start_game_button(frame_u8)[0] or detect_room_matching_countdown(frame_u8)[0]:
        return True
    tpl_rlist = load_template_rgb("assets/templates/common/btn_create_room.png")
    hit_rlist = match_template_ncc(frame_u8, tpl_rlist, roi_norm=(0.55, 0.75, 0.66, 0.82))
    if hit_rlist is not None and hit_rlist[2] >= 0.80:
        return True
    tpl_hall = load_template_rgb("assets/templates/common/hall_arena_mode_hdr.png")
    hit_hall = match_template_ncc(frame_u8, tpl_hall, roi_norm=(0.20, 0.22, 0.40, 0.35))
    if hit_hall is not None and hit_hall[2] >= 0.70:
        return True
    H, W, _ = frame_u8.shape
    if H >= 120 and W >= 200:
        step = max(1, int(round(H / 225.0)))
        small = frame_u8[::step, ::step, :].astype(np.float32) / 255.0
        mm_rgb = frame_u8[
            int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
            int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
        ].astype(np.float32) / 255.0
        wind_rgb = frame_u8[
            int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
            int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
        ].astype(np.float32) / 255.0
        sc = classify_game_scene(small, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
        if sc.scene == SCENE_ROOM and (sc.cues.get("rm_slot", 0.0) > 0.0 or sc.cues.get("rm_wi", 0.0) > 0.0):
            return True
    return False


def _is_cell_occupied(frame_u8: np.ndarray, rx: float, ry: float) -> bool:
    """Fast O(1) check whether a bag grid cell contains an item rather than empty dark-navy background."""
    H, W, _ = frame_u8.shape
    hw = max(6, int(round(W * 0.016)))
    hh = max(6, int(round(H * 0.025)))
    cx, cy = int(round(rx * W)), int(round(ry * H))
    patch = frame_u8[max(0, cy - hh) : min(H, cy + hh), max(0, cx - hw) : min(W, cx + hw)]
    if patch.size == 0:
        return False
    return float(patch.mean()) > 29.0 or float(patch.std()) > 16.0


def _is_paperdoll_slot_occupied(frame_u8: np.ndarray, rx: float, ry: float) -> bool:
    """Distinguish an occupied paper-doll equipment slot from an empty placeholder slot (`头部`/`上身`/etc.).

    Empirically verified across 1080p frames:
    - Empty paper-doll slots (dark-navy frame + desaturated gray text) have `vivid == 0.000` and `mean <= 43.2`.
    - Occupied slots (even darkest black hair/pants with rarity glow) have `vivid >= 0.306` and `mean >= 67.9`.
    """
    H, W, _ = frame_u8.shape
    hw = max(8, int(round(W * 0.022)))
    hh = max(8, int(round(H * 0.036)))
    cx, cy = int(round(rx * W)), int(round(ry * H))
    patch = frame_u8[max(0, cy - hh) : min(H, cy + hh), max(0, cx - hw) : min(W, cx + hw)]
    if patch.size == 0:
        return False
    r = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    b = patch[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    vivid = float((((mx - mn) >= 55) & (mx >= 90)).mean())
    return vivid >= 0.08 or float(patch.mean()) >= 56.0


class LoadoutInspector:
    """Automated visual inspector & equipper for pre-battle talisman, handheld weapon, and drop gear."""

    # Rules strictly tied to Sniper + Self-Damage quota farming (skipped in True Ballistic AI mode!)
    _SNIPER_SELF_DAMAGE_ONLY_KEYS = frozenset({"forbidden_blood_chalice", "handheld_weapon"})

    @classmethod
    def effective_rules_for_combat_mode(
        cls,
        rules: List[EquipmentRule],
        combat_mode: str = "sniper_farm",
        *,
        use_sniper_skill: bool = True,
        afk_turn_action: str = "self_damage",
    ) -> List[EquipmentRule]:
        if combat_mode == "ballistic_ai":
            # Active PvP combat is strictly for WINNING: never open the bag to equip self-harm chalice
            # or low-stat daily drop items (探索镜片 / 蔚蓝之星)!
            return []
        out: List[EquipmentRule] = []
        for r in rules:
            if not r.enabled:
                continue
            if r.key == "handheld_weapon" and not use_sniper_skill:
                continue
            if r.key == "forbidden_blood_chalice" and afk_turn_action != "self_damage":
                continue
            out.append(r)
        return out

    def __init__(
        self,
        driver: AdbDriver,
        manifest: ServerManifest,
        *,
        combat_mode: str = "sniper_farm",
        use_sniper_skill: bool = True,
        afk_turn_action: str = "self_damage",
        debug_dir: Optional[Path] = None,
        stop_event: Optional[threading.Event] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
        step_delay_s: float = 0.55,
    ) -> None:
        self.driver = driver
        self.manifest = manifest
        self.combat_mode = combat_mode
        self.use_sniper_skill = bool(use_sniper_skill)
        self.afk_turn_action = str(afk_turn_action or "self_damage")
        self._debug_dir = debug_dir
        self._stop_event = stop_event
        self._on_log = on_log
        self._on_frame = on_frame
        self._step_delay_s = max(0.01, float(step_delay_s))
        self._blocked_on_login = False

    def _cancelled(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _sleep(self, sec: float) -> bool:
        if self._stop_event is not None:
            return not self._stop_event.wait(max(0.0, sec))
        time.sleep(max(0.0, sec))
        return True

    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            self._on_log(msg)

    def _grab(self) -> Optional[np.ndarray]:
        f = self.driver.capture_frame()
        if f is not None and self._on_frame is not None:
            try:
                self._on_frame(f)
            except Exception:
                pass
        return f

    def _tap_and_wait(self, rx: float, ry: float, wait_s: Optional[float] = None) -> Optional[np.ndarray]:
        if self._cancelled():
            return None
        self.driver.tap_norm(rx, ry)
        if not self._sleep(self._step_delay_s if wait_s is None else wait_s):
            return None
        return self._grab()

    def _dismiss_tooltip(self) -> Optional[np.ndarray]:
        return self._tap_and_wait(*BAG_HEADER_DISMISS_XY, wait_s=self._step_delay_s * 0.7)

    def _tap_equip_in_open_tooltip(self, frame_u8: np.ndarray) -> bool:
        btn_tpl = load_template_rgb("assets/templates/common/btn_tooltip_equip.png")
        hit = match_template_ncc(frame_u8, btn_tpl, roi_norm=(0.00, 0.22, 0.98, 0.98))
        if hit is not None and hit[2] >= 0.68:
            self._tap_and_wait(hit[0], hit[1])
            return True
        return False

    def _tap_unequip_in_open_tooltip(self, frame_u8: np.ndarray) -> bool:
        btn_tpl = load_template_rgb("assets/templates/common/btn_tooltip_unequip.png")
        hit = match_template_ncc(frame_u8, btn_tpl, roi_norm=(0.00, 0.22, 0.98, 0.98))
        if hit is not None and hit[2] >= 0.72:
            self._tap_and_wait(hit[0], hit[1])
            return True
        return False

    def _unequip_paperdoll_slot(
        self,
        frame: np.ndarray,
        slot_name: str,
        xy: Tuple[float, float],
        *,
        stripped_out: Optional[List[str]] = None,
    ) -> Tuple[bool, np.ndarray]:
        """Strip one occupied paper-doll costume slot via tap -> `脱卸` (0 taps if already bare)."""
        if not _is_paperdoll_slot_occupied(frame, *xy):
            return (False, frame)
        f_tip = self._tap_and_wait(*xy)
        if f_tip is None:
            return (False, frame)
        if self._tap_unequip_in_open_tooltip(f_tip):
            self._log(f"✓ 挂机轻装降血：已脱下【{slot_name}】装扮")
            if stripped_out is not None and slot_name not in stripped_out:
                stripped_out.append(slot_name)
            f_after = self._grab()
            if f_after is not None and _is_paperdoll_slot_occupied(f_after, *xy):
                # Allow brief server/UI sync round-trip after tapping `脱卸`
                if self._sleep(min(0.45, max(0.01, self._step_delay_s * 0.8))):
                    f_retry = self._grab()
                    if f_retry is not None:
                        f_after = f_retry
            return (True, f_after if f_after is not None else frame)
        self._log(f"⚠ 【{slot_name}】槽检测到装扮但未找到【脱卸】按钮，已跳过")
        record_prebattle_event(
            self._debug_dir,
            tag=f"bag_unequip_miss_{slot_name}",
            detail=f"未找到【{slot_name}】脱卸按钮",
            frame=f_tip,
        )
        f_clean = self._dismiss_tooltip()
        return (False, f_clean if f_clean is not None else frame)

    def _strip_non_essential_costumes(
        self,
        frame: np.ndarray,
        active_rule_keys: set[str],
        stripped_out: List[str],
    ) -> np.ndarray:
        """During AFK farming (`sniper_farm`), strip all 6 non-essential costume slots (`头部/上身/下身/戒指/翅膀/项链`),
        plus `五官` / `面饰` whenever this server doesn't require `蔚蓝之星` / `探索镜片`, lowering HP for faster self-damage.
        Bottom row (`禁忌血杯`, `武器`, `宠物`) is NEVER touched.
        """
        slots_to_strip: List[Tuple[str, Tuple[float, float]]] = list(STRIP_ALWAYS_SLOTS)
        if "azure_star" not in active_rule_keys:
            slots_to_strip.append(("五官", SLOT_FACE_XY))
        if "monocle_lens" not in active_rule_keys:
            slots_to_strip.append(("面饰", SLOT_EYEWEAR_XY))

        before_cnt = len(stripped_out)
        cur = frame
        for slot_name, xy in slots_to_strip:
            if self._cancelled():
                break
            _, cur = self._unequip_paperdoll_slot(cur, slot_name, xy, stripped_out=stripped_out)
        if not self._cancelled() and len(stripped_out) == before_cnt:
            self._log("✓ 挂机轻装核对：常规装扮槽均已清空")
        return cur

    @staticmethod
    def _paperdoll_slots_changed(f_prev: np.ndarray, f_next: np.ndarray) -> bool:
        """Detect whether any of the 8 static paper-doll costume slots changed between two frames
        (ignores animated sparkles/bubbles in the center character preview).
        """
        if f_prev.shape != f_next.shape:
            return True
        H, W, _ = f_prev.shape
        hw = max(8, int(round(W * 0.022)))
        hh = max(8, int(round(H * 0.036)))
        for _, (rx, ry) in STRIP_ALWAYS_SLOTS + (("五官", SLOT_FACE_XY), ("面饰", SLOT_EYEWEAR_XY)):
            cx, cy = int(round(rx * W)), int(round(ry * H))
            p1 = f_prev[max(0, cy - hh) : min(H, cy + hh), max(0, cx - hw) : min(W, cx + hw)]
            p2 = f_next[max(0, cy - hh) : min(H, cy + hh), max(0, cx - hw) : min(W, cx + hw)]
            if p1.size == 0 or p2.size == 0:
                continue
            if abs(float(p1.mean()) - float(p2.mean())) > 6.0:
                return True
        return False

    def _wait_bag_content_ready(self, frame: np.ndarray) -> np.ndarray:
        """Wait until `我的背包` transitions from its Stage-1 blank dark-navy loading shell to a fully
        populated paper-doll & grid, then confirm the 8 paper-doll slots have settled.
        """
        poll_s = min(0.40, max(0.01, self._step_delay_s * 0.7))
        logged_wait = False
        cur = frame
        for _ in range(12):
            if self._cancelled() or is_bag_content_ready(cur):
                break
            if not logged_wait:
                self._log("检测到【我的背包】窗口刚打开，等待装扮与物品数据加载...")
                logged_wait = True
            if not self._sleep(poll_s):
                return cur
            f_next = self._grab()
            if f_next is not None:
                cur = f_next

        # Brief settle check so icons that pop in right after the tab strip finishes are never missed
        settle_s = min(0.35, max(0.01, self._step_delay_s * 0.6))
        for _ in range(2):
            if self._cancelled() or not self._sleep(settle_s):
                break
            f_settle = self._grab()
            if f_settle is None:
                break
            changed = self._paperdoll_slots_changed(cur, f_settle)
            cur = f_settle
            if not changed:
                break
        return cur

    @staticmethod
    def _bag_grid_unchanged(f_prev: np.ndarray, f_next: np.ndarray) -> bool:
        """Compare only the static right-side 6x6 bag grid + page bar so animated character sparkles
        on the left never spoof page changes, while even a single 1-item page change is reliably detected.
        """
        if f_prev.shape != f_next.shape:
            return False
        H, W, _ = f_prev.shape
        g1 = f_prev[int(H * 0.20) : int(H * 0.93), int(W * 0.47) : int(W * 0.85)].astype(np.int16)
        g2 = f_next[int(H * 0.20) : int(H * 0.93), int(W * 0.47) : int(W * 0.85)].astype(np.int16)
        changed_frac = float((np.abs(g1 - g2).max(axis=2) > 16).mean())
        return changed_frac < 0.0015

    def ensure_bag_open(self) -> Optional[np.ndarray]:
        from .daily_rewards import (
            SIGNIN_CLOSE_X_XY,
            detect_reward_confirm_button,
            detect_signin_book_open,
        )
        from .hud_detectors import detect_room_matching_countdown

        self._blocked_on_login = False
        frame = self._grab()
        if frame is None:
            return None
        ls0 = detect_login_or_splash_screen(frame)
        if ls0 != "none":
            self._blocked_on_login = True
            self._log(f"⚠ 当前停留在开屏/登录界面 ({ls0})，尚未登录进服，取消打开【我的背包】")
            return None
        if is_bag_open(frame):
            frame = self._wait_bag_content_ready(frame)
            f_clean = self._dismiss_tooltip()
            return f_clean if f_clean is not None else frame

        nav = self.manifest.nav_layout
        close_signin_xy = getattr(nav, "signin_close_x_xy", SIGNIN_CLOSE_X_XY)
        city_bag_xy = nav.dock_bag_xy
        room_bag_xy = getattr(nav, "room_dock_bag_xy", (0.755, 0.945))

        for attempt in range(4):
            ls_cur = detect_login_or_splash_screen(frame)
            if ls_cur != "none":
                self._blocked_on_login = True
                self._log(f"⚠ 检测到画面停留在开屏/登录界面 ({ls_cur})，停止尝试打开【我的背包】")
                return None
            # If the waiting room is actively counting down matchmaking, cancel it first so `背包` responds!
            if detect_room_matching_countdown(frame)[0]:
                self._log("开背包前先取消房间匹配倒计时...")
                f_cancel = self._tap_and_wait(0.892, 0.665)
                if f_cancel is not None:
                    frame = f_cancel

            # Clear any leftover `签到奖励` confirm modal or open `签到本` dialog before tapping bottom `背包`!
            pop_xy = detect_reward_confirm_button(frame)
            if pop_xy is not None:
                self._log(f"开背包前先关闭阻塞弹窗 ({pop_xy[0]:.3f}, {pop_xy[1]:.3f})...")
                f_pop = self._tap_and_wait(pop_xy[0], pop_xy[1])
                if f_pop is not None:
                    frame = f_pop
            if detect_signin_book_open(frame):
                self._log("开背包前先关闭未退出的【签到本】窗口...")
                f_cls = self._tap_and_wait(*close_signin_xy)
                if f_cls is not None:
                    frame = f_cls

            detected_xy = find_dock_bag_button(frame)
            if detected_xy is not None:
                bag_xy = detected_xy
            else:
                in_room_or_hall = _is_room_or_hall_dock_screen(frame)
                primary_xy = room_bag_xy if in_room_or_hall else city_bag_xy
                secondary_xy = city_bag_xy if in_room_or_hall else room_bag_xy
                bag_xy = primary_xy if (attempt % 2 == 0) else secondary_xy

            self._log(f"正在打开【我的背包】进行战前装备核对 ({bag_xy[0]:.3f}, {bag_xy[1]:.3f})...")
            f2 = self._tap_and_wait(bag_xy[0], bag_xy[1], wait_s=max(self._step_delay_s * 1.4, 0.02))
            if f2 is not None:
                frame = f2
                if is_bag_open(frame):
                    return self._wait_bag_content_ready(frame)
        return None

    def close_bag(self) -> None:
        frame = self._grab()
        if frame is not None and is_bag_open(frame):
            self._dismiss_tooltip()
            self._tap_and_wait(*BAG_CLOSE_X_XY)

    def _ensure_chalice(self, frame: np.ndarray, rule: EquipmentRule) -> LoadoutCheckItemResult:
        tpl = load_template_rgb("assets/templates/common/slot_chalice_inner.png")
        hit_slot = match_template_ncc(frame, tpl, roi_norm=(0.155, 0.640, 0.235, 0.755))
        if hit_slot is not None and hit_slot[2] >= 0.70:
            self._log(f"✓ 战前核对通过：{rule.label} 已穿戴 (匹配度 {hit_slot[2]:.2f})")
            return LoadoutCheckItemResult(rule.key, rule.label, True, "already_equipped")

        self._log(f"○ 未检测到已装备【{rule.label}】，切换【宝物】栏自动查找穿戴...")
        f_tab = self._tap_and_wait(*BAG_TAB_TALISMAN_XY)
        if f_tab is None:
            return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

        for page in range(3):
            hit_grid = match_template_ncc(f_tab, tpl, roi_norm=(0.47, 0.20, 0.85, 0.85))
            if hit_grid is not None and hit_grid[2] >= 0.66:
                f_tip = self._tap_and_wait(hit_grid[0], hit_grid[1])
                if f_tip is not None and self._tap_equip_in_open_tooltip(f_tip):
                    self._log(f"✓ 已从背包自动穿戴：{rule.label}")
                    return LoadoutCheckItemResult(rule.key, rule.label, True, "auto_equipped")
                self._dismiss_tooltip()
            if page < 2:
                f_next = self._tap_and_wait(*BAG_PAGE_NEXT_XY)
                if f_next is None or self._bag_grid_unchanged(f_tab, f_next):
                    break
                f_tab = f_next

        self._log(f"⚠ 背包中未找到【{rule.label}】")
        return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

    def _ensure_handheld_weapon(self, frame: np.ndarray, rule: EquipmentRule) -> LoadoutCheckItemResult:
        glyph = load_template_rgb("assets/templates/common/glyph_weapon_handheld.png")
        if _is_cell_occupied(frame, *SLOT_WEAPON_XY):
            f_tip = self._tap_and_wait(*SLOT_WEAPON_XY)
            if f_tip is not None:
                hit_hh = match_template_ncc(f_tip, glyph, roi_norm=(0.28, 0.16, 0.70, 0.70))
                self._dismiss_tooltip()
                if hit_hh is not None and hit_hh[2] >= 0.72:
                    self._log(f"✓ 战前核对通过：当前武器确认为【手持类】 (匹配度 {hit_hh[2]:.2f})")
                    return LoadoutCheckItemResult(rule.key, rule.label, True, "already_equipped")

        self._log("○ 当前未装备手持类武器，切换【武器】栏自动检索手持类武器...")
        f_tab = self._tap_and_wait(*BAG_TAB_WEAPON_XY)
        if f_tab is None:
            return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

        for page in range(3):
            for r_y in BAG_GRID_ROWS:
                for c_x in BAG_GRID_COLS:
                    if not _is_cell_occupied(f_tab, c_x, r_y):
                        continue
                    f_tip = self._tap_and_wait(c_x, r_y)
                    if f_tip is None:
                        continue
                    # Wide ROI covers Col-1 double comparison tooltips (`x=0.031`) AND lower-row tooltips (`y>0.52`)!
                    hit_hh = match_template_ncc(f_tip, glyph, roi_norm=(0.00, 0.12, 0.96, 0.84))
                    if hit_hh is not None and hit_hh[2] >= 0.72:
                        if self._tap_equip_in_open_tooltip(f_tip):
                            self._log("✓ 已自动切换并穿戴【手持类武器】（神枪手可用）")
                            return LoadoutCheckItemResult(rule.key, rule.label, True, "auto_equipped")
                    f_clean = self._dismiss_tooltip()
                    if f_clean is not None:
                        f_tab = f_clean
            if page < 2:
                f_next = self._tap_and_wait(*BAG_PAGE_NEXT_XY)
                if f_next is None or self._bag_grid_unchanged(f_tab, f_next):
                    break
                f_tab = f_next

        self._log("⚠ 背包武器栏未检索到可用的【手持类武器】")
        return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

    def _ensure_monocle(
        self,
        frame: np.ndarray,
        rule: EquipmentRule,
        *,
        stripped_out: Optional[List[str]] = None,
    ) -> LoadoutCheckItemResult:
        icon_tpl = load_template_rgb("assets/templates/common/slot_monocle_inner.png")
        title_tpl = load_template_rgb("assets/templates/common/title_monocle.png")

        hit_slot = match_template_ncc(frame, icon_tpl, roi_norm=(0.395, 0.325, 0.468, 0.430))
        if hit_slot is not None and hit_slot[2] >= 0.72:
            self._log(f"✓ 战前核对通过：{rule.label} 已穿戴 (匹配度 {hit_slot[2]:.2f})")
            return LoadoutCheckItemResult(rule.key, rule.label, True, "already_equipped")

        # Strip any non-monocle eyewear (e.g. high-HP +7 sunglasses) before searching bag so even if
        # today's monocles are exhausted, `面饰` stays bare!
        if _is_paperdoll_slot_occupied(frame, *SLOT_EYEWEAR_XY):
            _, frame = self._unequip_paperdoll_slot(frame, "面饰", SLOT_EYEWEAR_XY, stripped_out=stripped_out)

        self._log(f"○ 未穿戴【{rule.label}】，切换【装扮】栏自动穿戴...")
        f_tab = self._tap_and_wait(*BAG_TAB_COSTUME_XY)
        if f_tab is None:
            return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

        best_grid_sc = 0.0
        for page in range(3):
            hit_grid = match_template_ncc(f_tab, icon_tpl, roi_norm=(0.47, 0.20, 0.85, 0.85))
            if hit_grid is not None:
                best_grid_sc = max(best_grid_sc, hit_grid[2])
            if hit_grid is not None and hit_grid[2] >= 0.64:
                f_tip = self._tap_and_wait(hit_grid[0], hit_grid[1])
                if f_tip is not None:
                    # Full tooltip ROI (x=0.00..0.96, y=0.10..0.80): Col-1 double comparison card places
                    # `探索镜片` title at `x=0.0312` (which old `x1=0.04` clipped!), and lower rows reach `y=0.65`.
                    t_hit = match_template_ncc(f_tip, title_tpl, roi_norm=(0.00, 0.10, 0.96, 0.80))
                    if (t_hit is None or t_hit[2] >= 0.66) and self._tap_equip_in_open_tooltip(f_tip):
                        self._log(f"✓ 已从背包自动穿戴：{rule.label}")
                        return LoadoutCheckItemResult(rule.key, rule.label, True, "auto_equipped")
                f_clean = self._dismiss_tooltip()
                if f_clean is not None:
                    f_tab = f_clean
            if page < 2:
                f_next = self._tap_and_wait(*BAG_PAGE_NEXT_XY)
                if f_next is None or self._bag_grid_unchanged(f_tab, f_next):
                    break
                f_tab = f_next

        self._log(f"⚠ 背包中未找到【{rule.label}】（最高图标匹配 {best_grid_sc:.2f}，可能今日镜片已耗尽或未购买）")
        return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

    def _ensure_azure_star(
        self,
        frame: np.ndarray,
        rule: EquipmentRule,
        *,
        stripped_out: Optional[List[str]] = None,
    ) -> LoadoutCheckItemResult:
        icon_tpl = load_template_rgb("assets/templates/common/slot_azure_star_inner.png")
        title_tpl = load_template_rgb("assets/templates/common/title_azure_star.png")

        # Verify via crisp tooltip title '蔚蓝之星' so regular permanent face avatars never trigger false pass;
        # if occupied by a non-azure-star face (e.g. high-HP +8 face), tap `脱卸` immediately right inside this tooltip!
        if _is_paperdoll_slot_occupied(frame, *SLOT_FACE_XY):
            f_tip = self._tap_and_wait(*SLOT_FACE_XY)
            if f_tip is not None:
                hit_title = match_template_ncc(f_tip, title_tpl, roi_norm=(0.34, 0.12, 0.76, 0.48))
                if hit_title is not None and hit_title[2] >= 0.72:
                    self._dismiss_tooltip()
                    self._log(f"✓ 战前核对通过：{rule.label} 已穿戴 (匹配度 {hit_title[2]:.2f})")
                    return LoadoutCheckItemResult(rule.key, rule.label, True, "already_equipped")
                if self._tap_unequip_in_open_tooltip(f_tip):
                    self._log("✓ 挂机轻装降血：已脱下【五官】非蔚蓝之星装扮")
                    if stripped_out is not None and "五官" not in stripped_out:
                        stripped_out.append("五官")
                else:
                    self._dismiss_tooltip()

        self._log(f"○ 未穿戴【{rule.label}】，切换【装扮】栏自动查找穿戴...")
        f_tab = self._tap_and_wait(*BAG_TAB_COSTUME_XY)
        if f_tab is None:
            return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

        for page in range(3):
            # Rank occupied costume cells by visual similarity to `slot_azure_star_inner.png` and verify tooltip title
            candidates: List[Tuple[float, float, float]] = []
            for r_y in BAG_GRID_ROWS:
                for c_x in BAG_GRID_COLS:
                    if not _is_cell_occupied(f_tab, c_x, r_y):
                        continue
                    cell_roi = (c_x - 0.032, r_y - 0.055, c_x + 0.032, r_y + 0.055)
                    sc_hit = match_template_ncc(f_tab, icon_tpl, roi_norm=cell_roi)
                    score = sc_hit[2] if sc_hit is not None else 0.0
                    if score >= 0.55:
                        candidates.append((score, c_x, r_y))

            candidates.sort(key=lambda item: item[0], reverse=True)
            for _, c_x, r_y in candidates[:6]:
                f_tip = self._tap_and_wait(c_x, r_y)
                if f_tip is None:
                    continue
                # Full tooltip ROI covers Col-1 double comparison card (`x=0.0312`) and lower rows (`y>0.32`)!
                hit_title = match_template_ncc(f_tip, title_tpl, roi_norm=(0.00, 0.10, 0.96, 0.80))
                if hit_title is not None and hit_title[2] >= 0.70:
                    if self._tap_equip_in_open_tooltip(f_tip):
                        self._log(f"✓ 已从背包自动穿戴：{rule.label}")
                        return LoadoutCheckItemResult(rule.key, rule.label, True, "auto_equipped")
                f_clean = self._dismiss_tooltip()
                if f_clean is not None:
                    f_tab = f_clean

            if page < 2:
                f_next = self._tap_and_wait(*BAG_PAGE_NEXT_XY)
                if f_next is None or self._bag_grid_unchanged(f_tab, f_next):
                    break
                f_tab = f_next

        self._log(f"⚠ 背包中未找到【{rule.label}】（可能今日蔚蓝之星已耗尽或未购买）")
        return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

    def _ensure_custom_template_rule(self, frame: np.ndarray, rule: EquipmentRule) -> LoadoutCheckItemResult:
        tpl = load_template_rgb(rule.template_relpath)
        if tpl is None:
            self._log(f"⚠ 自定义装备【{rule.label}】尚未绑定图标模板，跳过核对")
            return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

        # Check left paper-doll slots first
        hit_doll = match_template_ncc(frame, tpl, roi_norm=(0.15, 0.21, 0.48, 0.76))
        if hit_doll is not None and hit_doll[2] >= 0.72:
            self._log(f"✓ 战前核对通过：{rule.label} 已穿戴")
            return LoadoutCheckItemResult(rule.key, rule.label, True, "already_equipped")

        tab_xy = (
            BAG_TAB_TALISMAN_XY
            if rule.slot_category == "talisman"
            else (BAG_TAB_WEAPON_XY if rule.slot_category == "weapon" else BAG_TAB_COSTUME_XY)
        )
        f_tab = self._tap_and_wait(*tab_xy)
        if f_tab is not None:
            for page in range(3):
                hit_grid = match_template_ncc(f_tab, tpl, roi_norm=(0.47, 0.20, 0.85, 0.85))
                if hit_grid is not None and hit_grid[2] >= 0.68:
                    f_tip = self._tap_and_wait(hit_grid[0], hit_grid[1])
                    if f_tip is not None and self._tap_equip_in_open_tooltip(f_tip):
                        self._log(f"✓ 已自动穿戴自定义装备：{rule.label}")
                        return LoadoutCheckItemResult(rule.key, rule.label, True, "auto_equipped")
                    f_clean = self._dismiss_tooltip()
                    if f_clean is not None:
                        f_tab = f_clean
                if page < 2:
                    f_next = self._tap_and_wait(*BAG_PAGE_NEXT_XY)
                    if f_next is None or self._bag_grid_unchanged(f_tab, f_next):
                        break
                    f_tab = f_next

        self._log(f"⚠ 背包中未找到自定义装备【{rule.label}】")
        return LoadoutCheckItemResult(rule.key, rule.label, False, "missing_in_bag")

    def inspect_and_equip_all(self) -> LoadoutInspectionReport:
        """Open `我的背包`, verify and auto-equip all enabled server equipment rules, and close `我的背包`."""
        active_rules = self.effective_rules_for_combat_mode(
            self.manifest.required_equipments,
            self.combat_mode,
            use_sniper_skill=self.use_sniper_skill,
            afk_turn_action=self.afk_turn_action,
        )
        report = LoadoutInspectionReport()
        if not active_rules:
            self._log("当前战斗模式无需强制更换装备，保留角色现有主力装")
            return report

        frame = self.ensure_bag_open()
        if frame is None:
            report.blocked_on_login = self._blocked_on_login
            record_prebattle_event(
                self._debug_dir,
                tag=("bag_blocked_on_login" if self._blocked_on_login else "bag_open_failed"),
                detail=(
                    f"{self.manifest.name} 停留在登录/开屏界面，无法打开背包"
                    if self._blocked_on_login
                    else f"{self.manifest.name} 未能打开我的背包"
                ),
                frame=self._grab(),
            )
            for r in active_rules:
                report.results.append(LoadoutCheckItemResult(r.key, r.label, False, "bag_open_failed"))
            return report

        report.bag_opened = True
        try:
            active_keys = {r.key for r in active_rules}
            frame = self._strip_non_essential_costumes(frame, active_keys, report.stripped_slots)

            for rule in active_rules:
                if self._cancelled():
                    break
                g_latest = self._grab()
                cur = g_latest if g_latest is not None else frame
                if rule.key == "forbidden_blood_chalice":
                    res = self._ensure_chalice(cur, rule)
                elif rule.key == "handheld_weapon":
                    res = self._ensure_handheld_weapon(cur, rule)
                elif rule.key == "monocle_lens":
                    res = self._ensure_monocle(cur, rule, stripped_out=report.stripped_slots)
                elif rule.key == "azure_star":
                    res = self._ensure_azure_star(cur, rule, stripped_out=report.stripped_slots)
                else:
                    res = self._ensure_custom_template_rule(cur, rule)
                if not res.satisfied:
                    f_miss = self._grab()
                    record_prebattle_event(
                        self._debug_dir,
                        tag=f"bag_missing_{rule.key}",
                        detail=f"未找齐装备：{rule.label} ({res.action_taken})",
                        frame=(f_miss if f_miss is not None else cur),
                        extra={"server": self.manifest.server_id, "rule_key": rule.key},
                    )
                report.results.append(res)
        finally:
            if not self._cancelled():
                self.close_bag()
        return report
