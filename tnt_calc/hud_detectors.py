# -*- coding: utf-8 -*-
"""Shared pure-NumPy full-screen HUD, character, and settlement visual detectors.

Battle-hardened across 100+ live matches and shared between the passive ballistic
combat assistant (`vision.py` / `main_window.py`) and the ADB auto-farm engine
(`auto_farm.py`). Zero Qt, zero ADB, zero input injection — strictly read-only CV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

# Tall minimap fallback ROI (maps such as Lotus Lantern extend down to y≈0.331, below MINIMAP_ROI=0.31)
TALL_MINIMAP_ROI: Tuple[float, float, float, float] = (0.00, 0.00, 0.28, 0.338)

# Bottom-row middle reward card (maps to empty room floor/table background, never top-row '点击开启' slots)
CARD_REWARD_TAP: Tuple[float, float] = (0.500, 0.620)

# Discrete vertical centers of player rows in the top-right '战斗信息' action-queue panel
_BATTLE_INFO_SLOTS: Tuple[float, ...] = (0.1394, 0.1861, 0.2328, 0.2795, 0.3262, 0.3729, 0.4196)


@dataclass
class BattleInfoRow:
    """One player entry detected in the top-right '战斗信息' action-queue panel."""

    team: str  # "red" or "blue"
    ry: float  # normalized vertical center of row
    tap_rx: float = 0.892
    hp_green_frac: float = 0.0
    badge_strength: float = 0.0

    @property
    def is_alive(self) -> bool:
        return self.hp_green_frac >= 0.004


@dataclass
class InWorldHpBar:
    """One detected in-world character segmented HP bar in unclamped normalized screen coords."""

    team: str           # "red" or "blue"
    body_rx: float      # unclamped estimated character torso x in [0, 1]
    body_ry: float      # unclamped estimated character torso y in [0, 1]
    bar_rx: float       # HP bar horizontal center in [0, 1]
    bar_ry: float       # HP bar vertical center in [0, 1]
    span_ratio: float   # detected black-border span / expected full HP-bar width (<0.72 implies HUD/edge clip)
    score: float


def detect_active_stage_x_norm(frame_u8: Optional[np.ndarray]) -> Tuple[float, float]:
    """Detect normalized horizontal `[stage_x1, stage_x2]` of the active 5:3/16:9 game canvas.

    On 16:9 Android emulators (e.g. 1920x1080 LDPlayer), TNT renders its 5:3 (1800x1080) battle stage
    centered with 60px (`0.03125`) dark diagonal-striped pillarbox bars on both left and right.
    Uses a bilateral symmetry guard when both sidebars exist so pitch-black space or dark volcano terrain
    touching one stage edge never shrinks the detected active stage.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return (0.0, 1.0)
    H, W, _ = frame_u8.shape
    if W < 160 or H < 90:
        return (0.0, 1.0)
    max_bar = int(W * 0.065)
    if max_bar < 6:
        return (0.0, 1.0)

    sub = frame_u8[int(H * 0.12) : int(H * 0.88) : 4, :, :].astype(np.float32)
    if sub.shape[0] < 8:
        return (0.0, 1.0)

    def _bar_width(cols_rgb: np.ndarray) -> int:
        c_max = cols_rgb.max(axis=2)
        c_std = cols_rgb.std(axis=0).max(axis=1)
        is_bar = (np.percentile(c_max, 95, axis=0) < 76.0) & (c_std < 11.5)
        if not bool(is_bar[0]):
            return 0
        non_bar = np.where(~is_bar)[0]
        return int(non_bar[0]) if len(non_bar) > 0 else max_bar

    lx = _bar_width(sub[:, :max_bar, :])
    rx_bar = _bar_width(sub[:, W - max_bar :, :][:, ::-1, :])
    min_sym = max(4, int(W * 0.015))
    if lx >= min_sym and rx_bar >= min_sym:
        sym = min(lx, rx_bar)
        lx = sym
        rx_bar = sym
    rx = W - rx_bar
    if (rx - lx) < int(W * 0.84):
        return (0.0, 1.0)
    return (round(lx / float(W), 5), round(rx / float(W), 5))


def clamp_safe_target_xy(rx: float, ry: float) -> Tuple[float, float]:
    """Keep enemy tap coordinate safely clear of bottom HUD / angle wheel / Sniper E / Fire / zoom-bar hitboxes.

    Calibrated on 1600x900 native screenshots:
    - Top-left zoom bar `[+][-][口]` (x<=0.215, y=0.335..0.422) -> clamp just below to 0.432.
    - Bottom-left Angle Dial (y>=0.618, x<=0.246) & Sniper E icon (y>=0.620, x<=0.305) -> clamp UP to 0.592.
    - Right-side Sniper active + Lv1 pet badges (x>=0.845, y=0.600..0.717) & Fire Gun ring (x>=0.803, y>=0.750):
        * Targets above badge mid (ry <= 0.655) clamp UP to 0.598.
        * Targets lower than badge mid (ry > 0.655) clamp to y = 0.730 (below Lv1, above Fire ring).
    - Mid-right Rage/Fly icons (0.755 <= tx < 0.845, y>=0.725) & center skill bar (y>=0.72) -> clamp <= 0.69.
    """
    tx = float(np.clip(rx, 0.06, 0.94))
    raw_ty = float(ry)
    if tx >= 0.845:
        if raw_ty >= 0.615:
            ty = 0.598 if raw_ty <= 0.655 else 0.730
        else:
            ty = float(np.clip(raw_ty, 0.16, 0.615))
    elif tx >= 0.800 and raw_ty >= 0.615:
        # Clear shifted Sniper active badge / extra pet badge (x=0.808..0.855, y=0.625..0.705) & Rage button below
        ty = 0.598
    else:
        ty = float(np.clip(raw_ty, 0.16, 0.69))
        if tx <= 0.215 and 0.335 <= ty <= 0.448:
            ty = 0.456
        if tx <= 0.305 and ty >= 0.600:
            ty = 0.592
        if tx <= 0.070 and 0.525 <= ty <= 0.600:
            tx = 0.074
    return (round(tx, 4), round(ty, 4))


def detect_angle_dial_facing(frame_u8: np.ndarray) -> Optional[str]:
    """Detect whether our character is currently facing 'left' or 'right' from the red aiming wedge on the Angle Dial."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None

    def _red_frac(x1: float, x2: float) -> float:
        sub = frame_u8[int(H * 0.64) : int(H * 0.80), int(W * x1) : int(W * x2)]
        r = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        b = sub[:, :, 2].astype(np.int16)
        return float(((r > 155) & ((r - g) > 65) & ((r - b) > 65)).mean()) if sub.size else 0.0

    l_red = _red_frac(0.055, 0.145)
    r_red = _red_frac(0.145, 0.235)
    if l_red >= 0.035 and l_red > r_red * 2.0:
        return "left"
    if r_red >= 0.035 and r_red > l_red * 2.0:
        return "right"
    return None


def detect_active_turn_team_from_top_bar(frame_u8: np.ndarray) -> Optional[str]:
    """Detect which team's top HUD player card currently shows the golden active-turn border.

    Left card (x=0.33..0.42) = Blue team; Right card (x=0.61..0.70) = Red team.
    Returns `"blue"`, `"red"`, or `None` if the pulsing border is momentarily dim.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None

    def _warm_border_peak(x1: float, x2: float) -> float:
        sub = frame_u8[int(H * 0.01) : int(H * 0.08), int(W * x1) : int(W * x2)]
        r = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        b = sub[:, :, 2].astype(np.int16)
        warm = (r > 155) & (g > 115) & ((r - b) > 50)
        return float(warm.mean(axis=1).max()) if warm.size else 0.0

    l_peak = _warm_border_peak(0.33, 0.42)
    r_peak = _warm_border_peak(0.61, 0.70)
    if l_peak >= 0.38 and l_peak > r_peak + 0.20:
        return "blue"
    if r_peak >= 0.38 and r_peak > l_peak + 0.20:
        return "red"
    return None


def detect_start_game_button(frame_u8: np.ndarray) -> Tuple[bool, float]:
    """Detect the orange circular '开始游戏' button in the waiting room (bottom-right)."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (False, 0.0)
    roi = frame_u8[int(H * 0.58) : int(H * 0.76), int(W * 0.84) : int(W * 0.95)]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    orange = (r > 155) & (g > 55) & (g < 160) & (b < 65) & ((r - b) > 95)
    frac = float(orange.mean())
    return (frac >= 0.032, round(frac, 4))


def detect_room_matching_countdown(frame_u8: np.ndarray) -> Tuple[bool, float, float]:
    """Detect the centered dark '倒计时 30..00' box shown in the waiting room while actively matchmaking."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0, 0.0)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (False, 0.0, 0.0)

    box = frame_u8[int(H * 0.560) : int(H * 0.755), int(W * 0.435) : int(W * 0.565)]
    r, g, b = box[:, :, 0].astype(np.int16), box[:, :, 1].astype(np.int16), box[:, :, 2].astype(np.int16)
    box_dark = float(((r < 45) & (g < 45) & (b < 45)).mean())

    dig = frame_u8[int(H * 0.600) : int(H * 0.735), int(W * 0.445) : int(W * 0.555)]
    dr, dg, db = dig[:, :, 0].astype(np.int16), dig[:, :, 1].astype(np.int16), dig[:, :, 2].astype(np.int16)
    dig_cream = float(((dr > 205) & (dg > 195) & (db > 160) & (np.abs(dr - dg) < 35)).mean())

    hdr = frame_u8[int(H * 0.562) : int(H * 0.598), int(W * 0.470) : int(W * 0.530)]
    hr, hg, hb = hdr[:, :, 0].astype(np.int16), hdr[:, :, 1].astype(np.int16), hdr[:, :, 2].astype(np.int16)
    hdr_white = float(((hr > 180) & (hg > 175) & (hb > 155)).mean())
    hdr_dark = float(((hr < 55) & (hg < 55) & (hb < 55)).mean())

    active = (box_dark >= 0.32) and (dig_cream >= 0.08) and (hdr_white >= 0.06) and (hdr_dark >= 0.35)
    return (active, round(box_dark, 4), round(dig_cream, 4))


def detect_turn_countdown(frame_u8: np.ndarray) -> Tuple[bool, float, float, Optional[np.ndarray]]:
    """Detect active orange countdown timer (15..0) above PASS button."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0, 0.0, None)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (False, 0.0, 0.0, None)
    roi = frame_u8[int(H * 0.105) : int(H * 0.200), int(W * 0.455) : int(W * 0.545)]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    orange = (r > 170) & (g > 70) & (g < 165) & (b < 60) & ((r - b) > 120)
    frac = float(orange.mean())
    cols = orange.any(axis=0)
    xs = np.where(cols)[0]
    x_span = float((xs[-1] - xs[0]) / max(1, roi.shape[1])) if len(xs) > 3 else 0.0
    step_y = max(1, roi.shape[0] // 24)
    step_x = max(1, roi.shape[1] // 36)
    sig = orange[::step_y, ::step_x].astype(np.float32)
    return (frac >= 0.050, round(frac, 4), round(x_span, 3), sig)


def detect_battle_chat_open(frame_u8: np.ndarray) -> bool:
    """Detect whether the in-battle chat overlay (and right-side '投降'/'撤票' buttons) is open."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return False
    b1 = frame_u8[int(H * 0.538) : int(H * 0.580), int(W * 0.710) : int(W * 0.760)]
    b2 = frame_u8[int(H * 0.538) : int(H * 0.580), int(W * 0.768) : int(W * 0.816)]
    if b1.size == 0 or b2.size == 0:
        return False

    def _blue_pill_frac(sub: np.ndarray) -> float:
        r = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        b = sub[:, :, 2].astype(np.int16)
        return float(((b > 120) & (g > 65) & (r < 65) & ((b - r) > 65)).mean())

    if _blue_pill_frac(b1) < 0.22 or _blue_pill_frac(b2) < 0.22:
        return False
    sep = frame_u8[int(H * 0.634) : int(H * 0.646), int(W * 0.308) : int(W * 0.690)]
    if sep.size == 0:
        return False
    sep_dark = float(((sep[:, :, 0] < 38) & (sep[:, :, 1] < 42) & (sep[:, :, 2] < 48)).mean(axis=1).max())
    return sep_dark >= 0.55


def detect_battle_info_rows(frame_u8: np.ndarray) -> List[BattleInfoRow]:
    """Detect player rows (red/blue team badge + HP track) in the top-right '战斗信息' action-queue panel.

    Note: In TNT's BattleInfo panel, `rows[0]` is ALWAYS the currently acting player!
    Uses per-slot left+right cool-steel vertical frame checks + discrete action-queue slot probing
    + HP track verification, supporting 1v1, 2v2, and 3v3 panels cleanly while staying completely
    immune to bright cyan sky, lavender night sky, yellow sky, and Sniper scope rings below the panel.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return []
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return []

    top_edge = frame_u8[int(H * 0.108) : int(H * 0.124), int(W * 0.822) : int(W * 0.955)]
    tr, tg, tb = top_edge[:, :, 0].astype(np.int16), top_edge[:, :, 1].astype(np.int16), top_edge[:, :, 2].astype(np.int16)
    cool_top = float(((tb >= tr + 8) & (tb > 55) & (tb < 190)).mean(axis=1).max()) if top_edge.size else 0.0

    lft_edge = frame_u8[int(H * 0.120) : int(H * 0.250), int(W * 0.813) : int(W * 0.821)]
    lr, lg, lb = lft_edge[:, :, 0].astype(np.int16), lft_edge[:, :, 1].astype(np.int16), lft_edge[:, :, 2].astype(np.int16)
    cool_left = float(((lb >= lr + 8) & (lb > 55) & (lb < 190)).mean(axis=0).max()) if lft_edge.size else 0.0
    if cool_top < 0.45 or cool_left < 0.45:
        return []

    rows: List[BattleInfoRow] = []
    bx1, bx2 = int(W * 0.827), int(W * 0.844)
    hx1, hx2 = int(W * 0.850), int(W * 0.946)
    lx1, lx2 = int(W * 0.813), int(W * 0.821)
    rx1, rx2 = int(W * 0.956), int(W * 0.966)

    for cy in _BATTLE_INFO_SLOTS:
        gy1 = int(H * (cy - 0.014))
        gy2 = int(H * (cy + 0.014))
        if gy2 > H:
            break

        sl = frame_u8[gy1:gy2, lx1:lx2]
        sr_ = frame_u8[gy1:gy2, rx1:rx2]
        if sl.size == 0 or sr_.size == 0:
            break
        sl_r, sl_b = sl[:, :, 0].astype(np.int16), sl[:, :, 2].astype(np.int16)
        sr_r, sr_b = sr_[:, :, 0].astype(np.int16), sr_[:, :, 2].astype(np.int16)
        slot_left = float(((sl_b >= sl_r + 8) & (sl_b > 55) & (sl_b < 190)).mean(axis=0).max())
        slot_right = float(((sr_b >= sr_r + 8) & (sr_b > 55) & (sr_b < 190)).mean(axis=0).max())
        if slot_left < 0.65 or slot_right < 0.65:
            break

        hp_bar = frame_u8[int(H * (cy + 0.007)) : min(H, int(H * (cy + 0.021))), hx1:hx2]
        if hp_bar.size == 0:
            continue
        hr, hg, hb = hp_bar[:, :, 0].astype(np.int16), hp_bar[:, :, 1].astype(np.int16), hp_bar[:, :, 2].astype(np.int16)
        hp_green = float(((hg > 115) & ((hg - hr) > 35) & ((hg - hb) > 35)).mean())
        dark_mask = (hr < 55) & (hg < 65) & (hb < 75)
        hp_track_row = float(dark_mask.mean(axis=1).max()) if dark_mask.size else 0.0
        if hp_green < 0.008 and hp_track_row < 0.48:
            continue

        badge = frame_u8[gy1:gy2, bx1:bx2]
        if badge.size == 0:
            continue
        br, bg, bb = badge[:, :, 0].astype(np.int16), badge[:, :, 1].astype(np.int16), badge[:, :, 2].astype(np.int16)
        red_fill = float(((br > 115) & ((br - bg) > 45) & ((br - bb) > 45)).mean())
        blue_fill = float(((br < 90) & (bb > 115) & ((bb - br) > 65) & ((bg - br) > 18) & (bg > 55)).mean())

        if red_fill >= 0.35 and red_fill > blue_fill + 0.15:
            rows.append(
                BattleInfoRow(
                    team="red",
                    ry=round(cy, 4),
                    tap_rx=0.892,
                    hp_green_frac=round(hp_green, 4),
                    badge_strength=round(red_fill, 3),
                )
            )
        elif blue_fill >= 0.35 and blue_fill > red_fill + 0.15:
            rows.append(
                BattleInfoRow(
                    team="blue",
                    ry=round(cy, 4),
                    tap_rx=0.892,
                    hp_green_frac=round(hp_green, 4),
                    badge_strength=round(blue_fill, 3),
                )
            )

    return rows


def summarize_battle_info_alive_counts(rows: List[BattleInfoRow]) -> Optional[Tuple[int, int]]:
    """Return `(alive_blue, alive_red)` when the BattleInfo panel shows a valid multi-player battle."""
    if len(rows) < 2:
        return None
    alive_blue = sum(1 for r in rows if r.team == "blue" and r.is_alive)
    alive_red = sum(1 for r in rows if r.team == "red" and r.is_alive)
    # Only trust counts when at least one side has confirmed alive entries
    if alive_blue + alive_red <= 0:
        return None
    return (alive_blue, alive_red)


def _scan_hp_bar_candidates(
    sub_s: np.ndarray,
    dark: np.ndarray,
    cand_yxs: Tuple[np.ndarray, np.ndarray],
    *,
    team: str,
    H: int,
    W: int,
    y_off: int,
    x_off: int,
    win_w: int,
    full_w: int,
    border_gap: int,
    b_band: int,
    st_off: int,
    st_band: int,
    top_d_2d: np.ndarray,
    bot_d_2d: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    minimap_hint: Optional[Tuple[float, float]] = None,
    team_px: Optional[np.ndarray] = None,
) -> Optional[InWorldHpBar]:
    """Score pre-filtered 2D black-border candidates lazily on tiny ~10x80px patches (zero full-frame color copies)."""
    c_yi, c_xi = cand_yxs
    if len(c_yi) == 0:
        return None
    sh, sw = dark.shape
    is_red = team == "red"
    best_score = 0.0
    best_cand: Optional[Tuple[int, int]] = None

    for yi_k, xi_k in zip(c_yi.tolist(), c_xi.tolist()):
        y = int(ys[yi_k])
        x = int(xs[xi_k])
        yb = y + border_gap
        yi1, yi2 = y + b_band, yb
        if yi2 <= yi1:
            continue
        if team_px is not None:
            sub_t = team_px[yi1:yi2, x : x + win_w]
            t_frac = float(sub_t.mean())
            if t_frac < 0.055:
                continue
        else:
            patch = sub_s[yi1:yi2, x : x + win_w]
            if is_red:
                if float((patch[:, :, 0] > 78).mean()) < 0.055:
                    continue
            else:
                if float((patch[:, :, 2] > 95).mean()) < 0.055:
                    continue
            pr = patch[:, :, 0].astype(np.int16)
            pg = patch[:, :, 1].astype(np.int16)
            pb = patch[:, :, 2].astype(np.int16)
            if is_red:
                sub_t = (pr > 78) & ((pr - pg) > 38) & ((pr - pb) > 38) & (pg < 85) & (pb < 85)
            else:
                sub_t = (pb > 95) & ((pb - pr) > 40) & (pg > 60)
            t_frac = float(sub_t.mean())
            if t_frac < 0.055:
                continue
        sub_d = dark[yi1:yi2, x : x + win_w]
        col_t = sub_t.mean(axis=0) > 0.45
        col_d = sub_d.mean(axis=0) > 0.45
        trans_t = int(np.sum(col_t[1:] != col_t[:-1]))
        if trans_t < 2:
            continue
        trans_d = int(np.sum(col_d[1:] != col_d[:-1]))
        if trans_d < 4:
            continue
        ys1, ys2 = y + st_off, min(sh, y + st_off + st_band)
        if ys2 > ys1:
            gp = sub_s[ys1:ys2, x : x + win_w]
            gr = gp[:, :, 0].astype(np.int16)
            gg = gp[:, :, 1].astype(np.int16)
            gb = gp[:, :, 2].astype(np.int16)
            g_frac = float(((gg > 72) & ((gg - gr) > 25) & ((gg - gb) > 22)).mean())
        else:
            g_frac = 0.0
        hint_dist = 999.0
        if minimap_hint is not None:
            hx, hy = minimap_hint
            est_bx = (x_off + x + full_w * 0.4) / float(W)
            est_by = ((y_off + y) / float(H)) - 0.095
            hint_dist = ((est_bx - hx) ** 2 + (est_by - hy) ** 2) ** 0.5
        full_hp_ok = (t_frac >= 0.14) and (trans_t >= 6) and (trans_d >= 4)
        low_hp_ok = (
            (t_frac >= 0.055)
            and (trans_t >= 2)
            and (trans_d >= 7)
            and ((g_frac >= 0.06) or (hint_dist <= 0.14))
        )
        if not (full_hp_ok or low_hp_ok):
            continue
        sc = (
            float(top_d_2d[yi_k, xi_k] + bot_d_2d[yi_k, xi_k])
            + min(0.8, t_frac * 2.2)
            + min(1.2, (trans_t + trans_d) * 0.04)
            + min(0.6, g_frac * 2.0)
        )
        if hint_dist <= 0.18:
            sc *= 1.45
        if sc > best_score:
            best_score = sc
            best_cand = (x, y)

    if best_cand is None or best_score < 2.6:
        return None

    bx, by = best_cand
    search_l = max(0, bx - full_w)
    search_r = min(sw, bx + win_w + full_w)
    top_row_d = dark[by : by + b_band, search_l:search_r].mean(axis=0) > 0.45
    rel_c = bx + win_w // 2 - search_l
    l_idx = rel_c
    gap = 0
    while l_idx > 0:
        if top_row_d[l_idx - 1]:
            l_idx -= 1
            gap = 0
        else:
            gap += 1
            if gap > 3:
                break
            l_idx -= 1
    l_idx += gap
    r_idx = rel_c
    gap = 0
    while r_idx < len(top_row_d) - 1:
        if top_row_d[r_idx + 1]:
            r_idx += 1
            gap = 0
        else:
            gap += 1
            if gap > 3:
                break
            r_idx += 1
    r_idx -= gap

    x_left = x_off + search_l + l_idx
    x_right = x_off + search_l + r_idx
    span = x_right - x_left
    span_ratio = float(span) / max(1.0, float(full_w))
    if span < full_w * 0.72:
        bar_cx = x_left + full_w * 0.5
    elif span > full_w * 1.25:
        bar_cx = x_off + bx + win_w * 0.5
    else:
        bar_cx = (x_left + x_right) * 0.5

    bar_cy = y_off + by + border_gap * 0.5
    bar_rx = bar_cx / float(W)
    bar_ry = bar_cy / float(H)
    body_rx = float(np.clip(bar_rx - 0.014, 0.0, 1.0))
    body_ry = float(np.clip(bar_ry - 0.098, 0.0, 1.0))
    return InWorldHpBar(
        team=team,
        body_rx=round(body_rx, 4),
        body_ry=round(body_ry, 4),
        bar_rx=round(bar_rx, 4),
        bar_ry=round(bar_ry, 4),
        span_ratio=round(span_ratio, 3),
        score=round(best_score, 3),
    )


def _prepare_hp_bar_grid(
    frame_u8: np.ndarray,
    *,
    minimap_hidden: bool = False,
    battle_info_hidden: bool = False,
):
    """Shared single-cumsum 2D vectorized black-border candidate pre-filter (~8-12 ms at 1600x900)."""
    H, W, _ = frame_u8.shape
    y_min = int(H * 0.18)
    y_max = int(H * 0.84)
    x_min = int(W * 0.04)
    x_max = int(W * 0.96)

    win_w = max(24, int(round(W * 0.050)))
    full_w = max(48, int(round(W * 0.096)))
    border_gap = max(6, int(round(H * 0.0145)))
    b_band = max(2, int(round(H * 0.0033)))
    st_off = max(8, int(round(H * 0.021)))
    st_band = max(2, int(round(H * 0.0055)))

    sub = frame_u8[y_min:y_max, x_min:x_max]
    sh, sw, _ = sub.shape
    scan_h = min(sh, max(1, int(H * 0.80) - y_min) + st_off + st_band)
    sub_s = sub[:scan_h]
    dark_scan = (sub_s[:, :, 0] < 42) & (sub_s[:, :, 1] < 42) & (sub_s[:, :, 2] < 42)
    # Exclude top-center countdown & PASS box so lowering y_min to 0.18 adds zero HUD candidates
    pc_y = max(0, min(scan_h, int(H * 0.28) - y_min))
    pc_x1 = max(0, int(W * 0.44) - x_min)
    pc_x2 = max(0, min(sw, int(W * 0.56) - x_min))
    if pc_y > 0 and pc_x2 > pc_x1:
        dark_scan[:pc_y, pc_x1:pc_x2] = False
    if not minimap_hidden:
        mm_y = max(0, min(scan_h, int(H * 0.42) - y_min))
        mm_x = max(0, int(W * 0.24) - x_min)
        if mm_y > 0 and mm_x > 0:
            dark_scan[:mm_y, :mm_x] = False
    if not battle_info_hidden:
        bi_rows = detect_battle_info_rows(frame_u8)
        bi_bottom_ry = min(0.46, max(r.ry for r in bi_rows) + 0.032) if bi_rows else 0.115
        bi_y = max(0, min(scan_h, int(H * bi_bottom_ry) - y_min))
        bi_x = max(0, int(W * 0.79) - x_min)
        if bi_y > 0 and bi_x < sw:
            dark_scan[:bi_y, bi_x:] = False
    se_y1 = max(0, int(H * 0.635) - y_min)
    se_y2 = max(0, min(scan_h, int(H * 0.725) - y_min))
    se_x1 = max(0, int(W * 0.242) - x_min)
    se_x2 = max(0, min(sw, int(W * 0.296) - x_min))
    if se_y2 > se_y1 and se_x2 > se_x1:
        dark_scan[se_y1:se_y2, se_x1:se_x2] = False

    d_ii = np.pad(dark_scan.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    y_lim = scan_h - st_off - st_band
    xs = np.arange(0, max(1, sw - win_w), max(3, win_w // 12))
    ys = np.arange(0, max(0, y_lim), max(1, b_band // 2))
    if len(ys) == 0 or len(xs) == 0:
        return None

    denom = float(win_w * b_band)
    y_col = ys[:, None]
    x_row = xs[None, :]
    top_d_2d = (
        d_ii[y_col + b_band, x_row + win_w]
        - d_ii[y_col, x_row + win_w]
        - d_ii[y_col + b_band, x_row]
        + d_ii[y_col, x_row]
    ) / denom
    yb_col = y_col + border_gap
    bot_d_2d = (
        d_ii[yb_col + b_band, x_row + win_w]
        - d_ii[yb_col, x_row + win_w]
        - d_ii[yb_col + b_band, x_row]
        + d_ii[yb_col, x_row]
    ) / denom
    in_h = max(1, border_gap - b_band)
    d_in_2d = (
        d_ii[yb_col, x_row + win_w]
        - d_ii[y_col + b_band, x_row + win_w]
        - d_ii[yb_col, x_row]
        + d_ii[y_col + b_band, x_row]
    ) / float(win_w * in_h)
    cand_mask = (
        (top_d_2d >= 0.65) & (bot_d_2d >= 0.65) & (d_in_2d >= 0.15) & (d_in_2d <= 0.78)
    )
    cand_yxs = np.where(cand_mask)

    # Vectorized uint8 team-color + segmented-divider integral-image pre-filter when dark candidates are dense
    # (cuts worst-case dark-map / modal scan latency from 200-740 ms down to ~25-45 ms with 100% exact parity!).
    blue_cands = cand_yxs
    red_cands = cand_yxs
    blue_px: Optional[np.ndarray] = None
    red_px: Optional[np.ndarray] = None
    if len(cand_yxs[0]) > 500:
        cy_idx, cx_idx = cand_yxs
        cy_v = ys[cy_idx]
        cx_v = xs[cx_idx]
        yb_v = cy_v + border_gap
        yi1_v = cy_v + b_band

        # First filter out flat non-segmented rectangles via horizontal dark-edge count (real HP bar has >=4 dividers)
        if len(cy_idx) > 200:
            de = np.zeros_like(dark_scan, dtype=np.uint8)
            de[:, 1:] = (dark_scan[:, 1:] != dark_scan[:, :-1])
            de_ii = np.pad(de.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
            edge_cnt = (
                de_ii[yb_v, cx_v + win_w]
                - de_ii[yi1_v, cx_v + win_w]
                - de_ii[yb_v, cx_v]
                + de_ii[yi1_v, cx_v]
            )
            e_keep = edge_cnt >= max(4, int(in_h * 2.0))
            cy_idx = cy_idx[e_keep]
            cx_idx = cx_idx[e_keep]
            cy_v = cy_v[e_keep]
            cx_v = cx_v[e_keep]
            yb_v = yb_v[e_keep]
            yi1_v = yi1_v[e_keep]

        if len(cy_idx) > 0:
            sr = sub_s[:, :, 0]
            sg = sub_s[:, :, 1]
            sb = sub_s[:, :, 2]
            # Pure uint8 overflow-free exact masks:
            red_px = (sr > 78) & (sg < 85) & (sb < 85) & (sr > (sg + 38)) & (sr > (sb + 38))
            blue_px = (sb > 95) & (sg > 60) & (sr < 215) & (sb > (sr + 40))

            in_denom = float(win_w * in_h)
            r_ii = np.pad(red_px.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
            b_ii = np.pad(blue_px.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

            r_frac = (
                r_ii[yb_v, cx_v + win_w]
                - r_ii[yi1_v, cx_v + win_w]
                - r_ii[yb_v, cx_v]
                + r_ii[yi1_v, cx_v]
            ) / in_denom
            b_frac = (
                b_ii[yb_v, cx_v + win_w]
                - b_ii[yi1_v, cx_v + win_w]
                - b_ii[yb_v, cx_v]
                + b_ii[yi1_v, cx_v]
            ) / in_denom

            r_keep = r_frac >= 0.055
            b_keep = b_frac >= 0.055
            red_cands = (cy_idx[r_keep], cx_idx[r_keep])
            blue_cands = (cy_idx[b_keep], cx_idx[b_keep])
        else:
            red_cands = (cy_idx, cx_idx)
            blue_cands = (cy_idx, cx_idx)

    return (
        H, W, y_min, x_min, win_w, full_w, border_gap, b_band, st_off, st_band,
        sub_s, dark_scan, top_d_2d, bot_d_2d, ys, xs, blue_cands, red_cands, blue_px, red_px,
    )


def detect_inworld_hp_bars_both(
    frame_u8: np.ndarray,
    *,
    blue_hint: Optional[Tuple[float, float]] = None,
    red_hint: Optional[Tuple[float, float]] = None,
    minimap_hidden: bool = False,
    battle_info_hidden: bool = False,
) -> Tuple[Optional[InWorldHpBar], Optional[InWorldHpBar]]:
    """Detect BOTH blue and red in-world character HP bars in a single vectorized pass."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (None, None)
    H, W, _ = frame_u8.shape
    if H < 360 or W < 640:
        return (None, None)
    grid = _prepare_hp_bar_grid(
        frame_u8,
        minimap_hidden=minimap_hidden,
        battle_info_hidden=battle_info_hidden,
    )
    if grid is None:
        return (None, None)
    (
        H, W, y_min, x_min, win_w, full_w, border_gap, b_band, st_off, st_band,
        sub_s, dark_scan, top_d_2d, bot_d_2d, ys, xs, blue_cands, red_cands, blue_px, red_px,
    ) = grid
    if len(blue_cands[0]) == 0 and len(red_cands[0]) == 0:
        return (None, None)

    blue_bar = _scan_hp_bar_candidates(
        sub_s, dark_scan, blue_cands,
        team="blue", H=H, W=W, y_off=y_min, x_off=x_min,
        win_w=win_w, full_w=full_w, border_gap=border_gap, b_band=b_band,
        st_off=st_off, st_band=st_band, top_d_2d=top_d_2d, bot_d_2d=bot_d_2d,
        ys=ys, xs=xs, minimap_hint=blue_hint, team_px=blue_px,
    )
    red_bar = _scan_hp_bar_candidates(
        sub_s, dark_scan, red_cands,
        team="red", H=H, W=W, y_off=y_min, x_off=x_min,
        win_w=win_w, full_w=full_w, border_gap=border_gap, b_band=b_band,
        st_off=st_off, st_band=st_band, top_d_2d=top_d_2d, bot_d_2d=bot_d_2d,
        ys=ys, xs=xs, minimap_hint=red_hint, team_px=red_px,
    )
    # Cross-team overlap deduplication: two players cannot occupy the exact same character HP bar;
    # when red & blue match the same character sprite (e.g. blue bar + red pet/border), keep ONLY the stronger!
    if blue_bar is not None and red_bar is not None:
        if float(np.hypot(blue_bar.body_rx - red_bar.body_rx, blue_bar.body_ry - red_bar.body_ry)) < 0.055:
            if blue_bar.score >= red_bar.score:
                red_bar = None
            else:
                blue_bar = None
    return (blue_bar, red_bar)


def detect_inworld_character_hp_bar_raw(
    frame_u8: np.ndarray,
    team: str,
    *,
    minimap_hint: Optional[Tuple[float, float]] = None,
    minimap_hidden: bool = False,
    battle_info_hidden: bool = False,
) -> Optional[InWorldHpBar]:
    """Locate one team's in-world segmented HP bar, returning unclamped normalized coordinates."""
    if frame_u8 is None or frame_u8.ndim != 3 or team not in ("red", "blue"):
        return None
    H, W, _ = frame_u8.shape
    if H < 360 or W < 640:
        return None
    grid = _prepare_hp_bar_grid(
        frame_u8,
        minimap_hidden=minimap_hidden,
        battle_info_hidden=battle_info_hidden,
    )
    if grid is None:
        return None
    (
        H, W, y_min, x_min, win_w, full_w, border_gap, b_band, st_off, st_band,
        sub_s, dark_scan, top_d_2d, bot_d_2d, ys, xs, blue_cands, red_cands, blue_px, red_px,
    ) = grid
    cand_yxs = red_cands if team == "red" else blue_cands
    t_px = red_px if team == "red" else blue_px
    if len(cand_yxs[0]) == 0:
        return None

    return _scan_hp_bar_candidates(
        sub_s, dark_scan, cand_yxs,
        team=team, H=H, W=W, y_off=y_min, x_off=x_min,
        win_w=win_w, full_w=full_w, border_gap=border_gap, b_band=b_band,
        st_off=st_off, st_band=st_band, top_d_2d=top_d_2d, bot_d_2d=bot_d_2d,
        ys=ys, xs=xs, minimap_hint=minimap_hint, team_px=t_px,
    )


def detect_inworld_character_hp_bar(
    frame_u8: np.ndarray,
    team: str,
    *,
    minimap_hint: Optional[Tuple[float, float]] = None,
    minimap_hidden: bool = False,
    battle_info_hidden: bool = False,
) -> Optional[Tuple[float, float, float]]:
    """Locate an in-world enemy character via their black-bordered segmented red/blue HP bar.

    Returns HUD-safe clamped `(body_rx, body_ry, score)` or `None` (used by Sniper auto-farm).
    """
    bar = detect_inworld_character_hp_bar_raw(
        frame_u8,
        team,
        minimap_hint=minimap_hint,
        minimap_hidden=minimap_hidden,
        battle_info_hidden=battle_info_hidden,
    )
    if bar is None:
        return None
    body_rx, body_ry = clamp_safe_target_xy(bar.body_rx, bar.body_ry)
    return (body_rx, body_ry, bar.score)


def detect_server_disconnected_banner(frame_u8: np.ndarray) -> bool:
    """Detect the centered cyan-bordered dark disconnect banner ('无法连接到服务器') when the server drops."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return False
    band = frame_u8[int(H * 0.425) : int(H * 0.518), int(W * 0.38) : int(W * 0.62)]
    if band.shape[0] < 10 or band.shape[1] < 24:
        return False
    r = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    b = band[:, :, 2].astype(np.int16)
    cyan_row = ((b > 130) & (g > 120) & (r < 55) & ((b - r) > 85)).mean(axis=1)
    bh = band.shape[0]
    top_cyan = float(cyan_row[: max(2, bh // 3)].max())
    bot_cyan = float(cyan_row[bh - max(2, bh // 3) :].max())
    if top_cyan < 0.36 or bot_cyan < 0.36:
        return False
    mid = band[bh // 4 : bh - bh // 4, int(band.shape[1] * 0.12) : int(band.shape[1] * 0.88)]
    if mid.size == 0:
        return False
    mr, mg, mb = mid[:, :, 0].astype(np.int16), mid[:, :, 1].astype(np.int16), mid[:, :, 2].astype(np.int16)
    dark_bg = float(((mr < 42) & (mg < 68) & (mb < 78)).mean())
    white_txt = float(((mr > 210) & (mg > 215) & (mb > 215)).mean())
    return dark_bg >= 0.48 and (0.030 <= white_txt <= 0.28)


def detect_settlement_or_popup(
    frame_u8: np.ndarray,
    scene: str,
) -> Tuple[str, Optional[Tuple[float, float]]]:
    """Classify non-battle post-match / loading / popup states safely without ever touching bottom toolbar icons.

    Returns `(kind, optional_tap_xy)` where `kind` is one of:
      - `"score_table"`: post-match experience/score table
      - `"card_flip"`: post-match reward card selection screen
      - `"vs_loading"`: pre-battle fiery VS loading screen
      - `"modal_confirm"`: centered modal confirm/OK pill button
      - `"none"`: none of the above
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return ("none", None)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return ("none", None)

    # 1. Score table ("总经验: XXX" golden text at x=0.70..0.89, y=0.835..0.895 + right-side score badges)
    #    Post-match settlement screens NEVER coexist with a live battle HUD.
    if scene != "battle":
        ex = frame_u8[int(H * 0.835) : int(H * 0.895), int(W * 0.70) : int(W * 0.89)]
        er = ex[:, :, 0].astype(np.int16)
        eg = ex[:, :, 1].astype(np.int16)
        eb = ex[:, :, 2].astype(np.int16)
        exp_gold = float(((er > 210) & (eg > 135) & (eb < 45)).mean())
        if exp_gold >= 0.085:
            ts = frame_u8[int(H * 0.24) : int(H * 0.78), int(W * 0.64) : int(W * 0.68)]
            tr, tg, tb = ts[:, :, 0].astype(np.int16), ts[:, :, 1].astype(np.int16), ts[:, :, 2].astype(np.int16)
            has_table_badges = (
                float(((tb > 135) & ((tb - tr) > 55)).mean()) >= 0.04
                and float(((tr > 135) & ((tr - tb) > 55)).mean()) >= 0.04
            )
            if has_table_badges:
                return ("score_table", None)

    # 2. Reward card flip ("选择奖励" 2x5 brown card grid over dark translucent modal backdrop)
    #    Requires BOTH non-battle/non-room scene AND the distinctive dark modal backdrop + inter-row corridor
    #    so warm sunset / brick / wooden battle maps NEVER trigger false "翻牌中" exits.
    if scene not in ("room", "battle"):
        cf = frame_u8[int(H * 0.29) : int(H * 0.72), int(W * 0.22) : int(W * 0.78)]
        cr = cf[:, :, 0].astype(np.int16)
        cg = cf[:, :, 1].astype(np.int16)
        cb = cf[:, :, 2].astype(np.int16)
        card_tan = float(
            ((cr > 80) & (cr < 165) & (cg > 60) & (cg < 135) & (cb > 40) & (cb < 105) & ((cr - cb) > 25)).mean()
        )
        if card_tan >= 0.115:
            dark_in = float(((cr < 75) & (cg < 75) & (cb < 88)).mean())
            mid = frame_u8[int(H * 0.485) : int(H * 0.525), int(W * 0.22) : int(W * 0.78)]
            mid_dark = float(((mid[:, :, 0] < 78) & (mid[:, :, 1] < 78) & (mid[:, :, 2] < 90)).mean())
            hdr = frame_u8[int(H * 0.235) : int(H * 0.290), int(W * 0.22) : int(W * 0.78)]
            hdr_dark = float(((hdr[:, :, 0] < 78) & (hdr[:, :, 1] < 78) & (hdr[:, :, 2] < 90)).mean())
            if dark_in >= 0.36 and mid_dark >= 0.80 and hdr_dark >= 0.78:
                return ("card_flip", CARD_REWARD_TAP)

    # 2b. Pre-battle 'VS' loading screen (fiery orange VS + cyan countdown + green '小提示' box)
    vs_roi = frame_u8[int(H * 0.22) : int(H * 0.52), int(W * 0.43) : int(W * 0.57)]
    vr, vg, vb = vs_roi[:, :, 0].astype(np.int16), vs_roi[:, :, 1].astype(np.int16), vs_roi[:, :, 2].astype(np.int16)
    vs_orange = float(((vr > 180) & (vg > 75) & (vg < 210) & (vb < 80) & ((vr - vb) > 120)).mean())
    if vs_orange >= 0.12:
        cd_roi = frame_u8[int(H * 0.58) : int(H * 0.66), int(W * 0.465) : int(W * 0.535)]
        cr2, cg2, cb2 = cd_roi[:, :, 0].astype(np.int16), cd_roi[:, :, 1].astype(np.int16), cd_roi[:, :, 2].astype(np.int16)
        cd_cyan = float(((cr2 < 70) & (cg2 > 140) & (cb2 > 190)).mean())
        tip_roi = frame_u8[int(H * 0.76) : int(H * 0.97), int(W * 0.75) : int(W * 0.96)]
        tr2, tg2, tb2 = tip_roi[:, :, 0].astype(np.int16), tip_roi[:, :, 1].astype(np.int16), tip_roi[:, :, 2].astype(np.int16)
        tip_green = float(((tg2 > 135) & ((tg2 - tr2) > 55) & ((tg2 - tb2) > 35)).mean())
        tip_dark = float(((tr2 < 45) & (tg2 < 65) & (tb2 < 80)).mean())
        if cd_cyan >= 0.04 and tip_green >= 0.015 and tip_dark >= 0.45:
            return ("vs_loading", None)

    # 3. Skip popup button scan on clear waiting-room screens
    if scene == "room" and detect_start_game_button(frame_u8)[0]:
        return ("none", None)

    # 4. Safe centered modal Confirm/Claim/OK pill button scan (x=0.30..0.70, y=0.52..0.80)
    step = 4 if H >= 480 else 2
    sub = frame_u8[::step, ::step, :]
    sh, sw, _ = sub.shape
    border_mean = float(
        np.concatenate(
            [
                sub[: max(2, int(sh * 0.10)), :, :].reshape(-1, 3),
                sub[int(sh * 0.90) :, :, :].reshape(-1, 3),
            ],
            axis=0,
        ).mean()
    )
    if border_mean > 115.0:
        return ("none", None)

    zx1, zx2 = int(sw * 0.30), int(sw * 0.70)
    zy1, zy2 = int(sh * 0.52), int(sh * 0.80)
    zone = sub[zy1:zy2, zx1:zx2]
    zr = zone[:, :, 0].astype(np.int16)
    zg = zone[:, :, 1].astype(np.int16)
    zb = zone[:, :, 2].astype(np.int16)

    masks = [
        (zr > 185) & (zg > 95) & (zg < 190) & (zb < 65) & ((zr - zb) > 120),
        (zb > 165) & (zg > 115) & (zr < 75) & ((zb - zr) > 95),
        (zg > 160) & (zr < 95) & (zb < 95) & ((zg - zr) > 65),
    ]

    min_w = max(14, int(sw * 0.065))
    max_w = int(sw * 0.28)
    min_h = max(6, int(sh * 0.036))
    max_h = int(sh * 0.125)

    best_btn: Optional[Tuple[float, float, float]] = None
    for mask in masks:
        ys, xs = np.where(mask)
        if len(xs) < min_w * min_h * 0.45:
            continue
        visited = np.zeros_like(mask, dtype=bool)
        mh, mw = mask.shape
        for py, px in zip(ys[::4], xs[::4]):
            if visited[py, px]:
                continue
            stack = [(int(py), int(px))]
            visited[py, px] = True
            x_min = x_max = int(px)
            y_min = y_max = int(py)
            cnt = 0
            while stack:
                cy, cx = stack.pop()
                cnt += 1
                if cx < x_min:
                    x_min = cx
                if cx > x_max:
                    x_max = cx
                if cy < y_min:
                    y_min = cy
                if cy > y_max:
                    y_max = cy
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < mh and 0 <= nx < mw and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            bw = x_max - x_min + 1
            bh = y_max - y_min + 1
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            aspect = bw / max(1.0, float(bh))
            fill = cnt / max(1.0, float(bw * bh))
            if 1.6 <= aspect <= 6.2 and fill >= 0.45:
                rx = (zx1 + (x_min + x_max) * 0.5) / float(sw)
                ry = (zy1 + (y_min + y_max) * 0.5) / float(sh)
                score = fill * cnt
                if best_btn is None or score > best_btn[2]:
                    best_btn = (round(rx, 4), round(ry, 4), score)

    if best_btn is not None:
        return ("modal_confirm", (best_btn[0], best_btn[1]))
    return ("none", None)
