# -*- coding: utf-8 -*-
"""Phase 3 True Ballistic AI combat engine (`全程真弹道 AI 强杀`).

Couples `physics.py` + `vision.py` with pure-touch ADB visual servoing:
1. Reads live Angle Dial state (`facing`, `angle_deg` to ±0.2° via white dotted aiming ray, AND
   the character's live terrain-tilted reachable weapon sector `[sector_min_deg, sector_max_deg]`
   from the red aiming wedge).
2. Faces the enemy (`◀` / `▶` micro-turn) and re-reads the slope-adjusted reachable angle sector.
3. Solves unobstructed (or minimum-solid-thickness bunker-buster) `(angle_deg, force)` strictly
   within the live reachable red sector.
4. Stacks all-in attack props (`×3 三叉` at close/mid range, `+2 连发`, `43% 增伤`, plus fiery
   `必杀技` Ultimate when Rage is full) without ever pressing Sniper (`0%` 道具互斥).
5. Closed-loop visual angle servoing via `▲` / `▼` (`±1.0°` verified before firing).
6. Self-calibrating Power Bar charge hold (`50.0 ms / 力` engine baseline + online closed-loop
   offset adaptation from the post-shot crimson force marker).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adb_driver import AdbDriver
from .battle_learning import (
    BattleMemoryStore,
    BlockedAngleBand,
    FlightEscapePlan,
    IndestructibleZone,
    ShotOutcomeSnapshot,
    compute_minimap_fingerprint,
    evaluate_previous_shot,
    measure_solid_ratio_at_norm,
    minimap_point_to_norm,
    plan_flight_escape,
    read_enemy_hp_ratio,
    read_enemy_hp_ratio_with_source,
)
from .hud_detectors import (
    InWorldHpBar,
    detect_battle_chat_open,
    detect_battle_info_rows,
    detect_inworld_hp_bars_both,
)
from .match_recorder import estimate_power_bar_state
from .physics import PhysicsParams, ShotSolution, apex_time_and_height, landing_x, position_at, solve_force_for_angle
from .vision import (
    FrameDetection,
    ObstructionResult,
    _connected_components,
    _dilate_sep,
    apply_inworld_hp_fusion,
    check_trajectory_obstruction,
    detect_overhead_ceiling,
)

# ---- 1920x1080 Calibrated Pure-Touch Battle HUD Coordinates ----
DIAL_CENTER_XY: Tuple[float, float] = (0.1453, 0.7963)
BTN_ANGLE_UP: Tuple[float, float] = (0.1453, 0.6606)
BTN_ANGLE_DOWN: Tuple[float, float] = (0.1454, 0.9320)
BTN_FACE_LEFT: Tuple[float, float] = (0.0690, 0.7959)
BTN_FACE_RIGHT: Tuple[float, float] = (0.2216, 0.7965)

SKILL_SLOT_XYS: Tuple[Tuple[float, float], ...] = (
    (0.3188, 0.7900),
    (0.3883, 0.7900),
    (0.4576, 0.7900),
    (0.5270, 0.7900),
    (0.5964, 0.7900),
    (0.6657, 0.7900),
)

BTN_ULTIMATE_RAGE: Tuple[float, float] = (0.7850, 0.7850)
BTN_FLIGHT_SKILL: Tuple[float, float] = (0.7850, 0.9050)
BTN_FIRE: Tuple[float, float] = (0.8910, 0.8620)
BTN_CHAT_TOGGLE: Tuple[float, float] = (0.0470, 0.5600)
BTN_BATTLE_INFO_TOGGLE: Tuple[float, float] = (0.8490, 0.0500)


@dataclass
class AngleDialState:
    """Live reading from the bottom-left circular Angle Dial."""

    facing: Optional[str] = None          # "left" | "right" | None
    angle_deg: Optional[float] = None     # Current world launch angle (-45.0 .. +89.0)
    sector_min_deg: Optional[float] = None  # Lower bound of red weapon+slope sector
    sector_max_deg: Optional[float] = None  # Upper bound of red weapon+slope sector
    confidence: float = 0.0


@dataclass
class SkillSlotState:
    """Visual classification of one of the 6 bottom battle item slots."""

    index: int
    xy: Tuple[float, float]
    kind: str        # "damage_boost" | "extra_shots" | "trident" | "other" | "empty"
    available: bool  # True when bright & affordable (not empty/dimmed/cooldown)
    brightness: float = 0.0


@dataclass
class BallisticShotPlan:
    """Selected optimal reachable shot + tactical prop recommendation."""

    target_angle_deg: int          # Physical world launch angle toward enemy (-35..88)
    target_force: float
    solution: ShotSolution
    obstruction: ObstructionResult
    use_trident: bool
    is_dig_shot: bool
    tier_tag: str
    obstacle_thickness_units: float = 0.0
    indestructible_blocked: bool = False
    use_reverse_facing: bool = False  # True = back to enemy, firing at dial angle `180 - target_angle_deg` (> 90°)

    @property
    def target_dial_deg(self) -> int:
        return (180 - int(self.target_angle_deg)) if self.use_reverse_facing else int(self.target_angle_deg)


@dataclass
class BallisticTurnConfig:
    """Tactical & timing parameters for `BallisticTurnExecutor`."""

    use_all_in_props: bool = True
    use_ultimate: bool = True
    ult_pierces_terrain: bool = False  # True = weapon Ultimate penetrates/ignores terrain obstacles
    tactic_style: str = "smart_siege"  # "smart_siege" (智能越障+连发破掩体) | "high_lob" (高抛吊射压制优先)
    allow_slope_walk: bool = True      # Auto-walk left/right onto nearby slopes when flat weapon sector cannot hit
    allow_flight_escape: bool = True   # Auto-use TNT Flight skill to relocate safely when trapped behind indestructible/ceiling cover
    slope_walk_ms: int = 300           # Single micro-walk duration onto adjacent slope (ms)
    thick_obstacle_units: float = 0.65 # Solid cover >= 0.65 距 (or blocked while Ult ready) triggers double `+2 连发` (`22`)
    known_weapon_span_deg: Optional[float] = None
    trident_max_dx: float = 9.0        # Use ×3 Trident (+2 + ×3 = 6 shells) within <= 9.0 距 when unobstructed
    turn_nudge_ms: int = 95            # Short tap-hold to flip facing without walking off narrow ledges
    angle_hold_ms_per_deg: float = 55.0
    step_delay_s: float = 0.16


@dataclass
class BallisticShotReport:
    """Telemetry summary returned after executing one ballistic turn."""

    fired: bool = False
    dx: Optional[float] = None
    dy: Optional[float] = None
    wind_eff: float = 0.0
    planned_angle_deg: Optional[int] = None
    achieved_angle_deg: Optional[float] = None
    planned_force: Optional[float] = None
    held_fire_ms: int = 0
    actual_power_mark: Optional[float] = None
    props_used: List[str] = field(default_factory=list)
    ultimate_used: bool = False
    flight_used: bool = False
    reverse_facing: bool = False
    prev_shot_outcome: str = ""
    repositioned_dir: Optional[str] = None
    stamina_ratio: Optional[float] = None
    reason: str = ""
    telemetry: Dict[str, Any] = field(default_factory=dict)
    start_frame: Optional[np.ndarray] = None
    pre_fire_frame: Optional[np.ndarray] = None
    post_shot_frame: Optional[np.ndarray] = None


class PowerChargeCalibrator:
    """Online self-calibrating mapping from target force (0..100) to ADB fire-hold duration (ms).

    Baseline `ms_per_force = 51.25 ms/力`, `offset_ms = 160.0 ms` was empirically fitted across
    101 live 1920x1080 TNT Q-Seven shots (MAE = 0.28..0.46 力 across 15..95 力), with automatic
    2-parameter online slope + offset adaptation so any emulator/FPS converges automatically.
    """

    def __init__(
        self,
        ms_per_force: float = 51.25,
        offset_ms: float = 160.0,
        *,
        min_offset_ms: Optional[float] = None,
    ) -> None:
        self.ms_per_force = float(np.clip(ms_per_force, 42.0, 60.0))
        # Physical touchscreen dispatch on emulators always has a positive overhead floor (>= 20 ms);
        # allow negative offsets only when caller explicitly starts below 20 ms (e.g. zero-offset unit tests).
        self._min_offset_ms = (
            float(min_offset_ms) if min_offset_ms is not None else (20.0 if offset_ms >= 20.0 else -140.0)
        )
        self.offset_ms = float(np.clip(offset_ms, self._min_offset_ms, 380.0))
        self.samples: int = 0
        self._history: List[Tuple[float, float]] = []

    def hold_ms_for_force(self, target_force: float) -> int:
        f = float(np.clip(target_force, 2.0, 99.5))
        raw_ms = self.offset_ms + self.ms_per_force * f
        return int(round(float(np.clip(raw_ms, 45.0, 5400.0))))

    def observe_actual_force(
        self,
        *,
        target_force: float,
        held_ms: int,
        actual_force: Optional[float],
        prev_force: Optional[float] = None,
    ) -> None:
        if actual_force is None:
            return
        if not (12.0 <= target_force <= 95.0 and 6.0 <= actual_force <= 98.5):
            return
        # Reject unchanged stale last-turn red marker when our target force was substantially different
        if (
            prev_force is not None
            and abs(float(actual_force) - float(prev_force)) <= 0.9
            and abs(float(target_force) - float(prev_force)) >= 5.0
        ):
            return
        err_force = float(actual_force) - float(target_force)
        # Reject false crimson-pixel glitches (e.g. red map cloth bleeding through empty power bar or
        # 15s turn-timer cutoff truncations) so calibrator offset never runs away into negative values!
        max_err = 6.5 if self.samples >= 5 else 9.5
        if abs(err_force) > max_err or (held_ms >= 3300 and err_force < -6.5):
            return
        implied_offset = float(held_ms) - self.ms_per_force * float(actual_force)
        alpha = 0.55 if self.samples < 3 else 0.35
        target_offset = (1.0 - alpha) * self.offset_ms + alpha * implied_offset
        if self.samples >= 3:
            delta_off = float(np.clip(target_offset - self.offset_ms, -45.0, 45.0))
            target_offset = self.offset_ms + delta_off
        self.offset_ms = float(np.clip(target_offset, self._min_offset_ms, 320.0))
        self.samples += 1

        # Gentle 2-parameter online (slope, offset) OLS adaptation once we have >= 4 clean samples
        # spanning >= 22 力 lever arm so high-force (85力) & low-force (20力) shots stay equally crisp!
        self._history.append((float(actual_force), float(held_ms)))
        if len(self._history) > 20:
            self._history = self._history[-20:]
        if len(self._history) >= 4:
            fs = np.array([p[0] for p in self._history], dtype=np.float64)
            ms = np.array([p[1] for p in self._history], dtype=np.float64)
            if float(fs.max() - fs.min()) >= 22.0:
                f_mean = float(fs.mean())
                m_mean = float(ms.mean())
                denom = float(np.sum((fs - f_mean) ** 2))
                if denom > 1e-3:
                    fit_slope = float(np.sum((fs - f_mean) * (ms - m_mean)) / denom)
                    fit_offset = m_mean - fit_slope * f_mean
                    if 45.0 <= fit_slope <= 56.0 and self._min_offset_ms <= fit_offset <= 320.0:
                        self.ms_per_force = float(np.clip(0.70 * self.ms_per_force + 0.30 * fit_slope, 45.0, 56.0))
                        self.offset_ms = float(
                            np.clip(0.70 * self.offset_ms + 0.30 * fit_offset, self._min_offset_ms, 320.0)
                        )


# Empirically extracted 12x8 area-pooled binary templates + aspect ratios for TNT Angle Dial digits (0..9).
# Calibrated jointly across native 1920x1080 RGB888 & 1280x720 live Q7 frames (79/79 = 100.0% on native 1080p!).
_DIAL_DIGIT_TEMPLATES: Dict[str, Tuple[np.ndarray, float]] = {
    ch: (
        np.array([[c == "#" for c in row] for row in rows], dtype=bool),
        ar,
    )
    for ch, ar, rows in (
        ("0", 0.70, ("########", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##", "########")),
        ("1", 0.32, ("########", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####", "....####")),
        ("2", 0.79, ("########", "##....##", "......##", "......##", "......##", "########", "##......", "##......", "##......", "##......", "##....##", "########")),
        ("3", 0.87, ("########", "##....##", "......##", "......##", "......##", "..######", "......##", "......##", "......##", "......##", "##....##", "########")),
        ("4", 0.78, ("##....##", "##....##", "##....##", "##....##", "##....##", "########", "########", "......##", "......##", "......##", "......##", "......##")),
        ("5", 0.79, ("######..", "##......", "##......", "##......", "##......", "########", ".....###", "......##", "......##", "......##", "##....##", "########")),
        ("6", 0.79, ("######..", "##......", "##......", "##......", "##......", "########", "##....##", "##....##", "##....##", "##....##", "##....##", "########")),
        ("7", 0.81, ("########", ".....###", ".....###", "....###.", "....###.", "....##..", "...##...", "...##...", "..###...", "..##....", ".###....", ".##.....")),
        ("8", 0.80, (".######.", ".##..##.", ".##...#.", ".##..##.", ".##..##.", "########", "##....##", "##....##", "##....##", "##....##", "##....##", "########")),
        ("9", 0.79, ("########", "##....##", "##....##", "##....##", "##....##", "########", ".....###", "......##", "......##", "......##", "##....##", "########")),
    )
}


def _pool_digit_crop_12x8(crop: np.ndarray) -> np.ndarray:
    """Area-pool a binary glyph crop into a 12x8 boolean grid so thin crisp 1080p strokes are never skipped."""
    ch, cw = crop.shape
    out = np.zeros((12, 8), dtype=bool)
    for r_i in range(12):
        y0 = int(round(r_i * ch / 12.0))
        y1 = max(y0 + 1, int(round((r_i + 1) * ch / 12.0)))
        for c_i in range(8):
            x0 = int(round(c_i * cw / 8.0))
            x1 = max(x0 + 1, int(round((c_i + 1) * cw / 8.0)))
            out[r_i, c_i] = float(crop[y0:y1, x0:x1].mean()) >= 0.36
    return out


def read_dial_center_number(frame_u8: Optional[np.ndarray]) -> Optional[int]:
    """OCR the crisp white-with-black-outline integer printed at the center of the Angle Dial (`-45..150`).

    Returns `None` on synthetic frames without center digits or occluded frames so callers fall back cleanly.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 240 or W < 360:
        return None
    cx = int(round(DIAL_CENTER_XY[0] * W))
    cy = int(round(DIAL_CENTER_XY[1] * H))
    rx = max(14, int(round(0.036 * H)))
    ry = max(10, int(round(0.019 * H)))
    y0, y1 = max(0, cy - ry), min(H, cy + ry)
    x0, x1 = max(0, cx - rx), min(W, cx + rx)
    if (y1 - y0) < 12 or (x1 - x0) < 20:
        return None

    sub = frame_u8[y0:y1, x0:x1].astype(np.int16)
    bright = (
        (sub[:, :, 0] > 180)
        & (sub[:, :, 1] > 180)
        & (sub[:, :, 2] > 180)
        & ((sub.max(axis=2) - sub.min(axis=2)) < 50)
    )
    dark = (sub[:, :, 0] < 85) & (sub[:, :, 1] < 85) & (sub[:, :, 2] < 85)
    rad_d = max(3, int(round(0.005 * H)))
    glyph_px = bright & _dilate_sep(dark, rad_d)

    min_h = max(8, int(round(0.013 * H)))
    max_h = max(16, int(round(0.028 * H)))
    min_w = max(2, int(round(0.003 * H)))
    min_area = max(10, int(round(0.000015 * H * W)))

    digit_comps: List[Tuple[int, int, int, int, np.ndarray]] = []
    minus_comps: List[Tuple[int, int, int, int]] = []
    for cx1, cy1, cx2, cy2, xs, ys in _connected_components(glyph_px):
        ch = cy2 - cy1 + 1
        cw = cx2 - cx1 + 1
        area = len(xs)
        if min_h <= ch <= max_h and cw >= min_w and area >= min_area:
            digit_comps.append((cx1, cy1, cx2, cy2, glyph_px[cy1 : cy2 + 1, cx1 : cx2 + 1]))
        elif (
            max(1, int(round(0.0015 * H))) <= ch <= max(5, int(round(0.006 * H)))
            and cw >= max(5, int(round(0.008 * H)))
            and cw >= int(ch * 2.0)
            and area >= max(6, int(round(0.000005 * H * W)))
        ):
            minus_comps.append((cx1, cy1, cx2, cy2))

    if not digit_comps:
        return None
    if len(digit_comps) > 3:
        # Discard stray outer-corner aiming-ray dots while keeping the centered 1–3 digit glyphs
        sub_cx = 0.5 * float(glyph_px.shape[1])
        sub_cy = 0.5 * float(glyph_px.shape[0])
        digit_comps.sort(key=lambda c: abs((c[0] + c[2]) * 0.5 - sub_cx) + 1.5 * abs((c[1] + c[3]) * 0.5 - sub_cy))
        digit_comps = digit_comps[:3]
    digit_comps.sort(key=lambda c: c[0])
    med_yc = float(np.median([(c[1] + c[3]) * 0.5 for c in digit_comps]))
    digit_comps = [c for c in digit_comps if abs((c[1] + c[3]) * 0.5 - med_yc) <= max(3.5, 0.005 * H)]
    if not (1 <= len(digit_comps) <= 3):
        return None

    # Check minus sign strictly to the left of the first digit at mid-row height
    is_neg = any(
        mc[2] < digit_comps[0][0] and abs((mc[1] + mc[3]) * 0.5 - med_yc) <= max(5.0, 0.007 * H)
        for mc in minus_comps
    )

    chars: List[str] = []
    for cx1, cy1, cx2, cy2, crop in digit_comps:
        ch, cw = crop.shape
        ar = float(cw) / max(1.0, float(ch))
        b_bin = _pool_digit_crop_12x8(crop)
        best_ch: Optional[str] = None
        best_sc = -1e9
        for d_ch, (tpl, tar) in _DIAL_DIGIT_TEMPLATES.items():
            inter = float((b_bin & tpl).sum())
            union = float((b_bin | tpl).sum())
            sc = (inter / max(1.0, union)) - 0.65 * abs(ar - tar)
            if sc > best_sc:
                best_sc = sc
                best_ch = d_ch
        if best_ch is None or best_sc < 0.22:
            return None
        chars.append(best_ch)

    try:
        val = int("".join(chars))
    except ValueError:
        return None
    if is_neg:
        val = -val
    if not (-55 <= val <= 165):
        return None
    return val


def read_angle_dial_state(frame_u8: Optional[np.ndarray]) -> AngleDialState:
    """Read live `(facing, angle_deg, sector_min_deg, sector_max_deg)` from the bottom-left Angle Dial.

    Uses a **Ray-First + Center-Digit Over-90° Disambiguation + Continuous 360° Red Wedge** strategy:
    1. Detects the crisp radial white dotted aiming ray polar angle `phi_ray ∈ [-55°, 235°]`.
    2. Cross-checks `phi_ray` against `read_dial_center_number()` via the exact TNT identity:
       - `facing == "right"` <=> `phi_ray ≈ dial_num` (handles `> 90°`, e.g. `106°` on steep slopes!)
       - `facing == "left"`  <=> `180° - phi_ray ≈ dial_num` (handles `> 90°`, e.g. `112°` & reverse-lob!)
    3. Extracts the contiguous translucent red weapon wedge continuously across 12 o'clock (`90°`),
       bridging the white `▲` arrow triangle while staying immune to red background objects.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return AngleDialState()
    H, W, _ = frame_u8.shape
    if H < 200 or W < 320:
        return AngleDialState()

    cx = DIAL_CENTER_XY[0] * W
    cy = DIAL_CENTER_XY[1] * H
    rad_max = int(math.ceil(0.165 * H))
    x0 = max(0, int(math.floor(cx - rad_max)))
    x1 = min(W, int(math.ceil(cx + rad_max)))
    y0 = max(0, int(math.floor(cy - rad_max)))
    y1 = min(H, int(math.ceil(cy + rad_max)))
    if (x1 - x0) < 30 or (y1 - y0) < 30:
        return AngleDialState()

    sub = frame_u8[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = cy - yy  # positive upward
    rad = np.sqrt(dx * dx + dy * dy)

    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)

    # 1. White dotted aiming ray FIRST across both semicircles.
    in_up_arrow = (dy >= 0.124 * H) & (dy <= 0.153 * H) & (np.abs(dx) <= 0.022 * H)
    in_dn_arrow = (dy <= -0.124 * H) & (dy >= -0.153 * H) & (np.abs(dx) <= 0.022 * H)
    in_lt_arrow = (dx <= -0.124 * H) & (dx >= -0.153 * H) & (np.abs(dy) <= 0.022 * H)
    in_rt_arrow = (dx >= 0.124 * H) & (dx <= 0.153 * H) & (np.abs(dy) <= 0.022 * H)
    in_center_digits = (np.abs(dx) <= 0.035 * H) & (np.abs(dy) <= 0.024 * H)
    ray_ring = (
        (rad >= 0.036 * H)
        & (rad <= 0.154 * H)
        & (~in_up_arrow)
        & (~in_dn_arrow)
        & (~in_lt_arrow)
        & (~in_rt_arrow)
        & (~in_center_digits)
    )
    white_px = (
        ray_ring
        & (r > 202)
        & (g > 202)
        & (b > 202)
        & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 38)
    )

    def _find_ray_on_side(side_mask: np.ndarray) -> Tuple[float, Optional[float]]:
        wm = white_px & side_mask
        if int(wm.sum()) < 5:
            return (0.0, None)
        w_dx = np.abs(dx[wm])
        w_dy = dy[wm]
        w_rad = rad[wm] / float(H)
        w_ang = np.degrees(np.arctan2(w_dy, np.maximum(1e-3, w_dx)))
        best_sc = 0.0
        best_deg: Optional[float] = None
        for deg in range(-50, 90):
            inl = np.abs(w_ang - deg) <= 2.4
            n_in = int(inl.sum())
            if n_in < 5:
                continue
            rads = w_rad[inl]
            r_span = float(rads.max() - rads.min())
            if r_span < 0.034:
                continue
            rbins = len(set((rads / 0.012).astype(int).tolist()))
            if rbins < 3:
                continue
            flank = (np.abs(w_ang - deg) > 3.5) & (np.abs(w_ang - deg) <= 10.0)
            purity = n_in / max(1.0, float(n_in + 0.5 * int(flank.sum())))
            sc = rbins * (0.4 + 0.6 * purity) * min(3.0, n_in / 8.0) * (0.6 + 4.0 * r_span)
            if sc > best_sc:
                best_sc = sc
                best_deg = float(np.median(w_ang[inl]))
        return (best_sc, round(best_deg, 1) if best_deg is not None else None)

    sc_r, ang_r = _find_ray_on_side(dx > 2)
    sc_l, ang_l = _find_ray_on_side(dx < -2)

    phi_ray: Optional[float] = None
    facing: Optional[str] = None
    angle_deg: Optional[float] = None
    if sc_r >= 2.2 and sc_r >= sc_l * 1.35 and ang_r is not None:
        phi_ray = float(ang_r)
        facing = "right"
        angle_deg = ang_r
    elif sc_l >= 2.2 and sc_l >= sc_r * 1.35 and ang_l is not None:
        phi_ray = 180.0 - float(ang_l)
        facing = "left"
        angle_deg = ang_l

    # 1b. Cross-check white ray polar angle against exact center-digit OCR to resolve >90° tilt!
    dial_num = read_dial_center_number(frame_u8)
    if dial_num is not None and phi_ray is not None:
        err_r = abs(phi_ray - float(dial_num))
        err_l = abs((180.0 - phi_ray) - float(dial_num))
        # Exact quadrant-sign law near 12 o'clock (e.g. `91°` left has `phi_ray=89° < 90`, which is
        # mathematically impossible for right-facing `91°` where `phi_ray=91° > 90`!):
        quad_left = (dial_num > 90 and phi_ray < 89.6) or (dial_num < 90 and phi_ray > 90.4)
        quad_right = (dial_num > 90 and phi_ray > 90.4) or (dial_num < 90 and phi_ray < 89.6)
        if err_r <= 4.5 and (err_r + 1.2 < err_l or (quad_right and err_r <= err_l + 0.4)):
            facing = "right"
            angle_deg = round(phi_ray, 1)
        elif err_l <= 4.5 and (err_l + 1.2 < err_r or (quad_left and err_l <= err_r + 0.4)):
            facing = "left"
            angle_deg = round(180.0 - phi_ray, 1)
    elif dial_num is not None and phi_ray is None and abs(dial_num - 90) <= 6:
        # Ray temporarily occluded behind the white `▲` arrow at 84°..96°: recover exact OCR angle
        # so closed-loop servoing never loses lock while sweeping across 90°!
        angle_deg = float(dial_num)
        phi_ray = float(dial_num) if facing == "right" else (180.0 - float(dial_num) if facing == "left" else 90.0)

    # 2. Red reachable-angle sector wedge scanned continuously in polar angle `phi ∈ [-55°, 235°]`.
    sector_ring = (rad >= 0.080 * H) & (rad <= 0.156 * H)
    outer_ring = (rad >= 0.115 * H) & (rad <= 0.154 * H)
    red_bright = sector_ring & (r > 142) & ((r - g) > 52) & ((r - b) > 42)
    red_crimson = sector_ring & (r > 160) & ((r - g) > 78) & ((r - b) > 65)
    red_dim = sector_ring & (r > 96) & ((r - g) > 32) & ((r - b) > 28)

    min_wedge_px = max(40, int(0.0004 * H * W))
    if facing is None:
        r_cnt_left = int((red_bright & (dx < -2)).sum())
        r_cnt_right = int((red_bright & (dx > 2)).sum())
        if r_cnt_right >= min_wedge_px and r_cnt_right > r_cnt_left * 1.8:
            facing = "right"
        elif r_cnt_left >= min_wedge_px and r_cnt_left > r_cnt_right * 1.8:
            facing = "left"
        else:
            d_left = int((red_dim & (dx < -2)).sum())
            d_right = int((red_dim & (dx > 2)).sum())
            if d_right >= min_wedge_px and d_right > d_left * 1.8:
                facing = "right"
            elif d_left >= min_wedge_px and d_left > d_right * 1.8:
                facing = "left"

    sector_min: Optional[float] = None
    sector_max: Optional[float] = None
    if facing is not None:
        phi_all = np.degrees(np.arctan2(dy, dx))
        phi_all = np.where(phi_all < -90.0, phi_all + 360.0, phi_all)
        phi_i = np.rint(phi_all).astype(np.int16)

        # Determine whether to scan full continuous 360° (needed whenever ray/OCR is near or > 90°)
        # vs single-semicircle (extra protection against red background on opposite half when < 76°).
        near_top = (
            (phi_ray is not None and 58.0 <= phi_ray <= 122.0)
            or (angle_deg is not None and angle_deg >= 72.0)
            or (dial_num is not None and dial_num >= 72)
        )
        if near_top:
            phi_degs = np.arange(-55, 236)
            scan_mask = outer_ring
            seed_phi = phi_ray if phi_ray is not None else (float(angle_deg) if (facing == "right" and angle_deg is not None) else (180.0 - float(angle_deg) if angle_deg is not None else None))
        else:
            phi_degs = np.arange(-55, 90) if facing == "right" else np.arange(91, 236)
            scan_mask = outer_ring & ((dx >= 0) if facing == "right" else (dx <= 0))
            seed_phi = phi_ray if phi_ray is not None else (float(angle_deg) if (facing == "right" and angle_deg is not None) else (180.0 - float(angle_deg) if angle_deg is not None else None))

        using_bright = int((red_bright & scan_mask).sum()) >= max(24, int(0.00022 * H * W))
        rm = red_bright if using_bright else red_dim

        def _profile_mask(red_m: np.ndarray, out_thr: float) -> np.ndarray:
            out_b = np.zeros(len(phi_degs), dtype=bool)
            for i_d, d in enumerate(phi_degs):
                mo = (phi_i == d) & scan_mask
                no = int(mo.sum())
                if no == 0:
                    continue
                if (float((red_m & mo).sum()) / no) >= out_thr:
                    out_b[i_d] = True
            return out_b

        def _expand_phi_run(mask_1d: np.ndarray, seed_p: Optional[float], max_gap: int = 1) -> Optional[Tuple[float, float]]:
            n_d = len(phi_degs)
            p_start = int(phi_degs[0])
            if seed_p is not None:
                seed_i = max(0, min(n_d - 1, int(round(seed_p)) - p_start))
                near_cardinal = (
                    abs(seed_p - 90.0) <= 11.0
                    or abs(seed_p) <= 11.0
                    or abs(seed_p - 180.0) <= 11.0
                )
                seed_rad = 16 if near_cardinal else 5
                near = [k for k in range(max(0, seed_i - seed_rad), min(n_d, seed_i + seed_rad + 1)) if mask_1d[k]]
                if not near:
                    return None
                lo_i, hi_i = min(near), max(near)

                def _gap_limit(idx_val: int) -> int:
                    pv = int(phi_degs[idx_val])
                    # Bridge the white cardinal arrow triangles on the outer dial ring:
                    # `▲` at 90° (82..98), `▶` at 0° (-8..+8), `◀` at 180° (172..188)
                    if (82 <= pv <= 98) or (-8 <= pv <= 8) or (172 <= pv <= 188):
                        return 15
                    return max_gap

                while lo_i > 0:
                    gl = _gap_limit(lo_i - 1)
                    found_k = None
                    for step in range(1, min(gl + 1, lo_i) + 1):
                        if mask_1d[lo_i - step]:
                            found_k = lo_i - step
                            break
                    if found_k is not None:
                        lo_i = found_k
                    else:
                        break
                while hi_i < n_d - 1:
                    gl = _gap_limit(hi_i + 1)
                    found_k = None
                    for step in range(1, min(gl + 1, (n_d - 1) - hi_i) + 1):
                        if mask_1d[hi_i + step]:
                            found_k = hi_i + step
                            break
                    if found_k is not None:
                        hi_i = found_k
                    else:
                        break
                if (hi_i - lo_i) >= 8:
                    return (float(phi_degs[lo_i]), float(phi_degs[hi_i]))
                return None

            best_run: Optional[Tuple[int, int]] = None
            i = 0
            while i < n_d:
                if not mask_1d[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n_d and (mask_1d[j + 1] or (j + 2 < n_d and mask_1d[j + 2])):
                    j += 1
                span_run = j - i
                if 8 <= span_run <= 56 and (best_run is None or span_run > (best_run[1] - best_run[0])):
                    best_run = (i, j)
                i = j + 1
            return (float(phi_degs[best_run[0]]), float(phi_degs[best_run[1]])) if best_run is not None else None

        is_wedge = _profile_mask(rm, out_thr=(0.48 if using_bright else 0.28))
        run = _expand_phi_run(is_wedge, seed_phi, max_gap=(1 if using_bright else 2))
        if run is not None and (run[1] - run[0]) > 52.0:
            # Red background object touched the wedge -> tighten to vivid crimson outer band!
            is_strict = _profile_mask(red_crimson, out_thr=0.68)
            run2 = _expand_phi_run(is_strict, seed_phi, max_gap=1)
            run = run2 if (run2 is not None and 8.0 <= (run2[1] - run2[0]) <= 52.0) else None
        if run is not None:
            phi_lo, phi_hi = run
            if facing == "right":
                sector_min, sector_max = phi_lo, phi_hi
            else:
                sector_min, sector_max = 180.0 - phi_hi, 180.0 - phi_lo
            # If the live aiming ray itself lies inside a white cardinal arrow (`0°` / `90°`) right at
            # the edge of the detected red wedge, extend the occluded edge up to the confirmed ray angle.
            if angle_deg is not None:
                if angle_deg < sector_min and (sector_min - angle_deg) <= 16.0:
                    sector_min = round(float(angle_deg), 1)
                elif angle_deg > sector_max and (angle_deg - sector_max) <= 16.0:
                    sector_max = round(float(angle_deg), 1)

    conf = 0.0
    if facing is not None:
        conf += 0.35
    if angle_deg is not None:
        conf += 0.40
    if sector_min is not None and sector_max is not None:
        conf += 0.25

    return AngleDialState(
        facing=facing,
        angle_deg=angle_deg,
        sector_min_deg=sector_min,
        sector_max_deg=sector_max,
        confidence=round(conf, 2),
    )


def detect_ultimate_ready(frame_u8: Optional[np.ndarray]) -> Tuple[bool, float]:
    """Detect whether the Ultimate (`必杀技`) button at `(0.785, 0.785)` is glowing with full-Rage fire."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0)
    H, W, _ = frame_u8.shape
    if H < 160 or W < 240:
        return (False, 0.0)
    patch = frame_u8[int(0.732 * H) : int(0.838 * H), int(0.750 * W) : int(0.820 * W)]
    if patch.size == 0:
        return (False, 0.0)
    r = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    b = patch[:, :, 2].astype(np.int16)
    fire_glow = float(((r > 210) & (g > 125) & ((r - b) > 95)).mean())
    return (fire_glow >= 0.14, round(fire_glow, 4))


def classify_skill_bar_slots(frame_u8: Optional[np.ndarray]) -> List[SkillSlotState]:
    """Classify the 6 bottom prop slots into core stamina attack props (`damage_boost`, `extra_shots`, `trident`),
    battlefield pickup/consumable props (`other`), or `empty`, and evaluate whether each occupied slot is
    currently bright/affordable (`available=True`) vs dimmed (`False`).

    Layout & robustness invariants verified across live 1080p/720p Q7 matches:
    - **Slots 0–2 (left 3 slots)** are the permanent stamina attack slots (`+XX% 增伤`, `+2 连发`, `×3 三叉`).
      Upgraded damage-boost icons (`46%`, `50%`, etc.) add a bright gold border/text (`gold_amber ~= 0.45`),
      so `damage_boost` MUST be detected from its crimson red arrow (`true_crimson` / upper-half `up_crimson`)
      rather than penalizing high `gold_amber`!
    - **Slots 3–5 (right 3 slots)** hold battlefield crate pickups / consumables (e.g., red-cross Medical Kit
      `医疗包`, freeze, stealth, bombs) and MUST NEVER be classified as `damage_boost` / `extra_shots` / `trident`!
    """
    out: List[SkillSlotState] = []
    if frame_u8 is None or frame_u8.ndim != 3:
        for i, xy in enumerate(SKILL_SLOT_XYS):
            out.append(SkillSlotState(index=i, xy=xy, kind="empty", available=False))
        return out

    H, W, _ = frame_u8.shape
    for idx, (sx, sy) in enumerate(SKILL_SLOT_XYS):
        x1 = max(0, int(round((sx - 0.020) * W)))
        x2 = min(W, int(round((sx + 0.020) * W)))
        y1 = max(0, int(round((sy - 0.028) * H)))
        y2 = min(H, int(round((sy + 0.028) * H)))
        patch = frame_u8[y1:y2, x1:x2]
        if patch.size == 0:
            out.append(SkillSlotState(index=idx, xy=(sx, sy), kind="empty", available=False))
            continue

        r = patch[:, :, 0].astype(np.int16)
        g = patch[:, :, 1].astype(np.int16)
        b = patch[:, :, 2].astype(np.int16)
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        chroma = max_c - min_c

        p90_max = float(np.percentile(max_c, 90))
        p85_chroma = float(np.percentile(chroma, 85))
        p90_chroma = float(np.percentile(chroma, 90))
        std_val = float(patch.astype(np.float32).std())
        pf = patch.astype(np.float32)
        edge_energy = float(np.abs(np.diff(pf, axis=1)).mean() + np.abs(np.diff(pf, axis=0)).mean())

        # Empty translucent teal slot: smooth blurred map background has edge_energy <= 9.5, whereas real
        # vector prop icons (43%/46%, +2, ×3, medkit, etc.) have crisp internal glyph strokes (>= 16.0)!
        if edge_energy < 11.5 or std_val < 16.0:
            out.append(SkillSlotState(index=idx, xy=(sx, sy), kind="empty", available=False, brightness=p90_max))
            continue

        # Empirically calibrated across 1080p/900p/720p gameplay + mid-turn stamina depletion (`scr_000051` -> `scr_000054`):
        # - True LIT (stamina-affordable) icons have p90_max = 225..255 AND p90_chroma = 170..244
        # - Mid-turn stamina-depleted icons drop to p90_max = 170..212 (even with white keybind hint overlay!)
        # - Sniper-locked / enemy-turn / explosion-flash icons have p90_max <= 200 or p90_chroma <= 137
        available = bool(p90_max >= 218.0 and p90_chroma >= 160.0)

        # Slots 3..5 strictly hold battlefield pickup / consumable items (e.g. red-cross Medical Kit) —
        # NEVER misclassify them as core stamina attack combos!
        if idx >= 3:
            out.append(
                SkillSlotState(
                    index=idx,
                    xy=(sx, sy),
                    kind="other",
                    available=available,
                    brightness=round(p90_max, 1),
                )
            )
            continue

        # Distinguishes crimson-red damage-boost arrow (any tier: 30%/40%/43%/46%/50%+ — true_crimson ~0.18..0.20,
        # upper-half up_crimson ~0.28..0.30 even when upgraded 46%+ gold text/border raises gold_amber to ~0.46)
        # from vivid orange-gold +2 bullets (true_crimson ~0.074, up_crimson ~0.11, gold_amber ~0.32)
        # and electric cyan-blue ×3 trident (blue_trident ~0.72).
        true_crimson = float(((r > g + 85) & (g < 80) & (r > b + 40) & (r > 110)).mean())
        ph = patch.shape[0]
        ru, gu, bu = r[: max(1, ph // 2)], g[: max(1, ph // 2)], b[: max(1, ph // 2)]
        up_crimson = float(((ru > gu + 85) & (gu < 80) & (ru > bu + 40) & (ru > 110)).mean())
        dim_rc = float(((r * 10 > g * 16) & (r > g + 30) & (r > b + 15) & (r > 65)).mean())
        up_dim_rc = float(((ru * 10 > gu * 16) & (ru > gu + 30) & (ru > bu + 15) & (ru > 65)).mean())
        gold_amber = float(((r > b + 50) & (g > b + 30) & (g >= 75) & (r > 100)).mean())
        blue_trident = float(((b > r + 55) & (g > r + 25) & (b > 105)).mean())

        if true_crimson >= 0.13 or up_crimson >= 0.20:
            kind = "damage_boost"
        elif (not available) and dim_rc >= 0.095 and up_dim_rc >= 0.14:
            kind = "damage_boost"
        elif (blue_trident >= 0.45 or (blue_trident >= 0.14 and idx == 2)) and true_crimson < 0.05 and gold_amber < 0.08:
            kind = "trident"
        elif gold_amber >= 0.12 and true_crimson < 0.12 and up_crimson < 0.18:
            kind = "extra_shots"
        elif true_crimson >= 0.06 and true_crimson >= gold_amber:
            kind = "damage_boost"
        elif gold_amber >= 0.08:
            kind = "extra_shots"
        elif idx == 0 and (p85_chroma >= 35.0):
            kind = "damage_boost"
        elif idx == 1 and (p85_chroma >= 35.0):
            kind = "extra_shots"
        elif idx == 2 and (p85_chroma >= 35.0):
            kind = "trident"
        elif std_val >= 28.0 and p85_chroma >= 55.0:
            kind = "other"
        else:
            out.append(SkillSlotState(index=idx, xy=(sx, sy), kind="empty", available=False, brightness=p90_max))
            continue

        out.append(
            SkillSlotState(
                index=idx,
                xy=(sx, sy),
                kind=kind,
                available=available,
                brightness=round(p90_max, 1),
            )
        )
    return out


def detect_flight_skill_ready(frame_u8: Optional[np.ndarray]) -> Tuple[bool, float]:
    """Detect whether the bottom-right TNT Flight Skill button (`(0.785, 0.905)`) is lit & usable.

    Empirically verified on live 1920x1080 Q7 frames:
    - Lit & ready: `cyan_hi ~= 0.178..0.182`, `v_p90 ~= 209..213`
    - Active/cooldown/dimmed: `cyan_hi ~= 0.001..0.041`, `v_p90 ~= 136..173`
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 160:
        return (False, 0.0)
    cx = int(round(BTN_FLIGHT_SKILL[0] * W))
    cy = int(round(BTN_FLIGHT_SKILL[1] * H))
    r = max(10, int(round(0.022 * W)))
    y1, y2 = max(0, cy - r), min(H, cy + r + 1)
    x1, x2 = max(0, cx - r), min(W, cx + r + 1)
    patch = frame_u8[y1:y2, x1:x2]
    if patch.size == 0:
        return (False, 0.0)
    pf = patch.astype(np.float32)
    vp = pf.max(axis=2)
    v_p90 = float(np.percentile(vp, 90))
    cyan_hi = float(((pf[:, :, 2] > 175.0) & (pf[:, :, 1] > 155.0)).mean())
    ready = bool(cyan_hi >= 0.085 and v_p90 >= 188.0)
    return (ready, round(cyan_hi, 3))


def read_inworld_stamina_ratio(
    frame_u8: Optional[np.ndarray],
    iw_self: Optional[InWorldHpBar],
) -> Optional[float]:
    """Read our character's thin green Stamina Bar (`体力条`, 0.0..1.0) right beneath their in-world HP bar."""
    if frame_u8 is None or frame_u8.ndim != 3 or iw_self is None:
        return None
    H, W, _ = frame_u8.shape
    if H < 160 or W < 240:
        return None
    x1 = max(0, int(round((iw_self.bar_rx - 0.048) * W)))
    x2 = min(W, int(round((iw_self.bar_rx + 0.048) * W)))
    y1 = max(0, int(round((iw_self.bar_ry + 0.009) * H)))
    y2 = min(H, int(round((iw_self.bar_ry + 0.024) * H)))
    if x2 - x1 < 20 or y2 - y1 < 3:
        return None
    sub = frame_u8[y1:y2, x1:x2]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    grn = (g > 82) & ((g - r) > 25) & ((g - b) > 20)
    dark_track = (r < 52) & (g < 58) & (b < 52)
    valid_cols = (grn | dark_track).any(axis=0)
    if float(valid_cols.mean()) < 0.45:
        return None
    grn_cols = grn.any(axis=0)
    if not grn_cols.any():
        return 0.0
    return round(float(np.clip(grn_cols.sum() / max(1.0, float(valid_cols.sum())), 0.0, 1.0)), 3)


def _resolve_forward_angle_bounds(
    dial: AngleDialState,
    known_weapon_span_deg: Optional[float] = None,
) -> Optional[Tuple[int, int]]:
    """Resolve strictly forward (`<= 86°`) world launch angle bounds `[a_lo, a_hi]`.

    Returns `None` when the character's entire red sector is pitched past vertical (`sector_min_deg > 88.5°`),
    where firing forward is physically impossible (every angle in the sector launches behind the character).
    """
    if (
        dial.sector_min_deg is not None
        and dial.sector_max_deg is not None
        and (dial.sector_max_deg - dial.sector_min_deg) >= 5.0
    ):
        if dial.sector_min_deg > 88.5:
            return None
        a_lo = max(-38, int(math.ceil(dial.sector_min_deg + 0.3)))
        a_hi = min(86, int(math.floor(dial.sector_max_deg - 0.3)))
        if a_lo > a_hi:
            if dial.sector_min_deg <= 87.5:
                clamped = min(86, max(-38, int(round(dial.sector_min_deg))))
                return (clamped, clamped)
            return None
        return (a_lo, a_hi)

    if dial.angle_deg is not None:
        span = float(np.clip(known_weapon_span_deg or 30.0, 12.0, 56.0))
        half = 0.5 * span
        est_lo = dial.angle_deg - half
        est_hi = dial.angle_deg + half
        if est_lo > 88.5:
            return None
        a_lo = max(-35, int(round(est_lo)))
        a_hi = min(86, int(round(est_hi)))
        if a_lo > a_hi:
            clamped = min(86, max(-35, a_lo))
            return (clamped, clamped)
        return (a_lo, a_hi)

    return (18, 65)


def _resolve_allowed_angle_bounds(
    dial: AngleDialState,
    known_weapon_span_deg: Optional[float] = None,
) -> Tuple[int, int]:
    """Resolve the weapon's currently allowed `[a_lo, a_hi]` world launch angle bounds.

    Always honors `dial.sector_min_deg..sector_max_deg` first; never collapses an over-90° sector
    into a backward angle `> 86°`.
    """
    fwd = _resolve_forward_angle_bounds(dial, known_weapon_span_deg)
    if fwd is not None:
        return fwd
    return (86, 86)


def _resolve_reverse_world_angle_bounds(
    dial: AngleDialState,
    known_weapon_span_deg: Optional[float] = None,
) -> Optional[Tuple[int, int]]:
    """When facing AWAY from the enemy (`back_facing`), extract the `> 90°` portion of the red sector
    and map it to equivalent forward world launch angles toward the enemy (`world = 180° - dial`).

    Example: facing left (away from a right-side enemy) with red sector `[86°, 118°]` gives dial angles
    `[93°..117°]`, which launch shells RIGHTWARD toward the enemy at world angles `[63°..87°]`!
    """
    if (
        dial.sector_min_deg is not None
        and dial.sector_max_deg is not None
        and (dial.sector_max_deg - dial.sector_min_deg) >= 5.0
    ):
        d_lo = max(93.0, float(dial.sector_min_deg) + 0.5)
        d_hi = min(165.0, float(dial.sector_max_deg) - 0.5)
    elif dial.angle_deg is not None and dial.angle_deg >= 93.0:
        span = float(np.clip(known_weapon_span_deg or 30.0, 12.0, 56.0))
        half = 0.5 * span
        d_lo = max(93.0, float(dial.angle_deg) - half)
        d_hi = min(165.0, float(dial.angle_deg) + half)
    else:
        return None

    if d_lo > d_hi:
        return None

    w_lo = max(15, int(math.ceil(180.0 - d_hi)))
    w_hi = min(87, int(math.floor(180.0 - d_lo)))
    if w_lo > w_hi:
        return None
    return (w_lo, w_hi)


def _best_range_angle_in_sector(
    dx: float,
    dy: float,
    wind_eff: float,
    a_lo: int,
    a_hi: int,
    params: PhysicsParams,
    *,
    max_force: float = 98.5,
) -> Optional[Tuple[int, float]]:
    """Return `(best_angle_deg, best_force)` inside `[a_lo, a_hi]` whose physical trajectory lands closest
    to `(dx, dy)` when exact `solve_force_for_angle` fails across the sector (e.g. out-of-range headwind
    on a steep uphill sector `[69°..85°]` where `69°` reaches much farther than `85°`!).
    """
    if a_lo > a_hi:
        return None
    best_ang: Optional[int] = None
    best_force: float = float(max_force)
    best_err: float = float("inf")

    for ang in range(int(a_lo), int(a_hi) + 1):
        if ang <= 2 and dy >= -0.08:
            continue
        ang_f = float(ang)
        res = landing_x(ang_f, max_force, dy, wind_eff, params)
        if res is not None:
            x_hit, _ = res
            cand_f = float(max_force)
            err = abs(x_hit - dx)
            # If full power overshoots (rare, e.g. point-blank forced low sector), bisect force down
            if x_hit > dx + 0.5:
                lo_f, hi_f = 10.0, float(max_force)
                for _ in range(10):
                    mid_f = 0.5 * (lo_f + hi_f)
                    r_m = landing_x(ang_f, mid_f, dy, wind_eff, params)
                    if r_m is None or r_m[0] < dx:
                        lo_f = mid_f
                    else:
                        hi_f = mid_f
                r_best = landing_x(ang_f, hi_f, dy, wind_eff, params)
                if r_best is not None and abs(r_best[0] - dx) < err:
                    cand_f = hi_f
                    err = abs(r_best[0] - dx)
        else:
            # Target elevation `dy` exceeds max apex height at this angle: rank by how high apex climbs
            t_ap, y_ap = apex_time_and_height(ang_f, max_force, params)
            x_ap, _ = position_at(t_ap, ang_f, max_force, wind_eff, params)
            cand_f = float(max_force)
            err = 100.0 + abs(dy - y_ap) * 4.0 + abs(x_ap - dx)

        if err < best_err:
            best_err = err
            best_ang = ang
            best_force = cand_f

    if best_ang is None:
        return None
    return (best_ang, round(float(best_force), 1))


def _is_direction_walk_safe(det: Optional[FrameDetection], dir_name: str) -> bool:
    """Quick cliff & map-edge safety gate before walking 1 step in `dir_name` ('left' or 'right')."""
    if det is None or det.terrain_mask is None or det.self_dot is None or dir_name not in ("left", "right"):
        return False
    mask = det.terrain_mask
    H_m, W_m = mask.shape
    scale = float(det.terrain_scale or 1.0)
    sx = int(round(det.self_dot.x * scale))
    sy = int(round(det.self_dot.y * scale))
    if not (3 <= sx < W_m - 3 and 3 <= sy < H_m - 3):
        return False

    bx1_c = int(round(det.minimap_bounds[0] * scale)) if det.minimap_bounds else 1
    bx2_c = int(round(det.minimap_bounds[2] * scale)) if det.minimap_bounds else (W_m - 2)
    dir_sign = 1 if dir_name == "right" else -1
    step_near = max(3, int(round(4.0 * scale)))
    step_far = max(step_near + 6, int(round(13.0 * scale)))
    x_a = sx + dir_sign * step_near
    x_b = sx + dir_sign * step_far
    lo_x, hi_x = min(x_a, x_b), max(x_a, x_b)
    if lo_x <= bx1_c + 2 or hi_x >= bx2_c - 2:
        return False

    y_lo = max(1, sy - max(6, int(round(8.0 * scale))))
    y_hi = min(H_m, sy + max(10, int(round(13.0 * scale))))
    foot_strip = mask[y_lo:y_hi, lo_x : hi_x + 1]
    if foot_strip.size == 0:
        return False
    # At least 70% of columns must have solid ground underfoot (rejects cliffs & pits)
    return float(foot_strip.any(axis=0).mean()) >= 0.70


def estimate_slope_reposition_direction(
    det: Optional[FrameDetection],
    *,
    req_facing_sign: int,
    need_angle_delta: float,
    cur_slope_hint_deg: Optional[float] = None,
) -> Optional[str]:
    """Inspect nearby minimap terrain around `self_dot` to find a cliff-safe left/right move onto a slope.

    - `need_angle_delta > 0`: current weapon sector is too LOW (cannot arch over obstacle or reach high target),
      so we look for an adjacent uphill slope rising toward `req_facing_sign` (or safe step-back from a close wall).
    - `need_angle_delta < 0`: current weapon sector is too HIGH (target is steep below), so we look for an
      adjacent downhill slope dipping toward `req_facing_sign`.
    - Strictly refuses cliff drop-offs / pits and sheer impassable walls.
    """
    if (
        det is None
        and need_angle_delta == 0.0
        or det is None
        or det.terrain_mask is None
        or det.self_dot is None
        or abs(need_angle_delta) < 1.5
    ):
        return None

    mask = det.terrain_mask
    H_m, W_m = mask.shape
    scale = float(det.terrain_scale or 1.0)
    sx = int(round(det.self_dot.x * scale))
    sy = int(round(det.self_dot.y * scale))
    if not (3 <= sx < W_m - 3 and 3 <= sy < H_m - 3):
        return None

    def _surface_y(col_x: int, ref_y: int) -> Optional[int]:
        if not (1 <= col_x < W_m - 1):
            return None
        head_top = max(1, ref_y - max(10, int(round(12 * scale))))
        head_bot = max(head_top + 1, ref_y - max(3, int(round(3 * scale))))
        if mask[head_top:head_bot, col_x].all():
            return None  # Sheer solid wall above head height
        y_lo = max(1, ref_y - max(13, int(round(15 * scale))))
        y_hi = min(H_m - 1, ref_y + max(13, int(round(15 * scale))))
        col = mask[y_lo : y_hi + 1, col_x]
        above = mask[y_lo - 1 : y_hi, col_x]
        surf_idxs = np.where(col & (~above))[0]
        if len(surf_idxs) == 0:
            return None  # Cliff drop-off / pit (all air) or buried solid interior
        # Pick surface closest to ref_y
        best_i = min(surf_idxs.tolist(), key=lambda i: abs((y_lo + int(i)) - ref_y))
        return y_lo + int(best_i)

    y_raw = _surface_y(sx, sy)
    d_probe = max(2, int(round(3.0 * scale)))
    # `build_terrain_mask` clears a circular dot-suppression hole (`r≈7.6px` canonical) around `self_dot`.
    # Inside `±8px` of `sx`, `_surface_y` either returns `None` or hits the curved bottom rim of that fake
    # circular hole (`y_raw >= sy + 4.5*scale`), fooling slope/cliff checks! Detect the dot hole and anchor
    # footing, slope, and walkable-ground probing strictly outside `dot_hole_r`!
    dot_hole_r = max(6, int(round(8.5 * scale)))
    in_dot_hole = (y_raw is None) or (y_raw >= sy + max(4, int(round(4.5 * scale))))

    def _nearest_surface(dir_sign: int, start_st: int, max_st: int, ref_y: int) -> Optional[Tuple[int, int]]:
        for st in range(start_st, max_st + 1):
            cx = sx + dir_sign * st
            yc = _surface_y(cx, ref_y)
            if yc is not None:
                return (cx, yc)
        return None

    anchor_start = (dot_hole_r + 1) if in_dot_hole else d_probe
    left_anchor = _nearest_surface(-1, anchor_start, dot_hole_r + max(10, int(round(12.0 * scale))), sy)
    right_anchor = _nearest_surface(+1, anchor_start, dot_hole_r + max(10, int(round(12.0 * scale))), sy)

    if not in_dot_hole and y_raw is not None:
        y0 = y_raw
    elif left_anchor is not None and right_anchor is not None:
        t_lerp = float(sx - left_anchor[0]) / max(1.0, float(right_anchor[0] - left_anchor[0]))
        y0 = int(round(left_anchor[1] + t_lerp * (right_anchor[1] - left_anchor[1])))
    elif left_anchor is not None:
        y0 = left_anchor[1]
    elif right_anchor is not None:
        y0 = right_anchor[1]
    else:
        y0 = sy

    yb0 = None if in_dot_hole else _surface_y(sx - req_facing_sign * d_probe, y0)
    yf0 = None if in_dot_hole else _surface_y(sx + req_facing_sign * d_probe, y0)
    if yb0 is not None and yf0 is not None:
        slope0_deg = math.degrees(math.atan2(float(yb0 - yf0), float(2 * d_probe)))
    elif left_anchor is not None and right_anchor is not None:
        back_pt = left_anchor if req_facing_sign > 0 else right_anchor
        front_pt = right_anchor if req_facing_sign > 0 else left_anchor
        span_px = max(2.0, abs(float(front_pt[0] - back_pt[0])))
        slope0_deg = math.degrees(math.atan2(float(back_pt[1] - front_pt[1]), span_px))
    elif cur_slope_hint_deg is not None:
        slope0_deg = float(cur_slope_hint_deg)
    else:
        slope0_deg = 0.0

    # Check if there is a close front obstacle within ~1.4 距 in front of self_dot (where backing up helps clearance)
    front_wall_close = False
    if need_angle_delta > 0:
        fx1 = max(0, min(W_m, sx + req_facing_sign * max(4, int(round(5 * scale)))))
        fx2 = max(0, min(W_m, sx + req_facing_sign * max(16, int(round(20 * scale)))))
        xa, xb = min(fx1, fx2), max(fx1, fx2)
        ya = max(0, y0 - max(16, int(round(22 * scale))))
        yb = max(ya + 1, y0 - max(3, int(round(4 * scale))))
        if xb > xa and mask[ya:yb, xa:xb].any():
            front_wall_close = True

    best_dir: Optional[str] = None
    best_score = 3.0  # Require at least +3.0° effective angle/clearance benefit before spending stamina to walk

    step_near = (dot_hole_r + 1) if in_dot_hole else max(3, int(round(4.0 * scale)))
    step_mid = max(step_near + d_probe, int(round(9.0 * scale)))
    step_far = max(step_mid + max(8, int(round(10.0 * scale))), int(round(22.0 * scale)))
    step_inc = max(2, int(round(2.0 * scale)))
    max_step_dy = max(6, int(round(7.5 * scale)))
    bx1_lim = (int(round(det.minimap_bounds[0] * scale)) + 2) if det.minimap_bounds else 2
    bx2_lim = (int(round(det.minimap_bounds[2] * scale)) - 2) if det.minimap_bounds else (W_m - 3)

    for dir_name, dir_sign in (("left", -1), ("right", 1)):
        # Verify continuous cliff-free walkable ground outward past any cleared dot-suppression hole
        y_prev = y0
        found_solid = False
        walk_pts: List[Tuple[int, int]] = []
        for st in range(step_near, step_far + 1, step_inc):
            cx = sx + dir_sign * st
            if cx <= bx1_lim or cx >= bx2_lim:
                break
            yc = _surface_y(cx, y_prev)
            if yc is None:
                # Allow missing surface strictly inside our own cleared dot-suppression hole (or narrow
                # dark-sail gap right adjacent to it before reaching solid deck), never after a cliff drop!
                if in_dot_hole and not found_solid and st <= dot_hole_r + max(6, int(round(7.0 * scale))):
                    continue
                break
            if found_solid and abs(yc - y_prev) > max_step_dy:
                break
            if not found_solid and abs(yc - y0) > max(12, int(round(14.0 * scale))):
                break
            found_solid = True
            y_prev = yc
            if st >= step_mid:
                walk_pts.append((cx, yc))

        if not walk_pts:
            continue

        for x_dest, yd in walk_pts:
            y_back = _surface_y(x_dest - req_facing_sign * d_probe, yd)
            y_front = _surface_y(x_dest + req_facing_sign * d_probe, yd)
            if y_back is None or y_front is None:
                continue

            dest_slope_deg = math.degrees(math.atan2(float(y_back - y_front), float(2 * d_probe)))
            tilt_delta = dest_slope_deg - slope0_deg
            # Higher ground elevation `(y0 - yd) > 0` also directly helps clear obstacles!
            elev_bonus = 0.8 * float(y0 - yd) if need_angle_delta > 0 else 0.0
            back_bonus = 4.5 if (front_wall_close and need_angle_delta > 0 and dir_sign == -req_facing_sign) else 0.0

            if need_angle_delta > 0:
                utility = tilt_delta + elev_bonus + back_bonus
            else:
                utility = -tilt_delta

            if utility > best_score:
                best_score = utility
                best_dir = dir_name

    # Fallback when live angle dial confirms we are trapped on a steep uphill slope (`cur_slope_hint >= 12°`)
    # needing a big downward angle shift (`<= -8°`, e.g. Pirate Ship ceiling trap `[64°..86°]`), yet foreground
    # ship railings/dome silhouettes painted solid by ONNX sit above `sy`: step safely inward onto verified
    # solid footing away from map edges (closed-loop verified by live angle dial after step 1!).
    if best_dir is None and need_angle_delta <= -8.0 and cur_slope_hint_deg is not None and cur_slope_hint_deg >= 12.0:
        bx1_c = int(round(det.minimap_bounds[0] * scale)) if det.minimap_bounds else 0
        bx2_c = int(round(det.minimap_bounds[2] * scale)) if det.minimap_bounds else (W_m - 1)
        edge_pad = max(14, int(round(0.10 * max(1, bx2_c - bx1_c))))
        # Prefer walking inward toward enemy/center first (climbing onto flat dome crest), else outward if safe
        order = (("left", -1), ("right", 1)) if req_facing_sign < 0 else (("right", 1), ("left", -1))
        for dir_name, dir_sign in order:
            x_chk1 = sx + dir_sign * max(4, int(round(5.0 * scale)))
            x_chk2 = sx + dir_sign * max(12, int(round(15.0 * scale)))
            lo_x, hi_x = min(x_chk1, x_chk2), max(x_chk1, x_chk2)
            if lo_x < bx1_c + edge_pad or hi_x > bx2_c - edge_pad:
                continue
            foot_strip = mask[min(H_m - 1, sy) : min(H_m, sy + max(10, int(round(14.0 * scale)))), lo_x : hi_x + 1]
            if foot_strip.size > 0 and float(foot_strip.any(axis=0).mean()) >= 0.85:
                return dir_name

    return best_dir


def plan_ballistic_turn(
    *,
    dx: float,
    dy: float,
    wind_eff: float,
    dial: AngleDialState,
    params: PhysicsParams,
    det: Optional[FrameDetection] = None,
    trident_max_dx: float = 9.0,
    tactic_style: str = "smart_siege",
    known_weapon_span_deg: Optional[float] = None,
    thick_obstacle_units: float = 0.95,
    indestructible_zones: Sequence[IndestructibleZone] = (),
    blocked_angle_bands: Sequence[BlockedAngleBand] = (),
    facing_sign: Optional[int] = None,
    _angle_bounds_override: Optional[Tuple[int, int]] = None,
) -> Optional[BallisticShotPlan]:
    """Compute the optimal reachable & shell-clearance-verified `(angle_deg, force)` strictly inside the weapon's allowed angle range."""
    if dx <= 0.05:
        dx = 0.35

    # Respect the equipped weapon's live terrain-tilted allowed angle sector first!
    if _angle_bounds_override is not None:
        a_lo, a_hi = _angle_bounds_override
    else:
        fwd_bounds = _resolve_forward_angle_bounds(dial, known_weapon_span_deg)
        if fwd_bounds is None:
            return None
        a_lo, a_hi = fwd_bounds

    has_terrain = (
        det is not None
        and det.terrain_mask is not None
        and det.self_dot is not None
        and det.enemy_dot is not None
        and det.box_width is not None
    )
    # Pre-dilate terrain mask by 2px once (~0.3 ms) to model physical artillery shell radius so
    # trajectories never graze 1-2px above a floating zeppelin / overhang / pillar cap only to clip it live!
    det_shell: Optional[FrameDetection] = None
    overhead_ceiling: Tuple[bool, float, float] = (False, 0.0, 0.0)
    if has_terrain and det is not None and det.terrain_mask is not None:
        from dataclasses import replace

        overhead_ceiling = detect_overhead_ceiling(det)
        det_shell = replace(det, terrain_mask=_dilate_sep(det.terrain_mask, 2))
    has_ceiling = bool(overhead_ceiling[0])

    cur_ang = dial.angle_deg if dial.angle_deg is not None else 0.5 * (a_lo + a_hi)
    close_for_trident = dx <= trident_max_dx
    eff_facing = facing_sign if facing_sign in (-1, 1) else (1 if dial.facing == "right" else (-1 if dial.facing == "left" else 1))
    self_norm = (
        minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
        if (det is not None and det.self_dot is not None)
        else None
    )

    raw_clean: List[Tuple[int, ShotSolution, ObstructionResult]] = []
    tight_clean: List[Tuple[float, int, ShotSolution, ObstructionResult]] = []
    dig_candidates: List[Tuple[float, float, bool, int, ShotSolution, ObstructionResult]] = []
    blocked_angles: List[int] = []

    for ang in range(a_lo, a_hi + 1):
        # Allow negative / near-zero weapon angles when shooting downhill (`dy < -0.08`),
        # while avoiding flat/downward shots when target is at or above our elevation.
        if ang <= 2 and dy >= -0.08:
            continue
        sol = solve_force_for_angle(dx, dy, wind_eff, float(ang), params, max_force=98.5)
        if sol is None or not (4.0 <= sol.force <= 98.5):
            continue
        obs = (
            check_trajectory_obstruction(
                det_shell,
                sol,
                dx,
                dy,
                wind_eff,
                params,
                num_points=160,
                overhead_ceiling=overhead_ceiling,
            )
            if det_shell is not None
            else ObstructionResult(blocked=False)
        )
        if not obs.blocked:
            raw_clean.append((ang, sol, obs))
        else:
            blocked_angles.append(ang)
            # Also measure true un-dilated obstacle thickness so bunker-buster picks the thinnest cover!
            raw_obs = (
                check_trajectory_obstruction(
                    det,
                    sol,
                    dx,
                    dy,
                    wind_eff,
                    params,
                    num_points=160,
                    overhead_ceiling=overhead_ceiling,
                )
                if (has_terrain and det is not None)
                else obs
            )
            eff_obs = raw_obs if raw_obs.blocked else obs
            solid_u = raw_obs.solid_distance_units if raw_obs.blocked else (obs.solid_distance_units * 0.35)
            first_seg_u = raw_obs.first_segment_units if raw_obs.blocked else (obs.first_segment_units * 0.35)
            seg_cnt = raw_obs.segment_count if raw_obs.blocked else (1 if obs.blocked else 0)
            hit_dist_u = raw_obs.first_hit_dist_units if raw_obs.blocked else obs.first_hit_dist_units
            hit_prog = raw_obs.hit_progress if raw_obs.blocked else obs.hit_progress
            ceil_pen = 28.0 if (obs.ceiling_blocked or raw_obs.ceiling_blocked) else 0.0
            # Check if impact point lies inside a confirmed indestructible obstacle zone!
            hit_indestructible = False
            if indestructible_zones and det is not None and det.minimap_bounds is not None:
                hp_pt = raw_obs.hit_point if raw_obs.hit_point is not None else obs.hit_point
                hp_norm = minimap_point_to_norm(hp_pt, det.minimap_bounds)
                if hp_norm is not None and any(z.contains_norm(hp_norm[0], hp_norm[1]) for z in indestructible_zones):
                    hit_indestructible = True
            # Tier-2 tight-clearance clean shot: true un-dilated trajectory is 100% CLEAR (`not raw_obs.blocked`)
            # and only grazes the 2px safety dilation slightly (`<= 0.40u`). Prefer Tier-1 padded clean shots
            # whenever available, but treat Tier-2 as clean direct damage (double +43% / direct Ultimate)
            # instead of wasting `+2连发` on thin air!
            if (
                has_terrain
                and not raw_obs.blocked
                and not obs.ceiling_blocked
                and not obs.out_of_bounds
                and not hit_indestructible
                and obs.solid_distance_units <= 0.60
            ):
                t_cost = (
                    obs.solid_distance_units * 8.0
                    + (1.4 * (sol.force - 91.5) if sol.force > 91.5 else 0.0)
                    + (0.8 * (16.0 - sol.force) if sol.force < 16.0 and dx > 2.5 else 0.0)
                    + 0.35 * abs(sol.wind_drift_per_05)
                    + 0.90 * abs(sol.force_sensitivity)
                    + 0.022 * abs(float(ang) - cur_ang)
                )
                if blocked_angle_bands:
                    for band in blocked_angle_bands:
                        if band.matches(float(ang), eff_facing, self_norm[0] if self_norm else None, self_norm[1] if self_norm else None):
                            t_cost += 26.0 * float(min(3, band.misses))
                            break
                tight_clean.append((t_cost, ang, sol, raw_obs))
            indestr_pen = 140.0 if hit_indestructible else 0.0
            # Respect blacklisted angle bands (e.g. from `dig_ineffective` or `invisible_obstacle`) in dig mode too!
            dig_band_pen = 0.0
            if blocked_angle_bands:
                for band in blocked_angle_bands:
                    if band.matches(float(ang), eff_facing, self_norm[0] if self_norm else None, self_norm[1] if self_norm else None):
                        dig_band_pen = 35.0 * float(min(3, band.misses))
                        break
            # Strongly prioritize the EASIEST-TO-BREACH path:
            # - Total solid rock (`*6.5`) + thickness of the FIRST barrier (`*3.0`, so shell #1-2 punches right through!)
            # - Multi-barrier penalty (`+2.2` per extra separate floating wall/island)
            # - Avoid point-blank self-blast walls (`<1.15u` from muzzle with `>=0.65u` rock)
            # - Prefer thin enemy-side crust (`hp >= 0.78`, `solid_u <= 1.25u`) where shell #1 splashes/buries immediately!
            point_blank_pen = 4.2 if (0.0 < hit_dist_u < 1.15 and first_seg_u >= 0.65) else 0.0
            enemy_crust_bonus = (
                -1.5
                if (hit_prog >= 0.78 and solid_u <= 1.25 and not hit_indestructible and not (obs.ceiling_blocked or raw_obs.ceiling_blocked))
                else 0.0
            )
            multi_wall_pen = max(0, int(seg_cnt) - 1) * 2.2
            # On overhead-ceiling maps (e.g. Pirate Ship), gently steer away from upper roof without overriding thin breaches
            roof_ang_pen = (0.15 * max(0.0, float(ang) - 56.0)) if has_ceiling else 0.0
            d_cost = (
                (500.0 if (obs.out_of_bounds or raw_obs.out_of_bounds) else 0.0)
                + indestr_pen
                + ceil_pen
                + dig_band_pen
                + solid_u * 6.5
                + first_seg_u * 3.0
                + multi_wall_pen
                + point_blank_pen
                + enemy_crust_bonus
                + roof_ang_pen
                + (0.45 * (sol.force - 92.0) if sol.force > 92.0 else 0.0)
                + (0.40 * (18.0 - sol.force) if sol.force < 18.0 and dx > 2.5 else 0.0)
                + 0.015 * abs(float(ang) - cur_ang)
            )
            dig_candidates.append((d_cost, solid_u, hit_indestructible, ang, sol, eff_obs))

    had_blocked = len(blocked_angles) > 0
    if raw_clean:
        scored_clean: List[Tuple[float, int, ShotSolution, ObstructionResult]] = []
        for ang, sol, obs in raw_clean:
            cost = 0.0
            if sol.force > 91.5:
                cost += (sol.force - 91.5) * 1.4
            elif sol.force < 16.0 and dx > 2.5:
                cost += (16.0 - sol.force) * 0.8
            # Uphill shots (`dy > 0.6`): keep >= 14° clearance above the straight line-of-sight
            # `atan2(dy, dx)` (e.g. dx=3.4, dy=+4.0 -> LOS=50°, never skim at 55..58° where ±1° dial error
            # shifts required force by ±7..15力 and clips the enemy's ledge!).
            if dy > 0.6:
                los_deg = math.degrees(math.atan2(dy, max(0.1, dx)))
                if ang < los_deg + 14.0:
                    cost += (los_deg + 14.0 - ang) * 0.48
            if dx <= 6.5 and sol.force > 62.0:
                cost += (sol.force - 62.0) * 0.45

            # Safety margin away from blocked obstacle lips: dead-center narrow corridors & never graze 1..2° lips!
            has_overhead_block = has_ceiling or (had_blocked and any(b_ang > ang for b_ang in blocked_angles))
            if had_blocked:
                min_gap = min(abs(ang - b_ang) for b_ang in blocked_angles)
                if min_gap <= 1:
                    cost += 6.0 if has_overhead_block else 5.0
                elif min_gap == 2:
                    cost += 3.0 if has_overhead_block else 2.4
                elif min_gap == 3:
                    cost += 1.4 if has_overhead_block else 0.9
                elif min_gap == 4 and has_overhead_block:
                    cost += 0.5

            if tactic_style == "high_lob" and not has_overhead_block:
                # Prefer 65°..80° high-lob top-down strikes ONLY when upper airspace isn't roof-blocked!
                if ang < 64:
                    cost += (64 - ang) * 0.32
                else:
                    cost += 0.18 * abs(ang - 72)
            else:
                # Score ALL clean angles by wind robustness & force stability
                wind_w = 0.22 if had_blocked else 0.48
                cost += wind_w * abs(sol.wind_drift_per_05) + 0.90 * abs(sol.force_sensitivity)

            # Penalize angle bands that produced 0 enemy damage from this same spot earlier in the match
            if blocked_angle_bands:
                for band in blocked_angle_bands:
                    if band.matches(float(ang), eff_facing, self_norm[0] if self_norm else None, self_norm[1] if self_norm else None):
                        cost += 26.0 * float(min(3, band.misses))
                        break

            cost += 0.022 * abs(float(ang) - cur_ang)
            scored_clean.append((cost, ang, sol, obs))

        scored_clean.sort(key=lambda item: item[0])
        _, best_ang, best_sol, best_obs = scored_clean[0]
        # If even the winning "unobstructed" angle hits a blacklisted band AND we already suffered >=2
        # zero-damage misses from this standing spot (e.g. unsegmented floating candy-cane platform),
        # promote to dig mode (`+2 + +2`) so we blast straight through the invisible barrier!
        all_clean_banned_misses = 0
        if blocked_angle_bands:
            best_hit_band = any(
                b.matches(float(best_ang), eff_facing, self_norm[0] if self_norm else None, self_norm[1] if self_norm else None)
                for b in blocked_angle_bands
            )
            if best_hit_band:
                all_clean_banned_misses = sum(
                    int(b.misses)
                    for b in blocked_angle_bands
                    if b.facing_sign == eff_facing
                    and (
                        self_norm is None
                        or math.hypot(b.self_nx - self_norm[0], b.self_ny - self_norm[1]) <= 0.065
                    )
                )
        if all_clean_banned_misses >= 2:
            return BallisticShotPlan(
                target_angle_deg=best_ang,
                target_force=round(best_sol.force, 1),
                solution=best_sol,
                obstruction=best_obs,
                use_trident=False,
                is_dig_shot=True,
                tier_tag="穿山破掩体",
                obstacle_thickness_units=0.8,
            )
        is_corridor_thread = (best_ang < 64) and (
            has_ceiling or (had_blocked and any(b_ang > best_ang for b_ang in blocked_angles))
        )
        if is_corridor_thread:
            tag = "穿隙半抛" if best_ang >= 46 else "穿隙平射"
        elif had_blocked and best_ang >= 55:
            tag = "高抛越障"
        elif best_ang >= 66:
            tag = "高抛"
        elif best_ang >= 46:
            tag = "半抛"
        else:
            tag = "直瞄低抛"
        return BallisticShotPlan(
            target_angle_deg=best_ang,
            target_force=round(best_sol.force, 1),
            solution=best_sol,
            obstruction=best_obs,
            use_trident=bool(close_for_trident and best_ang <= 54 and not had_blocked),
            is_dig_shot=False,
            tier_tag=tag,
        )

    if tight_clean:
        tight_clean.sort(key=lambda item: item[0])
        _, best_ang, best_sol, best_raw_obs = tight_clean[0]
        return BallisticShotPlan(
            target_angle_deg=best_ang,
            target_force=round(best_sol.force, 1),
            solution=best_sol,
            obstruction=best_raw_obs,
            use_trident=False,
            is_dig_shot=False,
            tier_tag="微隙直击",
        )

    if dig_candidates:
        dig_candidates.sort(key=lambda item: item[0])
        _, best_solid_u, best_indestr, best_ang, best_sol, best_obs = dig_candidates[0]
        is_thick = best_solid_u >= thick_obstacle_units
        tier_lbl = (
            "不可破坏障受阻"
            if best_indestr
            else ("双连发破厚障" if is_thick else "穿山破掩体")
        )
        return BallisticShotPlan(
            target_angle_deg=best_ang,
            target_force=round(best_sol.force, 1),
            solution=best_sol,
            obstruction=best_obs,
            use_trident=False,
            is_dig_shot=True,
            tier_tag=tier_lbl,
            obstacle_thickness_units=round(float(best_solid_u), 2),
            indestructible_blocked=bool(best_indestr),
        )

    return None


def plan_reverse_ballistic_turn(
    *,
    dx: float,
    dy: float,
    wind_eff: float,
    dial: AngleDialState,
    params: PhysicsParams,
    det: Optional[FrameDetection] = None,
    tactic_style: str = "smart_siege",
    known_weapon_span_deg: Optional[float] = None,
    thick_obstacle_units: float = 0.95,
    indestructible_zones: Sequence[IndestructibleZone] = (),
    blocked_angle_bands: Sequence[BlockedAngleBand] = (),
    facing_sign: int = 1,
) -> Optional[BallisticShotPlan]:
    """Plan a classic TNT reverse-facing (`反身倒挂`) shot when the character is facing AWAY from the
    enemy (`back_facing`) and the weapon's red sector extends past vertical (`> 90°`, e.g. `93°..125°`).

    Physical equivalence: facing away and firing at dial angle `θ_dial ∈ [93°, 165°]` launches the shell
    toward the enemy at world launch angle `α_world = 180° - θ_dial` with IDENTICAL `dx`, `dy`, `wind_eff`,
    required force, and trajectory obstruction (e.g., reverse `100°` == forward `80°`!).
    """
    rev_bounds = _resolve_reverse_world_angle_bounds(dial, known_weapon_span_deg)
    if rev_bounds is None:
        return None
    w_lo, w_hi = rev_bounds
    cur_world = (
        (180.0 - float(dial.angle_deg))
        if (dial.angle_deg is not None and dial.angle_deg > 90.0)
        else 0.5 * (w_lo + w_hi)
    )
    sim_dial = AngleDialState(
        facing="right" if facing_sign > 0 else "left",
        angle_deg=cur_world,
        sector_min_deg=float(w_lo),
        sector_max_deg=float(w_hi),
        confidence=dial.confidence,
    )
    plan = plan_ballistic_turn(
        dx=dx,
        dy=dy,
        wind_eff=wind_eff,
        dial=sim_dial,
        params=params,
        det=det,
        trident_max_dx=0.0,
        tactic_style=tactic_style,
        known_weapon_span_deg=known_weapon_span_deg,
        thick_obstacle_units=thick_obstacle_units,
        indestructible_zones=indestructible_zones,
        blocked_angle_bands=blocked_angle_bands,
        facing_sign=facing_sign,
        _angle_bounds_override=rev_bounds,
    )
    if plan is None:
        return None
    if plan.indestructible_blocked:
        rev_tag = "反身倒挂不可破障"
    elif plan.is_dig_shot:
        rev_tag = "反身倒挂破障"
    else:
        rev_tag = "反身倒挂"
    return BallisticShotPlan(
        target_angle_deg=plan.target_angle_deg,
        target_force=plan.target_force,
        solution=plan.solution,
        obstruction=plan.obstruction,
        use_trident=False,
        is_dig_shot=plan.is_dig_shot,
        tier_tag=rev_tag,
        obstacle_thickness_units=plan.obstacle_thickness_units,
        indestructible_blocked=plan.indestructible_blocked,
        use_reverse_facing=True,
    )


class BallisticTurnExecutor:
    """Executes one complete real-ballistic AI attack turn via pure ADB touch servoing."""

    def __init__(
        self,
        driver: AdbDriver,
        params: PhysicsParams,
        calibrator: PowerChargeCalibrator,
        *,
        turn_cfg: Optional[BallisticTurnConfig] = None,
        stop_event: Optional[threading.Event] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_state: Optional[Callable[[str, str, str], None]] = None,
        on_frame: Optional[Callable[[np.ndarray, Optional[Tuple[float, float]]], None]] = None,
        analyze_fn: Optional[Callable[[np.ndarray], FrameDetection]] = None,
        memory_store: Optional[BattleMemoryStore] = None,
    ) -> None:
        self.driver = driver
        self.params = params
        self.calibrator = calibrator
        self.cfg = turn_cfg or BallisticTurnConfig()
        self._stop_event = stop_event
        self._on_log = on_log
        self._on_state = on_state
        self._on_frame = on_frame
        self._analyze_fn = analyze_fn
        self._memory_store = memory_store
        self._ms_per_deg = float(self.cfg.angle_hold_ms_per_deg)
        self.observed_weapon_span_deg: Optional[float] = self.cfg.known_weapon_span_deg
        self._last_self_hp_bar: Optional[InWorldHpBar] = None

    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(msg)
            except Exception:
                pass

    def _set_state(self, code: str, label: str, detail: str = "") -> None:
        if self._on_state is not None:
            try:
                self._on_state(code, label, detail)
            except Exception:
                pass

    def _sleep(self, sec: float) -> bool:
        if self._stop_event is not None:
            return not self._stop_event.wait(max(0.0, sec))
        time.sleep(max(0.0, sec))
        return True

    def _grab(self, target: Optional[Tuple[float, float]] = None) -> Optional[np.ndarray]:
        f = self.driver.capture_frame()
        if f is not None and self._on_frame is not None:
            try:
                self._on_frame(f, target)
            except Exception:
                pass
        return f

    def _enrich_detection(self, frame: np.ndarray, det: FrameDetection, match_team: str) -> FrameDetection:
        iw_blue, iw_red = detect_inworld_hp_bars_both(frame)
        self._last_self_hp_bar = iw_blue if match_team == "blue" else iw_red
        apply_inworld_hp_fusion(
            det,
            inworld_blue=iw_blue,
            inworld_red=iw_red,
            self_team=match_team,
            units_per_screen=self.params.units_per_screen,
        )
        return det

    def _rescue_missing_enemy_geometry(
        self,
        frame: np.ndarray,
        det: FrameDetection,
        match_team: str,
    ) -> Tuple[np.ndarray, FrameDetection]:
        """If enemy dot was occluded on minimap, tap opposite-team BattleInfo row to pan & lock enemy."""
        if det.dx is not None and det.dy is not None and det.facing in (-1, 1):
            return (frame, det)

        enemy_team = "blue" if match_team == "red" else "red"
        rows = detect_battle_info_rows(frame)
        if not rows:
            self.driver.tap_norm(*BTN_BATTLE_INFO_TOGGLE)
            if not self._sleep(0.55):
                return (frame, det)
            f2 = self._grab()
            if f2 is not None:
                frame = f2
                rows = detect_battle_info_rows(frame)

        enemy_rows = [r for i, r in enumerate(rows) if i > 0 and r.team == enemy_team and r.hp_green_frac > 0.008]
        if not enemy_rows:
            enemy_rows = [r for i, r in enumerate(rows) if i > 0 and r.team == enemy_team]
        if enemy_rows and self._analyze_fn is not None:
            er = enemy_rows[0]
            self._log("小地图敌方点暂缺，点击右上战斗信息敌方行辅助定位...")
            self.driver.tap_norm(er.tap_rx, er.ry)
            if self._sleep(0.65):
                f_pan = self._grab()
                if f_pan is not None:
                    det_pan = self._enrich_detection(f_pan, self._analyze_fn(f_pan), match_team)
                    if det_pan.dx is not None and det_pan.dy is not None:
                        # Tap our own row rows[0] to snap camera back before adjusting dial
                        if rows:
                            self.driver.tap_norm(rows[0].tap_rx, rows[0].ry)
                            self._sleep(0.45)
                        f_back = self._grab()
                        return (f_back if f_back is not None else f_pan, det_pan)
        return (frame, det)

    def _compute_needed_slope_angle_delta(
        self,
        *,
        dx: float,
        dy: float,
        wind_eff: float,
        dial: AngleDialState,
        det: FrameDetection,
        cur_plan: Optional[BallisticShotPlan],
        indestructible_zones: Sequence[IndestructibleZone] = (),
        blocked_angle_bands: Sequence[BlockedAngleBand] = (),
        facing_sign: Optional[int] = None,
    ) -> float:
        """Return desired world-angle shift (`+deg` uphill / `-deg` downhill) if nearby terrain slope
        could unlock a clean unobstructed shot that the current flat-ground weapon sector cannot reach.
        Returns `0.0` if current plan is already clean OR if even ±24° tilt cannot clear the bunker
        (so we preserve 100% stamina for `+2 + +2` bunker-busting instead of pointless walking!).
        """
        if cur_plan is not None and not cur_plan.is_dig_shot:
            return 0.0
        a_lo, a_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
        hypo_dial = AngleDialState(
            facing=dial.facing,
            angle_deg=dial.angle_deg,
            sector_min_deg=float(max(-36, a_lo - 30)),
            sector_max_deg=float(min(86, a_hi + 30)),
            confidence=1.0,
        )
        hypo_plan = plan_ballistic_turn(
            dx=dx,
            dy=dy,
            wind_eff=wind_eff,
            dial=hypo_dial,
            params=self.params,
            det=det,
            trident_max_dx=self.cfg.trident_max_dx,
            tactic_style=self.cfg.tactic_style,
            known_weapon_span_deg=self.observed_weapon_span_deg,
            thick_obstacle_units=self.cfg.thick_obstacle_units,
            indestructible_zones=indestructible_zones,
            blocked_angle_bands=blocked_angle_bands,
            facing_sign=facing_sign,
        )
        if hypo_plan is not None:
            unlocks_from_unreachable = cur_plan is None
            unlocks_clean = not hypo_plan.is_dig_shot
            escapes_indestructible = bool(
                cur_plan is not None and cur_plan.indestructible_blocked and not hypo_plan.indestructible_blocked
            )
            cur_roof_stuck = bool(
                cur_plan is not None
                and (cur_plan.obstruction.ceiling_blocked or cur_plan.obstruction.out_of_bounds)
                and not hypo_plan.obstruction.ceiling_blocked
                and not hypo_plan.obstruction.out_of_bounds
            )
            major_thinning = bool(
                cur_plan is not None
                and cur_plan.obstacle_thickness_units >= 1.25
                and hypo_plan.obstacle_thickness_units <= max(0.55, cur_plan.obstacle_thickness_units * 0.55)
                and (cur_plan.obstacle_thickness_units - hypo_plan.obstacle_thickness_units) >= 0.85
            )
            if unlocks_from_unreachable or unlocks_clean or escapes_indestructible or cur_roof_stuck or major_thinning:
                if hypo_plan.target_angle_deg > a_hi:
                    return float(hypo_plan.target_angle_deg - a_hi)
                if hypo_plan.target_angle_deg < a_lo:
                    return float(hypo_plan.target_angle_deg - a_lo)
        if cur_plan is None:
            # Physics-grounded direction check: find the true closest-impact / max-reach angle within ±35°
            # so a high-angle headwind out-of-range sector `[69°..85°]` ALWAYS requests lowering angle (`< 0`),
            # never blindly asking for `+16°` upward!
            phys_best = _best_range_angle_in_sector(
                dx, dy, wind_eff, max(-36, a_lo - 35), min(86, a_hi + 35), self.params, max_force=98.5
            )
            if phys_best is not None:
                phys_ang, _ = phys_best
                if phys_ang < a_lo:
                    return float(max(-24, phys_ang - a_lo))
                if phys_ang > a_hi:
                    return float(min(24, phys_ang - a_hi))
                return 0.0
            return 16.0 if dy >= -1.2 else -16.0
        return 0.0

    def _maybe_reposition_on_slope(
        self,
        frame: np.ndarray,
        det: FrameDetection,
        dial: AngleDialState,
        plan: Optional[BallisticShotPlan],
        *,
        dx: float,
        dy: float,
        wind_eff: float,
        req_facing_sign: int,
        req_facing: str,
        match_team: str,
        indestructible_zones: Sequence[IndestructibleZone] = (),
        blocked_angle_bands: Sequence[BlockedAngleBand] = (),
    ) -> Tuple[np.ndarray, FrameDetection, AngleDialState, Optional[BallisticShotPlan], float, float, float, Optional[str]]:
        """When the weapon's allowed angle sector at the current spot cannot shoot cleanly, walk 1-2 short
        cliff-safe steps onto an adjacent terrain slope to tilt the character's firing sector into range.
        """
        if not self.cfg.allow_slope_walk:
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        need_delta = self._compute_needed_slope_angle_delta(
            dx=dx,
            dy=dy,
            wind_eff=wind_eff,
            dial=dial,
            det=det,
            cur_plan=plan,
            indestructible_zones=indestructible_zones,
            blocked_angle_bands=blocked_angle_bands,
            facing_sign=req_facing_sign,
        )
        if abs(need_delta) < 1.5:
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        # Ensure we have ample stamina before walking (keep +2 / 43% affordable!)
        slots_pre = classify_skill_bar_slots(frame)
        if not any(s.kind in ("extra_shots", "damage_boost") and s.available for s in slots_pre):
            return (frame, det, dial, plan, dx, dy, wind_eff, None)
        stam_pre = read_inworld_stamina_ratio(frame, self._last_self_hp_bar)
        if stam_pre is not None and stam_pre < 0.55:
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        # Infer a live terrain-tilt hint from the weapon's red sector bounds when clearly perched on a steep
        # slope (e.g. `[64°..86°]` -> `+22°` uphill) so slope walking still finds nearby flat ground even if
        # one side of `self_dot` lies inside the cleared dot-suppression hole or smooth cloth texture.
        cur_slope_hint: Optional[float] = None
        if dial.sector_min_deg is not None and dial.sector_min_deg >= 50.0:
            cur_slope_hint = float(dial.sector_min_deg - 42.0)
        elif dial.sector_max_deg is not None and dial.sector_max_deg <= 42.0:
            cur_slope_hint = float(dial.sector_max_deg - 52.0)

        walk_dir = estimate_slope_reposition_direction(
            det,
            req_facing_sign=req_facing_sign,
            need_angle_delta=need_delta,
            cur_slope_hint_deg=cur_slope_hint,
        )
        if walk_dir not in ("left", "right"):
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        moved_dir: Optional[str] = None
        reversed_once = False
        reversing_this_step = False
        max_steps = 3 if (plan is not None and (plan.obstruction.ceiling_blocked or plan.obstruction.out_of_bounds)) else 2
        step_idx = 0
        while step_idx < max_steps:
            if self._stop_event is not None and self._stop_event.is_set():
                break
            base_ms = self.cfg.slope_walk_ms if step_idx == 0 else int(self.cfg.slope_walk_ms * 0.85)
            if reversing_this_step:
                # Reversal recovery step: walk slightly farther to undo the wrong step and reach the opposite slope
                base_ms = int(round(self.cfg.slope_walk_ms * 1.35))
                reversing_this_step = False
            hold_ms = int(np.clip(base_ms, 180, 520))
            btn_walk = BTN_FACE_RIGHT if walk_dir == "right" else BTN_FACE_LEFT
            dir_cn = "右▶" if walk_dir == "right" else "左◀"
            old_lo, old_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
            self._set_state(
                "BALLISTIC_SLOPE",
                f"斜坡走位破角 ({dir_cn} {hold_ms}ms)",
                f"当前武器扇区 [{old_lo}°..{old_hi}°] 受限，借地形斜坡拓展仰俯角",
            )
            self._log(
                f"📐 当前武器角度范围 [{old_lo}°..{old_hi}°] 受限（需{need_delta:+.0f}°），向{dir_cn}走位 {hold_ms}ms 借斜坡调角..."
            )
            self.driver.touch_hold_norm(*btn_walk, duration_ms=hold_ms)
            moved_dir = walk_dir
            if not self._sleep(max(0.16, self.cfg.step_delay_s * 0.85)):
                break

            # If we backed up away from enemy, nudge facing back toward enemy so the red sector points at enemy!
            if walk_dir != req_facing:
                btn_face = BTN_FACE_RIGHT if req_facing == "right" else BTN_FACE_LEFT
                self.driver.touch_hold_norm(*btn_face, duration_ms=max(55, int(self.cfg.turn_nudge_ms)))
                if not self._sleep(max(0.14, self.cfg.step_delay_s * 0.7)):
                    break

            f_new = self._grab()
            if f_new is None:
                break
            frame = f_new
            if self._analyze_fn is not None:
                det = self._enrich_detection(frame, self._analyze_fn(frame), match_team)
                if det.dx is not None and det.dx > 0.05:
                    dx = float(det.dx)
                if det.dy is not None:
                    dy = float(det.dy)
                if det.facing in (-1, 1):
                    req_facing_sign = int(det.facing)
                w_dir = int(det.wind_dir) if det.wind_dir in (-1, 0, 1) else 0
                w_mag = float(det.wind_mag) if det.wind_mag is not None else 0.0
                wind_eff = round(float(w_dir * w_mag * req_facing_sign), 2)

            d_new = read_angle_dial_state(frame)
            if d_new.facing is not None or d_new.angle_deg is not None:
                dial = d_new
                if dial.sector_min_deg is not None and dial.sector_max_deg is not None:
                    span = dial.sector_max_deg - dial.sector_min_deg
                    if 6.0 <= span <= 70.0:
                        self.observed_weapon_span_deg = round(span, 1)

            plan = plan_ballistic_turn(
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                dial=dial,
                params=self.params,
                det=det,
                trident_max_dx=self.cfg.trident_max_dx,
                tactic_style=self.cfg.tactic_style,
                known_weapon_span_deg=self.observed_weapon_span_deg,
                thick_obstacle_units=self.cfg.thick_obstacle_units,
                indestructible_zones=indestructible_zones,
                blocked_angle_bands=blocked_angle_bands,
                facing_sign=req_facing_sign,
            )
            new_lo, new_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
            self._log(f"📐 斜坡走位后武器允许角度更新为 [{new_lo}°..{new_hi}°] (距={dx:.1f}, 高={dy:+.1f})")

            # Stop immediately once a clean unobstructed trajectory is unlocked!
            if plan is not None and not plan.is_dig_shot:
                break

            # Stop if stamina no longer comfortably supports +2 连发, or if sector didn't improve toward need_delta
            slots_now = classify_skill_bar_slots(frame)
            if not any(s.kind == "extra_shots" and s.available for s in slots_now):
                break
            gained = (new_hi - old_hi) if need_delta > 0 else (old_lo - new_lo)
            if gained < 2.0:
                # Closed-loop direction self-correction: if step 1 pushed the live weapon sector
                # in the OPPOSITE direction (`gained <= -1.5°`), reverse once onto verified cliff-safe ground!
                alt_dir = "right" if walk_dir == "left" else "left"
                if (
                    step_idx == 0
                    and not reversed_once
                    and gained <= -1.5
                    and _is_direction_walk_safe(det, alt_dir)
                ):
                    stam_chk = read_inworld_stamina_ratio(frame, self._last_self_hp_bar)
                    if stam_chk is None or stam_chk >= 0.45:
                        reversed_once = True
                        reversing_this_step = True
                        walk_dir = alt_dir
                        max_steps = min(max_steps + 1, 3)
                        alt_cn = "右▶" if alt_dir == "right" else "左◀"
                        self._log(
                            f"🔄 实测走位后角度向反方向恶化 [{old_lo}°..{old_hi}°] → [{new_lo}°..{new_hi}°]，"
                            f"自动调头向{alt_cn}纠偏..."
                        )
                        step_idx += 1
                        continue
                break
            step_idx += 1

        return (frame, det, dial, plan, dx, dy, wind_eff, moved_dir)

    def _activate_burst_props_and_ultimate(
        self,
        frame: np.ndarray,
        plan: BallisticShotPlan,
        *,
        walked_this_turn: bool = False,
        max_prop_budget_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[str], bool]:
        """Tactical obstacle-aware Ultimate & stamina-driven skill combinator (`+43% 增伤`, `+2 连发`).

        Rules grounded in live TNT PvP mechanics:
        1. **Ultimate Ready (`detect_ultimate_ready`)**:
           - If the verified firing trajectory is **UNOBSTRUCTED** (`not plan.is_dig_shot` and
             `not plan.obstruction.blocked`): cast Ultimate directly with ZERO stamina props!
           - If the firing trajectory is **BLOCKED BY AN OBSTACLE**: **HOLD THE ULTIMATE** (never
             waste Rage into a wall!) and fire `22` (`+2连发` + `+2连发`) first to blast open the
             obstacle so next turn's Ultimate has a guaranteed unobstructed path!
        2. **Unobstructed Direct Hit (`not plan.is_dig_shot`)**: Stack double `+43% 增伤` ONLY
           (`["damage_boost", "damage_boost"]`) — no `+2 连发` scatter/decay or wasted stamina!
        3. **Obstacle Breaching (`plan.is_dig_shot`)**:
           - Thick obstacle (`>= thick_obstacle_units`) OR holding a ready Ultimate:
             `[+2连发, +2连发, +43%增伤, +43%增伤]` (`22` bunker-buster!)
           - Thin obstacle (`< thick_obstacle_units` without ready Ultimate):
             `[+2连发, +43%增伤, +2连发, +43%增伤]` to breach cover and deal follow-up damage.
        """
        props_used: List[str] = []
        ult_used = False
        tap_gap = min(0.14, max(0.01, self.cfg.step_delay_s * 0.7))
        path_blocked = bool(plan.is_dig_shot or plan.obstruction.blocked)

        # 1. Ultimate check:
        # - If trajectory is clear OR weapon Ultimate pierces/ignores terrain -> fire Ultimate directly!
        # - Otherwise hold Ultimate and clear breakable cover with `22` first!
        holding_ult_for_obstacle = False
        if self.cfg.use_ultimate:
            ult_ready, glow = detect_ultimate_ready(frame)
            if ult_ready:
                if (not path_blocked) or self.cfg.ult_pierces_terrain:
                    ult_desc = (
                        "怒气已满 · 穿墙必杀直放"
                        if (path_blocked and self.cfg.ult_pierces_terrain)
                        else "怒气已满 · 无障直放必杀大招"
                    )
                    self._set_state("BALLISTIC_ULT", ult_desc, f"glow={glow:.2f}（跳过道具省体力）")
                    if path_blocked and self.cfg.ult_pierces_terrain:
                        self._log("⚡ 怒气已满且已启用【穿墙/无视地形大招】，直接穿透障碍释放必杀！")
                    self.driver.tap_norm(*BTN_ULTIMATE_RAGE)
                    ult_used = True
                    self._sleep(tap_gap)
                    f_ult = self._grab()
                    if f_ult is not None:
                        frame = f_ult
                    return (frame, props_used, ult_used)
                if plan.indestructible_blocked:
                    self._log("🛡 弹道受不可破坏障碍阻挡且飞行在冷却/不可用，保留大招怒气并避免浪费双+2连发")
                else:
                    holding_ult_for_obstacle = True
                    self._log(
                        f"🚧 怒气已满但弹道有障碍物（厚 {plan.obstacle_thickness_units:.2f} 距），"
                        "暂留大招，先用 22（双 +2 连发）打通掩体，确保无障后再放大招"
                    )

        label_map = {
            "extra_shots": ("+2连发", "激活 +2 连发"),
            "damage_boost": ("+43%增伤", "叠加 +43% 增伤"),
            "trident": ("×3三叉", "激活 ×3 三叉戟"),
        }

        if (self.cfg.use_all_in_props or holding_ult_for_obstacle) and not plan.indestructible_blocked:
            is_thick_dig = path_blocked and (
                holding_ult_for_obstacle or plan.obstacle_thickness_units >= self.cfg.thick_obstacle_units
            )
            if is_thick_dig:
                desired_queue = ["extra_shots", "extra_shots", "damage_boost", "damage_boost"]
            elif path_blocked:
                desired_queue = ["extra_shots", "damage_boost", "extra_shots", "damage_boost"]
            else:
                # Direct unobstructed hit: double +43% damage boost ONLY (never waste +2!)
                desired_queue = ["damage_boost", "damage_boost"]

            slots = classify_skill_bar_slots(frame)
            stam_now = read_inworld_stamina_ratio(frame, self._last_self_hp_bar)
            full_stamina_fast_pair = (not walked_this_turn) and (stam_now is None or stam_now >= 0.75)

            trident_used = False
            remaining = list(desired_queue)

            def _find_affordable_slot(cur_slots: List[SkillSlotState], kind: str) -> Optional[SkillSlotState]:
                if kind == "trident" and trident_used:
                    return None
                return next((s for s in cur_slots if s.index < 3 and s.kind == kind and s.available), None)

            # Fast initial pair when full-stamina (taps first 2 affordable items before 1st verification frame,
            # saving ~0.35s of the 15s turn countdown while still checking live HUD for 3rd/4th stamina combos!)
            if full_stamina_fast_pair and len(remaining) >= 2:
                s1 = _find_affordable_slot(slots, remaining[0])
                s2 = _find_affordable_slot(slots, remaining[1])
                if s1 is not None and s2 is not None:
                    for k_item, sl_obj in ((remaining[0], s1), (remaining[1], s2)):
                        tag_name, desc = label_map[k_item]
                        self._set_state("BALLISTIC_PROP", "挂载体力连招", desc)
                        self.driver.tap_norm(*sl_obj.xy)
                        props_used.append(tag_name)
                        if k_item == "trident":
                            trident_used = True
                        if not self._sleep(tap_gap):
                            break
                    remaining = remaining[2:]
                    f_chk = self._grab()
                    if f_chk is not None:
                        frame = f_chk
                        slots = classify_skill_bar_slots(frame)

            # Closed-loop stamina continuation: spend any remaining stamina on affordable items in priority order!
            prop_t0 = time.monotonic()
            while remaining and len(props_used) < 4:
                if max_prop_budget_s is not None and (time.monotonic() - prop_t0) >= max_prop_budget_s:
                    self._log("⏱ 剩余回合时间紧张，跳过后续可选道具立即蓄力开火以防 15s 超时")
                    break
                picked_idx: Optional[int] = None
                picked_slot: Optional[SkillSlotState] = None
                for q_i, k_cand in enumerate(remaining):
                    sl_cand = _find_affordable_slot(slots, k_cand)
                    if sl_cand is not None:
                        picked_idx = q_i
                        picked_slot = sl_cand
                        break
                if picked_idx is None or picked_slot is None:
                    # Fallback only on obstacle dig shots when +2 is too expensive (> remaining stamina)
                    # while cheaper +43% is still lit on HUD.
                    fb_dmg = _find_affordable_slot(slots, "damage_boost") if plan.is_dig_shot else None
                    if fb_dmg is not None:
                        k_exec = "damage_boost"
                        picked_slot = fb_dmg
                    else:
                        break
                else:
                    k_exec = remaining.pop(picked_idx)

                tag_name, desc = label_map[k_exec]
                self._set_state("BALLISTIC_PROP", "挂载体力连招", desc)
                self.driver.tap_norm(*picked_slot.xy)
                props_used.append(tag_name)
                if k_exec == "trident":
                    trident_used = True
                if not self._sleep(tap_gap):
                    break
                f_chk = self._grab()
                if f_chk is None:
                    break
                frame = f_chk
                slots = classify_skill_bar_slots(frame)

        return (frame, props_used, ult_used)

    def _servo_angle_closed_loop(
        self,
        frame: np.ndarray,
        target_deg: int,
        *,
        deadline_ts: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        """Closed-loop visual angle controller via `▲` / `▼` (`±1.0°` precision in <= 4 steps)."""
        dial = read_angle_dial_state(frame)
        if dial.angle_deg is None and self._sleep(min(0.16, max(0.01, self.cfg.step_delay_s * 0.75))):
            f_re = self._grab()
            if f_re is not None:
                frame = f_re
                dial = read_angle_dial_state(frame)
        cur_deg = dial.angle_deg
        if cur_deg is None:
            return (frame, None)

        moved_unverified = False
        prev_err_sign = 0
        for step in range(5):
            err = float(target_deg) - float(cur_deg)
            if abs(err) <= 0.9:
                break
            if deadline_ts is not None:
                now_s = time.monotonic()
                if (now_s >= deadline_ts and abs(err) <= 4.5) or now_s >= deadline_ts + 0.9:
                    break
            err_sign = 1 if err > 0 else -1
            btn = BTN_ANGLE_UP if err > 0 else BTN_ANGLE_DOWN
            dir_s = "上调▲" if err > 0 else "下调▼"

            if abs(err) >= 3.5 and step < 4:
                # Coarse hold: 88% on first big jump, damped 78% when reversing an overshoot, 96% otherwise
                if prev_err_sign != 0 and err_sign != prev_err_sign:
                    gain = 0.78
                elif abs(err) >= 12.0 and step == 0:
                    gain = 0.88
                else:
                    gain = 0.96
                prev_err_sign = err_sign
                hold_ms = int(round(float(np.clip(abs(err) * self._ms_per_deg * gain, 70.0, 1350.0))))
                self._set_state(
                    "BALLISTIC_ANGLE",
                    f"闭环调角 {cur_deg:.0f}° → {target_deg}°",
                    f"{dir_s} 按住 {hold_ms}ms",
                )
                prev_deg = cur_deg
                self.driver.touch_hold_norm(*btn, duration_ms=hold_ms)
                if not self._sleep(max(0.14, self.cfg.step_delay_s * 0.8)):
                    break
                f_new = self._grab()
                if f_new is None:
                    break
                frame = f_new
                d_new = read_angle_dial_state(frame)
                if d_new.angle_deg is None and self._sleep(min(0.14, max(0.01, self.cfg.step_delay_s * 0.65))):
                    f_new2 = self._grab()
                    if f_new2 is not None:
                        frame = f_new2
                        d_new = read_angle_dial_state(frame)
                if d_new.angle_deg is not None:
                    moved = abs(d_new.angle_deg - prev_deg)
                    # Adapt ms_per_deg online if hold actually moved unrestricted inside the red sector
                    if moved >= 2.0 and (
                        d_new.sector_max_deg is None
                        or (d_new.sector_min_deg + 1.0 < d_new.angle_deg < d_new.sector_max_deg - 1.0)
                    ):
                        obs_rate = float(hold_ms) / moved
                        self._ms_per_deg = float(np.clip(0.65 * self._ms_per_deg + 0.35 * obs_rate, 32.0, 95.0))
                    cur_deg = d_new.angle_deg
                    moved_unverified = False
                else:
                    # NEVER leave cur_deg at stale pre-hold angle (would re-hold blindly into ceiling and
                    # lie to the force solver with a 25° wrong angle!). Stop safely as unverified!
                    moved_unverified = True
                    break
            else:
                # Fine 1° discrete taps for exact integer lock
                taps = max(1, min(3, int(round(abs(err)))))
                self._set_state(
                    "BALLISTIC_ANGLE",
                    f"微调锁角 {cur_deg:.1f}° → {target_deg}°",
                    f"{dir_s} 点按 {taps} 次",
                )
                for _ in range(taps):
                    self.driver.tap_norm(*btn)
                    if not self._sleep(max(0.08, self.cfg.step_delay_s * 0.55)):
                        return (frame, cur_deg)
                f_new = self._grab()
                if f_new is None:
                    break
                frame = f_new
                d_new = read_angle_dial_state(frame)
                if d_new.angle_deg is None and self._sleep(min(0.14, max(0.01, self.cfg.step_delay_s * 0.65))):
                    f_new2 = self._grab()
                    if f_new2 is not None:
                        frame = f_new2
                        d_new = read_angle_dial_state(frame)
                if d_new.angle_deg is not None:
                    cur_deg = d_new.angle_deg
                    moved_unverified = False
                else:
                    moved_unverified = True
                    break

        return (frame, None if moved_unverified else cur_deg)

    def _maybe_execute_flight_escape(
        self,
        frame: np.ndarray,
        det: FrameDetection,
        dial: AngleDialState,
        plan: Optional[BallisticShotPlan],
        *,
        dx: float,
        dy: float,
        wind_eff: float,
        req_facing_sign: int,
        turn_idx: int,
        match_memory: Optional[Dict[str, Any]],
        indestructible_zones: Sequence[IndestructibleZone],
        blocked_angle_bands: Sequence[BlockedAngleBand],
    ) -> Optional[Tuple[np.ndarray, FlightEscapePlan, Optional[float], int, Optional[float], Optional[float]]]:
        """When trapped behind an indestructible obstacle, overhead roof, or hopeless pit/out-of-range spot,
        use the Q7 wind-immune TNT Flight Skill (`BTN_FLIGHT_SKILL`, 1-turn cooldown, ends turn on launch)
        to relocate onto a verified thick, cliff-free landing pad that unlocks a clean follow-up shot!
        """
        if not self.cfg.allow_flight_escape:
            return None
        # If piercing Ultimate is ready, nuke through the obstacle directly instead of spending a turn flying!
        if self.cfg.use_ultimate and self.cfg.ult_pierces_terrain and detect_ultimate_ready(frame)[0]:
            return None
        # Respect TNT Flight Skill's 1-turn cooldown (`last_flight_turn` -> next turn is CD -> available at +2)
        if match_memory is not None:
            last_ft = match_memory.get("last_flight_turn")
            if last_ft is not None and (int(turn_idx) - int(last_ft)) < 2:
                return None

        trapped_indestr = bool(plan is not None and plan.indestructible_blocked)
        trapped_roof = bool(plan is not None and (plan.obstruction.ceiling_blocked or plan.obstruction.out_of_bounds))
        trapped_unreachable = plan is None
        # Only trigger non-indestructible flight on genuine DEEP PIT traps (`dy >= 4.2` well below enemy AND
        # thick `>= 2.2u` pit wall/overhang) or extreme thick-mountain blocks (`>= 3.2u` solid rock) —
        # NEVER fly off high ground over ordinary breakable cover!
        trapped_deep_pit = bool(
            plan is not None
            and plan.is_dig_shot
            and dy >= 4.2
            and plan.obstacle_thickness_units >= 2.2
        )
        trapped_thick_mountain = bool(
            plan is not None
            and plan.is_dig_shot
            and plan.obstacle_thickness_units >= 3.2
        )
        if not (trapped_indestr or trapped_roof or trapped_unreachable or trapped_deep_pit or trapped_thick_mountain):
            return None

        fly_ready, _ = detect_flight_skill_ready(frame)
        if not fly_ready:
            return None

        fwd_bounds = _resolve_forward_angle_bounds(dial, self.observed_weapon_span_deg)
        if fwd_bounds is None:
            return None
        a_lo, a_hi = fwd_bounds
        span_est = float(np.clip(self.observed_weapon_span_deg or max(20.0, float(a_hi - a_lo)), 16.0, 48.0))

        def _eval_land(
            det_land: FrameDetection,
            new_dx: float,
            new_dy: float,
            new_weff: float,
            new_facing: int,
        ) -> Tuple[bool, float, Optional[int]]:
            # Assume reasonably level landing pad sector centered around ~45° with weapon's observed span
            sim_dial = AngleDialState(
                facing="right" if new_facing > 0 else "left",
                angle_deg=48.0,
                sector_min_deg=max(10.0, 48.0 - 0.5 * span_est),
                sector_max_deg=min(84.0, 48.0 + 0.5 * span_est),
                confidence=1.0,
            )
            p_next = plan_ballistic_turn(
                dx=new_dx,
                dy=new_dy,
                wind_eff=new_weff,
                dial=sim_dial,
                params=self.params,
                det=det_land,
                trident_max_dx=self.cfg.trident_max_dx,
                tactic_style=self.cfg.tactic_style,
                known_weapon_span_deg=self.observed_weapon_span_deg,
                thick_obstacle_units=self.cfg.thick_obstacle_units,
                indestructible_zones=indestructible_zones,
                blocked_angle_bands=blocked_angle_bands,
                facing_sign=new_facing,
            )
            if p_next is None:
                return (False, -10.0, None)
            if p_next.indestructible_blocked or p_next.obstruction.ceiling_blocked or p_next.obstruction.out_of_bounds:
                return (False, -5.0, p_next.target_angle_deg)
            if not p_next.is_dig_shot:
                # Huge bonus for unlocking a clean unobstructed direct shot!
                q = 25.0 + max(0.0, (dx - new_dx) * 1.2) - 0.15 * max(0.0, p_next.target_force - 80.0)
                return (True, q, p_next.target_angle_deg)
            # Non-clean landing: ONLY rate positively when landing cuts cover down to a thin breakable lip!
            cur_thick = plan.obstacle_thickness_units if plan is not None else 4.5
            thick_drop = cur_thick - p_next.obstacle_thickness_units
            if p_next.obstacle_thickness_units <= 1.6 and thick_drop >= 1.5:
                return (False, 18.0 + thick_drop * 4.0, p_next.target_angle_deg)
            if (trapped_indestr or trapped_roof or trapped_unreachable) and p_next.obstacle_thickness_units <= 1.8:
                return (False, 18.0, p_next.target_angle_deg)
            return (False, 4.0, p_next.target_angle_deg)

        failed_flights: List[Dict[str, Any]] = list((match_memory or {}).get("failed_flights", []))
        if failed_flights and det.self_dot is not None and det.minimap_bounds is not None:
            cur_sn = minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
            if cur_sn is not None:
                same_spot_fails = sum(
                    1
                    for ff in failed_flights
                    if math.hypot(
                        float(ff.get("self_nx", -9.0)) - cur_sn[0],
                        float(ff.get("self_ny", -9.0)) - cur_sn[1],
                    )
                    <= 0.08
                )
                if same_spot_fails >= 2:
                    return None

        fplan = plan_flight_escape(
            det=det,
            wind_eff=wind_eff,
            a_lo=a_lo,
            a_hi=a_hi,
            req_facing_sign=req_facing_sign,
            attack_params=self.params,
            indestructible_zones=indestructible_zones,
            eval_landing_fn=_eval_land,
            min_improvement_score=22.0,
            pit_escape=trapped_deep_pit,
            allow_elev_escape=bool(trapped_deep_pit or trapped_indestr or trapped_roof or trapped_unreachable),
            failed_flights=failed_flights,
        )
        if fplan is None:
            return None

        # 1. Flip facing if escape flies away from enemy
        if dial.facing is not None and dial.facing != fplan.target_facing:
            btn_turn = BTN_FACE_RIGHT if fplan.target_facing == "right" else BTN_FACE_LEFT
            for turn_try in range(2):
                if self._stop_event is not None and self._stop_event.is_set():
                    return None
                self.driver.touch_hold_norm(*btn_turn, duration_ms=max(55, int(self.cfg.turn_nudge_ms) + turn_try * 30))
                if not self._sleep(max(0.16, self.cfg.step_delay_s * 0.85)):
                    return None
                f_t = self._grab()
                if f_t is not None:
                    frame = f_t
                    dial = read_angle_dial_state(frame)
                    if dial.facing == fplan.target_facing or dial.facing is None:
                        break
            if dial.facing is not None and dial.facing != fplan.target_facing:
                return None

        # 2. Closed-loop servo to takeoff angle BEFORE activating Flight Skill
        if self._stop_event is not None and self._stop_event.is_set():
            return None
        frame, final_ang = self._servo_angle_closed_loop(frame, fplan.target_angle_deg)
        if self._stop_event is not None and self._stop_event.is_set():
            return None
        # Abort flight if physical sector clamped us > 6° away from verified safe landing arc!
        if final_ang is not None and abs(final_ang - fplan.target_angle_deg) > 6.0:
            self._log(f"⚠ 飞行起飞角实测受限在 {final_ang:.1f}°（偏离安全落点角 {fplan.target_angle_deg}°），取消起飞防坠崖")
            return None

        # 3. Activate TNT Flight Skill button (`BTN_FLIGHT_SKILL`) and launch (no attack props!)
        tap_gap = min(0.18, max(0.02, self.cfg.step_delay_s * 0.8))
        self._set_state(
            "BALLISTIC_FLIGHT",
            f"✈ 飞行安全换位 ({fplan.target_angle_deg}° / {fplan.target_force:.1f}力)",
            f"{fplan.reason}（飞行不受风力影响，飞后自动结束回合）",
        )
        self._log(
            f"✈ 检测到卡位/不可破坏障碍，激活【飞行】技能安全换位：{fplan.target_facing} "
            f"{fplan.target_angle_deg}° / {fplan.target_force:.1f}力（{fplan.reason}）"
        )
        self.driver.tap_norm(*BTN_FLIGHT_SKILL)
        if not self._sleep(tap_gap):
            return None
        f_pre = self._grab()
        if f_pre is not None:
            frame = f_pre
        if self._stop_event is not None and self._stop_event.is_set():
            return None

        _, pre_mark = estimate_power_bar_state(frame)
        hold_ms = self.calibrator.hold_ms_for_force(fplan.target_force)
        ok_fire, _ = self.driver.touch_hold_norm(*BTN_FIRE, duration_ms=hold_ms)
        if not ok_fire:
            return None

        actual_mark: Optional[float] = None
        if self._sleep(max(0.32, self.cfg.step_delay_s * 1.4)):
            f_after = self._grab()
            if f_after is not None:
                _, actual_mark = estimate_power_bar_state(f_after)
                self.calibrator.observe_actual_force(
                    target_force=fplan.target_force,
                    held_ms=hold_ms,
                    actual_force=actual_mark,
                    prev_force=pre_mark,
                )
        return (frame, fplan, final_ang, hold_ms, pre_mark, actual_mark)

    @staticmethod
    def _is_self_dot_in_viewport(det: FrameDetection) -> bool:
        """On our own turn start, camera snaps onto us so genuine `self_dot` lies inside `box_rect`."""
        if det.self_dot is None or det.box_rect is None:
            return True
        bx1, by1, bx2, by2 = det.box_rect
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        return (bx1 - 0.12 * bw) <= det.self_dot.x <= (bx2 + 0.12 * bw) and (
            by1 - 0.15 * bh
        ) <= det.self_dot.y <= (by2 + 0.15 * bh)

    def _refine_detection_with_match_memory(
        self,
        det: FrameDetection,
        match_team: str,
        match_memory: Optional[Dict[str, Any]],
    ) -> FrameDetection:
        """Temporal continuity guards for both `self_dot` and `enemy_dot`:
        1. Reject impossible >5.0u 1-turn `self_dot` teleports when no Flight occurred (e.g. bright blue
           clock-rim sparkle grabbed inside the viewport corner when the real dot dimmed in a crater).
        2. Prefer enemy dot candidate closest to previous turn's confirmed enemy position when multiple
           candidates exist, and reject single-candidate phantom teleports / weak specks."""
        if not match_memory or det.box_width is None or det.box_width <= 20.0:
            return det
        ppu_x = det.box_width / max(1.0, self.params.units_per_screen)
        ppu_y = ppu_x
        if (
            det.box_height is not None
            and det.box_height > 12.0
            and det.viewport_aspect is not None
            and 1.1 <= det.viewport_aspect <= 2.6
        ):
            cand_y = det.box_height / max(1.0, self.params.units_per_screen / det.viewport_aspect)
            if 0.55 * ppu_x <= cand_y <= 1.50 * ppu_x:
                ppu_y = cand_y

        # 1. Temporal `self_dot` teleport guard (strictly when we did NOT fly on the previous turn!)
        prev_self_xy = match_memory.get("last_self_xy")
        prev_was_flight = (
            match_memory.get("last_flight_turn") is not None
            and int(match_memory["last_flight_turn"]) >= int(match_memory.get("turn_counter", 0))
        )
        if (
            prev_self_xy is not None
            and not prev_was_flight
            and det.inworld_self_norm is None
            and det.self_dot is not None
        ):
            spx, spy = float(prev_self_xy[0]), float(prev_self_xy[1])
            cur_s_jump_u = math.hypot(det.self_dot.x - spx, det.self_dot.y - spy) / max(1e-3, ppu_x)
            self_list = det.blue_dots if match_team == "blue" else det.red_dots
            if self_list and len(self_list) >= 2 and cur_s_jump_u >= 4.0:
                best_s = min(self_list, key=lambda d: math.hypot(d.x - spx, d.y - spy))
                best_s_jump_u = math.hypot(best_s.x - spx, best_s.y - spy) / max(1e-3, ppu_x)
                if (
                    best_s is not det.self_dot
                    and best_s_jump_u <= 3.5
                    and cur_s_jump_u >= best_s_jump_u + 2.5
                    and best_s.ring_ratio >= 0.55
                ):
                    det.self_dot = best_s
                    if det.enemy_dot is not None:
                        dx_px = det.enemy_dot.x - best_s.x
                        dy_px = best_s.y - det.enemy_dot.y
                        det.facing = 1 if dx_px >= 0.0 else -1
                        det.dx = abs(dx_px) / ppu_x
                        det.dy = dy_px / ppu_y
                    cur_s_jump_u = best_s_jump_u
            if cur_s_jump_u >= 5.0:
                # Impossible 1-turn teleport without Flight -> clear phantom self_dot for re-capture / memory fallback!
                det.self_dot = None
                det.dx = None
                det.dy = None
                det.facing = None
                return det

        if det.self_dot is None:
            return det
        prev_ex = match_memory.get("last_enemy_xy")
        if prev_ex is None or det.inworld_enemy_norm is not None:
            return det
        enemy_list = det.red_dots if match_team == "blue" else det.blue_dots
        if not enemy_list:
            return det
        px, py = float(prev_ex[0]), float(prev_ex[1])
        best_e = min(enemy_list, key=lambda d: math.hypot(d.x - px, d.y - py))
        best_jump_u = math.hypot(best_e.x - px, best_e.y - py) / max(1e-3, ppu_x)
        cur_e = det.enemy_dot
        cur_jump_u = (
            math.hypot(cur_e.x - px, cur_e.y - py) / max(1e-3, ppu_x)
            if cur_e is not None
            else 999.0
        )
        if (
            len(enemy_list) >= 2
            and best_e is not cur_e
            and best_jump_u <= 3.5
            and cur_jump_u >= best_jump_u + 2.5
            and best_e.ring_ratio >= 0.65
            and (cur_e is None or best_e.score >= cur_e.score - 1.2)
        ):
            det.enemy_dot = best_e
            dx_px = best_e.x - det.self_dot.x
            dy_px = det.self_dot.y - best_e.y
            det.facing = 1 if dx_px >= 0.0 else -1
            det.dx = abs(dx_px) / ppu_x
            det.dy = dy_px / ppu_y
            return det

        # Single-candidate phantom jump guard: if the ONLY detected enemy dot jumped > 5.5 units in 1 turn
        # AND either has weak ring/score (`ring_ratio < 0.72` or `score < 8.2`) OR flipped facing 180°
        # against a confirmed far enemy (`prev_dx >= 4.0`) with `ring_ratio < 0.90`, discard the phantom
        # decoy so `_needs_geom_recheck` re-grabs or falls back cleanly to confirmed `match_memory`!
        prev_f = match_memory.get("last_facing")
        prev_dx = match_memory.get("last_dx")
        flipped_far = (
            prev_f in (-1, 1)
            and det.facing in (-1, 1)
            and det.facing != prev_f
            and prev_dx is not None
            and float(prev_dx) >= 4.0
        )
        if cur_e is not None and cur_jump_u >= 5.5:
            weak_phantom = (cur_e.ring_ratio < 0.72) or (cur_e.score < 8.2) or (flipped_far and cur_e.ring_ratio < 0.90)
            if weak_phantom:
                det.enemy_dot = None
                det.dx = None
                det.dy = None
                det.facing = None
        return det

    def _probe_reverse_facing_if_beneficial(
        self,
        frame: np.ndarray,
        det: FrameDetection,
        dial: AngleDialState,
        front_plan: Optional[BallisticShotPlan],
        *,
        dx: float,
        dy: float,
        wind_eff: float,
        req_facing_sign: int,
        req_facing: str,
        indestructible_zones: Sequence[IndestructibleZone],
        blocked_angle_bands: Sequence[BlockedAngleBand],
    ) -> Tuple[np.ndarray, AngleDialState, Optional[BallisticShotPlan]]:
        """When facing `req_facing` is blocked on a downhill slope, unreachable (`front_plan is None`),
        or trapped behind an indestructible obstacle, briefly turn 180° (`back_facing`, zero stamina cost!)
        to check whether the opposite-slope `> 90°` red sector unlocks a classic TNT reverse-facing
        (`反身倒挂`) shot. Keeps `back_facing` ONLY if strictly better; otherwise flips straight back!
        """
        if front_plan is not None and not front_plan.is_dig_shot and not front_plan.indestructible_blocked:
            return (frame, dial, front_plan)
        if self.cfg.use_ultimate and self.cfg.ult_pierces_terrain and detect_ultimate_ready(frame)[0]:
            return (frame, dial, front_plan)

        should_probe = (
            front_plan is None
            or front_plan.indestructible_blocked
            or (front_plan.is_dig_shot and front_plan.obstacle_thickness_units >= 1.45)
            or (dial.sector_max_deg is not None and dial.sector_max_deg <= 54.0)
            or (dial.sector_min_deg is not None and dial.sector_min_deg <= 18.0)
        )
        if not should_probe:
            return (frame, dial, front_plan)

        back_facing = "left" if req_facing == "right" else "right"
        btn_back = BTN_FACE_RIGHT if back_facing == "right" else BTN_FACE_LEFT
        btn_front = BTN_FACE_RIGHT if req_facing == "right" else BTN_FACE_LEFT
        back_cn = "右▶" if back_facing == "right" else "左◀"

        dial_back = dial
        for turn_try in range(2):
            if self._stop_event is not None and self._stop_event.is_set():
                return (frame, dial, front_plan)
            nudge_ms = max(55, int(self.cfg.turn_nudge_ms) + turn_try * 30)
            self._set_state("BALLISTIC_REVERSE_PROBE", f"试探反身倒挂 ({back_cn})", "检测背身 >90° 高抛扇区")
            self.driver.touch_hold_norm(*btn_back, duration_ms=nudge_ms)
            if not self._sleep(max(0.16, self.cfg.step_delay_s * 0.85)):
                return (frame, dial, front_plan)
            f_b = self._grab()
            if f_b is not None:
                frame = f_b
                dial_back = read_angle_dial_state(frame)
                if dial_back.facing == back_facing:
                    break

        rev_plan: Optional[BallisticShotPlan] = None
        if dial_back.facing == back_facing:
            rev_plan = plan_reverse_ballistic_turn(
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                dial=dial_back,
                params=self.params,
                det=det,
                tactic_style=self.cfg.tactic_style,
                known_weapon_span_deg=self.observed_weapon_span_deg,
                thick_obstacle_units=self.cfg.thick_obstacle_units,
                indestructible_zones=indestructible_zones,
                blocked_angle_bands=blocked_angle_bands,
                facing_sign=req_facing_sign,
            )

        adopt_reverse = False
        rev_self_norm = (
            minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
            if det.self_dot is not None
            else None
        )
        rev_is_banned = bool(
            rev_plan is not None
            and blocked_angle_bands
            and any(
                b.matches(
                    float(rev_plan.target_angle_deg),
                    req_facing_sign,
                    rev_self_norm[0] if rev_self_norm else None,
                    rev_self_norm[1] if rev_self_norm else None,
                )
                for b in blocked_angle_bands
            )
        )
        if rev_plan is not None and (not rev_is_banned or front_plan is None):
            if not rev_plan.is_dig_shot and rev_plan.target_force <= 96.0:
                adopt_reverse = True  # Unlocks a clean unobstructed reverse high-lob!
            elif front_plan is None:
                adopt_reverse = True  # Escapes total forward unreachable!
            elif front_plan.indestructible_blocked and not rev_plan.indestructible_blocked:
                adopt_reverse = True
            elif (
                front_plan.is_dig_shot
                and rev_plan.is_dig_shot
                and (front_plan.obstacle_thickness_units - rev_plan.obstacle_thickness_units) >= 0.80
                and rev_plan.obstacle_thickness_units <= front_plan.obstacle_thickness_units * 0.68
            ):
                adopt_reverse = True

        if adopt_reverse and rev_plan is not None:
            self._log(
                f"🔄 反身倒挂解锁更优弹道！背身朝{'右' if back_facing == 'right' else '左'} "
                f"盘角={rev_plan.target_dial_deg}°（等效正向 {rev_plan.target_angle_deg}°） / {rev_plan.target_force:.1f}力"
                f"（{rev_plan.tier_tag}）"
            )
            return (frame, dial_back, rev_plan)

        # Back-facing did not yield a better reverse shot -> flip cleanly back toward enemy (up to 3 escalating tries)!
        if dial_back.facing == back_facing:
            flipped_back = False
            last_df = dial_back
            for turn_try in range(3):
                if self._stop_event is not None and self._stop_event.is_set():
                    break
                nudge_ms = max(55, int(self.cfg.turn_nudge_ms) + turn_try * 40)
                self.driver.touch_hold_norm(*btn_front, duration_ms=nudge_ms)
                if not self._sleep(max(0.16, self.cfg.step_delay_s * 0.85)):
                    break
                f_f = self._grab()
                if f_f is not None:
                    frame = f_f
                    d_f = read_angle_dial_state(frame)
                    if d_f.facing is not None or d_f.angle_deg is not None:
                        last_df = d_f
                    if d_f.facing == req_facing:
                        dial = d_f
                        flipped_back = True
                        break
            if not flipped_back and last_df.facing == back_facing:
                # NEVER return stale `dial` claiming `req_facing` when live character is still facing `back_facing`!
                if rev_plan is not None:
                    self._log("⚠ 反身试探后回转正向受阻，改为沿用有效反身倒挂弹道避免打反")
                    return (frame, last_df, rev_plan)
                self._log("⚠ 反身试探后回转正向未生效，同步真实角度盘朝向防止调角失控")
                dial = last_df
        return (frame, dial, front_plan)

    def execute_turn(
        self,
        first_frame: np.ndarray,
        first_det: FrameDetection,
        *,
        match_team: str,
        match_memory: Optional[Dict[str, Any]] = None,
    ) -> BallisticShotReport:
        rep = BallisticShotReport()
        turn_t0 = time.monotonic()
        frame = first_frame

        # 0. Close open chat overlay if present
        if detect_battle_chat_open(frame):
            self.driver.tap_norm(*BTN_CHAT_TOGGLE)
            if not self._sleep(0.28):
                rep.reason = "stopped"
                return rep
            f_c = self._grab()
            if f_c is not None:
                frame = f_c

        det = self._enrich_detection(frame, first_det, match_team)
        det = self._refine_detection_with_match_memory(det, match_team, match_memory)

        # 0b. Multi-frame blink & viewport-box sanity verification:
        # Minimap dots pulse every ~0.4s; if `self_dot` fell outside our active viewport box (stray decoy
        # when our real dot blinked dim), or `dx is None`, or facing suddenly flipped without an in-world
        # enemy confirmation, take up to 2 quick re-captures (0.26s apart) to catch the bright blink phase!
        def _needs_geom_recheck(d: FrameDetection) -> bool:
            if d.dx is None or d.dy is None or d.facing not in (-1, 1):
                return True
            if not self._is_self_dot_in_viewport(d):
                return True
            # Weak black-ring ratio (<0.55, e.g. Eiffel Tower sky window when our real pulsing dot
            # momentarily blinked dark!) warrants a 0.26s re-capture to catch the bright blink phase!
            if d.self_dot is not None and d.self_dot.ring_ratio < 0.55:
                return True
            if d.enemy_dot is not None and d.enemy_dot.ring_ratio < 0.55:
                return True
            if match_memory and d.inworld_enemy_norm is None:
                prev_f = match_memory.get("last_facing")
                prev_dx = match_memory.get("last_dx")
                if prev_f in (-1, 1) and d.facing != prev_f and prev_dx is not None and float(prev_dx) >= 3.5:
                    return True
            return False

        def _geom_quality(d: FrameDetection) -> float:
            if d.dx is None or d.self_dot is None or d.enemy_dot is None:
                return -10.0
            vp_ok = 10.0 if self._is_self_dot_in_viewport(d) else 0.0
            min_rr = min(float(d.self_dot.ring_ratio), float(d.enemy_dot.ring_ratio))
            return vp_ok + min_rr * 6.0 + 0.35 * (float(d.self_dot.score) + float(d.enemy_dot.score))

        if self._analyze_fn is not None and _needs_geom_recheck(det):
            best_frame, best_det = frame, det
            best_q = _geom_quality(det)
            for _rc in range(2):
                if not self._sleep(min(0.26, max(0.01, self.cfg.step_delay_s * 1.15))):
                    rep.reason = "stopped"
                    return rep
                f_rc = self._grab()
                if f_rc is None:
                    break
                d_rc = self._enrich_detection(f_rc, self._analyze_fn(f_rc), match_team)
                d_rc = self._refine_detection_with_match_memory(d_rc, match_team, match_memory)
                if not _needs_geom_recheck(d_rc):
                    best_frame, best_det = f_rc, d_rc
                    break
                q_rc = _geom_quality(d_rc)
                if q_rc > best_q:
                    best_frame, best_det, best_q = f_rc, d_rc, q_rc
            frame, det = best_frame, best_det

        # Hard reject any stray off-viewport `self_dot` decoy (e.g. far-right red brick when our real dot
        # blinked off on the left!) so we fall back cleanly to rescue/match-memory instead of firing backwards!
        if det.self_dot is not None and not self._is_self_dot_in_viewport(det):
            self._log("⚠ 检测到小地图己方红/蓝点偏离当前视口框（疑似背景杂点），拒绝错误朝向并触发定位恢复")
            det.self_dot = None
            det.dx = None
            det.dy = None
            det.facing = None

        frame, det = self._rescue_missing_enemy_geometry(frame, det, match_team)
        rep.start_frame = frame

        # 0c. Zero-latency previous-shot outcome evaluation (enemy HP drop + indestructible obstacle detection)
        turn_idx = int((match_memory or {}).get("turn_counter", 0)) + 1
        if match_memory is not None:
            match_memory["turn_counter"] = turn_idx
            map_fp = str(match_memory.get("map_fingerprint") or "")
            if not map_fp:
                map_fp = compute_minimap_fingerprint(det)
                if map_fp:
                    match_memory["map_fingerprint"] = map_fp
            prev_snap = match_memory.get("last_shot")
            if isinstance(prev_snap, ShotOutcomeSnapshot):
                ev = evaluate_previous_shot(
                    last_shot=prev_snap,
                    cur_frame=frame,
                    cur_det=det,
                    match_team=match_team,
                    match_memory=match_memory,
                    memory_store=self._memory_store,
                )
                if ev is not None:
                    rep.prev_shot_outcome = ev.outcome
                    if ev.summary:
                        self._log(ev.summary)
                match_memory["last_shot"] = None
        else:
            map_fp = compute_minimap_fingerprint(det)

        # Combine in-match indestructible zones + cross-match confirmed zones for this map fingerprint
        active_indestr: List[IndestructibleZone] = list((match_memory or {}).get("indestructible_zones", []))
        if self._memory_store is not None and map_fp:
            for kz in self._memory_store.get_confirmed_zones(map_fp, min_confirmations=2):
                if not any(z.contains_norm(kz.nx, kz.ny, pad=0.01) for z in active_indestr):
                    active_indestr.append(kz)
        active_bands: List[BlockedAngleBand] = list((match_memory or {}).get("blocked_angle_bands", []))
        enemy_hp_before, enemy_hp_src = read_enemy_hp_ratio_with_source(frame, match_team)

        # Snapshot pre-turn HUD state (skill slots, ultimate readiness, calibrator) for full match telemetry
        slots_init = classify_skill_bar_slots(frame)
        ult_ready_init, ult_glow_init = detect_ultimate_ready(frame)
        cal_before = {
            "ms_per_force": round(float(self.calibrator.ms_per_force), 3),
            "offset_ms": round(float(self.calibrator.offset_ms), 2),
            "samples": int(self.calibrator.samples),
        }

        # Fallback geometry if minimap enemy dot was still obscured: ALWAYS prefer match_memory over blind right!
        if det.dx is not None and det.dx > 0.05 and det.facing in (-1, 1):
            dx = float(det.dx)
            dy = float(det.dy) if det.dy is not None else 0.0
            req_facing_sign = int(det.facing)
        elif match_memory and match_memory.get("last_facing") in (-1, 1):
            dx = float(match_memory.get("last_dx") or 8.0)
            dy = float(match_memory.get("last_dy") or 0.0)
            req_facing_sign = int(match_memory["last_facing"])
            self._log(f"ℹ 本帧小地图目标暂缺，沿用本局上次确认坐标（距={dx:.1f} 高={dy:+.1f} 朝{'右' if req_facing_sign > 0 else '左'}）")
        else:
            dx = 8.0
            dy = 0.0
            req_facing_sign = 1
        req_facing = "right" if req_facing_sign > 0 else "left"

        w_dir = int(det.wind_dir) if det.wind_dir in (-1, 0, 1) else 0
        w_mag = float(det.wind_mag) if det.wind_mag is not None else 0.0
        wind_eff = round(float(w_dir * w_mag * req_facing_sign), 2)

        # 1. Read Angle Dial: if ALREADY facing away with a `> 90°` red sector that yields a clean
        #    unobstructed reverse-facing (`反身倒挂`) shot, keep back-facing directly with ZERO turn taps!
        #    Otherwise execute closed-loop turn verification toward `req_facing` (up to 3 nudges).
        dial = read_angle_dial_state(frame)
        if dial.sector_min_deg is None and self._sleep(min(0.18, max(0.01, self.cfg.step_delay_s))):
            f_retry = self._grab()
            if f_retry is not None:
                d_retry = read_angle_dial_state(f_retry)
                if d_retry.sector_min_deg is not None or d_retry.angle_deg is not None:
                    frame = f_retry
                    dial = d_retry

        dial_before_dict = {
            "facing": dial.facing,
            "angle_deg": round(dial.angle_deg, 2) if dial.angle_deg is not None else None,
            "sector_min_deg": round(dial.sector_min_deg, 2) if dial.sector_min_deg is not None else None,
            "sector_max_deg": round(dial.sector_max_deg, 2) if dial.sector_max_deg is not None else None,
            "confidence": round(float(dial.confidence), 3),
        }

        if dial.sector_min_deg is not None and dial.sector_max_deg is not None:
            span = dial.sector_max_deg - dial.sector_min_deg
            if 6.0 <= span <= 58.0:
                self.observed_weapon_span_deg = round(span, 1)

        plan: Optional[BallisticShotPlan] = None
        if dial.facing is not None and dial.facing != req_facing:
            # Scenario A: check whether current back-facing `> 90°` sector ALREADY yields a clean reverse shot!
            if dial.sector_max_deg is not None and dial.sector_max_deg >= 92.5:
                rev_pre = plan_reverse_ballistic_turn(
                    dx=dx,
                    dy=dy,
                    wind_eff=wind_eff,
                    dial=dial,
                    params=self.params,
                    det=det,
                    tactic_style=self.cfg.tactic_style,
                    known_weapon_span_deg=self.observed_weapon_span_deg,
                    thick_obstacle_units=self.cfg.thick_obstacle_units,
                    indestructible_zones=active_indestr,
                    blocked_angle_bands=active_bands,
                    facing_sign=req_facing_sign,
                )
                rev_sn = (
                    minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
                    if det.self_dot is not None
                    else None
                )
                rev_pre_banned = bool(
                    rev_pre is not None
                    and active_bands
                    and any(
                        b.matches(
                            float(rev_pre.target_angle_deg),
                            req_facing_sign,
                            rev_sn[0] if rev_sn else None,
                            rev_sn[1] if rev_sn else None,
                        )
                        for b in active_bands
                    )
                )
                if rev_pre is not None and not rev_pre.is_dig_shot and not rev_pre_banned and rev_pre.target_force <= 94.0:
                    plan = rev_pre
                    self._log(
                        f"🔄 当前背身扇区可达 >90°（[{dial.sector_min_deg:.0f}°..{dial.sector_max_deg:.0f}°]），"
                        f"直接启用【反身倒挂】免转身直击：盘角 {rev_pre.target_dial_deg}°（等效正向 {rev_pre.target_angle_deg}°）"
                        f" / {rev_pre.target_force:.1f}力"
                    )

            if plan is None:
                btn_turn = BTN_FACE_RIGHT if req_facing == "right" else BTN_FACE_LEFT
                dir_cn = "右▶" if req_facing == "right" else "左◀"
                for turn_try in range(3):
                    nudge_ms = max(55, int(self.cfg.turn_nudge_ms) + turn_try * 35)
                    self._set_state("BALLISTIC_TURN", f"转向朝敌 ({dir_cn})", f"距离 {dx:.1f} 距")
                    self._log(
                        f"角色当前朝{'右' if dial.facing == 'right' else '左'}，轻触向{dir_cn}转向锁敌"
                        + ("" if turn_try == 0 else f"（第 {turn_try + 1} 次校验补按 {nudge_ms}ms）")
                    )
                    self.driver.touch_hold_norm(*btn_turn, duration_ms=nudge_ms)
                    if not self._sleep(max(0.18, self.cfg.step_delay_s)):
                        rep.reason = "stopped"
                        return rep
                    f_turned = self._grab()
                    if f_turned is not None:
                        frame = f_turned
                        dial = read_angle_dial_state(frame)
                        if dial.facing == req_facing or dial.facing is None:
                            break
                if dial.facing is not None and dial.facing != req_facing:
                    rep.reason = "facing_flip_failed"
                    self._log(f"⚠ 连续 3 次转向后角色仍朝{'右' if dial.facing == 'right' else '左'}（目标朝{dir_cn}），放弃本次发射防止反向打空")
                    return rep

                if dial.sector_min_deg is None and self._sleep(min(0.18, max(0.01, self.cfg.step_delay_s))):
                    f_retry2 = self._grab()
                    if f_retry2 is not None:
                        d_retry2 = read_angle_dial_state(f_retry2)
                        if d_retry2.sector_min_deg is not None or d_retry2.angle_deg is not None:
                            frame = f_retry2
                            dial = d_retry2

                if dial.sector_min_deg is not None and dial.sector_max_deg is not None:
                    span = dial.sector_max_deg - dial.sector_min_deg
                    if 6.0 <= span <= 58.0:
                        self.observed_weapon_span_deg = round(span, 1)

        # 2. Solve strictly within the equipped weapon's allowed angle sector FIRST (unless Scenario A already locked reverse!)
        if plan is None:
            plan = plan_ballistic_turn(
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                dial=dial,
                params=self.params,
                det=det,
                trident_max_dx=self.cfg.trident_max_dx,
                tactic_style=self.cfg.tactic_style,
                known_weapon_span_deg=self.observed_weapon_span_deg,
                thick_obstacle_units=self.cfg.thick_obstacle_units,
                indestructible_zones=active_indestr,
                blocked_angle_bands=active_bands,
                facing_sign=req_facing_sign,
            )

            # Scenario B: if front-facing is downhill-trapped, unreachable, or indestructible-blocked,
            # probe back-facing ONCE (0 stamina!) to see if >90° reverse high-lob unlocks a better shot!
            frame, dial, plan = self._probe_reverse_facing_if_beneficial(
                frame,
                det,
                dial,
                plan,
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                req_facing_sign=req_facing_sign,
                req_facing=req_facing,
                indestructible_zones=active_indestr,
                blocked_angle_bands=active_bands,
            )

        # 2b. If flat-ground weapon sector cannot achieve a clean shot (and not using reverse-facing),
        #     try walking onto an adjacent terrain slope!
        moved_dir: Optional[str] = None
        if plan is None or not plan.use_reverse_facing:
            frame, det, dial, plan, dx, dy, wind_eff, moved_dir = self._maybe_reposition_on_slope(
                frame,
                det,
                dial,
                plan,
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                req_facing_sign=req_facing_sign,
                req_facing=req_facing,
                match_team=match_team,
                indestructible_zones=active_indestr,
                blocked_angle_bands=active_bands,
            )
            # If walking still left us unreachable (`plan is None`, e.g. steep uphill LOS > sector_max),
            # give reverse-facing one post-walk probe before falling back to extreme shot!
            if moved_dir is not None and plan is None:
                frame, dial, plan = self._probe_reverse_facing_if_beneficial(
                    frame,
                    det,
                    dial,
                    plan,
                    dx=dx,
                    dy=dy,
                    wind_eff=wind_eff,
                    req_facing_sign=req_facing_sign,
                    req_facing=req_facing,
                    indestructible_zones=active_indestr,
                    blocked_angle_bands=active_bands,
                )
        rep.repositioned_dir = moved_dir
        rep.stamina_ratio = read_inworld_stamina_ratio(frame, self._last_self_hp_bar)

        if self._stop_event is not None and self._stop_event.is_set():
            rep.reason = "stopped"
            return rep

        # 2c. If STILL trapped behind indestructible obstacles / ceiling / deep pit, relocate safely via TNT Flight!
        flight_res = None
        if plan is None or not plan.use_reverse_facing or plan.is_dig_shot:
            flight_res = self._maybe_execute_flight_escape(
                frame,
                det,
                dial,
                plan,
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                req_facing_sign=req_facing_sign,
                turn_idx=turn_idx,
                match_memory=match_memory,
                indestructible_zones=active_indestr,
                blocked_angle_bands=active_bands,
            )
        if flight_res is not None:
            f_pre_fly, fplan, fly_ang, fly_hold_ms, fly_pre_mark, fly_actual_mark = flight_res
            rep.fired = True
            rep.flight_used = True
            rep.dx = round(dx, 2)
            rep.dy = round(dy, 2)
            rep.wind_eff = wind_eff
            rep.planned_angle_deg = fplan.target_angle_deg
            rep.achieved_angle_deg = fly_ang
            rep.planned_force = fplan.target_force
            rep.held_fire_ms = fly_hold_ms
            rep.actual_power_mark = fly_actual_mark
            rep.pre_fire_frame = f_pre_fly
            if match_memory is not None:
                match_memory["last_flight_turn"] = turn_idx
                match_memory["last_shot"] = ShotOutcomeSnapshot(
                    turn_idx=turn_idx,
                    angle_deg=float(fly_ang if fly_ang is not None else fplan.target_angle_deg),
                    force=float(fplan.target_force),
                    dx=float(dx),
                    dy=float(dy),
                    wind_eff=float(wind_eff),
                    facing_sign=1 if fplan.target_facing == "right" else -1,
                    was_dig_shot=False,
                    was_flight=True,
                    was_ultimate=False,
                    enemy_hp_before=enemy_hp_before,
                    self_xy_norm=(
                        minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
                        if det.self_dot is not None
                        else None
                    ),
                    hit_point_norm=None,
                    hit_patch_solid_ratio=None,
                    map_fingerprint=map_fp,
                    flight_expected_norm=fplan.land_xy_norm,
                )
            rep.telemetry = {
                "match_team": match_team,
                "dx": rep.dx,
                "dy": rep.dy,
                "wind_eff": wind_eff,
                "prev_shot_outcome": rep.prev_shot_outcome,
                "flight_used": True,
                "flight_plan": {
                    "target_facing": fplan.target_facing,
                    "target_angle_deg": fplan.target_angle_deg,
                    "target_force": fplan.target_force,
                    "land_xy_norm": list(fplan.land_xy_norm),
                    "unlocks_clean_attack": fplan.unlocks_clean_attack,
                    "reason": fplan.reason,
                },
                "achieved_angle_deg": round(float(fly_ang), 2) if fly_ang is not None else None,
                "held_fire_ms": int(fly_hold_ms),
                "pre_shot_power_mark": round(float(fly_pre_mark), 2) if fly_pre_mark is not None else None,
                "actual_power_mark": round(float(fly_actual_mark), 2) if fly_actual_mark is not None else None,
                "fired": True,
            }
            return rep

        if plan is None:
            # Extreme out-of-range fallback strictly clamped inside weapon's allowed sector!
            # Use true physical landing_x scan so high-angle headwind `[70°..85°]` picks `70°` (max reach)
            # instead of firing `85°` straight up into the sky!
            w_lo, w_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
            phys_fb = _best_range_angle_in_sector(dx, dy, wind_eff, w_lo, w_hi, self.params, max_force=98.5)
            if phys_fb is not None:
                fb_ang, fb_force = phys_fb
            else:
                fb_ang = w_hi if dy >= -1.2 else w_lo
                fb_force = 92.0
            fb_sol = ShotSolution(
                label="极限强轰",
                angle_deg=float(fb_ang),
                force=float(fb_force),
                flight_time=3.5,
                apex_y=5.0,
                impact_angle_deg=45.0,
                wind_drift_per_05=0.2,
                force_sensitivity=0.2,
                tag="极限强轰",
            )
            fb_obs = (
                check_trajectory_obstruction(det, fb_sol, dx, dy, wind_eff, self.params, num_points=140, shell_radius_px=2)
                if det.terrain_mask is not None
                else ObstructionResult(blocked=False)
            )
            plan = BallisticShotPlan(
                target_angle_deg=fb_ang,
                target_force=float(fb_force),
                solution=fb_sol,
                obstruction=fb_obs,
                use_trident=False,
                is_dig_shot=bool(fb_obs.blocked),
                tier_tag="极限破障强轰" if fb_obs.blocked else "极限强轰",
                obstacle_thickness_units=round(float(fb_obs.solid_distance_units), 2) if fb_obs.blocked else 0.0,
            )

        rep.dx = round(dx, 2)
        rep.dy = round(dy, 2)
        rep.wind_eff = wind_eff
        rep.planned_angle_deg = plan.target_angle_deg
        rep.planned_force = plan.target_force
        rep.reverse_facing = bool(plan.use_reverse_facing)

        # 2d. Facing safety sync: if a reverse probe or slope step left the character physically facing
        # the wrong way relative to `plan.use_reverse_facing`, force-flip back BEFORE angle servoing
        # so we NEVER clamp against the opposite-side dial limit and fire backwards!
        want_facing = ("left" if req_facing == "right" else "right") if plan.use_reverse_facing else req_facing
        if dial.facing is not None and dial.facing != want_facing:
            btn_sync = BTN_FACE_RIGHT if want_facing == "right" else BTN_FACE_LEFT
            for sync_try in range(2):
                if self._stop_event is not None and self._stop_event.is_set():
                    rep.reason = "stopped"
                    return rep
                self.driver.touch_hold_norm(*btn_sync, duration_ms=155 + sync_try * 65)
                if not self._sleep(max(0.18, self.cfg.step_delay_s * 0.9)):
                    rep.reason = "stopped"
                    return rep
                f_sy = self._grab()
                if f_sy is not None:
                    frame = f_sy
                    d_sy = read_angle_dial_state(frame)
                    if d_sy.facing is not None or d_sy.angle_deg is not None:
                        dial = d_sy
                    if dial.facing == want_facing:
                        break
            if dial.facing is not None and dial.facing != want_facing and not plan.use_reverse_facing:
                rev_rescue = plan_reverse_ballistic_turn(
                    dx=dx,
                    dy=dy,
                    wind_eff=wind_eff,
                    dial=dial,
                    params=self.params,
                    det=det,
                    tactic_style=self.cfg.tactic_style,
                    known_weapon_span_deg=self.observed_weapon_span_deg,
                    thick_obstacle_units=self.cfg.thick_obstacle_units,
                    indestructible_zones=active_indestr,
                    blocked_angle_bands=active_bands,
                    facing_sign=req_facing_sign,
                )
                if rev_rescue is not None:
                    self._log(
                        f"🔄 回转正向受阻，自动切换有效反身倒挂弹道 {rev_rescue.target_dial_deg}°/{rev_rescue.target_force:.1f}力 避免反向开炮"
                    )
                    plan = rev_rescue
                    rep.planned_angle_deg = plan.target_angle_deg
                    rep.planned_force = plan.target_force
                    rep.reverse_facing = True

        # 3. Closed-loop Angle Dial servoing FIRST (before spending stamina on props/Ultimate!)
        # For reverse-facing (`反身倒挂`), servo the Angle Dial to `plan.target_dial_deg = 180 - target_angle_deg`
        # (e.g. `100°` dial == `80°` world launch toward enemy!), then convert achieved dial angle back to world angle!
        if self._stop_event is not None and self._stop_event.is_set():
            rep.reason = "stopped"
            return rep
        servo_deadline = turn_t0 + 8.5
        frame, final_dial = self._servo_angle_closed_loop(frame, plan.target_dial_deg, deadline_ts=servo_deadline)
        if self._stop_event is not None and self._stop_event.is_set():
            rep.reason = "stopped"
            return rep

        if plan.use_reverse_facing and final_dial is not None and final_dial <= 90.5:
            # NEVER forfeit the entire turn when reverse-facing servoing clamps <= 90.5°!
            # Flip cleanly back to `req_facing`, re-plan a normal forward shot, and re-servo!
            self._log(
                f"⚠ 反身倒挂调角受限在 {final_dial:.1f}°（≤90°），自动转回正向 {req_facing} 常规攻击避免空过回合..."
            )
            btn_back_fwd = BTN_FACE_RIGHT if req_facing == "right" else BTN_FACE_LEFT
            for turn_try in range(3):
                if self._stop_event is not None and self._stop_event.is_set():
                    rep.reason = "stopped"
                    return rep
                nudge_ms = max(55, int(self.cfg.turn_nudge_ms) + turn_try * 35)
                self.driver.touch_hold_norm(*btn_back_fwd, duration_ms=nudge_ms)
                if not self._sleep(max(0.16, self.cfg.step_delay_s * 0.85)):
                    rep.reason = "stopped"
                    return rep
                f_fb = self._grab()
                if f_fb is not None:
                    frame = f_fb
                    dial = read_angle_dial_state(frame)
                    if dial.facing == req_facing or dial.facing is None:
                        break
            if dial.facing is not None and dial.facing != req_facing:
                rep.reason = "reverse_angle_clamped_below_90"
                return rep

            fb_plan = plan_ballistic_turn(
                dx=dx,
                dy=dy,
                wind_eff=wind_eff,
                dial=dial,
                params=self.params,
                det=det,
                trident_max_dx=self.cfg.trident_max_dx,
                tactic_style=self.cfg.tactic_style,
                known_weapon_span_deg=self.observed_weapon_span_deg,
                thick_obstacle_units=self.cfg.thick_obstacle_units,
                indestructible_zones=active_indestr,
                blocked_angle_bands=active_bands,
                facing_sign=req_facing_sign,
            )
            if fb_plan is None:
                w_lo, w_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
                phys_fb = _best_range_angle_in_sector(dx, dy, wind_eff, w_lo, w_hi, self.params, max_force=98.5)
                fb_ang, fb_force = phys_fb if phys_fb is not None else ((w_hi if dy >= -1.2 else w_lo), 92.0)
                fb_sol = ShotSolution(
                    label="极限强轰",
                    angle_deg=float(fb_ang),
                    force=float(fb_force),
                    flight_time=3.5,
                    apex_y=5.0,
                    impact_angle_deg=45.0,
                    wind_drift_per_05=0.2,
                    force_sensitivity=0.2,
                    tag="极限强轰",
                )
                fb_obs = (
                    check_trajectory_obstruction(det, fb_sol, dx, dy, wind_eff, self.params, num_points=140, shell_radius_px=2)
                    if det.terrain_mask is not None
                    else ObstructionResult(blocked=False)
                )
                fb_plan = BallisticShotPlan(
                    target_angle_deg=fb_ang,
                    target_force=float(fb_force),
                    solution=fb_sol,
                    obstruction=fb_obs,
                    use_trident=False,
                    is_dig_shot=bool(fb_obs.blocked),
                    tier_tag="极限破障强轰" if fb_obs.blocked else "极限强轰",
                    obstacle_thickness_units=round(float(fb_obs.solid_distance_units), 2) if fb_obs.blocked else 0.0,
                )
            plan = fb_plan
            rep.planned_angle_deg = plan.target_angle_deg
            rep.planned_force = plan.target_force
            rep.reverse_facing = False
            frame, final_dial = self._servo_angle_closed_loop(frame, plan.target_dial_deg)
            if self._stop_event is not None and self._stop_event.is_set():
                rep.reason = "stopped"
                return rep

        final_ang = (
            round(180.0 - float(final_dial), 2)
            if (final_dial is not None and plan.use_reverse_facing)
            else final_dial
        )
        rep.achieved_angle_deg = final_ang

        fire_force = plan.target_force
        if final_ang is not None and abs(final_ang - plan.target_angle_deg) >= 0.8 and (final_ang > 2.0 or dy < -0.08):
            re_sol = solve_force_for_angle(dx, dy, wind_eff, float(round(final_ang)), self.params, max_force=99.0)
            if re_sol is not None and 4.0 <= re_sol.force <= 99.0:
                fire_force = round(re_sol.force, 1)
                rep.planned_force = fire_force
                if det.terrain_mask is not None and det.self_dot is not None and det.enemy_dot is not None:
                    obs_final = check_trajectory_obstruction(
                        det, re_sol, dx, dy, wind_eff, self.params, num_points=160, shell_radius_px=2
                    )
                    if obs_final.blocked and not plan.is_dig_shot:
                        raw_obs_f = check_trajectory_obstruction(det, re_sol, dx, dy, wind_eff, self.params, num_points=160)
                        thick_f = round(float(raw_obs_f.solid_distance_units if raw_obs_f.blocked else obs_final.solid_distance_units * 0.4), 2)
                        self._log(
                            f"🚧 实测调角锁定在 {final_ang:.1f}°（受限未达 {plan.target_angle_deg}°）且该弹道受掩体阻挡（厚 {thick_f:.2f} 距），自动切换破障连招"
                        )
                        plan = BallisticShotPlan(
                            target_angle_deg=int(round(final_ang)),
                            target_force=fire_force,
                            solution=re_sol,
                            obstruction=obs_final,
                            use_trident=False,
                            is_dig_shot=True,
                            tier_tag=(
                                "反身倒挂破障"
                                if plan.use_reverse_facing
                                else ("双连发破厚障" if thick_f >= self.cfg.thick_obstacle_units else "穿山破掩体")
                            ),
                            obstacle_thickness_units=thick_f,
                            use_reverse_facing=plan.use_reverse_facing,
                        )

        # 4. Stack obstacle-aware burst props (`22` when blocked / `11` when clear) & Ultimate (ONLY when clear!)
        est_hold_s = self.calibrator.hold_ms_for_force(fire_force) / 1000.0
        rem_prop_budget_s = max(0.35, 13.8 - (time.monotonic() - turn_t0) - est_hold_s)
        frame, props_used, ult_used = self._activate_burst_props_and_ultimate(
            frame,
            plan,
            walked_this_turn=(moved_dir is not None),
            max_prop_budget_s=rem_prop_budget_s,
        )
        rep.props_used = props_used
        rep.ultimate_used = ult_used

        # Persist ONLY high-confidence confirmed geometry for multi-turn continuity
        # (never let a weak sky/crater speck poison match_memory for subsequent turns!)
        if match_memory is not None and det.dx is not None and det.facing in (-1, 1):
            self_ok = det.self_dot is None or (det.self_dot.score >= 6.0 and det.self_dot.ring_ratio >= 0.60)
            enemy_ok = det.enemy_dot is None or (det.enemy_dot.score >= 6.5 and det.enemy_dot.ring_ratio >= 0.65)
            if self_ok and enemy_ok:
                match_memory["last_dx"] = float(dx)
                match_memory["last_dy"] = float(dy)
                match_memory["last_facing"] = int(req_facing_sign)
                if det.self_dot is not None:
                    match_memory["last_self_xy"] = (float(det.self_dot.x), float(det.self_dot.y))
                if det.enemy_dot is not None:
                    match_memory["last_enemy_xy"] = (float(det.enemy_dot.x), float(det.enemy_dot.y))

        # 5. Calibrated Power Bar charge & release (capture pre-shot mark to guard against stale calibration)
        if self._stop_event is not None and self._stop_event.is_set():
            rep.reason = "stopped"
            return rep
        _, pre_shot_mark = estimate_power_bar_state(frame)
        rep.pre_fire_frame = frame
        hold_ms = self.calibrator.hold_ms_for_force(fire_force)
        rep.held_fire_ms = hold_ms
        combo_txt = "+".join(props_used + (["必杀"] if ult_used else [])) or "平A"
        disp_ang_hdr = (
            f"盘{round(final_dial or plan.target_dial_deg)}°→{round(final_ang or plan.target_angle_deg)}°"
            if plan.use_reverse_facing
            else f"{round(final_ang or plan.target_angle_deg)}°"
        )
        self._set_state(
            "BALLISTIC_FIRE",
            f"真弹道蓄力轰炸 ({plan.tier_tag} {disp_ang_hdr} / {fire_force:.1f}力)",
            f"连招[{combo_txt}] · 按住 {hold_ms}ms",
        )
        ok_fire, _ = self.driver.touch_hold_norm(*BTN_FIRE, duration_ms=hold_ms)
        if not ok_fire:
            rep.reason = "fire_touch_failed"
            rep.telemetry = {
                "match_team": match_team,
                "dx": rep.dx,
                "dy": rep.dy,
                "wind_dir": det.wind_dir,
                "wind_mag": det.wind_mag,
                "wind_eff": wind_eff,
                "facing_required": req_facing,
                "dial_before": dial_before_dict,
                "planned_angle_deg": rep.planned_angle_deg,
                "achieved_angle_deg": rep.achieved_angle_deg,
                "reverse_facing": bool(plan.use_reverse_facing),
                "planned_force": rep.planned_force,
                "held_fire_ms": hold_ms,
                "props_used": list(props_used),
                "ultimate_used": ult_used,
                "fired": False,
                "reason": rep.reason,
            }
            return rep

        rep.fired = True

        # Save shot outcome snapshot for zero-latency evaluation on our next turn
        if match_memory is not None:
            hp_norm = (
                minimap_point_to_norm(plan.obstruction.hit_point, det.minimap_bounds)
                if (plan.is_dig_shot and plan.obstruction.hit_point is not None)
                else None
            )
            hp_solid = measure_solid_ratio_at_norm(det, hp_norm, radius_px=6) if hp_norm is not None else None
            match_memory["last_shot"] = ShotOutcomeSnapshot(
                turn_idx=turn_idx,
                angle_deg=float(final_ang if final_ang is not None else plan.target_angle_deg),
                force=float(fire_force),
                dx=float(dx),
                dy=float(dy),
                wind_eff=float(wind_eff),
                facing_sign=int(req_facing_sign),
                was_dig_shot=bool(plan.is_dig_shot),
                was_flight=False,
                was_ultimate=bool(ult_used),
                enemy_hp_before=enemy_hp_before,
                self_xy_norm=(
                    minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
                    if det.self_dot is not None
                    else None
                ),
                hit_point_norm=hp_norm,
                hit_patch_solid_ratio=hp_solid,
                map_fingerprint=map_fp,
                enemy_hp_source=enemy_hp_src,
            )

        # 6. Post-shot crimson marker readout & online closed-loop calibrator update
        if self._sleep(max(0.32, self.cfg.step_delay_s * 1.4)):
            f_after = self._grab(det.inworld_enemy_norm)
            if f_after is not None:
                rep.post_shot_frame = f_after
                _, pm = estimate_power_bar_state(f_after)
                rep.actual_power_mark = pm
                self.calibrator.observe_actual_force(
                    target_force=fire_force,
                    held_ms=hold_ms,
                    actual_force=pm,
                    prev_force=pre_shot_mark,
                )

        rep.telemetry = {
            "match_team": match_team,
            "dx": rep.dx,
            "dy": rep.dy,
            "minimap_debug": {
                "box_rect": [round(float(v), 1) for v in det.box_rect] if det.box_rect is not None else None,
                "box_color": det.box_color,
                "inworld_src": det.inworld_fusion_source or "",
                "self_dot": (
                    [round(float(det.self_dot.x), 1), round(float(det.self_dot.y), 1), round(float(det.self_dot.score), 2), round(float(det.self_dot.ring_ratio), 2)]
                    if det.self_dot is not None
                    else None
                ),
                "enemy_dot": (
                    [round(float(det.enemy_dot.x), 1), round(float(det.enemy_dot.y), 1), round(float(det.enemy_dot.score), 2), round(float(det.enemy_dot.ring_ratio), 2)]
                    if det.enemy_dot is not None
                    else None
                ),
                "n_red": len(det.red_dots),
                "n_blue": len(det.blue_dots),
            },
            "wind_dir": det.wind_dir,
            "wind_mag": round(float(det.wind_mag), 2) if det.wind_mag is not None else None,
            "wind_conf": round(float(det.wind_conf), 3),
            "wind_eff": wind_eff,
            "facing_required": req_facing,
            "dial_before": dial_before_dict,
            "dial_after_slope": {
                "facing": dial.facing,
                "angle_deg": round(dial.angle_deg, 2) if dial.angle_deg is not None else None,
                "sector_min_deg": round(dial.sector_min_deg, 2) if dial.sector_min_deg is not None else None,
                "sector_max_deg": round(dial.sector_max_deg, 2) if dial.sector_max_deg is not None else None,
            },
            "repositioned_dir": moved_dir,
            "stamina_ratio": round(float(rep.stamina_ratio), 3) if rep.stamina_ratio is not None else None,
            "plan": {
                "tier_tag": plan.tier_tag,
                "target_angle_deg": int(plan.target_angle_deg),
                "target_dial_deg": int(plan.target_dial_deg),
                "use_reverse_facing": bool(plan.use_reverse_facing),
                "target_force": round(float(fire_force), 2),
                "is_dig_shot": bool(plan.is_dig_shot),
                "obstacle_thickness_units": round(float(plan.obstacle_thickness_units), 2),
                "obstructed": bool(plan.obstruction.blocked),
                "hit_progress": round(float(plan.obstruction.hit_progress), 3),
                "solid_distance_units": round(float(plan.obstruction.solid_distance_units), 2),
            },
            "skill_slots_before": [
                {
                    "index": s.index,
                    "kind": s.kind,
                    "available": bool(s.available),
                    "brightness": round(float(s.brightness), 1),
                }
                for s in slots_init
            ],
            "ultimate_ready_before": bool(ult_ready_init),
            "ultimate_glow_before": round(float(ult_glow_init), 3),
            "ultimate_used": bool(ult_used),
            "flight_used": False,
            "reverse_facing": bool(plan.use_reverse_facing),
            "prev_shot_outcome": rep.prev_shot_outcome,
            "indestructible_zones_count": len(active_indestr),
            "blocked_angle_bands_count": len(active_bands),
            "props_used": list(props_used),
            "achieved_angle_deg": round(float(final_ang), 2) if final_ang is not None else None,
            "achieved_dial_deg": round(float(final_dial), 2) if final_dial is not None else None,
            "held_fire_ms": int(hold_ms),
            "pre_shot_power_mark": round(float(pre_shot_mark), 2) if pre_shot_mark is not None else None,
            "actual_power_mark": round(float(rep.actual_power_mark), 2) if rep.actual_power_mark is not None else None,
            "calibrator_before": cal_before,
            "calibrator_after": {
                "ms_per_force": round(float(self.calibrator.ms_per_force), 3),
                "offset_ms": round(float(self.calibrator.offset_ms), 2),
                "samples": int(self.calibrator.samples),
            },
            "fired": True,
        }

        w_txt = f"顺风+{wind_eff:.1f}" if wind_eff > 0.05 else (f"逆风{wind_eff:.1f}" if wind_eff < -0.05 else "无风")
        if plan.use_reverse_facing:
            d_txt = f"{final_dial:.1f}°" if final_dial is not None else f"{plan.target_dial_deg}°"
            w_ang_txt = f"{final_ang:.1f}°" if final_ang is not None else f"{plan.target_angle_deg}°"
            ang_txt = f"盘角{d_txt}(反身等效{w_ang_txt})"
        else:
            ang_txt = f"{final_ang:.1f}°" if final_ang is not None else f"{plan.target_angle_deg}°"
        pm_txt = f" → 实测红标 {rep.actual_power_mark:.1f}力" if rep.actual_power_mark is not None else ""
        self._log(
            f"🔥 真弹道发射 [{plan.tier_tag}]：距={dx:.1f} 高={dy:+.1f} {w_txt} | "
            f"角度={ang_txt} 目标={fire_force:.1f}力 (按住{hold_ms}ms{pm_txt}) | 连招=[{combo_txt}]"
        )
        return rep
