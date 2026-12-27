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
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .adb_driver import AdbDriver
from .hud_detectors import (
    InWorldHpBar,
    detect_battle_chat_open,
    detect_battle_info_rows,
    detect_inworld_hp_bars_both,
)
from .match_recorder import estimate_power_bar_state
from .physics import PhysicsParams, ShotSolution, solve_force_for_angle
from .vision import (
    FrameDetection,
    ObstructionResult,
    _dilate_sep,
    apply_inworld_hp_fusion,
    check_trajectory_obstruction,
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

    target_angle_deg: int
    target_force: float
    solution: ShotSolution
    obstruction: ObstructionResult
    use_trident: bool
    is_dig_shot: bool
    tier_tag: str
    obstacle_thickness_units: float = 0.0


@dataclass
class BallisticTurnConfig:
    """Tactical & timing parameters for `BallisticTurnExecutor`."""

    use_all_in_props: bool = True
    use_ultimate: bool = True
    tactic_style: str = "smart_siege"  # "smart_siege" (智能越障+连发破掩体) | "high_lob" (高抛吊射压制优先)
    allow_slope_walk: bool = True      # Auto-walk left/right onto nearby slopes when flat weapon sector cannot hit
    slope_walk_ms: int = 300           # Single micro-walk duration onto adjacent slope (ms)
    thick_obstacle_units: float = 0.95 # Solid cover >= 0.95 距 triggers consecutive double `+2 连发` (`+2 + +2`)
    known_weapon_span_deg: Optional[float] = None
    trident_max_dx: float = 9.0        # Use ×3 Trident (+2 + ×3 = 6 shells) within <= 9.0 距 when unobstructed
    turn_nudge_ms: int = 95            # Short tap-hold to flip facing without walking off narrow ledges
    angle_hold_ms_per_deg: float = 55.0
    step_delay_s: float = 0.22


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
    repositioned_dir: Optional[str] = None
    stamina_ratio: Optional[float] = None
    reason: str = ""
    telemetry: Dict[str, Any] = field(default_factory=dict)
    start_frame: Optional[np.ndarray] = None
    pre_fire_frame: Optional[np.ndarray] = None
    post_shot_frame: Optional[np.ndarray] = None


class PowerChargeCalibrator:
    """Online self-calibrating mapping from target force (0..100) to ADB fire-hold duration (ms).

    Baseline `ms_per_force = 50.0 ms/力` (`0..100 = 5000 ms`) was empirically measured from
    timestamped 1920x1080 TNT live charging frames (`49.92` and `50.51 ms/力`).
    """

    def __init__(self, ms_per_force: float = 50.0, offset_ms: float = 0.0) -> None:
        self.ms_per_force = float(np.clip(ms_per_force, 42.0, 60.0))
        self.offset_ms = float(np.clip(offset_ms, -180.0, 450.0))
        self.samples: int = 0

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
        if not (10.0 <= target_force <= 95.0 and 5.0 <= actual_force <= 98.5):
            return
        # Reject unchanged stale last-turn red marker when our target force was substantially different
        if (
            prev_force is not None
            and abs(float(actual_force) - float(prev_force)) <= 0.8
            and abs(float(target_force) - float(prev_force)) >= 6.0
        ):
            return
        err_force = float(actual_force) - float(target_force)
        # Reject wild outliers or 15s turn-timer cutoff truncations (e.g. timer ran out mid-charge at 62力 vs 75力)
        if abs(err_force) > 22.0 or (held_ms >= 3300 and err_force < -10.5):
            return
        implied_offset = float(held_ms) - self.ms_per_force * float(actual_force)
        alpha = 0.55 if self.samples < 3 else 0.35
        self.offset_ms = float(
            np.clip((1.0 - alpha) * self.offset_ms + alpha * implied_offset, -180.0, 450.0)
        )
        self.samples += 1


def read_angle_dial_state(frame_u8: Optional[np.ndarray]) -> AngleDialState:
    """Read live `(facing, angle_deg, sector_min_deg, sector_max_deg)` from the bottom-left Angle Dial."""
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

    # 1. Red reachable-angle sector wedge in outer dial ring (0.080*H .. 0.158*H)
    # Primary crisp red wedge; if dark map shadows dim the translucent wedge (e.g. Weapon Box R=103..124),
    # fall back cleanly to the dimmed translucent red band where non-wedge blue dial has R-G <= -15.
    sector_ring = (rad >= 0.080 * H) & (rad <= 0.158 * H)
    red_mask = sector_ring & (r > 142) & ((r - g) > 54) & ((r - b) > 42)
    r_cnt_left = int((red_mask & (dx < -2)).sum())
    r_cnt_right = int((red_mask & (dx > 2)).sum())

    facing: Optional[str] = None
    sector_min: Optional[float] = None
    sector_max: Optional[float] = None
    min_wedge_px = max(40, int(0.0004 * H * W))

    if r_cnt_right >= min_wedge_px and r_cnt_right > r_cnt_left * 1.8:
        facing = "right"
        side_red = red_mask & (dx >= 0)
    elif r_cnt_left >= min_wedge_px and r_cnt_left > r_cnt_right * 1.8:
        facing = "left"
        side_red = red_mask & (dx <= 0)
    else:
        dim_red = sector_ring & (r > 96) & ((r - g) > 32) & ((r - b) > 28)
        d_left = int((dim_red & (dx < -2)).sum())
        d_right = int((dim_red & (dx > 2)).sum())
        if d_right >= min_wedge_px and d_right > d_left * 1.8:
            facing = "right"
            side_red = dim_red & (dx >= 0)
        elif d_left >= min_wedge_px and d_left > d_right * 1.8:
            facing = "left"
            side_red = dim_red & (dx <= 0)
        else:
            side_red = None

    if side_red is not None and int(side_red.sum()) >= min_wedge_px:
        s_dy = dy[side_red]
        s_adx = np.maximum(1e-3, np.abs(dx[side_red]))
        s_angs = np.degrees(np.arctan2(s_dy, s_adx))
        sector_min = round(float(np.percentile(s_angs, 1.5)), 1)
        sector_max = round(float(np.percentile(s_angs, 98.5)), 1)

    # 2. White dotted aiming ray (excludes the 4 cardinal white arrow triangles at UP/DOWN/LEFT/RIGHT)
    not_up_dn_arrow = (np.abs(dx) > 0.026 * H) | (np.abs(dy) < 0.092 * H)
    not_lr_arrow = (np.abs(dy) > 0.026 * H) | (np.abs(dx) < 0.092 * H)
    ray_ring = (rad >= 0.036 * H) & (rad <= 0.154 * H) & not_up_dn_arrow & not_lr_arrow
    white_ray = ray_ring & (r > 212) & (g > 212) & (b > 212) & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 35)

    if facing == "right":
        white_ray = white_ray & (dx >= 0)
    elif facing == "left":
        white_ray = white_ray & (dx <= 0)

    w_pts = int(white_ray.sum())
    angle_deg: Optional[float] = None
    if w_pts >= 8:
        w_dx = dx[white_ray]
        w_dy = dy[white_ray]
        if facing is None:
            facing = "right" if float(np.median(w_dx)) >= 0 else "left"
        ray_angs = np.degrees(np.arctan2(w_dy, np.maximum(1e-3, np.abs(w_dx))))
        # Filter outliers via IQR median if background had stray bright clouds inside the dial
        med = float(np.median(ray_angs))
        inliers = ray_angs[np.abs(ray_angs - med) <= 6.0]
        if len(inliers) >= 6:
            angle_deg = round(float(np.median(inliers)), 1)
        else:
            angle_deg = round(med, 1)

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
    """Classify the 6 bottom prop slots into `damage_boost` (43%), `extra_shots` (+2), `trident` (×3), or `empty`,
    and evaluate whether each occupied slot is currently bright/affordable (`available=True`) vs dimmed (`False`).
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
        # vector prop icons (43%, +2, ×3) have crisp internal glyph strokes with edge_energy >= 16.0!
        if edge_energy < 11.5 or std_val < 16.0:
            out.append(SkillSlotState(index=idx, xy=(sx, sy), kind="empty", available=False, brightness=p90_max))
            continue

        # Distinguishes crimson-red 43% arrow (low G < 80, R - G > 85) from vivid orange-gold +2 bullets
        # (high G >= 75, R > B + 50, G > B + 30; gold_amber ~0.33 vs strict crimson ~0.09 on real 1080p HUD)
        # so full-brightness +2 连发 (Slot 1) is NEVER misclassified as 43%!
        true_crimson = float(((r > g + 85) & (g < 80) & (r > b + 40) & (r > 110)).mean())
        gold_amber = float(((r > b + 50) & (g > b + 30) & (g >= 75) & (r > 100)).mean())
        blue_trident = float(((b > r + 55) & (g > r + 25) & (b > 105)).mean())

        if blue_trident >= 0.14 and true_crimson < 0.05 and gold_amber < 0.08:
            kind = "trident"
        elif true_crimson >= 0.12 and true_crimson >= gold_amber * 0.65:
            kind = "damage_boost"
        elif gold_amber >= 0.12 and gold_amber > true_crimson * 1.5:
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

        # Empirically calibrated across 1080p/900p gameplay + mid-turn stamina depletion (`scr_000051` -> `scr_000054`):
        # - True LIT (stamina-affordable) icons have p90_max = 225..255 AND p90_chroma = 170..244
        # - Mid-turn stamina-depleted icons drop to p90_max = 170..212 (even with white keybind hint overlay!)
        # - Sniper-locked / enemy-turn / explosion-flash icons have p90_max <= 200 or p90_chroma <= 137
        available = bool(p90_max >= 218.0 and p90_chroma >= 160.0)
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


def _resolve_allowed_angle_bounds(
    dial: AngleDialState,
    known_weapon_span_deg: Optional[float] = None,
) -> Tuple[int, int]:
    """Resolve the weapon's currently allowed `[a_lo, a_hi]` world launch angle bounds.

    Different weapons have distinct angular spans (e.g. 20°..50°, 35°..75°, or downhill -18°..+12°).
    Always honors `dial.sector_min_deg..sector_max_deg` first; if the red sector flickers out on 1 frame,
    anchors around `dial.angle_deg` using `known_weapon_span_deg` (never blindly clamping 72° down to 65°!).
    """
    if (
        dial.sector_min_deg is not None
        and dial.sector_max_deg is not None
        and (dial.sector_max_deg - dial.sector_min_deg) >= 5.0
    ):
        a_lo = max(-38, int(math.ceil(dial.sector_min_deg + 0.3)))
        a_hi = min(86, int(math.floor(dial.sector_max_deg - 0.3)))
    elif dial.angle_deg is not None:
        span = float(np.clip(known_weapon_span_deg or 30.0, 12.0, 56.0))
        half = 0.5 * span
        a_lo = max(-35, int(round(dial.angle_deg - half)))
        a_hi = min(86, int(round(dial.angle_deg + half)))
    else:
        a_lo, a_hi = 18, 65

    if a_lo > a_hi:
        mid = int(round(((dial.sector_min_deg or 35.0) + (dial.sector_max_deg or 45.0)) * 0.5))
        a_lo = a_hi = mid
    return (a_lo, a_hi)


def estimate_slope_reposition_direction(
    det: Optional[FrameDetection],
    *,
    req_facing_sign: int,
    need_angle_delta: float,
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

    y0 = _surface_y(sx, sy)
    if y0 is None:
        y0 = sy

    d_probe = max(2, int(round(3.0 * scale)))
    yb0 = _surface_y(sx - req_facing_sign * d_probe, y0)
    yf0 = _surface_y(sx + req_facing_sign * d_probe, y0)
    if yb0 is not None and yf0 is not None:
        slope0_deg = math.degrees(math.atan2(float(yb0 - yf0), float(2 * d_probe)))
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

    step_near = max(3, int(round(4.0 * scale)))
    step_mid = max(7, int(round(9.0 * scale)))

    for dir_name, dir_sign in (("left", -1), ("right", 1)):
        # Verify continuous cliff-free walkable ground across near..mid columns
        y_prev = y0
        walkable = True
        for st in range(step_near, step_mid + 1, max(2, int(round(2.0 * scale)))):
            yc = _surface_y(sx + dir_sign * st, y_prev)
            if yc is None or abs(yc - y_prev) > max(6, int(round(7.0 * scale))):
                walkable = False
                break
            y_prev = yc
        if not walkable:
            continue

        x_dest = sx + dir_sign * step_mid
        yd = y_prev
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
) -> Optional[BallisticShotPlan]:
    """Compute the optimal reachable & shell-clearance-verified `(angle_deg, force)` strictly inside the weapon's allowed angle range."""
    if dx <= 0.05:
        dx = 0.35

    # Respect the equipped weapon's live terrain-tilted allowed angle sector first!
    a_lo, a_hi = _resolve_allowed_angle_bounds(dial, known_weapon_span_deg)

    has_terrain = (
        det is not None
        and det.terrain_mask is not None
        and det.self_dot is not None
        and det.enemy_dot is not None
        and det.box_width is not None
    )
    # Pre-dilate terrain mask by 2px once (~0.3 ms) to model physical artillery shell radius so
    # trajectories never graze 1px above an overhang/lip on paper only to clip it in live combat!
    det_shell: Optional[FrameDetection] = None
    if has_terrain and det is not None and det.terrain_mask is not None:
        from dataclasses import replace

        det_shell = replace(det, terrain_mask=_dilate_sep(det.terrain_mask, 2))

    cur_ang = dial.angle_deg if dial.angle_deg is not None else 0.5 * (a_lo + a_hi)
    close_for_trident = dx <= trident_max_dx

    raw_clean: List[Tuple[int, ShotSolution, ObstructionResult]] = []
    dig_candidates: List[Tuple[float, float, int, ShotSolution, ObstructionResult]] = []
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
            check_trajectory_obstruction(det_shell, sol, dx, dy, wind_eff, params, num_points=160)
            if det_shell is not None
            else ObstructionResult(blocked=False)
        )
        if not obs.blocked:
            raw_clean.append((ang, sol, obs))
        else:
            blocked_angles.append(ang)
            # Also measure true un-dilated obstacle thickness so bunker-buster picks the thinnest cover!
            raw_obs = (
                check_trajectory_obstruction(det, sol, dx, dy, wind_eff, params, num_points=160)
                if (has_terrain and det is not None)
                else obs
            )
            solid_u = raw_obs.solid_distance_units if raw_obs.blocked else (obs.solid_distance_units * 0.35)
            d_cost = (
                (500.0 if obs.out_of_bounds else 0.0)
                + solid_u * 3.2
                + (1.2 * (sol.force - 92.0) if sol.force > 92.0 else 0.0)
                + (0.8 * (18.0 - sol.force) if sol.force < 18.0 and dx > 2.5 else 0.0)
                + 0.02 * abs(float(ang) - cur_ang)
            )
            dig_candidates.append((d_cost, solid_u, ang, sol, obs))

    had_blocked = len(blocked_angles) > 0
    if raw_clean:
        scored_clean: List[Tuple[float, int, ShotSolution, ObstructionResult]] = []
        for ang, sol, obs in raw_clean:
            cost = 0.0
            if sol.force > 91.5:
                cost += (sol.force - 91.5) * 1.4
            elif sol.force < 16.0 and dx > 2.5:
                cost += (16.0 - sol.force) * 0.8

            # Safety margin away from blocked obstacle lips: never pick a 1° razor-thin lip graze if a cleaner arc exists!
            if had_blocked:
                min_gap = min(abs(ang - b_ang) for b_ang in blocked_angles)
                if min_gap <= 1:
                    cost += 4.5
                elif min_gap == 2:
                    cost += 2.0
                elif min_gap == 3:
                    cost += 0.7

            if tactic_style == "high_lob":
                # Prefer 65°..80° high-lob top-down strikes
                if ang < 64:
                    cost += (64 - ang) * 0.32
                else:
                    cost += 0.18 * abs(ang - 72)
            elif close_for_trident and not had_blocked:
                if ang > 48:
                    cost += (ang - 48) * 0.35
            else:
                # Don't over-penalize high throws when clearing obstacles!
                wind_w = 0.22 if had_blocked else 0.50
                cost += wind_w * abs(sol.wind_drift_per_05) + 0.85 * abs(sol.force_sensitivity)

            cost += 0.022 * abs(float(ang) - cur_ang)
            scored_clean.append((cost, ang, sol, obs))

        scored_clean.sort(key=lambda item: item[0])
        _, best_ang, best_sol, best_obs = scored_clean[0]
        if had_blocked and best_ang >= 55:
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

    if dig_candidates:
        dig_candidates.sort(key=lambda item: item[0])
        _, best_solid_u, best_ang, best_sol, best_obs = dig_candidates[0]
        is_thick = best_solid_u >= thick_obstacle_units
        return BallisticShotPlan(
            target_angle_deg=best_ang,
            target_force=round(best_sol.force, 1),
            solution=best_sol,
            obstruction=best_obs,
            use_trident=False,
            is_dig_shot=True,
            tier_tag="双连发破厚障" if is_thick else "穿山破掩体",
            obstacle_thickness_units=round(float(best_solid_u), 2),
        )

    return None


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
            sector_min_deg=float(max(-36, a_lo - 24)),
            sector_max_deg=float(min(86, a_hi + 24)),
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
        )
        if hypo_plan is not None and not hypo_plan.is_dig_shot:
            if hypo_plan.target_angle_deg > a_hi:
                return float(hypo_plan.target_angle_deg - a_hi)
            if hypo_plan.target_angle_deg < a_lo:
                return float(hypo_plan.target_angle_deg - a_lo)
        if cur_plan is None:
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
    ) -> Tuple[np.ndarray, FrameDetection, AngleDialState, Optional[BallisticShotPlan], float, float, float, Optional[str]]:
        """When the weapon's allowed angle sector at the current spot cannot shoot cleanly, walk 1-2 short
        cliff-safe steps onto an adjacent terrain slope to tilt the character's firing sector into range.
        """
        if not self.cfg.allow_slope_walk:
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        need_delta = self._compute_needed_slope_angle_delta(
            dx=dx, dy=dy, wind_eff=wind_eff, dial=dial, det=det, cur_plan=plan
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

        walk_dir = estimate_slope_reposition_direction(
            det,
            req_facing_sign=req_facing_sign,
            need_angle_delta=need_delta,
        )
        if walk_dir not in ("left", "right"):
            return (frame, det, dial, plan, dx, dy, wind_eff, None)

        moved_dir: Optional[str] = None
        for step_idx in range(2):
            hold_ms = int(np.clip(self.cfg.slope_walk_ms if step_idx == 0 else int(self.cfg.slope_walk_ms * 0.85), 180, 480))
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
                break

        return (frame, det, dial, plan, dx, dy, wind_eff, moved_dir)

    def _activate_burst_props_and_ultimate(
        self,
        frame: np.ndarray,
        plan: BallisticShotPlan,
        *,
        walked_this_turn: bool = False,
    ) -> Tuple[np.ndarray, List[str], bool]:
        """Tactical Ultimate-first & stamina-aware skill combinator (`+43% 增伤`, `+2 连发`).

        Rules grounded in live TNT PvP mechanics:
        1. **Ultimate Ready (`detect_ultimate_ready`)**: Cast Ultimate directly and return immediately
           with ZERO stamina props — for most TNT weapons, `+43%` / `+2` / `×3` have no effect on
           an Ultimate shot and would only waste stamina & turn delay!
        2. **Unobstructed Direct Hit (`not plan.is_dig_shot`)**: Stack double `+43% 增伤` ONLY
           (`["damage_boost", "damage_boost"]`) — no `+2 连发` scatter/decay or wasted stamina!
        3. **Thick Obstacle (`plan.is_dig_shot` & `obstacle_thickness_units >= thick_obstacle_units`)**:
           `[+2连发, +2连发, +43%增伤, +43%增伤]` to blast through thick cover.
        4. **Thin/Medium Obstacle (`plan.is_dig_shot`)**:
           `[+2连发, +43%增伤, +2连发, +43%增伤]` to breach cover and deal follow-up damage.
        """
        props_used: List[str] = []
        ult_used = False
        tap_gap = min(0.14, max(0.01, self.cfg.step_delay_s * 0.7))

        # 1. Ultimate takes absolute priority: cast directly without wasting stamina on skill props!
        if self.cfg.use_ultimate:
            ult_ready, glow = detect_ultimate_ready(frame)
            if ult_ready:
                self._set_state("BALLISTIC_ULT", "怒气已满 · 直接释放大招", f"glow={glow:.2f}（跳过道具省体力）")
                self.driver.tap_norm(*BTN_ULTIMATE_RAGE)
                ult_used = True
                self._sleep(tap_gap)
                f_ult = self._grab()
                if f_ult is not None:
                    frame = f_ult
                return (frame, props_used, ult_used)

        label_map = {
            "extra_shots": ("+2连发", "激活 +2 连发"),
            "damage_boost": ("+43%增伤", "叠加 +43% 增伤"),
            "trident": ("×3三叉", "激活 ×3 三叉戟"),
        }

        if self.cfg.use_all_in_props:
            is_thick_dig = plan.is_dig_shot and plan.obstacle_thickness_units >= self.cfg.thick_obstacle_units
            if is_thick_dig:
                desired_queue = ["extra_shots", "extra_shots", "damage_boost", "damage_boost"]
            elif plan.is_dig_shot:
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
                return next((s for s in cur_slots if s.kind == kind and s.available), None)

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
            while remaining and len(props_used) < 4:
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

    def _servo_angle_closed_loop(self, frame: np.ndarray, target_deg: int) -> Tuple[np.ndarray, Optional[float]]:
        """Closed-loop visual angle controller via `▲` / `▼` (`±1.0°` precision in <= 3 steps)."""
        dial = read_angle_dial_state(frame)
        cur_deg = dial.angle_deg
        if cur_deg is None:
            return (frame, None)

        for step in range(4):
            err = float(target_deg) - float(cur_deg)
            if abs(err) <= 0.9:
                break
            btn = BTN_ANGLE_UP if err > 0 else BTN_ANGLE_DOWN
            dir_s = "上调▲" if err > 0 else "下调▼"

            if abs(err) >= 3.5 and step < 3:
                # Coarse hold (85% proportional gain on first big jump to prevent overshoot, 100% thereafter)
                gain = 0.88 if abs(err) >= 12.0 and step == 0 else 0.98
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
                if d_new.angle_deg is not None:
                    cur_deg = d_new.angle_deg

        return (frame, cur_deg)

    def execute_turn(
        self,
        first_frame: np.ndarray,
        first_det: FrameDetection,
        *,
        match_team: str,
    ) -> BallisticShotReport:
        rep = BallisticShotReport()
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
        frame, det = self._rescue_missing_enemy_geometry(frame, det, match_team)
        rep.start_frame = frame

        # Snapshot pre-turn HUD state (skill slots, ultimate readiness, calibrator) for full match telemetry
        slots_init = classify_skill_bar_slots(frame)
        ult_ready_init, ult_glow_init = detect_ultimate_ready(frame)
        cal_before = {
            "ms_per_force": round(float(self.calibrator.ms_per_force), 3),
            "offset_ms": round(float(self.calibrator.offset_ms), 2),
            "samples": int(self.calibrator.samples),
        }

        # Fallback geometry if minimap enemy dot was still obscured (blind forward medium shot)
        dx = float(det.dx) if (det.dx is not None and det.dx > 0.05) else 8.0
        dy = float(det.dy) if det.dy is not None else 0.0
        req_facing_sign = int(det.facing) if det.facing in (-1, 1) else 1
        req_facing = "right" if req_facing_sign > 0 else "left"

        # 1. Read Angle Dial & turn character toward enemy if facing opposite direction
        dial = read_angle_dial_state(frame)
        dial_before_dict = {
            "facing": dial.facing,
            "angle_deg": round(dial.angle_deg, 2) if dial.angle_deg is not None else None,
            "sector_min_deg": round(dial.sector_min_deg, 2) if dial.sector_min_deg is not None else None,
            "sector_max_deg": round(dial.sector_max_deg, 2) if dial.sector_max_deg is not None else None,
            "confidence": round(float(dial.confidence), 3),
        }
        if dial.facing is not None and dial.facing != req_facing:
            btn_turn = BTN_FACE_RIGHT if req_facing == "right" else BTN_FACE_LEFT
            dir_cn = "右▶" if req_facing == "right" else "左◀"
            self._set_state("BALLISTIC_TURN", f"转向朝敌 ({dir_cn})", f"距离 {dx:.1f} 距")
            self._log(f"角色当前朝{'右' if dial.facing == 'right' else '左'}，轻触向{dir_cn}转向锁敌")
            self.driver.touch_hold_norm(*btn_turn, duration_ms=max(55, int(self.cfg.turn_nudge_ms)))
            if not self._sleep(max(0.18, self.cfg.step_delay_s)):
                rep.reason = "stopped"
                return rep
            f_turned = self._grab()
            if f_turned is not None:
                frame = f_turned
                dial = read_angle_dial_state(frame)

        # If red sector wedge was momentarily absent during turn-start banner (e.g. `scr_000030`), re-read once
        if dial.sector_min_deg is None and self._sleep(min(0.18, max(0.01, self.cfg.step_delay_s))):
            f_retry = self._grab()
            if f_retry is not None:
                d_retry = read_angle_dial_state(f_retry)
                if d_retry.sector_min_deg is not None or d_retry.angle_deg is not None:
                    frame = f_retry
                    dial = d_retry

        if dial.sector_min_deg is not None and dial.sector_max_deg is not None:
            span = dial.sector_max_deg - dial.sector_min_deg
            if 6.0 <= span <= 70.0:
                self.observed_weapon_span_deg = round(span, 1)

        # 2. Solve strictly within the equipped weapon's allowed angle sector FIRST
        w_dir = int(det.wind_dir) if det.wind_dir in (-1, 0, 1) else 0
        w_mag = float(det.wind_mag) if det.wind_mag is not None else 0.0
        wind_eff = round(float(w_dir * w_mag * req_facing_sign), 2)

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
        )

        # 2b. If flat-ground weapon sector cannot achieve a clean shot, try walking onto an adjacent terrain slope!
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
        )
        rep.repositioned_dir = moved_dir
        rep.stamina_ratio = read_inworld_stamina_ratio(frame, self._last_self_hp_bar)

        if plan is None:
            # Extreme out-of-range fallback strictly clamped inside weapon's allowed sector!
            w_lo, w_hi = _resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
            fb_ang = w_hi if dy >= -1.2 else w_lo
            fb_sol = ShotSolution(
                label="极限强轰",
                angle_deg=float(fb_ang),
                force=92.0,
                flight_time=3.5,
                apex_y=5.0,
                impact_angle_deg=45.0,
                wind_drift_per_05=0.2,
                force_sensitivity=0.2,
                tag="极限强轰",
            )
            plan = BallisticShotPlan(
                target_angle_deg=fb_ang,
                target_force=92.0,
                solution=fb_sol,
                obstruction=ObstructionResult(blocked=False),
                use_trident=False,
                is_dig_shot=False,
                tier_tag="极限强轰",
            )

        rep.dx = round(dx, 2)
        rep.dy = round(dy, 2)
        rep.wind_eff = wind_eff
        rep.planned_angle_deg = plan.target_angle_deg
        rep.planned_force = plan.target_force

        # 3. Stack stamina-aware burst props (+2 / +2++2 / 43% / ×3) & fiery Ultimate Rage
        frame, props_used, ult_used = self._activate_burst_props_and_ultimate(
            frame,
            plan,
            walked_this_turn=(moved_dir is not None),
        )
        rep.props_used = props_used
        rep.ultimate_used = ult_used

        # 4. Closed-loop Angle Dial servoing
        frame, final_ang = self._servo_angle_closed_loop(frame, plan.target_angle_deg)
        rep.achieved_angle_deg = final_ang

        # If final achieved angle clamped 1..2° off due to tight weapon/slope limit, re-solve exact force for `final_ang`!
        fire_force = plan.target_force
        if final_ang is not None and abs(final_ang - plan.target_angle_deg) >= 0.8 and (final_ang > 2.0 or dy < -0.08):
            re_sol = solve_force_for_angle(dx, dy, wind_eff, float(round(final_ang)), self.params, max_force=99.0)
            if re_sol is not None and 4.0 <= re_sol.force <= 99.0:
                fire_force = round(re_sol.force, 1)
                rep.planned_force = fire_force

        # 5. Calibrated Power Bar charge & release (capture pre-shot mark to guard against stale calibration)
        _, pre_shot_mark = estimate_power_bar_state(frame)
        rep.pre_fire_frame = frame
        hold_ms = self.calibrator.hold_ms_for_force(fire_force)
        rep.held_fire_ms = hold_ms
        combo_txt = "+".join(props_used + (["必杀"] if ult_used else [])) or "平A"
        self._set_state(
            "BALLISTIC_FIRE",
            f"真弹道蓄力轰炸 ({plan.tier_tag} {round(final_ang or plan.target_angle_deg)}° / {fire_force:.1f}力)",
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
                "planned_force": rep.planned_force,
                "held_fire_ms": hold_ms,
                "props_used": list(props_used),
                "ultimate_used": ult_used,
                "fired": False,
                "reason": rep.reason,
            }
            return rep

        rep.fired = True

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
            "props_used": list(props_used),
            "achieved_angle_deg": round(float(final_ang), 2) if final_ang is not None else None,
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
        ang_txt = f"{final_ang:.1f}°" if final_ang is not None else f"{plan.target_angle_deg}°"
        pm_txt = f" → 实测红标 {rep.actual_power_mark:.1f}力" if rep.actual_power_mark is not None else ""
        self._log(
            f"🔥 真弹道发射 [{plan.tier_tag}]：距={dx:.1f} 高={dy:+.1f} {w_txt} | "
            f"角度={ang_txt} 目标={fire_force:.1f}力 (按住{hold_ms}ms{pm_txt}) | 连招=[{combo_txt}]"
        )
        return rep
