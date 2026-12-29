# -*- coding: utf-8 -*-
"""Sniper pure-touch ADB auto-farm vision detectors and state machine.

100% touchscreen-only via `AdbDriver` (zero keyboard mapping dependency, zero keyboard
events, zero memory access, zero game injection).

Hardened enemy targeting & anti-conflict pipeline:
1. Room screen: detects orange "开始游戏" button and taps it via ADB.
2. Battle screen:
   - Waits for player's turn (`PASS` visible + active orange countdown).
   - Locks self team (red/blue) from the turn-start camera frame.
   - Checks Sniper active badge `(0.860..0.905, 0.625..0.705)` AND Sniper skill button readiness:
       * If Sniper skill is ALREADY active -> NEVER taps Slot 1 (+43% buff, prevents 道具互斥!).
       * If Sniper skill is READY -> runs Sniper direct-hit sequence:
           a) Ensures top-right "战斗信息" panel is expanded (taps `≡` if collapsed).
           b) Taps alive enemy row by opposite team color square to pan camera & highlight enemy.
           c) Fuses THREE independent enemy body locators:
              1. In-world black-bordered segmented enemy HP bar (non-fading, team-color filtered,
                 ~10px accuracy on every map & sky color).
              2. Temporal-brightening / minimap-anchored golden highlight halo (immune to static
                 moons & lanterns).
              3. Minimap 1-screen viewport box -> enemy dot geometric projection.
           d) Taps Sniper skill button, verifies activation via the sky-independent purple-cyan
              Sniper active buff badge (and sky-adaptive cyan+reticle scope detector).
           e) Re-checks enemy HP bar directly on the post-cast frame if needed, taps enemy body,
              confirms scope snapped off screen center (retrying once if needed), and fires!
       * If Sniper skill is on COOLDOWN (and NOT active) -> runs cooldown self-damage turn:
           a) Taps Slot 1 (`+43%` damage boost) 1–2 times.
           b) Micro-holds bottom-right Fire button (`self_fire_hold_ms`, default 65 ms -> power <= 5).
3. Settlement & popups:
   - Lets score table / card flip auto-return to room (optional 1-tap card speedup).
   - Safely detects centered modal confirm pills without ever touching bottom shop/bag icons.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .adb_driver import AdbDriver
from .ballistic_ai import (
    BallisticTurnConfig,
    BallisticTurnExecutor,
    PowerChargeCalibrator,
    classify_skill_bar_slots,
    detect_ultimate_ready,
)
from .hud_detectors import (
    CARD_REWARD_TAP,
    TALL_MINIMAP_ROI as _TALL_MINIMAP_ROI,
    BattleInfoRow,
    InWorldHpBar,
    clamp_safe_target_xy,
    detect_active_stage_x_norm,
    detect_active_turn_team_from_top_bar,
    detect_angle_dial_facing,
    detect_battle_chat_open,
    detect_battle_info_rows,
    detect_inworld_character_hp_bar,
    detect_inworld_character_hp_bar_raw,
    detect_room_matching_countdown,
    detect_server_disconnected_banner,
    detect_settlement_or_popup,
    detect_start_game_button,
    detect_turn_countdown,
)
from .auto_match_recorder import (
    AutoBattleMatchRecorder,
    DEFAULT_MAX_FRAMES_PER_AUTO_MATCH,
    DEFAULT_MAX_RECORDED_MATCHES,
)
from .loadout_inspector import (
    detect_login_or_splash_screen,
    detect_startup_crash_report_screen,
)
from .match_recorder import (
    ARCHIVE_SCREEN_JPG_QUALITY,
    DEFAULT_MAX_TOTAL_LOG_MB,
    estimate_power_bar_state,
    save_full_screen_jpg,
)
from .physics import PhysicsParams
from .profiles import is_dev_unlimited_recording
from .version import APP_VERSION
from .vision import (
    MINIMAP_ROI,
    PASS_ROI,
    SCENE_BATTLE,
    SCENE_LOADING,
    SCENE_ROOM,
    WIND_ROI,
    FrameDetection,
    MinimapTerrainCache,
    SceneClassification,
    SceneTracker,
    analyze_rois,
    classify_game_scene,
    detect_pass_button,
    reassign_team_on_detection,
)


# ---- Calibrated 16:9 normalized touch coordinates (pure on-screen UI buttons, zero keymaps) ----
BTN_START_GAME: Tuple[float, float] = (0.892, 0.665)
BTN_MINIMAP_TOGGLE: Tuple[float, float] = (0.801, 0.050)
BTN_BATTLE_INFO_TOGGLE: Tuple[float, float] = (0.849, 0.050)
BTN_SNIPER_SKILL: Tuple[float, float] = (0.268, 0.678)
BTN_BUFF_SLOT_1: Tuple[float, float] = (0.318, 0.773)
BTN_SKILL_SLOT_2: Tuple[float, float] = (0.388, 0.785)
BTN_SKILL_SLOT_3: Tuple[float, float] = (0.458, 0.785)
BTN_PASS_TURN: Tuple[float, float] = (0.502, 0.240)
BTN_MOVE_LEFT: Tuple[float, float] = (0.068, 0.794)
BTN_MOVE_RIGHT: Tuple[float, float] = (0.222, 0.796)
BTN_FIRE: Tuple[float, float] = (0.891, 0.862)
BTN_CHAT_TOGGLE: Tuple[float, float] = (0.047, 0.560)

# Safe playable-field mask bounds
_FIELD_Y1, _FIELD_Y2 = 0.13, 0.735
_FIELD_X1, _FIELD_X2 = 0.032, 0.968
_MAX_DEBUG_IMAGES = 100
_MAX_STANDARD_DEBUG_IMAGES = 100


@dataclass
class AutoFarmConfig:
    """User-configurable parameters for Sniper pure-touch ADB auto-farm."""

    adb_path: str = ""
    device_serial: str = ""
    combat_mode: str = "sniper_farm"      # "sniper_farm" (神枪手+血杯自伤速刷) | "ballistic_ai" (全程真弹道AI强杀)
    ballistic_tactic: str = "smart_siege" # "smart_siege" (智能越障+连发破掩体) | "high_lob" (高抛吊射压制优先)
    ballistic_allow_slope_walk: bool = True  # Auto-adjust left/right onto nearby slopes when flat weapon sector cannot hit
    ballistic_allow_flight_escape: bool = True  # Auto-use TNT Flight skill to escape indestructible obstacles / trapped ledges
    ballistic_all_in_props: bool = True   # Auto-stack +2 / 43% / ×3 burst props within available stamina
    ballistic_use_ultimate: bool = True   # Auto-activate glowing Ultimate (必杀) when Rage is full
    ballistic_ult_pierces_terrain: bool = False  # True = weapon Ultimate pierces/ignores obstacles (fire Ult directly)
    power_ms_per_force: float = 51.25     # Empirically fitted 51.25 ms/力 on 101 Q7 live shots, online self-calibrated
    power_offset_ms: float = 160.0        # Empirically fitted +160ms touch-down startup compensation
    auto_start_in_room: bool = True       # Automatically tap orange '开始游戏' when waiting in room
    physics_params: Optional[PhysicsParams] = None
    use_sniper_skill: bool = True         # False = skip Sniper skill (for accounts without handheld weapon / Sniper)
    afk_turn_action: str = "self_damage"  # "self_damage" (增伤自杀) | "dig_bury" (2+3挖坑自埋) | "pass_turn" (直接PASS)
    self_buff_taps: int = 2          # 1 or 2 taps on Slot 1 (+43%) during cooldown turns
    self_move_hold_ms: int = 240     # Slight pure-touch left/right nudge on Angle Dial before self-shot (0 = off)
    self_fire_hold_ms: int = 65      # Touch-hold duration on Fire button for power <= 5 self-damage
    sniper_fire_hold_ms: int = 75    # Quick tap/hold on Fire button after locking sniper scope
    max_matches: int = 0             # 0 = unlimited; e.g. 15 = stop after 15 matches (daily mirror quota)
    auto_dismiss_popups: bool = True
    quick_flip_card: bool = True
    save_debug_screens: bool = True
    fallback_team: str = "red"
    units_per_screen: float = 12.0


@dataclass
class AutoFarmStats:
    """Live runtime telemetry exposed to the UI."""

    state: str = "IDLE"
    state_label: str = "已停止"
    detail: str = ""
    device_label: str = ""
    matches_started: int = 0
    matches_completed: int = 0
    sniper_shots: int = 0
    self_shots: int = 0
    pass_turns: int = 0
    ballistic_shots: int = 0
    ballistic_hits: int = 0
    ballistic_evaluated: int = 0
    flight_escapes: int = 0
    popups_dismissed: int = 0
    last_power_mark: Optional[float] = None
    last_target_norm: Optional[Tuple[float, float]] = None
    started_ts: float = 0.0
    paused_reason: str = ""

    def elapsed_s(self) -> float:
        if self.started_ts <= 0.0:
            return 0.0
        return max(0.0, time.monotonic() - self.started_ts)


# =============================================================================
# Pure NumPy Visual Detectors (Fast, Deterministic, Sky-Color-Agnostic)
# =============================================================================


def _playable_field_mask(H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=bool)
    mask[int(H * _FIELD_Y1) : int(H * _FIELD_Y2), int(W * _FIELD_X1) : int(W * _FIELD_X2)] = True
    # Exclude top-left minimap + zoom bar
    mask[: int(H * 0.44), : int(W * 0.24)] = False
    # Exclude top-center orange countdown timer + PASS button box (prevents blue-sky countdown false scope!)
    mask[: int(H * 0.27), int(W * 0.44) : int(W * 0.56)] = False
    # Exclude top-right BattleInfo panel
    mask[: int(H * 0.34), int(W * 0.79) :] = False
    # Exclude bottom-left angle dial and the Sniper E circular skill icon
    mask[int(H * 0.63) :, : int(W * 0.20)] = False
    mask[int(H * 0.635) : int(H * 0.725), int(W * 0.242) : int(W * 0.296)] = False
    # Exclude only the right-side Sniper active buff + Lv1 pet badges (preserve extreme-right enemies at y=0.55..0.62!)
    mask[int(H * 0.625) :, int(W * 0.855) :] = False
    return mask


def choose_self_move_direction(
    frame_u8: np.ndarray,
    det: Optional[FrameDetection],
    self_shot_idx: int,
    last_dir: Optional[str],
) -> str:
    """Pick 'left' or 'right' for a slight pure-touch nudge on cooldown self-damage turns.

    Goal: ensure low-power (<=5) self-shots explode on the platform/yourself rather than
    dropping off the edge of a floating building or through a previously blasted crater:
    - On the 1st self-shot of a match (`self_shot_idx == 0`):
        * If character stands on the right half of the map (or faces right near the right edge),
          nudge 'left' to turn muzzle inward across the foothold.
        * If character stands on the left half (or faces left near the left edge), nudge 'right'.
        * Otherwise flip opposite to the current Angle Dial facing direction.
    - On subsequent self-shots in the same match: alternate 'left' <-> 'right' so consecutive
      shots never drop repeatedly down the same crater on a thin floating platform.
    """
    if self_shot_idx > 0 and last_dir in ("left", "right"):
        return "right" if last_dir == "left" else "left"

    facing = detect_angle_dial_facing(frame_u8)
    # Check our horizontal position on the minimap (0.0 = far left, 1.0 = far right)
    if det is not None and det.self_dot is not None:
        H, W, _ = frame_u8.shape
        mm_w = max(1.0, float(W) * (MINIMAP_ROI[2] - MINIMAP_ROI[0]))
        x_frac = float(det.self_dot.x) / mm_w
        if x_frac >= 0.56:
            return "left"
        if x_frac <= 0.44:
            return "right"

    if facing == "right":
        return "left"
    if facing == "left":
        return "right"
    return "left" if (self_shot_idx % 2 == 0) else "right"


def detect_sniper_skill_ready(frame_u8: np.ndarray) -> Tuple[bool, float, float]:
    """Detect whether the Sniper direct-hit skill button (rx≈0.268, ry≈0.678) is READY vs on COOLDOWN.

    Masks strictly inside the circular skill icon (`dist < 0.72`) and checks for the glowing white center
    star (`dist < 0.38`, `w_ctr >= 0.020`) so bright cyan-blue skies or white clouds leaking into the four
    square ROI corners on cooldown turns (e.g. Stone Pillars `184728` / `184750`) never trigger a false READY!
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0, 0.0)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (False, 0.0, 0.0)
    roi = frame_u8[int(H * 0.640) : int(H * 0.720), int(W * 0.246) : int(W * 0.292)]
    rh, rw, _ = roi.shape
    if rh < 8 or rw < 8:
        return (False, 0.0, 0.0)
    yy, xx = np.mgrid[0:rh, 0:rw]
    dist = np.hypot((xx - rw * 0.5) / (rw * 0.5), (yy - rh * 0.5) / (rh * 0.5))
    inner = dist < 0.72
    ctr = dist < 0.38
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    bright_ring = float(((r > 165) & (g > 175) & (b > 215))[inner].mean())
    purple_core = float(((r > 130) & (b > 210) & (b > g + 35))[inner].mean())
    center_star = float(((r > 210) & (g > 205) & (b > 230))[ctr].mean())
    ready = (bright_ring >= 0.045) and (purple_core >= 0.035) and (center_star >= 0.020)
    return (ready, round(bright_ring, 4), round(purple_core, 4))


def detect_sniper_active_badge(frame_u8: np.ndarray) -> Tuple[bool, float, float]:
    """Sky-independent sliding-window structural detector for the active Sniper buff icon on the right HUD bar.

    In TNT, equipped pets/passives sit on the right side (`y=0.625..0.705`) next to the `Lv 1` slot and push
    the active Sniper badge leftward by ~0.052 per icon (e.g. `x≈0.880` with 0 pets, `x≈0.828` with 1 pet,
    `x≈0.775` with 2 pets). Scanning `x=0.680..0.912` with a fixed icon-sized window (`w=0.045*W`, ~1.0ms/frame)
    detects the badge reliably regardless of how many pets/buffs are equipped, while strictly rejecting
    blue-purple backgrounds (Crystal Ball, Penguin Airship) via:
    - Bounded purple interior (`0.045..0.145`) and cyan rim (`0.035..0.115`)
    - Crisp white center star core (`ctr_w >= 0.025`, real badge ≈ `0.054..0.060`, bg = `0.000`)
    - Dark outer navy bezel ring (`dark_ring >= 0.26`) and concentrated inner purple core (`in_p >= 0.09`)
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0, 0.0)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (False, 0.0, 0.0)
    y1, y2 = int(H * 0.625), int(H * 0.705)
    win_w = max(8, int(round(W * 0.045)))
    rh = y2 - y1
    if rh < 8 or win_w < 8:
        return (False, 0.0, 0.0)

    x_start = int(W * 0.735)
    x_end = min(W - win_w, int(W * 0.912) - win_w)
    if x_end < x_start:
        return (False, 0.0, 0.0)

    cy, cx = rh // 2, win_w // 2
    cr_r = max(3, int(min(rh, win_w) * 0.22))
    yy, xx = np.mgrid[0:rh, 0:win_w]
    dist = np.hypot((xx - cx) / max(1.0, win_w * 0.5), (yy - cy) / max(1.0, rh * 0.5))
    ring_m = (dist >= 0.72) & (dist <= 0.94)
    inner_m = dist < 0.72

    strip = frame_u8[y1:y2, x_start : x_end + win_w]
    sr = strip[:, :, 0].astype(np.int16)
    sg = strip[:, :, 1].astype(np.int16)
    sb = strip[:, :, 2].astype(np.int16)
    p_all = (sr > 110) & (sb > 200) & (sb > sg + 35)
    c_all = (sr > 165) & (sg > 175) & (sb > 215)
    w_all = (sr > 215) & (sg > 210) & (sb > 230)
    d_all = (sr < 75) & (sg < 85) & (sb < 130)

    step_x = max(2, int(round(W * 0.004)))
    best_score = -1.0
    best_res: Tuple[bool, float, float] = (False, 0.0, 0.0)
    for ox in range(0, x_end - x_start + 1, step_x):
        pm = p_all[:, ox : ox + win_w]
        purple = float(pm.mean())
        if not (0.045 <= purple <= 0.145):
            continue
        cyan_ring = float(c_all[:, ox : ox + win_w].mean())
        if not (0.035 <= cyan_ring <= 0.115):
            continue
        ctr_w = float(w_all[cy - cr_r : cy + cr_r + 1, ox + cx - cr_r : ox + cx + cr_r + 1].mean())
        if ctr_w < 0.025:
            continue
        dark_ring = float(d_all[:, ox : ox + win_w][ring_m].mean()) if ring_m.any() else 0.0
        if dark_ring < 0.26:
            continue
        in_p = float(pm[inner_m].mean()) if inner_m.any() else 0.0
        if in_p < 0.09:
            continue
        sc = ctr_w * 2.0 + dark_ring + in_p
        if sc > best_score:
            best_score = sc
            best_res = (True, round(purple, 4), round(cyan_ring, 4))
    return best_res


def detect_center_loading_spinner(frame_u8: Optional[np.ndarray]) -> bool:
    """Detect the centered white circular network-sync spinner (`🔄`) over a dimmed battle screen."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return False
    field = frame_u8[int(H * 0.20) : int(H * 0.75) : 4, int(W * 0.20) : int(W * 0.80) : 4]
    if float(field.mean()) >= 88.0:
        return False

    ctr = frame_u8[int(H * 0.455) : int(H * 0.545), int(W * 0.470) : int(W * 0.530)]
    if ctr.size == 0:
        return False
    cr, cg, cb = ctr[:, :, 0].astype(np.int16), ctr[:, :, 1].astype(np.int16), ctr[:, :, 2].astype(np.int16)
    cmax = np.maximum(np.maximum(cr, cg), cb)
    cmin = np.minimum(np.minimum(cr, cg), cb)
    white_ctr = (cmin > 220) & ((cmax - cmin) < 20)
    w_frac = float(white_ctr.mean())
    if not (0.0020 <= w_frac <= 0.14):
        return False

    # Verify outer halo around center is dark (rejects bright white clouds/banners spanning center)
    ring_top = frame_u8[int(H * 0.41) : int(H * 0.445), int(W * 0.46) : int(W * 0.54)]
    ring_bot = frame_u8[int(H * 0.555) : int(H * 0.59), int(W * 0.46) : int(W * 0.54)]
    for halo in (ring_top, ring_bot):
        if halo.size == 0:
            return False
        hmin = np.minimum(np.minimum(halo[:, :, 0], halo[:, :, 1]), halo[:, :, 2])
        if float((hmin > 215).mean()) > 0.015:
            return False
    return True


def detect_sniper_scope(frame_u8: np.ndarray) -> Optional[Tuple[float, float, int]]:
    """Detect the blue-ring + warm-crosshair Sniper targeting scope on ANY map sky (including high-ledge & right-edge)."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None
    # A Sniper targeting scope can ONLY exist while the sky-independent Sniper active buff badge is lit
    if not detect_sniper_active_badge(frame_u8)[0]:
        return None

    step = 2 if H >= 480 else 1
    sub = frame_u8[::step, ::step, :]
    sh, sw, _ = sub.shape
    # Scope search mask preserves high-ledge (y=0.11..0.22) and extreme-right (x=0.80..0.95) targets
    # while masking only top-center wind/timer, bottom-left dial/Sniper-E, and bottom-right pet/buff badges!
    play = np.zeros((sh, sw), dtype=bool)
    play[int(sh * 0.08) : int(sh * 0.74), int(sw * 0.03) : int(sw * 0.97)] = True
    play[: int(sh * 0.26), int(sw * 0.44) : int(sw * 0.56)] = False
    play[int(sh * 0.63) :, : int(sw * 0.20)] = False
    play[int(sh * 0.635) : int(sh * 0.725), int(sw * 0.242) : int(sw * 0.296)] = False
    play[int(sh * 0.635) :, int(sw * 0.855) :] = False

    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)

    # Outer cyan ring is opaque and consistent across all map skies
    cyan = play & (b > 165) & (g > 110) & (r < 100) & ((b - r) > 85)
    # Translucent orange reticle blends with pink/purple skies (B rises to ~130) while R - G stays strongly positive!
    reticle = play & (r > 180) & (g > 65) & (g < 165) & ((r - g) > 55) & (b < 170)

    ys, xs = np.where(cyan)
    if len(xs) < 60:
        return None

    win_r = max(14, int(round(sw * 0.045)))
    inner_r = max(5, win_r // 3)
    stride = max(6, win_r // 3)
    best_score = 0
    best_xy: Optional[Tuple[float, float]] = None

    c_int = np.pad(cyan.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    o_int = np.pad(reticle.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    def _box_sum(ii: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> int:
        return int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])

    for gy in range(int(sh * 0.12), int(sh * 0.72), stride):
        y1, y2 = max(0, gy - win_r), min(sh, gy + win_r)
        for gx in range(int(sw * 0.06), int(sw * 0.95), stride):
            x1, x2 = max(0, gx - win_r), min(sw, gx + win_r)
            c_cnt = _box_sum(c_int, x1, y1, x2, y2)
            if c_cnt < 130:
                continue
            o_cnt = _box_sum(o_int, x1, y1, x2, y2)
            if o_cnt < 24:
                continue
            # Check cyan pixels surround the reticle (split into top/bottom & left/right halves).
            # Near bottom-left dial / bottom-right pet-chalice icons / top-center timer, in-game HUD
            # can physically overlap the lower/side edge of the scope ring -> relax only that occluded half
            # when a strong orange crosshair (`o_cnt >= 35`) is confirmed!
            c_top = _box_sum(c_int, x1, y1, x2, gy)
            c_bot = _box_sum(c_int, x1, gy, x2, y2)
            c_lft = _box_sum(c_int, x1, y1, gx, y2)
            c_rgt = _box_sum(c_int, gx, y1, x2, y2)
            near_hud_edge = (
                (gy >= int(sh * 0.52) and (gx <= int(sw * 0.22) or gx >= int(sw * 0.83)))
                or (gy <= int(sh * 0.22))
            )
            if near_hud_edge and o_cnt >= 35:
                if min(c_top, c_lft, c_rgt) < 16:
                    continue
            elif min(c_top, c_bot, c_lft, c_rgt) < 18:
                continue
            # Check hollow center & thin-ring density at the ACTUAL cyan centroid (rejects solid cyan UFOs
            # inner_cyan ~0.43 AND solid cyan snow/sky patches outer_cyan >=0.26 vs real scope <=0.15).
            lys, lxs = np.where(cyan[y1:y2, x1:x2])
            if len(lxs) == 0:
                continue
            cx = int(round(x1 + float(lxs.mean())))
            cy = int(round(y1 + float(lys.mean())))
            ox1, ox2 = max(0, cx - win_r), min(sw, cx + win_r)
            oy1, oy2 = max(0, cy - win_r), min(sh, cy + win_r)
            outer_area = max(1, (ox2 - ox1) * (oy2 - oy1))
            outer_cyan = _box_sum(c_int, ox1, oy1, ox2, oy2) / float(outer_area)
            ix1, ix2 = max(0, cx - inner_r), min(sw, cx + inner_r)
            iy1, iy2 = max(0, cy - inner_r), min(sh, cy + inner_r)
            inner_area = max(1, (ix2 - ix1) * (iy2 - iy1))
            inner_cyan = _box_sum(c_int, ix1, iy1, ix2, iy2) / float(inner_area)
            ret_r = max(8, int(round(win_r * 0.75)))
            rx1, rx2 = max(0, cx - ret_r), min(sw, cx + ret_r)
            ry1, ry2 = max(0, cy - ret_r), min(sh, cy + ret_r)
            if _box_sum(o_int, rx1, ry1, rx2, ry2) < 16:
                continue
            # Circular ring continuity check: a real scope ring populates >=6 of 8 angular octants around
            # r ∈ [0.56, 1.00]*win_r and has clean non-cyan outer corners (rejects snow slopes like 225128!).
            # On cool blue skies (e.g. 231159), the translucent blue scope lens boosts interior cyan (up to ~0.72)
            # while leaving outer corners crystal clean (<=0.06); allow tinted lens ONLY when corners are clean!
            sub_c = cyan[oy1:oy2, ox1:ox2]
            sy_c, sx_c = np.where(sub_c)
            if len(sx_c) < 60:
                continue
            dx_c = sx_c.astype(np.float32) - float(cx - ox1)
            dy_c = sy_c.astype(np.float32) - float(cy - oy1)
            dist_c = np.hypot(dx_c, dy_c)
            outer_cnt = int((dist_c > float(win_r) * 1.00).sum())
            corner_area = max(1.0, float(outer_area) * 0.215)
            corner_frac = outer_cnt / corner_area
            if corner_frac > 0.16:
                continue
            if corner_frac <= 0.06 and o_cnt >= 28:
                if outer_cyan > 0.55 or inner_cyan > 0.78:
                    continue
            else:
                if outer_cyan > 0.21 or inner_cyan > 0.22:
                    continue
            ring_sel = (dist_c >= float(win_r) * 0.50) & (dist_c <= float(win_r) * 1.05)
            min_ring_px = 42 if (near_hud_edge and o_cnt >= 35) else 60
            if int(ring_sel.sum()) < min_ring_px:
                continue
            ang_bins = ((np.arctan2(dy_c[ring_sel], dx_c[ring_sel]) + np.pi) * (4.0 / np.pi)).astype(np.int32)
            ang_bins = np.clip(ang_bins, 0, 7)
            oct_counts = np.bincount(ang_bins, minlength=8)
            min_octs = 4 if (near_hud_edge and o_cnt >= 35) else 6
            if int((oct_counts >= 6).sum()) < min_octs:
                continue
            score = c_cnt + min(c_cnt, o_cnt * 2)
            if score > best_score:
                best_score = score
                best_xy = (float(gx), float(gy))

    if best_xy is None or best_score < 280:
        return None

    gx, gy = int(best_xy[0]), int(best_xy[1])
    x1, x2 = max(0, gx - win_r), min(sw, gx + win_r)
    y1, y2 = max(0, gy - win_r), min(sh, gy + win_r)
    local = cyan[y1:y2, x1:x2]
    lys, lxs = np.where(local)
    if len(lxs) == 0:
        return None
    rx = float(x1 + lxs.mean()) / float(sw)
    ry = float(y1 + lys.mean()) / float(sh)
    return (round(rx, 4), round(ry, 4), int(best_score))


def _find_border_merged_enemy_dot(
    frame_u8: np.ndarray,
    box_rect: Tuple[float, float, float, float],
    enemy_team: str,
) -> Optional[Tuple[float, float]]:
    """Fallback minimap dot locator when an extreme-edge enemy dot merges with the viewport box border.

    Strips the 2px viewport-box border lines and scores candidate team-color cores inside `box_rect`
    by requiring a crisp partial black outline ring (radius ~4.8..5.6px at 900p). Fixes cases like
    red enemy dots touching a red viewport box's right/left edge (e.g. `204319`, `194530`) while
    strictly returning `None` when the enemy is outside the viewport box (e.g. `195128`).
    """
    if frame_u8 is None or frame_u8.ndim != 3 or enemy_team not in ("red", "blue"):
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None
    mm = frame_u8[
        int(H * _TALL_MINIMAP_ROI[1]) : int(H * _TALL_MINIMAP_ROI[3]),
        int(W * _TALL_MINIMAP_ROI[0]) : int(W * _TALL_MINIMAP_ROI[2]),
    ]
    mh, mw, _ = mm.shape
    bx1, by1, bx2, by2 = box_rect
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 20.0 or bh < 12.0:
        return None

    scale = max(0.55, float(H) / 900.0)
    pad = max(4, int(round(4.0 * scale)))
    x1 = max(0, int(bx1) - pad)
    x2 = min(mw, int(bx2) + pad + 1)
    y1 = max(0, int(by1) - pad)
    y2 = min(mh, int(by2) + pad + 1)
    crop = mm[y1:y2, x1:x2]
    ch, cw, _ = crop.shape
    if ch < 12 or cw < 12:
        return None

    r = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    b = crop[:, :, 2].astype(np.int16)
    if enemy_team == "red":
        team_m = (r > 145) & ((r - g) > 55) & ((r - b) > 55)
    else:
        team_m = (b > 130) & ((b - r) > 45) & (g > 70)
    dark_m = (r < 62) & (g < 62) & (b < 62)

    # Mask out the 2px viewport box border lines so red/blue box borders never merge with or mimic the dot core,
    # AND restrict strictly to a narrow border band (`<= 12px * scale`) around the 4 box edges so interior terrain
    # features (e.g. blue ice spire 222101 or yellow airship 232019) can never hallucinate a border-merged dot!
    yy_g, xx_g = np.mgrid[y1:y2, x1:x2]
    b_tol = 1.6 * scale
    edge_band_x = max(8.5, 9.5 * scale)
    edge_band_y = max(6.0, 6.8 * scale)
    on_border = (
        (np.abs(xx_g - bx1) <= b_tol)
        | (np.abs(xx_g - bx2) <= b_tol)
        | (np.abs(yy_g - by1) <= b_tol)
        | (np.abs(yy_g - by2) <= b_tol)
    )
    near_border = (
        (np.abs(xx_g - bx1) <= edge_band_x)
        | (np.abs(xx_g - bx2) <= edge_band_x)
        | (np.abs(yy_g - by1) <= edge_band_y)
    )
    core_m = team_m & (~on_border)
    cys, cxs = np.where(core_m & near_border)
    if len(cxs) < 6:
        return None

    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    r1 = 4.8 * scale
    r2 = 5.6 * scale
    r_out = 8.4 * scale
    rdx1 = np.round(r1 * np.cos(angles)).astype(int)
    rdy1 = np.round(r1 * np.sin(angles)).astype(int)
    rdx2 = np.round(r2 * np.cos(angles)).astype(int)
    rdy2 = np.round(r2 * np.sin(angles)).astype(int)
    odx = np.round(r_out * np.cos(angles)).astype(int)
    ody = np.round(r_out * np.sin(angles)).astype(int)
    cr = max(1, int(round(2.0 * scale)))
    margin = max(3, int(round(4.0 * scale)))

    best_score = 0.0
    best_pt: Optional[Tuple[float, float]] = None
    for cy, cx in zip(cys, cxs):
        if cy < margin or cy >= ch - margin or cx < margin or cx >= cw - margin:
            continue
        core_fill = float(core_m[cy - cr : cy + cr + 1, cx - cr : cx + cr + 1].mean())
        if core_fill < 0.48:
            continue
        dark_hits = 0
        outer_team_hits = 0
        for k in range(16):
            nx1, ny1 = int(cx + rdx1[k]), int(cy + rdy1[k])
            nx2, ny2 = int(cx + rdx2[k]), int(cy + rdy2[k])
            if (0 <= nx1 < cw and 0 <= ny1 < ch and dark_m[ny1, nx1]) or (
                0 <= nx2 < cw and 0 <= ny2 < ch and dark_m[ny2, nx2]
            ):
                dark_hits += 1
            ox, oy = int(cx + odx[k]), int(cy + ody[k])
            if 0 <= ox < cw and 0 <= oy < ch and team_m[oy, ox] and not on_border[oy, ox]:
                outer_team_hits += 1
        # Genuine player dot is compact (not embedded inside a solid wide blue/red backdrop unless ringed >=12/16)
        if dark_hits < 6 or (outer_team_hits > 9 and dark_hits < 12):
            continue
        score = core_fill * 1.2 + (dark_hits / 16.0) * 2.0
        if score > best_score:
            best_score = score
            best_pt = (float(x1 + cx), float(y1 + cy))

    if best_pt is None or best_score < 1.35:
        return None
    u = (best_pt[0] - bx1) / bw
    v = (best_pt[1] - by1) / bh
    if not (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
        return None
    sx1, sx2 = detect_active_stage_x_norm(frame_u8)
    rx = sx1 + (sx2 - sx1) * u
    return clamp_safe_target_xy(rx, v - 0.044)


def project_enemy_from_minimap(
    det: Optional[FrameDetection],
    *,
    frame_u8: Optional[np.ndarray] = None,
    enemy_team: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """Project enemy minimap dot inside the active 1-screen viewport box into normalized screen coords.

    Accounts for 16:9 emulator 5:3 active-stage pillarbox sidebars (`[0.03125..0.96875]` on 1920x1080)
    when `frame_u8` is provided so far-left and far-right projections land dead-center on the enemy character.
    """
    if det is None or det.box_rect is None:
        return None
    bx1, by1, bx2, by2 = det.box_rect
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 20.0 or bh < 12.0:
        return None
    if det.enemy_dot is not None:
        u = (det.enemy_dot.x - bx1) / bw
        v = (det.enemy_dot.y - by1) / bh
        if -0.05 <= u <= 1.05 and -0.05 <= v <= 1.05:
            sx1, sx2 = detect_active_stage_x_norm(frame_u8) if frame_u8 is not None else (0.0, 1.0)
            rx = sx1 + (sx2 - sx1) * u
            return clamp_safe_target_xy(rx, v - 0.044)
        # When a high-confidence sole enemy dot is already cleanly detected outside the viewport box
        # (camera still mid-pan), never search for a second phantom dot inside the unsettled box.
        if (
            det.enemy_count <= 1
            and det.enemy_dot.score >= 7.2
            and det.enemy_dot.ring_ratio >= 0.90
            and (u < -0.08 or u > 1.08 or v < -0.08 or v > 1.08)
        ):
            return None
    # Fallback when enemy dot touches/merges into a same-colored viewport box edge (e.g. 204319 / 194530)
    if frame_u8 is not None and enemy_team in ("red", "blue"):
        return _find_border_merged_enemy_dot(frame_u8, det.box_rect, enemy_team)
    return None


def detect_enemy_highlight(
    frame_u8: np.ndarray,
    *,
    minimap_hint: Optional[Tuple[float, float]] = None,
    ref_frame_u8: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float]]:
    """Locate the bright golden-white highlight aura flashed around an enemy after clicking their name.

    When `ref_frame_u8` (another frame of the same camera view) is supplied, suppresses static
    background moons/lanterns by preferring pixels that changed in luminance between frames.
    When `minimap_hint` is supplied, strongly prefers peaks within `0.18` of the projected enemy.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return None

    step = 2 if H >= 480 else 1
    sub = frame_u8[::step, ::step, :]
    sh, sw, _ = sub.shape
    play = _playable_field_mask(sh, sw)

    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)

    gold = play & (r > 220) & (g > 200) & (b > 105) & ((r - b) > 20)
    white_core = play & (r > 238) & (g > 228) & (b > 175)

    # If a static reference frame of the same camera view exists, STRICTLY require temporal brightening
    # so static bright cake frosting, moons, golden knots, and yellow skies never trigger a false lock!
    if ref_frame_u8 is not None and ref_frame_u8.shape == frame_u8.shape:
        ref_sub = ref_frame_u8[::step, ::step, :]
        # Only apply temporal filter if both frames share the same settled camera pan;
        # if the camera is still panning (global_diff >= 22), NEVER fall back to static gold detection!
        global_diff = float(np.abs(sub.astype(np.int16) - ref_sub.astype(np.int16)).mean())
        if global_diff >= 22.0:
            return None
        lum_diff = np.abs(sub.astype(np.int16) - ref_sub.astype(np.int16)).mean(axis=2)
        dyn = lum_diff > 18.0
        if int((gold & dyn).sum()) < 100:
            return None
        gold = gold & dyn
        white_core = white_core & dyn

    g_int = np.pad(gold.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    w_int = np.pad(white_core.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    win_r = max(18, int(round(sw * 0.042)))
    stride = max(6, win_r // 3)
    win_area = float((2 * win_r) * (2 * win_r))

    best_weighted = 0.0
    best_raw = 0.0
    best_xy: Optional[Tuple[int, int]] = None

    for gy in range(int(sh * 0.20), int(sh * 0.69), stride):
        y1, y2 = max(0, gy - win_r), min(sh, gy + win_r)
        for gx in range(int(sw * 0.07), int(sw * 0.93), stride):
            x1, x2 = max(0, gx - win_r), min(sw, gx + win_r)
            g_cnt = int(g_int[y2, x2] - g_int[y1, x2] - g_int[y2, x1] + g_int[y1, x1])
            if g_cnt < int(win_area * 0.055):
                continue
            w_cnt = int(w_int[y2, x2] - w_int[y1, x2] - w_int[y2, x1] + w_int[y1, x1])
            raw_score = (g_cnt + w_cnt * 1.5) / win_area
            weight = 1.0
            if minimap_hint is not None:
                hx, hy = minimap_hint
                dist = (((gx / float(sw)) - hx) ** 2 + ((gy / float(sh)) - hy) ** 2) ** 0.5
                if dist <= 0.16:
                    weight = 3.2 - dist * 8.0
                elif dist <= 0.26:
                    weight = 1.05
                else:
                    weight = 0.25  # Reject faraway bright lanterns/moons when minimap tells us where enemy is!
            weighted = raw_score * weight
            if weighted > best_weighted:
                best_weighted = weighted
                best_raw = raw_score
                best_xy = (gx, gy)

    if best_xy is None or best_raw < 0.095:
        return None

    gx, gy = best_xy
    x1, x2 = max(0, gx - win_r), min(sw, gx + win_r)
    y1, y2 = max(0, gy - win_r), min(sh, gy + win_r)
    lys, lxs = np.where(gold[y1:y2, x1:x2])
    if len(lxs) == 0:
        return None
    cx = float(x1 + lxs.mean()) / float(sw)
    cy = float(y1 + lys.mean()) / float(sh)
    tx, ty = clamp_safe_target_xy(cx, cy + 0.022)
    return (tx, ty, round(best_raw, 4))


# =============================================================================
# Background Pure-Touch ADB Auto-Farm Engine
# =============================================================================


class SniperAutoFarmer:
    """Dedicated background-thread pure-touch ADB auto-farm controller."""

    def __init__(
        self,
        config: AutoFarmConfig,
        *,
        driver: Optional[AdbDriver] = None,
        debug_dir: Optional[Path] = None,
        expected_package: str = "",
        fast_watchdog_abort: bool = False,
        on_match_completed: Optional[Callable[[int], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_stats: Optional[Callable[[AutoFarmStats], None]] = None,
        on_frame: Optional[Callable[[np.ndarray, Optional[Tuple[float, float]]], None]] = None,
        on_stopped: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.driver = driver or AdbDriver(adb_path=config.adb_path, serial=config.device_serial)
        self.debug_dir = debug_dir
        self._expected_package = expected_package.strip()
        self._fast_watchdog_abort = bool(fast_watchdog_abort)
        self._on_match_completed = on_match_completed
        self._on_log = on_log
        self._on_stats = on_stats
        self._on_frame = on_frame
        self._on_stopped = on_stopped

        self.stats = AutoFarmStats()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._scene_tracker = SceneTracker()
        self._terrain_cache = MinimapTerrainCache(max_reuse_frames=5)
        self._tall_terrain_cache = MinimapTerrainCache(max_reuse_frames=5)
        self._power_calibrator = PowerChargeCalibrator(
            ms_per_force=config.power_ms_per_force,
            offset_ms=config.power_offset_ms,
        )
        dev_unlim = is_dev_unlimited_recording()
        self._match_recorder = AutoBattleMatchRecorder(
            base_dir=(self.debug_dir.parent / "auto_matches") if self.debug_dir is not None else None,
            enabled=bool(config.save_debug_screens and self.debug_dir is not None),
            max_matches=(None if dev_unlim else DEFAULT_MAX_RECORDED_MATCHES),
            max_frames_per_match=(0 if dev_unlim else DEFAULT_MAX_FRAMES_PER_AUTO_MATCH),
            max_total_mb=(None if dev_unlim else DEFAULT_MAX_TOTAL_LOG_MB),
        )
        from .battle_learning import BattleMemoryStore

        mem_path = (self.debug_dir.parent / "battle_memory.json") if self.debug_dir is not None else None
        self._battle_memory_store = BattleMemoryStore(mem_path)

        # Per-match state
        self._in_match: bool = False
        self._match_team: str = config.fallback_team
        self._match_team_locked: bool = False
        self._match_team_confidence: int = 0
        self._match_entered_ts: float = 0.0
        self._match_self_shots: int = 0
        self._last_self_move_dir: Optional[str] = None
        self._ballistic_match_memory: Dict[str, Any] = {}
        self._last_start_tap_ts: float = -999.0
        self._post_shot_until_ts: float = 0.0
        self._post_shot_min_ts: float = 0.0
        self._frozen_countdown_sig: Optional[np.ndarray] = None
        self._saw_pass_off_after_shot: bool = False
        self._pass_visible_at_shot: bool = True
        self._turn_banner_seen_ts: float = 0.0
        self._last_card_tap_ts: float = -999.0
        self._card_flipped_for_match: bool = False
        self._post_match_settle_latch: bool = False
        self._last_popup_tap_ts: float = -999.0
        self._last_exit_report_tap_ts: float = -999.0
        self._unknown_since_ts: float = 0.0
        self._consecutive_popup_taps: int = 0
        self._last_popup_save_ts: float = -999.0
        self._capture_fail_streak: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.is_running:
            return False
        self._stop_event.clear()
        self._scene_tracker.reset()
        self._reset_match_state()
        self._card_flipped_for_match = False
        self._post_match_settle_latch = False
        self._last_card_tap_ts = -999.0
        self._last_exit_report_tap_ts = -999.0
        self.stats = AutoFarmStats(
            state="CONNECTING",
            state_label="连接模拟器中...",
            started_ts=time.monotonic(),
        )
        self._thread = threading.Thread(target=self._run_loop, name="tnt-sniper-autofarm", daemon=True)
        self._thread.start()
        return True

    def stop(self, reason: str = "用户停止") -> None:
        self._stop_event.set()
        self._log(f"收到停止指令：{reason}")

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _reset_match_state(self) -> None:
        self._in_match = False
        self._match_team = self.config.fallback_team
        self._match_team_locked = False
        self._match_team_confidence = 0
        self._match_entered_ts = 0.0
        self._match_self_shots = 0
        self._last_self_move_dir = None
        self._ballistic_match_memory.clear()
        self._terrain_cache.reset()
        self._tall_terrain_cache.reset()
        self._post_shot_until_ts = 0.0
        self._post_shot_min_ts = 0.0
        self._frozen_countdown_sig = None
        self._saw_pass_off_after_shot = False
        self._pass_visible_at_shot = True
        self._turn_banner_seen_ts = 0.0

    def _sleep(self, seconds: float) -> bool:
        return not self._stop_event.wait(max(0.0, seconds))

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        if self._on_log is not None:
            try:
                self._on_log(line)
            except Exception:
                pass

    def _set_state(self, state: str, label: str, detail: str = "") -> None:
        self.stats.state = state
        self.stats.state_label = label
        self.stats.detail = detail
        if self._on_stats is not None:
            try:
                self._on_stats(self.stats)
            except Exception:
                pass

    def _emit_frame(self, frame_u8: np.ndarray, target: Optional[Tuple[float, float]] = None) -> None:
        if self._on_frame is not None:
            try:
                self._on_frame(frame_u8, target)
            except Exception:
                pass

    def _save_debug_frame(self, frame_u8: np.ndarray, tag: str) -> Optional[Path]:
        if not self.config.save_debug_screens or self.debug_dir is None:
            return None
        try:
            # In-match frames belong strictly inside the active match archive (avoid duplicate flat copies)
            if self._match_recorder.is_active:
                self._match_recorder.record_anomaly(
                    tag=tag,
                    frame=frame_u8,
                    is_popup=tag.startswith("popup_"),
                )
                return self._match_recorder.current_match_dir

            # Out-of-match anomalies (room/lobby popups, disconnects, stuck screens) go to `auto_farm/`
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            safe = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:32]
            out = self.debug_dir / f"{ts}_{safe}.jpg"
            ok = save_full_screen_jpg(out, frame_u8, quality=ARCHIVE_SCREEN_JPG_QUALITY)
            jpgs = sorted(self.debug_dir.glob("*.jpg"), key=lambda p: p.name)
            while len(jpgs) > _MAX_DEBUG_IMAGES:
                oldest = jpgs.pop(0)
                oldest.unlink(missing_ok=True)
            return out if ok else None
        except Exception:
            pass
        return None

    def _analyze_battle_frame(self, frame_u8: np.ndarray) -> Tuple[Any, FrameDetection]:
        H, W, _ = frame_u8.shape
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
        pass_rgb = frame_u8[
            int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
            int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
        ].astype(np.float32) / 255.0

        scene_cls = classify_game_scene(small, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
        # Fast-path outside active battle: skip heavy minimap/ONNX/wind ROI analysis completely
        # during lobby, room, matchmaking, loading, and post-match settlement (~240-340 ms saved/frame!).
        if scene_cls.scene != SCENE_BATTLE and not self._in_match:
            return (
                scene_cls,
                FrameDetection(
                    viewport_aspect=W / max(1.0, float(H)),
                    scene=scene_cls.scene,
                    scene_confidence=scene_cls.confidence,
                    scene_cues=dict(scene_cls.cues),
                ),
            )

        skip_terrain = self.config.combat_mode != "ballistic_ai"
        det = analyze_rois(
            mm_rgb,
            wind_rgb,
            units_per_screen=self.config.units_per_screen,
            self_team=self._match_team,
            viewport_aspect=W / max(1.0, float(H)),
            pass_rgb=pass_rgb,
            scene_cls=scene_cls,
            terrain_cache=(None if skip_terrain else self._terrain_cache),
            skip_terrain=skip_terrain,
        )
        # Fallback for tall minimaps (e.g. Lotus Lantern / Stone Pillars 200338 extending to y≈0.325..0.335)
        # whenever box/enemy_dot was cropped OR MINIMAP_ROI clipped the real bottom viewport border and picked
        # an unrelated terrain sub-box that does not contain enemy_dot!
        def _frames_enemy(d: FrameDetection) -> bool:
            if d.box_rect is None or d.enemy_dot is None:
                return False
            bx1, by1, bx2, by2 = d.box_rect
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 20.0 or bh < 12.0:
                return False
            u = (d.enemy_dot.x - bx1) / bw
            v = (d.enemy_dot.y - by1) / bh
            return -0.05 <= u <= 1.05 and -0.05 <= v <= 1.05

        if det.box_rect is None or det.enemy_dot is None or not _frames_enemy(det):
            mm_tall = frame_u8[
                int(H * _TALL_MINIMAP_ROI[1]) : int(H * _TALL_MINIMAP_ROI[3]),
                int(W * _TALL_MINIMAP_ROI[0]) : int(W * _TALL_MINIMAP_ROI[2]),
            ].astype(np.float32) / 255.0
            det_tall = analyze_rois(
                mm_tall,
                wind_rgb,
                units_per_screen=self.config.units_per_screen,
                self_team=self._match_team,
                viewport_aspect=W / max(1.0, float(H)),
                pass_rgb=pass_rgb,
                scene_cls=scene_cls,
                roi_h_frac=_TALL_MINIMAP_ROI[3] - _TALL_MINIMAP_ROI[1],
                terrain_cache=(None if skip_terrain else self._tall_terrain_cache),
                skip_terrain=skip_terrain,
            )
            def _dot_q(d_obj: Any) -> float:
                if d_obj is None:
                    return 0.0
                return 1.0 + 0.6 * float(d_obj.ring_ratio) + 0.05 * min(12.0, float(d_obj.score))

            std_q = (2.0 if det.box_rect is not None else 0.0) + _dot_q(det.self_dot) + _dot_q(det.enemy_dot)
            tall_bezel_bonus = (
                0.35
                if (det_tall.minimap_bounds is not None and det_tall.minimap_bounds[3] < mm_tall.shape[0] - 6)
                else 0.0
            )
            tall_q = (
                (2.0 if det_tall.box_rect is not None else 0.0)
                + _dot_q(det_tall.self_dot)
                + _dot_q(det_tall.enemy_dot)
                + tall_bezel_bonus
            )
            if (
                _frames_enemy(det_tall)
                or (not _frames_enemy(det) and det_tall.box_rect is not None and det_tall.enemy_dot is not None and det.enemy_dot is None)
                or (det.box_rect is None and det_tall.box_rect is not None)
                or (not _frames_enemy(det) and det_tall.box_rect is not None and tall_q > std_q + 0.25)
            ):
                det_tall.used_tall_minimap = True
                det = det_tall
        return scene_cls, det

    def _lock_self_team_on_turn(self, frame_u8: np.ndarray, det: FrameDetection) -> None:
        """Lock our team (blue/red) on our turn start with a strict confidence hierarchy + self-healing.

        Confidence tiers:
        - Tier 3 (authoritative): Top-right BattleInfo action queue `rows[0].team`
          (cross-checked against top golden border so a 150ms turn-handover slide animation never freezes
          the enemy's team for the whole match!).
        - Tier 2 (high): Top HUD active-turn player card golden glow border.
        - Tier 1 (fallback): In-world HP bar XOR or minimap PASS/viewport-box inference.
        """
        rows = detect_battle_info_rows(frame_u8)
        has_auth_queue = len(rows) >= 2 or (len(rows) == 1 and rows[0].ry <= 0.21)
        top_team = detect_active_turn_team_from_top_bar(frame_u8)

        # Runtime self-healing contradiction guard: even if Tier 3 previously locked during a brief
        # turn-handover animation (e.g. enemy row0 still sliding out when PASS appeared), if live
        # `BattleInfo row0` now disagrees with `self._match_team` AND either `top_team` agrees with
        # `row0` OR `box_rect` contains `row0`'s dot while our locked team has NO dot inside `box_rect`,
        # immediately heal `self._match_team` so we never suffer 4 turns of blind `dx=8.0` fallback!
        if self._match_team_confidence >= 3:
            if has_auth_queue and rows[0].team in ("blue", "red") and rows[0].team != self._match_team:
                cand_team = rows[0].team
                vp_confirms = False
                if det.box_rect is not None:
                    bx1, by1, bx2, by2 = det.box_rect
                    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
                    in_b = lambda d: (bx1 - 0.12 * bw) <= d.x <= (bx2 + 0.12 * bw) and (by1 - 0.15 * bh) <= d.y <= (by2 + 0.15 * bh)
                    cand_dots = det.blue_dots if cand_team == "blue" else det.red_dots
                    cur_dots = det.blue_dots if self._match_team == "blue" else det.red_dots
                    vp_confirms = any(in_b(d) for d in cand_dots) and not any(in_b(d) for d in cur_dots)
                if top_team == cand_team or vp_confirms:
                    self._match_team = cand_team
                    self._match_team_locked = True
                    self._log(
                        f"🔄 阵营自愈纠偏：战斗信息首行与{'顶部回合头像' if top_team == cand_team else '视口点位'}一致指向"
                        f"{'红队' if cand_team == 'red' else '蓝队'}，已纠正"
                    )
                    self._match_recorder.record_team_locked(cand_team, 3, "battle_info_self_heal")
            return

        # Tier 3: BattleInfo action-queue top row (defer if top golden border actively contradicts it mid-handover!)
        if has_auth_queue:
            queue_team = rows[0].team
            if top_team in ("blue", "red") and top_team != queue_team:
                return
            changed = (queue_team != self._match_team) or (self._match_team_confidence < 3)
            self._match_team = queue_team
            self._match_team_locked = True
            self._match_team_confidence = 3
            if changed:
                self._log(f"本局按战斗信息首行锁定阵营：{'红队' if queue_team == 'red' else '蓝队'}")
                self._match_recorder.record_team_locked(queue_team, 3, "battle_info_row0")
            return

        # Tier 2: Top HUD golden active-turn player card border
        if self._match_team_confidence < 2:
            if top_team in ("blue", "red"):
                self._match_team = top_team
                self._match_team_locked = True
                self._match_team_confidence = 2
                self._log(f"本局按顶部回合头像锁定阵营：{'红队' if top_team == 'red' else '蓝队'}")
                self._match_recorder.record_team_locked(top_team, 2, "top_bar_gold")
                return

        if self._match_team_confidence >= 1:
            return

        # Tier 1a: On turn start, camera is centered on OUR character -> check which team's HP bar is on screen
        red_hp = detect_inworld_character_hp_bar(frame_u8, "red")
        blue_hp = detect_inworld_character_hp_bar(frame_u8, "blue")
        if (red_hp is not None) != (blue_hp is not None):
            self._match_team = "red" if red_hp is not None else "blue"
            self._match_team_locked = True
            self._match_team_confidence = 1
            self._log(f"本局按自身血条锁定阵营：{'红队' if self._match_team == 'red' else '蓝队'}")
            return
        # Tier 1b: Existing minimap PASS + viewport box inference
        if det.inferred_team in ("blue", "red") and det.inferred_team_tier >= 1:
            self._match_team = det.inferred_team
            self._match_team_locked = True
            self._match_team_confidence = 1
            self._log(f"本局按小地图锁定阵营：{'红队' if self._match_team == 'red' else '蓝队'} (tier={det.inferred_team_tier})")
            return
        # Tier 1c: Closest dot to active viewport box center
        if det.box_rect is not None and (det.blue_dots or det.red_dots):
            bx1, by1, bx2, by2 = det.box_rect
            cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            b_dist = min((((d.x - cx) ** 2 + (d.y - cy) ** 2) ** 0.5 for d in det.blue_dots), default=9999.0)
            r_dist = min((((d.x - cx) ** 2 + (d.y - cy) ** 2) ** 0.5 for d in det.red_dots), default=9999.0)
            if abs(b_dist - r_dist) >= 12.0:
                self._match_team = "blue" if b_dist < r_dist else "red"
                self._match_team_locked = True
                self._match_team_confidence = 1
                self._log(f"本局按回合镜头锁定阵营：{'红队' if self._match_team == 'red' else '蓝队'}")

    def _is_own_turn_active(
        self,
        frame_u8: np.ndarray,
        det: FrameDetection,
        *,
        cd_active: bool,
        cd_span: float,
    ) -> bool:
        """Determine whether it is currently our active turn, even if a character/HP bar/toast occludes PASS.

        In TNT, the top-center orange turn countdown (`cd_active`) only appears on our own turn,
        never on an enemy turn. When `det.pass_visible` is occluded (`False`), we cross-verify a
        compact countdown numeral (`0.08 <= cd_span <= 0.78`, rejecting full-width orange walls)
        against authoritative turn-ownership HUD cues (`BattleInfo` action-queue `rows[0]` or top
        active-turn golden avatar card) so enemy turns can never false-trigger.
        """
        if not cd_active:
            return False
        if det.pass_visible is True:
            return True
        if not (0.08 <= cd_span <= 0.78):
            return False

        rows = detect_battle_info_rows(frame_u8)
        has_auth_queue = len(rows) >= 2 or (len(rows) == 1 and rows[0].ry <= 0.21)
        top_team = detect_active_turn_team_from_top_bar(frame_u8)

        if self._match_team_locked:
            if has_auth_queue:
                return rows[0].team == self._match_team
            if not rows and top_team in ("blue", "red"):
                return top_team == self._match_team
            return False

        # Before team is locked (Turn 1 Frame 1 with 100% PASS occlusion): require dual-HUD agreement or Sniper HUD
        if detect_sniper_skill_ready(frame_u8)[0] or detect_sniper_active_badge(frame_u8)[0]:
            return True
        if has_auth_queue and top_team in ("blue", "red") and rows[0].team == top_team:
            return True
        return False

    def _tap_norm_logged(self, rx: float, ry: float, label: str) -> bool:
        ok, _ = self.driver.tap_norm(rx, ry)
        if not ok:
            self._log(f"⚠ 触控失败({label}): {self.driver.last_error}")
        return ok

    def _hold_norm_logged(self, rx: float, ry: float, duration_ms: int, label: str) -> bool:
        ok, _ = self.driver.touch_hold_norm(rx, ry, duration_ms=duration_ms)
        if not ok:
            self._log(f"⚠ 触控长按失败({label}): {self.driver.last_error}")
        return ok

    @staticmethod
    def _fuse_hp_bar_with_hint(
        bar: InWorldHpBar,
        hint_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Tuple[float, float], bool]:
        """Return HUD-safe `(tx, ty)` and `was_x_fused` from an `InWorldHpBar` + pillarbox-corrected `hint_xy`.

        When a HUD badge/widget or center text partially clips an HP bar (`span_ratio < 0.82` or `> 1.16`),
        its horizontal midpoint shifts by 0.015..0.090 while `bar.body_ry` stays exact; fuse X aggressively
        with `hint_xy[0]`. Even on full-span bars, fuse X if discrepancy exceeds `0.032`.
        """
        hp_xy = clamp_safe_target_xy(bar.body_rx, bar.body_ry)
        if hint_xy is None or abs(hp_xy[1] - hint_xy[1]) > 0.092:
            return (hp_xy, False)
        is_clipped = (bar.span_ratio < 0.82) or (bar.span_ratio > 1.16)
        x_tol = 0.015 if is_clipped else 0.032
        if abs(hp_xy[0] - hint_xy[0]) > x_tol:
            return (clamp_safe_target_xy(hint_xy[0], hp_xy[1]), True)
        return (hp_xy, False)

    def _locate_enemy_on_frames(
        self,
        frames: List[np.ndarray],
        enemy_team: str,
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]], str]:
        """Fuse in-world segmented HP bar + temporal/anchored golden highlight + minimap projection.

        Returns `(best_target_xy, minimap_hint, source_description)`.
        """
        minimap_hint: Optional[Tuple[float, float]] = None
        best_bar: Optional[InWorldHpBar] = None
        best_halo: Optional[Tuple[float, float, float]] = None

        eval_frames = frames
        if len(frames) >= 2 and frames[0].shape == frames[-1].shape:
            step_p = 4 if frames[0].shape[0] >= 480 else 2
            pan_diff = float(
                np.abs(
                    frames[-1][::step_p, ::step_p].astype(np.int16)
                    - frames[-2][::step_p, ::step_p].astype(np.int16)
                ).mean()
            )
            if pan_diff >= 3.5:
                # Camera was still panning/decelerating prior to frames[-1]; evaluate only the latest frame!
                eval_frames = [frames[-1]]

        for i, f in enumerate(eval_frames):
            _, det = self._analyze_battle_frame(f)
            hint = project_enemy_from_minimap(det, frame_u8=f, enemy_team=enemy_team)
            if hint is not None:
                minimap_hint = hint
            bar = detect_inworld_character_hp_bar_raw(f, enemy_team, minimap_hint=minimap_hint)
            if bar is not None and (best_bar is None or bar.score > best_bar.score):
                best_bar = bar

            # Cross-reference paired camera frames so static bright cake/moons are filtered on BOTH frames
            if len(eval_frames) >= 2:
                ref = eval_frames[1] if i == 0 else eval_frames[i - 1]
            elif len(frames) >= 2:
                ref = frames[0]
            else:
                ref = None
            halo = detect_enemy_highlight(f, minimap_hint=minimap_hint, ref_frame_u8=ref)
            if halo is not None and (best_halo is None or halo[2] > best_halo[2]):
                best_halo = halo

        # Priority 1: In-world enemy team segmented HP bar (with span-aware HUD-clip X fusion!)
        if best_bar is not None:
            fused_xy, was_fused = self._fuse_hp_bar_with_hint(best_bar, minimap_hint)
            if was_fused:
                return (
                    fused_xy,
                    minimap_hint,
                    f"敌方血条+小地图横向修正({best_bar.score:.2f})",
                )
            return (fused_xy, minimap_hint, f"敌方血条({best_bar.score:.2f})")

        # Priority 2: Dynamic golden highlight halo tightly anchored near minimap hint (never override accurate minimap!)
        if best_halo is not None:
            if minimap_hint is None:
                return ((best_halo[0], best_halo[1]), minimap_hint, f"高亮光圈({best_halo[2]:.2f})")
            dist = ((best_halo[0] - minimap_hint[0]) ** 2 + (best_halo[1] - minimap_hint[1]) ** 2) ** 0.5
            if dist <= 0.075:
                return ((best_halo[0], best_halo[1]), minimap_hint, f"高亮+小地图({best_halo[2]:.2f})")

        # Priority 3: Minimap viewport box projection
        if minimap_hint is not None:
            return (minimap_hint, minimap_hint, "小地图视口投影")

        return (None, None, "未定位")

    def _execute_sniper_turn(
        self,
        first_frame: np.ndarray,
        first_det: FrameDetection,
        *,
        already_active: bool = False,
    ) -> bool:
        """Pure-touch Sniper skill sequence with zero-conflict guarantee (never triggers 道具互斥)."""
        enemy_team = "blue" if self._match_team == "red" else "red"
        frame = first_frame

        # 0. If the in-battle chat overlay was accidentally opened, close it before targeting so it cannot swallow taps!
        if detect_battle_chat_open(frame):
            self._log("检测到战斗聊天框已展开，点击左侧聊天气泡收起")
            if self._tap_norm_logged(*BTN_CHAT_TOGGLE, "收起聊天框"):
                if not self._sleep(0.32):
                    return False
                f_closed = self.driver.capture_frame()
                if f_closed is not None:
                    frame = f_closed
                    self._emit_frame(frame)

        # 1. Ensure top-right '战斗信息' panel is expanded (retry once if slide-down animation is slow)
        rows = detect_battle_info_rows(frame)
        if not rows:
            for attempt in range(2):
                self._set_state(
                    "SNIPER_OPEN_PANEL",
                    "展开战斗信息面板",
                    f"点击右上列表图标 ({attempt + 1}/2)",
                )
                self._log(f"战斗信息面板未展开，点击右上 ≡ 展开（第 {attempt + 1} 次）")
                self._tap_norm_logged(*BTN_BATTLE_INFO_TOGGLE, "展开战斗信息")
                if not self._sleep(0.75):
                    return False
                f2 = self.driver.capture_frame()
                if f2 is not None:
                    frame = f2
                    self._emit_frame(frame)
                    rows = detect_battle_info_rows(frame)
                    if rows:
                        break

        # Action-queue invariant: on our turn, rows[0] is ALWAYS our active character, and opposite-team
        # rows in rows[1:] are strictly enemies. NEVER fall back to clicking our own row!
        if len(rows) >= 2 or (len(rows) == 1 and rows[0].ry <= 0.21):
            queue_self = rows[0].team
            if queue_self != self._match_team or self._match_team_confidence < 3:
                prev_team = self._match_team
                self._match_team = queue_self
                self._match_team_locked = True
                self._match_team_confidence = 3
                if prev_team != queue_self:
                    self._log(
                        f"按战斗信息首行纠正我方阵营：{'红队' if queue_self == 'red' else '蓝队'}"
                    )
            enemy_team = "blue" if self._match_team == "red" else "red"
            enemy_rows = [r for r in rows[1:] if r.team != self._match_team]
        else:
            enemy_rows = [r for r in rows if r.team == enemy_team]

        target_xy: Optional[Tuple[float, float]] = None
        minimap_hint: Optional[Tuple[float, float]] = None
        src_desc = "未定位"
        latest_frame = frame

        if enemy_rows:
            alive_enemies = [r for r in enemy_rows if r.is_alive]
            target_row = alive_enemies[0] if alive_enemies else enemy_rows[0]
            # 2. Tap enemy name row in BattleInfo to pan camera onto enemy (retry once if turn-start snap overrode pan!)
            for cam_try in range(2):
                self._set_state(
                    "SNIPER_SWITCH_CAM",
                    "切换敌方视角",
                    f"点击右侧{'蓝' if target_row.team == 'blue' else '红'}队名称"
                    + ("" if cam_try == 0 else " (重试)"),
                )
                self._log(
                    f"点击右侧敌方名称 ({target_row.team} @ ry={target_row.ry:.3f}) 切视角"
                    + ("" if cam_try == 0 else "（镜头未切到位，补点重试）")
                )
                if not self._tap_norm_logged(target_row.tap_rx, target_row.ry, "右侧敌方名称"):
                    return False

                cam_frames: List[np.ndarray] = []
                for wait_s in (0.52, 0.38):
                    if not self._sleep(wait_s):
                        return False
                    f_cam = self.driver.capture_frame()
                    if f_cam is not None:
                        cam_frames.append(f_cam)
                        latest_frame = f_cam

                # Wait up to 2 short settle ticks if a wide cross-map camera pan is still decelerating
                for _settle_step in range(2):
                    if len(cam_frames) < 2 or cam_frames[-1].shape != cam_frames[-2].shape:
                        break
                    sp = 4 if cam_frames[-1].shape[0] >= 480 else 2
                    p_diff = float(
                        np.abs(
                            cam_frames[-1][::sp, ::sp].astype(np.int16)
                            - cam_frames[-2][::sp, ::sp].astype(np.int16)
                        ).mean()
                    )
                    if p_diff < 3.5:
                        break
                    if not self._sleep(0.26):
                        return False
                    f_extra = self.driver.capture_frame()
                    if f_extra is None:
                        break
                    cam_frames.append(f_extra)
                    latest_frame = f_extra

                if cam_frames:
                    target_xy, minimap_hint, src_desc = self._locate_enemy_on_frames(cam_frames, enemy_team)
                    self._emit_frame(latest_frame, target_xy)
                if target_xy is not None:
                    break
        elif not already_active:
            self._log("⚠ 未检测到右侧敌方行，回退冷却自伤")
            self._save_debug_frame(frame, "no_enemy_row")
            return False

        # 3. Tap Sniper skill button (unless already active on screen!)
        # Always use sky-independent structural `detect_sniper_active_badge` PLUS physical mutual-exclusion
        # (a live active Sniper buff NEVER coexists with a still-lit READY skill button at bottom-left!).
        # Even when called with `already_active=True`, re-confirm on the panned frame so a transient
        # pre-pan visual glitch on a cooldown turn (e.g. Astronaut helmet 135854) cannot fire unbuffed!
        badge_now = detect_sniper_active_badge(latest_frame)[0] and not detect_sniper_skill_ready(latest_frame)[0]
        if already_active and not badge_now and not detect_sniper_skill_ready(latest_frame)[0]:
            self._log("⚠ 切视角后未确认神枪手激活徽章，取消误重入并转为自伤回合")
            return False
        sniper_is_active = badge_now
        if not sniper_is_active:
            for cast_try in range(2):
                self._set_state(
                    "SNIPER_CAST",
                    "释放神枪手技能",
                    "触控神枪手技能键" + ("" if cast_try == 0 else " (重试)"),
                )
                if cast_try > 0:
                    self._log("神枪手按钮仍亮起（首次点击未生效），自动补点一次技能键")
                if not self._tap_norm_logged(*BTN_SNIPER_SKILL, "神枪手技能按钮"):
                    return False
                if not self._sleep(0.50):
                    return False

                f_scope = self.driver.capture_frame()
                if f_scope is None:
                    break
                latest_frame = f_scope
                if detect_sniper_active_badge(f_scope)[0]:
                    sniper_is_active = True
                    break
                # Wait one more tick for cast animation
                if not self._sleep(0.35):
                    return False
                f_scope2 = self.driver.capture_frame()
                if f_scope2 is not None:
                    latest_frame = f_scope2
                    if detect_sniper_active_badge(f_scope2)[0]:
                        sniper_is_active = True
                        break
                # If a transient white network-sync spinner (`🔄`) dimmed the screen right after tapping,
                # wait briefly for it to clear before deciding Sniper failed to activate!
                if detect_center_loading_spinner(latest_frame):
                    self._log("检测到画面中央网络同步转圈，等待恢复后再核验神枪手状态")
                    for _ in range(2):
                        if not self._sleep(0.55):
                            return False
                        f_sync = self.driver.capture_frame()
                        if f_sync is not None:
                            latest_frame = f_sync
                            if detect_sniper_active_badge(f_sync)[0]:
                                sniper_is_active = True
                                break
                            if not detect_center_loading_spinner(f_sync):
                                break
                    if sniper_is_active:
                        break
                # Only retry tapping if the Sniper skill icon is STILL visibly READY (not on cooldown!)
                if not detect_sniper_skill_ready(latest_frame)[0]:
                    break

            if not sniper_is_active:
                self._log("⚠ 神枪手技能未激活（可能刚进冷却），转为自伤回合")
                self._save_debug_frame(latest_frame, "sniper_not_activated")
                return False

        # 3b. Once Sniper skill IS active, NEVER fall back to +43% buff (prevents 道具互斥!).
        # Always analyze the settled post-cast `latest_frame` (~1.4s after camera pan began) so:
        #   - Missing pre-cast locks or unanchored panning halos (140740 / 142603) get overridden;
        #   - Right-pet-badge-clipped HP bars where pre-cast minimap box hadn't cycled into view yet
        #     (Mario World 1-1 220508: pre-cast HP x=0.834 vs settled post_hint x=0.940) get X-fused;
        #   - Slow cross-map camera pans (Ice Spire 222101) get updated to the settled post-cast target!
        _, det_post = self._analyze_battle_frame(latest_frame)
        post_hint = project_enemy_from_minimap(
            det_post,
            frame_u8=latest_frame,
            enemy_team=enemy_team,
        )
        eff_hint = post_hint if post_hint is not None else minimap_hint
        bar_post = detect_inworld_character_hp_bar_raw(latest_frame, enemy_team, minimap_hint=eff_hint)
        hp_post_xy: Optional[Tuple[float, float]] = None
        if bar_post is not None:
            hp_post_xy, _ = self._fuse_hp_bar_with_hint(bar_post, eff_hint)

        if target_xy is None or src_desc.startswith("高亮光圈"):
            if hp_post_xy is not None and bar_post is not None:
                target_xy = hp_post_xy
                src_desc = f"施放后血条({bar_post.score:.2f})"
            elif eff_hint is not None:
                target_xy = eff_hint
                src_desc = "施放后小地图投影"
            elif target_xy is None:
                target_xy = (0.50, 0.50)
                src_desc = "默认屏幕中心"
                self._save_debug_frame(latest_frame, "enemy_fallback_center")
        elif post_hint is not None:
            gap_post = ((target_xy[0] - post_hint[0]) ** 2 + (target_xy[1] - post_hint[1]) ** 2) ** 0.5
            if src_desc.startswith("敌方血条"):
                if (
                    minimap_hint is None
                    and abs(target_xy[1] - post_hint[1]) <= 0.090
                    and abs(target_xy[0] - post_hint[0]) > 0.018
                ):
                    target_xy = clamp_safe_target_xy(post_hint[0], target_xy[1])
                    src_desc = f"{src_desc}+施放后横向修正"
                elif gap_post > 0.024:
                    # Override stale decelerating mid-pan pre-cast HP bar lock using the 100% settled post-cast frame!
                    if hp_post_xy is not None and bar_post is not None:
                        target_xy = hp_post_xy
                        src_desc = f"施放后纠偏血条({bar_post.score:.2f})"
                    else:
                        target_xy = post_hint
                        src_desc = "施放后小地图纠偏"
            elif gap_post > 0.022:
                if hp_post_xy is not None and bar_post is not None:
                    target_xy = hp_post_xy
                    src_desc = f"施放后稳态血条({bar_post.score:.2f})"
                else:
                    target_xy = post_hint
                    src_desc = "施放后稳态小地图"
        elif (
            hp_post_xy is not None
            and bar_post is not None
            and 0.82 <= bar_post.span_ratio <= 1.16
            and not (0.39 <= bar_post.bar_rx <= 0.61 and 0.54 <= bar_post.bar_ry <= 0.65)
        ):
            gap_hp = ((target_xy[0] - hp_post_xy[0]) ** 2 + (target_xy[1] - hp_post_xy[1]) ** 2) ** 0.5
            if gap_hp > 0.020:
                target_xy = hp_post_xy
                src_desc = f"施放后稳态血条({bar_post.score:.2f})"

        target_xy = clamp_safe_target_xy(target_xy[0], target_xy[1])
        # Verify our turn is still active before tapping & firing (prevents bogus post-turn double-shots,
        # while staying resilient if the panned enemy/terrain/toast happens to cover the PASS pill!)
        H_l, W_l, _ = latest_frame.shape
        pass_roi_l = latest_frame[
            int(H_l * PASS_ROI[1]) : int(H_l * PASS_ROI[3]),
            int(W_l * PASS_ROI[0]) : int(W_l * PASS_ROI[2]),
        ].astype(np.float32) / 255.0
        pass_post_ok = detect_pass_button(pass_roi_l)
        det_post.pass_visible = pass_post_ok
        cd_post, _, span_post, _ = detect_turn_countdown(latest_frame)
        sniper_turn_still_live = (
            pass_post_ok
            or self._is_own_turn_active(latest_frame, det_post, cd_active=cd_post, cd_span=span_post)
            or (cd_post and 0.08 <= span_post <= 0.78 and detect_sniper_active_badge(latest_frame)[0])
        )
        if not sniper_turn_still_live:
            self._log("回合已结束或进入结算动画，取消本次神枪手后续点击")
            return True

        self.stats.last_target_norm = target_xy
        self._emit_frame(latest_frame, target_xy)
        self._log(f"锁定敌人坐标 ({target_xy[0]:.3f}, {target_xy[1]:.3f}) [来源: {src_desc}]")

        # If target sits behind the top-left minimap (x<=0.258, y<=0.335) OR behind the expanded top-right
        # BattleInfo panel (e.g. Airship 232019 at (0.94, 0.18) where tapping clicked rows[0] and panned camera
        # back to self!), temporarily collapse the occluding HUD panel AND refine target_xy directly on the
        # newly uncovered enemy HP bar (fixes high-ledge 221302 from (0.10, 0.32) -> (0.115, 0.160))!
        minimap_hidden = False
        battle_info_hidden = False
        try:
            if target_xy[0] <= 0.258 and target_xy[1] <= 0.335:
                self._log("目标位于左上小地图下方，临时收起小地图后再锁敌")
                if self._tap_norm_logged(*BTN_MINIMAP_TOGGLE, "临时隐藏小地图"):
                    minimap_hidden = True
                    if not self._sleep(0.32):
                        return True

            panel_rows_now = detect_battle_info_rows(latest_frame)
            panel_bottom_ry = (max(r.ry for r in panel_rows_now) + 0.042) if panel_rows_now else 0.0
            if panel_rows_now and target_xy[0] >= 0.800 and target_xy[1] <= max(0.285, panel_bottom_ry):
                self._log("目标位于右上战斗信息面板下方，临时收起战斗信息面板后再锁敌")
                if self._tap_norm_logged(*BTN_BATTLE_INFO_TOGGLE, "临时收起战斗信息"):
                    battle_info_hidden = True
                    if not self._sleep(0.32):
                        return True

            if minimap_hidden or battle_info_hidden:
                f_unmasked = self.driver.capture_frame()
                if f_unmasked is not None:
                    latest_frame = f_unmasked
                    bar_unmasked = detect_inworld_character_hp_bar_raw(
                        f_unmasked,
                        enemy_team,
                        minimap_hint=target_xy,
                        minimap_hidden=minimap_hidden,
                        battle_info_hidden=battle_info_hidden,
                    )
                    if bar_unmasked is not None:
                        cand_xy = clamp_safe_target_xy(bar_unmasked.body_rx, bar_unmasked.body_ry)
                        if (
                            bar_unmasked.span_ratio < 0.72
                            and abs(cand_xy[1] - target_xy[1]) <= 0.085
                            and abs(cand_xy[0] - target_xy[0]) > 0.038
                        ):
                            cand_xy = clamp_safe_target_xy(target_xy[0], cand_xy[1])
                        if ((cand_xy[0] - target_xy[0]) ** 2 + (cand_xy[1] - target_xy[1]) ** 2) ** 0.5 <= 0.25:
                            target_xy = cand_xy
                            src_desc = f"收起HUD后血条精修({bar_unmasked.score:.2f})"
                            self.stats.last_target_norm = target_xy
                            self._emit_frame(latest_frame, target_xy)
                            self._log(f"收起遮挡面板后精修敌人坐标 ({target_xy[0]:.3f}, {target_xy[1]:.3f}) [{src_desc}]")
                    # Safety guard: if BattleInfo collapse tap ever dropped, steer left of x=0.813 panel frame
                    # so SNIPER_LOCK can NEVER click a BattleInfo player row and pan the camera away!
                    if battle_info_hidden:
                        still_rows = detect_battle_info_rows(f_unmasked)
                        if still_rows and target_xy[0] >= 0.800:
                            still_bot = max(r.ry for r in still_rows) + 0.042
                            if target_xy[1] <= still_bot:
                                target_xy = (0.792, target_xy[1])
                                self.stats.last_target_norm = target_xy

            # 4. Tap enemy body so crosshair snaps from center onto enemy
            self._set_state("SNIPER_LOCK", "瞄准镜锁定敌人", f"点击 ({target_xy[0]:.3f}, {target_xy[1]:.3f})")
            if not self._tap_norm_logged(target_xy[0], target_xy[1], "点击敌人身体"):
                return True  # Skill already active; do NOT fall back to +43% buff!
            if not self._sleep(0.45):
                return True

            f_locked = self.driver.capture_frame()
            if f_locked is not None:
                latest_frame = f_locked
                scope_after = detect_sniper_scope(f_locked)
                self._emit_frame(f_locked, target_xy)
                # If scope stayed stuck at screen center while enemy is off-center, retry UPWARD (clear bottom HUD!)
                # then INWARD+UPWARD if still swallowed by an edge HUD widget.
                if scope_after is not None:
                    dist_from_center = ((scope_after[0] - 0.50) ** 2 + (scope_after[1] - 0.50) ** 2) ** 0.5
                    target_from_center = ((target_xy[0] - 0.50) ** 2 + (target_xy[1] - 0.50) ** 2) ** 0.5
                    if dist_from_center < 0.06 and target_from_center > 0.08:
                        # Tap was likely swallowed by bottom-left/right/top-left HUD edge -> escape cleanly
                        if target_xy[0] >= 0.845 and target_xy[1] >= 0.715:
                            retry_candidates = [
                                (target_xy[0], 0.598),
                                (0.835, 0.685),
                            ]
                        elif target_xy[0] <= 0.258 and target_xy[1] <= 0.468:
                            # Escape strictly BELOW (0.482) or RIGHT (0.225+) of the top-left zoom bar (bezel ends at y=0.442),
                            # never clamping back upward into the zoom bar hitbox!
                            retry_candidates = [
                                (target_xy[0], 0.482),
                                (max(0.225, target_xy[0] + 0.045), 0.465),
                            ]
                        else:
                            retry_candidates = [
                                clamp_safe_target_xy(target_xy[0], max(0.20, target_xy[1] - 0.048)),
                                clamp_safe_target_xy(
                                    target_xy[0] + (0.045 if target_xy[0] < 0.50 else -0.045),
                                    max(0.20, target_xy[1] - 0.055),
                                ),
                            ]
                        for r_idx, retry_xy in enumerate(retry_candidates, start=1):
                            self._log(
                                f"瞄准镜仍在中心，避让 HUD 补点#{r_idx} ({retry_xy[0]:.3f}, {retry_xy[1]:.3f})"
                            )
                            self._tap_norm_logged(retry_xy[0], retry_xy[1], f"补点敌人身体#{r_idx}")
                            if not self._sleep(0.40):
                                return True
                            f_retry = self.driver.capture_frame()
                            if f_retry is not None:
                                latest_frame = f_retry
                                target_xy = retry_xy
                                self.stats.last_target_norm = retry_xy
                                self._emit_frame(f_retry, retry_xy)
                                sc_retry = detect_sniper_scope(f_retry)
                                if sc_retry is not None:
                                    d_ctr = ((sc_retry[0] - 0.50) ** 2 + (sc_retry[1] - 0.50) ** 2) ** 0.5
                                    if d_ctr >= 0.06:
                                        break

            # 5. Tap bottom-right Fire button (no power requirement for sniper skill!)
            # (Locked scope frame `latest_frame` is archived cleanly inside `auto_matches/` by `record_afk_turn` below.)
            self._set_state("SNIPER_FIRE", "发射神枪手技能", "触控开火键")
            if not self._hold_norm_logged(*BTN_FIRE, self.config.sniper_fire_hold_ms, "神枪手发射"):
                return True

            self.stats.sniper_shots += 1
            self._log(f"✓ 神枪手技能已发射（累计第 {self.stats.sniper_shots} 次 · {src_desc}）")
            # Capture actual POST-FIRE frozen countdown frame so 10->9 pre-fire ticks never cause premature re-entry!
            f_post: Optional[np.ndarray] = None
            if self._sleep(0.40):
                f_post = self.driver.capture_frame()
                self._arm_post_shot_wait(f_post if f_post is not None else latest_frame, min_wait_s=3.2)
            else:
                self._arm_post_shot_wait(latest_frame, min_wait_s=3.2)
            self._match_recorder.record_afk_turn(
                kind="sniper",
                telemetry={
                    "match_team": self._match_team,
                    "target_xy": [round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)],
                    "minimap_hint": (
                        [round(float(minimap_hint[0]), 4), round(float(minimap_hint[1]), 4)]
                        if minimap_hint is not None
                        else None
                    ),
                    "source": src_desc,
                    "sniper_shots_total": int(self.stats.sniper_shots),
                },
                key_frame=latest_frame,
                post_frame=f_post,
            )
            return True
        finally:
            if minimap_hidden:
                self._tap_norm_logged(*BTN_MINIMAP_TOGGLE, "恢复显示小地图")
                self._sleep(0.25)
            if battle_info_hidden:
                self._tap_norm_logged(*BTN_BATTLE_INFO_TOGGLE, "恢复展开战斗信息")
                self._sleep(0.25)

    def _execute_self_damage_turn(self, frame: np.ndarray, det: Optional[FrameDetection] = None) -> bool:
        """Cooldown turn: tap Slot 1 (+43% damage boost) 1–2x, nudge left/right so shot hits self, then micro-hold Fire."""
        # Hard guard against 道具互斥: never press Slot 1 if Sniper active badge is lit!
        if detect_sniper_active_badge(frame)[0]:
            self._log("检测到神枪手技能已激活，跳过增伤避免道具互斥")
            return False

        taps = max(1, min(3, int(self.config.self_buff_taps)))
        self._set_state("SELF_BUFF", "冷却回合 · 叠加增伤", f"点击第1技能 {taps} 次")
        for i in range(taps):
            if not self._tap_norm_logged(*BTN_BUFF_SLOT_1, f"第1增伤技能#{i + 1}"):
                return False
            if not self._sleep(0.28):
                return False

        # Slight pure-touch left/right nudge on Angle Dial so low-power shots on floating platforms
        # hit solid footing & ourselves instead of dropping off an edge or through a blasted crater!
        move_ms = max(0, min(800, int(self.config.self_move_hold_ms)))
        if move_ms > 0:
            move_dir = choose_self_move_direction(
                frame,
                det,
                self._match_self_shots,
                self._last_self_move_dir,
            )
            btn_move = BTN_MOVE_LEFT if move_dir == "left" else BTN_MOVE_RIGHT
            dir_cn = "左" if move_dir == "left" else "右"
            self._set_state("SELF_MOVE", "冷却回合 · 微移调位", f"向{dir_cn}微移 {move_ms}ms 确保命中自身")
            if not self._hold_norm_logged(*btn_move, move_ms, f"自伤向{dir_cn}微移"):
                return False
            self._last_self_move_dir = move_dir
            if not self._sleep(0.20):
                return False

        hold_ms = max(25, min(250, int(self.config.self_fire_hold_ms)))
        self._set_state("SELF_FIRE", "冷却回合 · 低力度自伤", f"短按开火键 {hold_ms}ms (目标力度≤5)")
        if not self._hold_norm_logged(*BTN_FIRE, hold_ms, "低力度自伤发射"):
            return False

        self.stats.self_shots += 1
        self._match_self_shots += 1
        f_after_sd: Optional[np.ndarray] = None
        if self._sleep(0.35):
            f_after = self.driver.capture_frame()
            if f_after is not None:
                f_after_sd = f_after
                _, pm = estimate_power_bar_state(f_after)
                if pm is not None:
                    self.stats.last_power_mark = pm
                self._emit_frame(f_after)
                self._arm_post_shot_wait(f_after, min_wait_s=2.4)
            else:
                self._arm_post_shot_wait(frame, min_wait_s=2.4)
        else:
            return False

        self._match_recorder.record_afk_turn(
            kind="self_damage",
            telemetry={
                "match_team": self._match_team,
                "buff_taps": int(taps),
                "move_ms": int(move_ms),
                "move_dir": self._last_self_move_dir if move_ms > 0 else None,
                "hold_ms": int(hold_ms),
                "actual_power_mark": self.stats.last_power_mark,
            },
            key_frame=frame,
            post_frame=f_after_sd,
        )
        pm_txt = f"（实测力度标度≈{self.stats.last_power_mark:.1f}）" if self.stats.last_power_mark is not None else ""
        mv_txt = f"，微移{'左' if self._last_self_move_dir == 'left' else '右'} {move_ms}ms" if move_ms > 0 else ""
        self._log(f"✓ 冷却回合增伤自伤已发射（累计第 {self.stats.self_shots} 次{mv_txt}，按住 {hold_ms}ms）{pm_txt}")
        return True

    def _execute_dig_bury_turn(self, frame: np.ndarray) -> bool:
        """AFK bury turn: tap Slot 2 (+2 连发) + Slot 3 (×3 三叉) and micro-hold Fire straight under feet to dig & bury self."""
        if detect_sniper_active_badge(frame)[0]:
            self._log("检测到神枪手技能已激活，跳过 2+3 技能避免道具互斥")
            return False

        self._set_state("SELF_DIG", "挂机回合 · 2+3 技能挖坑自埋", "点击第 2 格 (+2) + 第 3 格 (×3)")
        if not self._tap_norm_logged(*BTN_SKILL_SLOT_2, "第2技能(+2连发)"):
            return False
        if not self._sleep(0.28):
            return False
        if not self._tap_norm_logged(*BTN_SKILL_SLOT_3, "第3技能(×3三叉)"):
            return False
        if not self._sleep(0.28):
            return False

        # Stay stationary so consecutive turns dig straight through the same crater under our feet!
        hold_ms = max(25, min(250, int(self.config.self_fire_hold_ms)))
        self._set_state("SELF_FIRE", "挂机回合 · 脚下连轰挖坑", f"原地短按开火键 {hold_ms}ms 挖坑自埋")
        if not self._hold_norm_logged(*BTN_FIRE, hold_ms, "2+3挖坑自埋发射"):
            return False

        self.stats.self_shots += 1
        self._match_self_shots += 1
        f_after_db: Optional[np.ndarray] = None
        if self._sleep(0.35):
            f_after = self.driver.capture_frame()
            if f_after is not None:
                f_after_db = f_after
                _, pm = estimate_power_bar_state(f_after)
                if pm is not None:
                    self.stats.last_power_mark = pm
                self._emit_frame(f_after)
                self._arm_post_shot_wait(f_after, min_wait_s=3.2)
            else:
                self._arm_post_shot_wait(frame, min_wait_s=3.2)
        else:
            return False

        self._match_recorder.record_afk_turn(
            kind="dig_bury",
            telemetry={
                "match_team": self._match_team,
                "skills": ["+2连发", "×3三叉"],
                "hold_ms": int(hold_ms),
                "actual_power_mark": self.stats.last_power_mark,
            },
            key_frame=frame,
            post_frame=f_after_db,
        )
        pm_txt = f"（实测力度标度≈{self.stats.last_power_mark:.1f}）" if self.stats.last_power_mark is not None else ""
        self._log(f"✓ 2+3 技能挖坑自埋已发射（累计第 {self.stats.self_shots} 次，按住 {hold_ms}ms）{pm_txt}")
        return True

    def _execute_pass_turn(self, frame: np.ndarray) -> bool:
        """AFK pass turn: tap top-center PASS button directly to skip the turn without using any skill."""
        self._set_state("AFK_PASS", "挂机回合 · 点击 PASS 跳过", "直接结束本回合（零技能消耗）")
        if not self._tap_norm_logged(*BTN_PASS_TURN, "PASS跳过回合"):
            return False

        self.stats.pass_turns += 1
        f_after_ps: Optional[np.ndarray] = None
        if self._sleep(0.35):
            f_after = self.driver.capture_frame()
            if f_after is not None:
                f_after_ps = f_after
                self._emit_frame(f_after)
                self._arm_post_shot_wait(f_after, min_wait_s=2.0)
            else:
                self._arm_post_shot_wait(frame, min_wait_s=2.0)
        else:
            return False

        self._match_recorder.record_afk_turn(
            kind="pass_turn",
            telemetry={"match_team": self._match_team, "pass_turns_total": int(self.stats.pass_turns)},
            key_frame=frame,
            post_frame=f_after_ps,
        )
        self._log(f"✓ 已点击 PASS 跳过本回合（累计第 {self.stats.pass_turns} 次）")
        return True

    def _afk_action_label(self) -> str:
        return {
            "self_damage": "增伤自杀",
            "dig_bury": "2+3挖坑自埋",
            "pass_turn": "直接PASS跳过",
        }.get(self.config.afk_turn_action, "增伤自杀")

    def _execute_afk_turn_action(self, frame: np.ndarray, det: Optional[FrameDetection] = None) -> bool:
        action = str(self.config.afk_turn_action or "self_damage")
        if action == "dig_bury":
            return self._execute_dig_bury_turn(frame)
        if action == "pass_turn":
            return self._execute_pass_turn(frame)
        return self._execute_self_damage_turn(frame, det)

    @staticmethod
    def _is_ballistic_turn_actionable(frame_u8: np.ndarray) -> bool:
        """Guard against post-Ultimate flight, mid-explosion, and post-victory phantom turns.

        In TNT, `PASS` and the frozen countdown digit remain visible while an Ultimate cutscene,
        multi-volley shell flight, or victory banner (`您获得了胜利`) plays, whereas ALL populated
        combat item slots (`43%`, `+2`, `×3`) are dimmed (`available=False`) and Rage is unlit.
        At the start of every genuine actionable turn, stamina refills to 100% and combat items light up.
        """
        slots = classify_skill_bar_slots(frame_u8)
        combat_slots = [s for s in slots if s.kind in ("damage_boost", "extra_shots", "trident")]
        if not combat_slots:
            return True
        if any(s.available for s in combat_slots):
            return True
        if detect_ultimate_ready(frame_u8)[0]:
            return True
        return False

    def _execute_ballistic_ai_turn(self, frame: np.ndarray, det: FrameDetection) -> bool:
        """True Ballistic AI turn: turn toward enemy, solve weapon-sector arc (or walk onto slope), servo angle, stack obstacle-aware combo / Ultimate, and fire!"""
        prev_team = self._match_team
        self._lock_self_team_on_turn(frame, det)
        if self._match_team != prev_team:
            reassign_team_on_detection(det, self._match_team, units_per_screen=self.config.units_per_screen)
        params = self.config.physics_params or PhysicsParams(units_per_screen=self.config.units_per_screen)
        known_span = getattr(self, "_known_weapon_span_deg", None)
        executor = BallisticTurnExecutor(
            driver=self.driver,
            params=params,
            calibrator=self._power_calibrator,
            turn_cfg=BallisticTurnConfig(
                use_all_in_props=self.config.ballistic_all_in_props,
                use_ultimate=self.config.ballistic_use_ultimate,
                ult_pierces_terrain=self.config.ballistic_ult_pierces_terrain,
                tactic_style=self.config.ballistic_tactic,
                allow_slope_walk=self.config.ballistic_allow_slope_walk,
                allow_flight_escape=self.config.ballistic_allow_flight_escape,
                known_weapon_span_deg=known_span,
            ),
            stop_event=self._stop_event,
            on_log=self._log,
            on_state=self._set_state,
            on_frame=self._emit_frame,
            analyze_fn=lambda f: self._analyze_battle_frame(f)[1],
            memory_store=self._battle_memory_store,
        )
        rep = executor.execute_turn(
            frame,
            det,
            match_team=self._match_team,
            match_memory=self._ballistic_match_memory,
        )
        if rep.prev_shot_outcome == "hit":
            self.stats.ballistic_evaluated += 1
            self.stats.ballistic_hits += 1
        elif rep.prev_shot_outcome in ("indestructible_detected", "invisible_obstacle", "dig_ineffective"):
            self.stats.ballistic_evaluated += 1
        if executor.observed_weapon_span_deg is not None:
            self._known_weapon_span_deg = executor.observed_weapon_span_deg
        self._match_recorder.record_ballistic_turn(
            telemetry=rep.telemetry or {"fired": rep.fired, "reason": rep.reason},
            start_frame=rep.start_frame,
            pre_fire_frame=rep.pre_fire_frame,
            post_shot_frame=rep.post_shot_frame,
        )
        if rep.fired:
            if rep.flight_used:
                self.stats.flight_escapes += 1
            else:
                self.stats.ballistic_shots += 1
            if rep.actual_power_mark is not None:
                self.stats.last_power_mark = rep.actual_power_mark
            # Anchor frozen countdown signature on the ACTUAL post-shot frame (never the stale pre-turn
            # frame 5-8s earlier!), and wait longer for Ultimate cutscenes, flight animations, and 5-shell volleys!
            n_extra = rep.props_used.count("+2连发")
            if rep.flight_used:
                wait_s, max_wait_s = 4.2, 10.5
            elif rep.ultimate_used:
                wait_s, max_wait_s = 6.5, 14.5
            elif n_extra >= 2:
                wait_s, max_wait_s = 5.5, 13.0
            elif n_extra == 1:
                wait_s, max_wait_s = 4.2, 11.0
            else:
                wait_s, max_wait_s = 3.2, 9.5
            post_ref = rep.post_shot_frame if rep.post_shot_frame is not None else (
                rep.pre_fire_frame if rep.pre_fire_frame is not None else frame
            )
            self._arm_post_shot_wait(post_ref, min_wait_s=wait_s, max_wait_s=max_wait_s)
            return True
        return False

    def _arm_post_shot_wait(
        self,
        ref_frame: np.ndarray,
        *,
        min_wait_s: float = 2.4,
        max_wait_s: Optional[float] = None,
    ) -> None:
        now = time.monotonic()
        _, _, _, cd_sig = detect_turn_countdown(ref_frame)
        H_r, W_r, _ = ref_frame.shape
        pass_roi_r = ref_frame[
            int(H_r * PASS_ROI[1]) : int(H_r * PASS_ROI[3]),
            int(W_r * PASS_ROI[0]) : int(W_r * PASS_ROI[2]),
        ].astype(np.float32) / 255.0
        self._pass_visible_at_shot = detect_pass_button(pass_roi_r)
        self._frozen_countdown_sig = cd_sig
        self._saw_pass_off_after_shot = False
        self._post_shot_min_ts = now + max(1.0, float(min_wait_s))
        eff_max = float(max_wait_s) if max_wait_s is not None else max(8.8, float(min_wait_s) + 5.6)
        self._post_shot_until_ts = now + max(eff_max, float(min_wait_s) + 1.5)
        self._turn_banner_seen_ts = 0.0

    def _check_post_shot_released(
        self,
        now: float,
        pass_visible: Optional[bool],
        cd_active: bool,
        cd_sig: Optional[np.ndarray],
    ) -> bool:
        if now >= self._post_shot_until_ts:
            return True
        if not cd_active or (self._pass_visible_at_shot and pass_visible is False):
            self._saw_pass_off_after_shot = True
        if now < self._post_shot_min_ts:
            return False
        if self._saw_pass_off_after_shot:
            return True
        if (
            cd_active
            and cd_sig is not None
            and self._frozen_countdown_sig is not None
            and cd_sig.shape == self._frozen_countdown_sig.shape
        ):
            diff = float(np.mean(np.abs(cd_sig - self._frozen_countdown_sig)))
            if diff >= 0.065:
                return True
        return False

    def _run_loop(self) -> None:
        stop_reason = "已停止"
        last_pkg_probe_ts = 0.0
        try:
            dev = self.driver.connect_first_available(self.driver.serial or self.config.device_serial)
            if dev is None:
                stop_reason = self.driver.last_error or "未找到在线 ADB 模拟器"
                self._log(f"✗ {stop_reason}")
                self._set_state("ERROR", "ADB 连接失败", stop_reason)
                return

            self.stats.device_label = dev.display_label
            self._log(f"✓ [v{APP_VERSION}] 已连接 ADB 设备：{dev.display_label}（纯触控后台模式，无需键盘映射）")
            self._set_state("RUNNING", "运行中 · 识别当前界面", dev.display_label)

            while not self._stop_event.is_set():
                now = time.monotonic()
                frame = self.driver.capture_frame()
                if frame is None:
                    self._capture_fail_streak += 1
                    self._log(f"⚠ ADB 截屏失败 ({self._capture_fail_streak}/5): {self.driver.last_error}")
                    if self._capture_fail_streak >= 5:
                        stop_reason = f"连续截屏失败：{self.driver.last_error}"
                        self._set_state("ERROR", "ADB 断开", stop_reason)
                        break
                    if not self._sleep(1.0):
                        break
                    continue
                self._capture_fail_streak = 0
                self._emit_frame(frame)

                scene_cls, det = self._analyze_battle_frame(frame)
                # Pre-check post-match settlement / VS loading overlays (0% false positives across 884 real battle frames)
                # so uncovered cyan/red map edges behind `选择奖励` flipped cards NEVER trigger a phantom battle entry!
                pre_settle_kind, _ = detect_settlement_or_popup(frame, SCENE_LOADING)
                if pre_settle_kind in ("score_table", "card_flip", "vs_loading"):
                    scene_cls = SceneClassification(scene=SCENE_LOADING, confidence=0.96, full_screen=True)
                    if pre_settle_kind in ("score_table", "card_flip"):
                        self._post_match_settle_latch = True

                stable_scene, in_battle, just_exited = self._scene_tracker.update(scene_cls, now)

                if just_exited and self._in_match:
                    self.stats.matches_completed += 1
                    self._match_recorder.end_match(
                        reason="battle_exited",
                        extra={
                            "matches_completed_session": int(self.stats.matches_completed),
                            "sniper_shots_total": int(self.stats.sniper_shots),
                            "self_shots_total": int(self.stats.self_shots),
                            "pass_turns_total": int(self.stats.pass_turns),
                            "ballistic_shots_total": int(self.stats.ballistic_shots),
                        },
                    )
                    self._log(
                        f"🏁 第 {self.stats.matches_completed} 局战斗结束，等待结算返房"
                        f"（神枪手 {self.stats.sniper_shots} / 自伤 {self.stats.self_shots}）"
                    )
                    if self._on_match_completed is not None:
                        try:
                            self._on_match_completed(self.stats.matches_completed)
                        except Exception:
                            pass
                    self._reset_match_state()
                    self._post_match_settle_latch = True
                    self._unknown_since_ts = now
                    self._consecutive_popup_taps = 0

                if self._post_match_settle_latch:
                    if (
                        stable_scene == SCENE_ROOM
                        or pre_settle_kind == "vs_loading"
                        or detect_start_game_button(frame)[0]
                        or detect_room_matching_countdown(frame)[0]
                    ):
                        self._post_match_settle_latch = False
                    elif in_battle and (
                        det.pass_visible is True
                        or detect_turn_countdown(frame)[0]
                        or len(detect_battle_info_rows(frame)) >= 2
                    ):
                        self._post_match_settle_latch = False
                    elif in_battle and not self._in_match:
                        # Suppress post-card-flip background-bleed battle flickers before returning to room
                        stable_scene, in_battle, _ = self._scene_tracker.force_exit_battle(SCENE_LOADING, now)

                # ---- Branch 1: In Battle ----
                if in_battle:
                    self._unknown_since_ts = 0.0
                    self._consecutive_popup_taps = 0
                    if not self._in_match:
                        self._in_match = True
                        self._card_flipped_for_match = False
                        self._match_entered_ts = now
                        self.stats.matches_started += 1
                        self._match_recorder.begin_match(
                            combat_mode=self.config.combat_mode,
                            device_label=self.stats.device_label,
                            config_summary={
                                "use_sniper_skill": bool(self.config.use_sniper_skill),
                                "afk_turn_action": str(self.config.afk_turn_action),
                                "ballistic_tactic": str(self.config.ballistic_tactic),
                                "ballistic_allow_slope_walk": bool(self.config.ballistic_allow_slope_walk),
                                "ballistic_allow_flight_escape": bool(self.config.ballistic_allow_flight_escape),
                                "ballistic_all_in_props": bool(self.config.ballistic_all_in_props),
                                "ballistic_use_ultimate": bool(self.config.ballistic_use_ultimate),
                                "ballistic_ult_pierces_terrain": bool(self.config.ballistic_ult_pierces_terrain),
                                "units_per_screen": float(self.config.units_per_screen),
                            },
                            first_frame=frame,
                        )
                        self._log(f"⚔ 进入第 {self.stats.matches_started} 局战斗")

                    cd_active, _, cd_span, cd_sig = detect_turn_countdown(frame)

                    if self._post_shot_until_ts > 0.0:
                        if not self._check_post_shot_released(now, det.pass_visible, cd_active, cd_sig):
                            self._set_state("POST_SHOT_WAIT", "等待回合动画结算", "炮弹飞行/切换回合中")
                            if not self._sleep(0.24):
                                break
                            continue
                        self._post_shot_until_ts = 0.0
                        self._frozen_countdown_sig = None

                    if self._is_own_turn_active(frame, det, cd_active=cd_active, cd_span=cd_span):
                        self._lock_self_team_on_turn(frame, det)
                        if self._turn_banner_seen_ts <= 0.0:
                            self._turn_banner_seen_ts = now
                            self._set_state("MY_TURN_SETTLE", "我方回合开始", "等待镜头与技能栏就绪...")
                            if not self._sleep(0.38):
                                break
                            continue

                        if self.config.combat_mode == "ballistic_ai":
                            if not self._is_ballistic_turn_actionable(frame):
                                self._set_state(
                                    "POST_SHOT_WAIT",
                                    "等待炮弹飞行 / 结算动画",
                                    "技能栏暂灰（大招演出、炮弹飞行或结算横幅中）",
                                )
                                if not self._sleep(0.28):
                                    break
                                continue
                            self._execute_ballistic_ai_turn(frame, det)
                            continue

                        if not self.config.use_sniper_skill:
                            self._log(
                                f"轮到我方 · 阵营={'红' if self._match_team == 'red' else '蓝'} · "
                                f"跳过神枪手，执行【{self._afk_action_label()}】"
                            )
                            self._execute_afk_turn_action(frame, det)
                            continue

                        ready, bright_ring, purple_core = detect_sniper_skill_ready(frame)
                        sniper_active = detect_sniper_active_badge(frame)[0] and not ready
                        if sniper_active:
                            # Badge stays lit during missile flight/explosion (scope=None)! Only re-enter if scope is visible!
                            if detect_sniper_scope(frame) is not None:
                                self._log("检测到神枪手技能已处于瞄准态，直接锁敌发射")
                                self._execute_sniper_turn(frame, det, already_active=True)
                            else:
                                self._set_state("POST_SHOT_WAIT", "等待神枪手炮弹结算", "炮弹飞行/命中结算中")
                                if not self._sleep(0.45):
                                    break
                        elif ready:
                            self._log(
                                f"轮到我方 · 阵营={'红' if self._match_team == 'red' else '蓝'} · "
                                f"神枪手就绪 (ring={bright_ring:.3f}, core={purple_core:.3f})"
                            )
                            ok = self._execute_sniper_turn(frame, det, already_active=False)
                            if not ok and not self._stop_event.is_set():
                                self._execute_afk_turn_action(frame, det)
                        else:
                            self._log(
                                f"轮到我方 · 阵营={'红' if self._match_team == 'red' else '蓝'} · "
                                f"神枪手冷却中 (ring={bright_ring:.3f}, core={purple_core:.3f}) -> 【{self._afk_action_label()}】"
                            )
                            self._execute_afk_turn_action(frame, det)
                        continue
                    else:
                        self._turn_banner_seen_ts = 0.0
                        self._set_state(
                            "BATTLE_WAIT_TURN",
                            "战斗中 · 等待我方回合",
                            f"阵营={'红队' if self._match_team == 'red' else '蓝队'} · 已完成 {self.stats.matches_completed} 局",
                        )
                        if not self._sleep(0.28):
                            break
                        continue

                # ---- Branch 2: Waiting Room ----
                if stable_scene == SCENE_ROOM:
                    is_matching, _, _ = detect_room_matching_countdown(frame)
                    if is_matching:
                        # Actively matchmaking ('倒计时 30..00' visible, orange circle is now '取消游戏'!):
                        # NEVER re-tap BTN_START_GAME (would cancel matchmaking!) and never trip 60s timeout.
                        self._unknown_since_ts = 0.0
                        self._consecutive_popup_taps = 0
                        self._last_start_tap_ts = now
                        self._set_state("MATCHING", "匹配排队中...", "正在匹配对手，等待进场")
                        if not self._sleep(0.50):
                            break
                        continue

                    has_start, start_score = detect_start_game_button(frame)
                    if has_start:
                        self._unknown_since_ts = 0.0
                        self._consecutive_popup_taps = 0
                        if self.config.max_matches > 0 and self.stats.matches_completed >= self.config.max_matches:
                            stop_reason = f"已完成目标局数 ({self.stats.matches_completed}/{self.config.max_matches})，自动停止"
                            self._log(f"🎉 {stop_reason}")
                            self._set_state("DONE", "已完成目标局数", stop_reason)
                            break
                        if not self.config.auto_start_in_room:
                            self._set_state("ROOM_WAIT", "已在房间待命（手动开局）", f"已完成 {self.stats.matches_completed} 局")
                            if not self._sleep(0.55):
                                break
                            continue
                        if (now - self._last_start_tap_ts) >= 6.0:
                            self._set_state(
                                "ROOM_START",
                                "房间就绪 · 点击开始游戏",
                                f"已完成 {self.stats.matches_completed} 局",
                            )
                            self._log(f"检测到房间【开始游戏】按钮 (score={start_score:.3f})，触控开局")
                            if self._tap_norm_logged(*BTN_START_GAME, "开始游戏"):
                                self._last_start_tap_ts = now
                        else:
                            self._set_state("MATCHING", "等待进入匹配...", "已点击开始游戏，等待匹配倒计时")
                        if not self._sleep(0.50):
                            break
                        continue

                # ---- Branch 3: Post-Crash Startup Check / Settlement / Card Flip / Loading / Popups ----
                exit_report_xy = detect_startup_crash_report_screen(frame)
                if exit_report_xy is not None:
                    self._unknown_since_ts = 0.0
                    self._consecutive_popup_taps = 0
                    if (now - self._last_exit_report_tap_ts) >= 3.0:
                        self._set_state("LOGIN_GATE", "跳过闪退【启动检查】", "点击【继续进入游戏】")
                        self._log(
                            f"检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({exit_report_xy[0]:.3f}, {exit_report_xy[1]:.3f})"
                        )
                        self._tap_norm_logged(exit_report_xy[0], exit_report_xy[1], "继续进入游戏")
                        self._last_exit_report_tap_ts = now
                    if not self._sleep(1.8):
                        break
                    continue

                kind, tap_xy = detect_settlement_or_popup(frame, stable_scene)
                if kind == "score_table":
                    self._unknown_since_ts = 0.0
                    self._consecutive_popup_taps = 0
                    self._set_state("SETTLEMENT", "赛后经验结算中", "等待自动跳转翻牌...")
                    if not self._sleep(0.45):
                        break
                    continue

                if kind == "card_flip":
                    self._unknown_since_ts = 0.0
                    self._consecutive_popup_taps = 0
                    # Flip AT MOST ONCE per match (plus 25s cooldown) on the safe bottom-row card (0.500, 0.620),
                    # eliminating late-countdown 2nd-tap race conditions that could click room '点击开启' slots!
                    if (
                        self.config.quick_flip_card
                        and tap_xy is not None
                        and not self._card_flipped_for_match
                        and (now - self._last_card_tap_ts) >= 25.0
                    ):
                        self._set_state("CARD_FLIP", "选择奖励翻牌", "点击下排中央奖励卡加速")
                        self._log("检测到【选择奖励】界面，点击下排中央奖励卡（每局仅点 1 次）")
                        self._tap_norm_logged(tap_xy[0], tap_xy[1], "翻牌奖励")
                        self._last_card_tap_ts = now
                        self._card_flipped_for_match = True
                    else:
                        self._set_state("CARD_FLIP", "等待翻牌返回房间", "自动返房中...")
                    if not self._sleep(0.50):
                        break
                    continue

                if kind == "vs_loading":
                    self._unknown_since_ts = 0.0
                    self._consecutive_popup_taps = 0
                    self._set_state("LOADING", "匹配成功 · 对手加载中", "等待进入战斗...")
                    if not self._sleep(0.45):
                        break
                    continue

                if stable_scene == SCENE_LOADING and kind == "none":
                    self._set_state("LOADING", "匹配 / 加载对局中...", "等待进入战斗")
                    if not self._sleep(0.45):
                        break
                    continue

                if self._unknown_since_ts <= 0.0:
                    self._unknown_since_ts = now
                stuck_s = now - self._unknown_since_ts

                if (
                    kind == "modal_confirm"
                    and tap_xy is not None
                    and self.config.auto_dismiss_popups
                    and stuck_s >= 1.8
                    and (now - self._last_popup_tap_ts) >= 2.8
                ):
                    if self._consecutive_popup_taps >= 5:
                        saved = self._save_debug_frame(frame, "popup_stuck_pause")
                        stop_reason = "连续处理 5 次弹窗仍未回到房间/战斗，已安全暂停等待人工确认"
                        self.stats.paused_reason = stop_reason
                        self._log(f"⚠ {stop_reason}" + (f"（已存图：{saved.name}）" if saved else ""))
                        self._set_state("PAUSED", "检测到未知弹窗 · 已安全暂停", stop_reason)
                        break
                    saved = self._save_debug_frame(frame, f"popup_dismiss_{self._consecutive_popup_taps + 1}")
                    self._set_state("POPUP_DISMISS", "处理结算/任务弹窗", f"点击确认 ({tap_xy[0]:.2f}, {tap_xy[1]:.2f})")
                    self._log(
                        f"检测到居中弹窗确认按钮 ({tap_xy[0]:.3f}, {tap_xy[1]:.3f})，触控关闭"
                        + (f"（存图：{saved.name}）" if saved else "")
                    )
                    self._tap_norm_logged(tap_xy[0], tap_xy[1], "弹窗确认按钮")
                    self._last_popup_tap_ts = now
                    self._consecutive_popup_taps += 1
                    self.stats.popups_dismissed += 1
                    if not self._sleep(1.0):
                        break
                    continue

                if self._fast_watchdog_abort:
                    if self._expected_package and stuck_s >= 4.0 and (now - last_pkg_probe_ts) >= 4.5:
                        last_pkg_probe_ts = now
                        top_pkg = self.driver.get_top_package()
                        if top_pkg and top_pkg != self._expected_package:
                            stop_reason = f"检测到游戏进程已退回后台/闪退 (当前前台: {top_pkg})"
                            self._log(f"⚠ {stop_reason}")
                            self._set_state("CRASHED", "检测到游戏闪退", stop_reason)
                            break
                    if stuck_s >= 6.0 and detect_login_or_splash_screen(frame) in ("splash_gate", "login_form"):
                        stop_reason = "检测到游戏已退回开屏/登录界面，移交看门狗自动重连"
                        self._log(f"⚠ {stop_reason}")
                        self._set_state("CRASHED", "检测到退回登录页", stop_reason)
                        break
                    if stuck_s >= 10.0 and detect_server_disconnected_banner(frame):
                        self._save_debug_frame(frame, "watchdog_disconnect")
                        stop_reason = "检测到【无法连接到服务器】断线横幅，移交看门狗自动重连"
                        self._log(f"⚠ {stop_reason}")
                        self._set_state("DISCONNECTED", "检测到服务器断线", stop_reason)
                        break

                if stuck_s >= 12.0 and (now - self._last_popup_save_ts) >= 20.0:
                    saved = self._save_debug_frame(frame, f"unknown_{stable_scene}")
                    self._last_popup_save_ts = now
                    if saved:
                        self._log(f"ℹ 停留非战斗画面 {stuck_s:.0f}s，已自动保存诊断截图：{saved.name}")

                if stuck_s >= 60.0:
                    self._save_debug_frame(frame, "stuck_60s_pause")
                    if detect_server_disconnected_banner(frame):
                        stop_reason = "检测到游戏【无法连接到服务器】断线提示超过 60 秒，已安全停止"
                    else:
                        stop_reason = "停留在未知非战斗/弹窗画面超过 60 秒，为防误点已安全停止"
                    self.stats.paused_reason = stop_reason
                    self._log(f"⚠ {stop_reason}")
                    self._set_state("PAUSED", "未知界面超时 · 已安全停止", stop_reason)
                    break

                self._set_state(
                    "WAIT_SCENE",
                    f"等待房间 / 对局 ({stable_scene})",
                    f"已停留 {stuck_s:.0f}s · 如遇特殊弹窗请先确认",
                )
                if not self._sleep(0.45):
                    break

        except Exception as exc:
            stop_reason = f"运行异常: {exc}"
            self._log(f"✗ {stop_reason}")
            self._set_state("ERROR", "运行异常", stop_reason)
        finally:
            if self._match_recorder.is_active:
                self._match_recorder.end_match(reason=stop_reason)
            if self.stats.state not in ("ERROR", "PAUSED", "DONE", "CRASHED", "DISCONNECTED"):
                self._set_state("IDLE", "已停止", stop_reason)
            if self._on_stopped is not None:
                try:
                    self._on_stopped(stop_reason)
                except Exception:
                    pass
