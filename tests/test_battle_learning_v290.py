# -*- coding: utf-8 -*-
"""Unit & integration tests for v2.9.0 online battle learning, indestructible obstacles,
TNT Flight Skill safe escape (wind-immune Q7 fitted physics), and terrain-piercing Ultimate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from tnt_calc.auto_farm import AutoFarmStats
from tnt_calc.ballistic_ai import (
    BTN_FIRE,
    BTN_FLIGHT_SKILL,
    BTN_ULTIMATE_RAGE,
    AngleDialState,
    BallisticTurnConfig,
    BallisticTurnExecutor,
    PowerChargeCalibrator,
    detect_flight_skill_ready,
    plan_ballistic_turn,
)
from tnt_calc.battle_learning import (
    BattleMemoryStore,
    BlockedAngleBand,
    IndestructibleZone,
    ShotOutcomeSnapshot,
    compute_minimap_fingerprint,
    evaluate_previous_shot,
    fingerprint_hamming,
    get_flight_physics_params,
    measure_solid_ratio_at_norm,
    minimap_point_to_norm,
    plan_flight_escape,
)
from tnt_calc.physics import PhysicsParams, landing_x
from tnt_calc.profiles import AppConfig
from tnt_calc.vision import DotCandidate, FrameDetection


def _paint_flight_button(frame: np.ndarray, *, lit: bool) -> None:
    H, W, _ = frame.shape
    cx = int(round(BTN_FLIGHT_SKILL[0] * W))
    cy = int(round(BTN_FLIGHT_SKILL[1] * H))
    r = max(12, int(round(0.022 * W)))
    if lit:
        frame[cy - r : cy + r, cx - r : cx + r] = (180, 215, 245)
        frame[cy - r // 2 : cy + r // 2, cx - r // 2 : cx + r // 2] = (145, 225, 255)
    else:
        frame[cy - r : cy + r, cx - r : cx + r] = (70, 82, 96)


def _paint_battle_info_hp(frame: np.ndarray, *, my_team: str, enemy_hp_frac: float) -> None:
    """Paint synthetic top-right BattleInfo panel matching `detect_battle_info_rows` geometry."""
    from tnt_calc.hud_detectors import _BATTLE_INFO_SLOTS

    H, W, _ = frame.shape
    enemy_team = "blue" if my_team == "red" else "red"
    # Panel cool-steel borders (top, left, right)
    frame[int(0.112 * H) : int(0.120 * H), int(0.815 * W) : int(0.964 * W)] = (58, 92, 128)
    frame[int(0.116 * H) : int(0.285 * H), int(0.814 * W) : int(0.820 * W)] = (58, 92, 128)
    frame[int(0.116 * H) : int(0.285 * H), int(0.958 * W) : int(0.964 * W)] = (58, 92, 128)
    for row_idx, (team, hp) in enumerate(((my_team, 0.90), (enemy_team, enemy_hp_frac))):
        cy = _BATTLE_INFO_SLOTS[row_idx]
        gy1, gy2 = int((cy - 0.012) * H), int((cy + 0.012) * H)
        bx1, bx2 = int(0.827 * W), int(0.844 * W)
        frame[gy1:gy2, bx1:bx2] = (205, 42, 42) if team == "red" else (35, 115, 215)
        hy1, hy2 = int((cy + 0.008) * H), int((cy + 0.020) * H)
        hx1, hx2 = int(0.850 * W), int(0.946 * W)
        frame[hy1:hy2, hx1:hx2] = (30, 35, 42)
        fill_w = int(round((hx2 - hx1) * max(0.0, min(1.0, hp))))
        if fill_w > 0:
            frame[hy1:hy2, hx1 : hx1 + fill_w] = (55, 215, 75)


def test_tnt_flight_physics_matches_all_6_q7_live_flights_and_is_wind_immune():
    """Empirical Q7 TNT Flight Skill physics must be wind-immune (`wind_accel==0`) and fit all 6
    captured live flights across 36°..80° and strong winds (-8.9..+9.5) with RMSE < 0.15 units."""
    p_fly = get_flight_physics_params(12.0)
    assert p_fly.wind_accel == 0.0
    assert p_fly.v_offset == 0.0
    assert p_fly.x_offset == 0.0

    # (dx_units, dy_units, angle_deg, force, strong_wind_eff)
    live_flights = [
        (4.65, +1.02, 75.0, 40.6, -1.2),
        (5.03, -0.58, 56.0, 27.5, +8.6),
        (7.76, +2.65, 36.0, 45.0, +7.6),
        (11.20, -1.44, 40.0, 39.7, +9.5),
        (9.37, -1.39, 40.0, 35.0, -6.4),
        (4.99, +3.18, 80.0, 54.4, -8.9),
    ]
    sq_errs = []
    for dx, dy, ang, force, weff in live_flights:
        r_wind = landing_x(ang, force, dy, weff, p_fly)
        r_zero = landing_x(ang, force, dy, 0.0, p_fly)
        assert r_wind is not None and r_zero is not None
        assert abs(r_wind[0] - r_zero[0]) < 1e-9  # Strictly wind-immune!
        sq_errs.append((r_wind[0] - dx) ** 2)
    rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
    assert rmse < 0.15, f"Flight physics RMSE {rmse:.4f} exceeded 0.15u"

    # Scale consistency check: 10-unit vs 12-unit screen must yield identical fractional screen distance!
    p10 = get_flight_physics_params(10.0)
    r12 = landing_x(45.0, 50.0, 0.0, 0.0, p_fly)
    r10 = landing_x(45.0, 50.0, 0.0, 0.0, p10)
    assert r12 is not None and r10 is not None
    assert abs((r12[0] / 12.0) - (r10[0] / 10.0)) < 1e-3


def test_detect_flight_skill_ready_lit_vs_cooldown():
    f_lit = np.full((720, 1280, 3), 45, dtype=np.uint8)
    _paint_flight_button(f_lit, lit=True)
    ok_lit, score_lit = detect_flight_skill_ready(f_lit)
    assert ok_lit is True and score_lit >= 0.15

    f_cd = np.full((720, 1280, 3), 45, dtype=np.uint8)
    _paint_flight_button(f_cd, lit=False)
    ok_cd, score_cd = detect_flight_skill_ready(f_cd)
    assert ok_cd is False and score_cd < 0.05


def test_indestructible_obstacle_detection_cross_match_memory_and_invisible_angle_blacklist(tmp_path: Path):
    """Verify full online learning loop:
    1. Dig shot yielding 0 enemy damage + intact obstacle pixels -> detects indestructible zone & persists to store.
    2. Map fingerprint tolerates crater edits and recognizes the same map across matches after >=2 confirmations.
    3. Allegedly clean shot yielding 0 enemy damage -> blacklists that angle band at the same firing spot.
    """
    mask = np.zeros((198, 318), dtype=bool)
    mask[135:185, 20:300] = True
    mask[60:136, 145:175] = True  # Indestructible steel tower in center!

    det = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=132.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=245.0, y=132.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask,
        terrain_scale=1.0,
        dx=11.3,
        dy=0.0,
        facing=1,
    )
    fp1 = compute_minimap_fingerprint(det)
    assert len(fp1) == 40

    # Blast a small crater elsewhere -> fingerprint still matches within Hamming <= 22!
    mask_crater = mask.copy()
    mask_crater[135:148, 210:226] = False
    det_crater = FrameDetection(
        self_dot=det.self_dot,
        enemy_dot=det.enemy_dot,
        box_width=det.box_width,
        box_height=det.box_height,
        viewport_aspect=det.viewport_aspect,
        minimap_bounds=det.minimap_bounds,
        terrain_mask=mask_crater,
        terrain_scale=1.0,
    )
    fp2 = compute_minimap_fingerprint(det_crater)
    assert fingerprint_hamming(fp1, fp2) <= 10

    store_path = tmp_path / "battle_memory.json"
    store = BattleMemoryStore(store_path)

    # Simulate Turn 1 dig shot hitting steel tower (155, 95) -> Turn 2: 0 enemy HP drop & wall intact!
    hit_norm = minimap_point_to_norm((155.0, 95.0), det.minimap_bounds)
    assert hit_norm is not None
    solid_before = measure_solid_ratio_at_norm(det, hit_norm, radius_px=6)
    assert solid_before is not None and solid_before > 0.9

    f_turn2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
    _paint_battle_info_hp(f_turn2, my_team="red", enemy_hp_frac=0.80)
    match_mem: Dict[str, Any] = {}
    snap1 = ShotOutcomeSnapshot(
        turn_idx=1,
        angle_deg=48.0,
        force=62.0,
        dx=11.3,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=1,
        was_dig_shot=True,
        was_flight=False,
        was_ultimate=False,
        enemy_hp_before=0.220,  # Note: read_enemy_hp_ratio returns bar-region green frac (~0.21..0.25)
        self_xy_norm=minimap_point_to_norm((75.0, 132.0), det.minimap_bounds),
        hit_point_norm=hit_norm,
        hit_patch_solid_ratio=solid_before,
        map_fingerprint=fp1,
    )
    # Match exact scale returned by `read_enemy_hp_ratio` on f_turn2
    from tnt_calc.battle_learning import read_enemy_hp_ratio

    hp_now = read_enemy_hp_ratio(f_turn2, "red")
    assert hp_now is not None and hp_now > 0.05
    snap1.enemy_hp_before = hp_now  # 0 HP drop!

    ev1 = evaluate_previous_shot(
        last_shot=snap1,
        cur_frame=f_turn2,
        cur_det=det,
        match_team="red",
        match_memory=match_mem,
        memory_store=store,
    )
    assert ev1 is not None and ev1.outcome == "indestructible_detected"
    assert len(match_mem["indestructible_zones"]) == 1
    assert store_path.exists()

    # Confirm a 2nd time across matches -> reloads from disk & auto-applies on turn 1!
    ev2 = evaluate_previous_shot(
        last_shot=snap1,
        cur_frame=f_turn2,
        cur_det=det_crater,
        match_team="red",
        match_memory={},
        memory_store=store,
    )
    assert ev2 is not None and ev2.outcome == "indestructible_detected"
    store_reloaded = BattleMemoryStore(store_path)
    confirmed = store_reloaded.get_confirmed_zones(fp2, min_confirmations=2)
    assert len(confirmed) == 1 and confirmed[0].confirmations >= 2

    # Clean shot with 0 enemy damage -> blacklists angle band & shifts planner away from that angle!
    snap_clean = ShotOutcomeSnapshot(
        turn_idx=2,
        angle_deg=50.0,
        force=55.0,
        dx=11.3,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=1,
        was_dig_shot=False,
        was_flight=False,
        was_ultimate=False,
        enemy_hp_before=hp_now,
        self_xy_norm=minimap_point_to_norm((75.0, 132.0), det.minimap_bounds),
        hit_point_norm=None,
        hit_patch_solid_ratio=None,
        map_fingerprint=fp1,
    )
    mem_b: Dict[str, Any] = {}
    ev_clean = evaluate_previous_shot(
        last_shot=snap_clean,
        cur_frame=f_turn2,
        cur_det=det,
        match_team="red",
        match_memory=mem_b,
    )
    assert ev_clean is not None and ev_clean.outcome == "invisible_obstacle"
    bands = mem_b["blocked_angle_bands"]
    assert len(bands) == 1
    # Verify planner avoids blacklisted 50° band on open sky!
    det_open = FrameDetection(
        self_dot=det.self_dot,
        enemy_dot=det.enemy_dot,
        box_width=det.box_width,
        box_height=det.box_height,
        viewport_aspect=det.viewport_aspect,
        minimap_bounds=det.minimap_bounds,
        terrain_mask=np.zeros((198, 318), dtype=bool),
        terrain_scale=1.0,
        dx=11.3,
        dy=0.0,
        facing=1,
    )
    dial = AngleDialState(facing="right", angle_deg=50.0, sector_min_deg=35.0, sector_max_deg=72.0, confidence=1.0)
    plan_avoid = plan_ballistic_turn(
        dx=11.3,
        dy=0.0,
        wind_eff=0.0,
        dial=dial,
        params=PhysicsParams(),
        det=det_open,
        blocked_angle_bands=bands,
        facing_sign=1,
    )
    assert plan_avoid is not None
    assert abs(plan_avoid.target_angle_deg - 50) > 4


def test_flight_escape_relocates_over_indestructible_wall_respects_1_turn_cd_and_refuses_cliffs():
    """1. Trapped behind an indestructible wall with safe plateau ahead -> activates TNT Flight Skill
          (`BTN_FLIGHT_SKILL`, no attack props!), launches cleanly, and ends turn.
       2. Next turn (`+1`): 1-turn cooldown prevents flying again even if button looks lit.
       3. Abyss/cliff-only map: `plan_flight_escape` returns `None` (NEVER suicides off map!).
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    params = PhysicsParams()
    # Map: self at (68, 144) in a pocket; tall indestructible wall at x=98..118 rising to y=48..192.
    # Under strong tailwind (`+6.0`), all [25°..76°] attack shots require lower force & arc right into
    # the wall; wind-immune TNT Flight at 75°/58力 soars cleanly over y=48 onto the wide flat right deck!
    mask = np.zeros((198, 318), dtype=bool)
    mask[148:192, 30:100] = True     # Left pocket ground
    mask[48:192, 98:118] = True      # Tall indestructible wall blocking attack shots (cleared by wind-immune 75° flight!)
    mask[148:192, 118:285] = True    # Wide safe plateau on right side!

    det = FrameDetection(
        self_dot=DotCandidate(x=68.0, y=144.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=248.0, y=144.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask,
        terrain_scale=1.0,
        dx=12.0,
        dy=0.0,
        facing=1,
        wind_dir=1,
        wind_mag=6.0,
        pass_visible=True,
    )
    # Mark upper + lower face of the steel wall as confirmed indestructible!
    wall_zones = [
        IndestructibleZone(
            nx=minimap_point_to_norm((104.0, 62.0), det.minimap_bounds)[0],  # type: ignore[index]
            ny=minimap_point_to_norm((104.0, 62.0), det.minimap_bounds)[1],  # type: ignore[index]
            radius=0.18,
            confirmations=2,
        ),
        IndestructibleZone(
            nx=minimap_point_to_norm((104.0, 128.0), det.minimap_bounds)[0],  # type: ignore[index]
            ny=minimap_point_to_norm((104.0, 128.0), det.minimap_bounds)[1],  # type: ignore[index]
            radius=0.18,
            confirmations=2,
        ),
    ]

    class _FlightSimDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__(stamina=240)
            self.facing = "right"
            self.sector_min_deg = 25.0
            self.sector_max_deg = 76.0
            self.angle_deg = 45.0
            self.rage_ready = False
            self.flight_lit = True
            self.flight_taps = 0

        def capture_frame(self) -> np.ndarray:
            f = super().capture_frame()
            _paint_flight_button(f, lit=self.flight_lit)
            return f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            if abs(rx - BTN_FLIGHT_SKILL[0]) < 0.03 and abs(ry - BTN_FLIGHT_SKILL[1]) < 0.04:
                self.flight_taps += 1
                self.flight_lit = False
                return (True, (int(rx * 1920), int(ry * 1080)))
            return super().tap_norm(rx, ry)

    sim = _FlightSimDriver()
    match_mem: Dict[str, Any] = {"indestructible_zones": wall_zones}
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(
            use_all_in_props=True,
            use_ultimate=False,
            allow_slope_walk=False,
            allow_flight_escape=True,
            step_delay_s=0.01,
        ),
    )
    rep1 = ex.execute_turn(sim.capture_frame(), det, match_team="red", match_memory=match_mem)
    assert rep1.fired is True
    assert rep1.flight_used is True
    assert sim.flight_taps == 1
    assert sim.props_tapped == []  # Never wastes attack props on a flight turn!
    assert match_mem["last_flight_turn"] == 1

    # Next turn (turn 2 = 1-turn cooldown!): must NOT tap flight even if button UI appears lit!
    sim.flight_lit = True
    rep2 = ex.execute_turn(sim.capture_frame(), det, match_team="red", match_memory=match_mem)
    assert rep2.flight_used is False
    assert sim.flight_taps == 1  # Strictly obeyed 1-turn cooldown!

    # Cliff/abyss safety test: map with NO safe landing pad anywhere (only tiny launch island & abyss)
    mask_abyss = np.zeros((198, 318), dtype=bool)
    mask_abyss[148:190, 52:76] = True
    det_abyss = FrameDetection(
        self_dot=det.self_dot,
        enemy_dot=det.enemy_dot,
        box_width=det.box_width,
        box_height=det.box_height,
        viewport_aspect=det.viewport_aspect,
        minimap_bounds=det.minimap_bounds,
        terrain_mask=mask_abyss,
        terrain_scale=1.0,
        dx=12.0,
        dy=0.0,
        facing=1,
    )
    esc_none = plan_flight_escape(
        det=det_abyss,
        wind_eff=0.0,
        a_lo=25,
        a_hi=75,
        req_facing_sign=1,
        attack_params=params,
    )
    assert esc_none is None


def test_piercing_ultimate_toggle_fires_ult_directly_through_obstacle_and_ui_exposes_controls(monkeypatch):
    """When `ult_pierces_terrain=True` and Rage is full, AI fires Ultimate directly even through cover
    (without spending a turn on 22 or Flight); when `False` (default), holds Ultimate and uses 22 first."""
    from PySide6.QtWidgets import QApplication
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver
    from tnt_calc.ui.battle_ai_panel import BattleAiPanel

    params = PhysicsParams()
    mask = np.zeros((198, 318), dtype=bool)
    mask[145:190, 20:300] = True
    mask[45:146, 130:155] = True  # Thick wall blocking all [25..55] shots

    det = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=142.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=245.0, y=142.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask,
        terrain_scale=1.0,
        dx=11.3,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )

    sim = _SimulatedBallisticBattleDriver(stamina=240)
    sim.facing = "right"
    sim.sector_min_deg, sim.sector_max_deg, sim.angle_deg = 25.0, 55.0, 40.0
    sim.rage_ready = True
    ex_pierce = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(
            use_ultimate=True,
            ult_pierces_terrain=True,
            allow_slope_walk=False,
            allow_flight_escape=True,
            step_delay_s=0.01,
        ),
    )
    rep = ex_pierce.execute_turn(sim.capture_frame(), det, match_team="red")
    assert rep.fired is True
    assert rep.ultimate_used is True
    assert rep.flight_used is False
    assert rep.props_used == []

    # UI panel controls & stats counter check
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    panel = BattleAiPanel(AppConfig())
    assert panel.chk_flight_escape.isChecked() is True
    assert panel.chk_ult_pierce.isChecked() is False
    panel.chk_ult_pierce.setChecked(True)
    ccfg = panel.build_combat_config()
    pcfg = panel.build_pipeline_config()
    assert ccfg.ballistic_allow_flight_escape is True
    assert ccfg.ballistic_ult_pierces_terrain is True
    assert pcfg.ballistic_allow_flight_escape is True
    assert pcfg.ballistic_ult_pierces_terrain is True
    panel._apply_stats(AutoFarmStats(matches_completed=3, ballistic_shots=10, ballistic_hits=8, ballistic_evaluated=9, flight_escapes=1))
    assert "命中 8/9" in panel.lbl_counters.text()
    assert "飞行换位 1" in panel.lbl_counters.text()
    panel.close()
    app.processEvents()


def _paint_synthetic_dial_with_center_digits(
    frame: np.ndarray,
    *,
    facing: str,
    dial_angle_deg: float,
    sector_min_deg: float,
    sector_max_deg: float,
) -> None:
    """Paint a realistic Angle Dial supporting `> 90°` sectors + white-on-black center digits for testing."""
    from tnt_calc.ballistic_ai import DIAL_CENTER_XY, _DIAL_DIGIT_TEMPLATES

    H, W, _ = frame.shape
    cx, cy = DIAL_CENTER_XY[0] * W, DIAL_CENTER_XY[1] * H
    yy, xx = np.mgrid[0:H, 0:W]
    dx = xx - cx
    dy = cy - yy
    rad = np.sqrt(dx * dx + dy * dy)
    phi = np.degrees(np.arctan2(dy, dx))
    phi = np.where(phi < -90.0, phi + 360.0, phi)

    # Dark dial disc
    disc = rad <= 0.160 * H
    frame[disc] = (34, 48, 62)

    # Continuous red wedge across 12 o'clock (exact TNT convention!)
    if facing == "right":
        p_lo, p_hi = sector_min_deg, sector_max_deg
        phi_ray = dial_angle_deg
    else:
        p_lo, p_hi = 180.0 - sector_max_deg, 180.0 - sector_min_deg
        phi_ray = 180.0 - dial_angle_deg

    wedge = (rad >= 0.036 * H) & (rad <= 0.155 * H) & (phi >= p_lo) & (phi <= p_hi)
    frame[wedge] = (210, 38, 36)

    # White dotted aiming ray along `phi_ray`
    ray_r = math.radians(phi_ray)
    for k in range(4, 15):
        rr = (0.038 + k * 0.008) * H
        px = int(round(cx + rr * math.cos(ray_r)))
        py = int(round(cy - rr * math.sin(ray_r)))
        frame[max(0, py - 3) : min(H, py + 4), max(0, px - 3) : min(W, px + 4)] = (248, 248, 248)

    # Paint crisp center integer digits with black outline using `_DIAL_DIGIT_TEMPLATES`
    num_str = str(int(round(dial_angle_deg)))
    is_neg = num_str.startswith("-")
    digits = num_str[1:] if is_neg else num_str
    gh = max(14, int(round(0.019 * H)))
    gap = max(2, int(round(gh * 0.14)))
    minus_w = max(7, int(round(gh * 0.55))) if is_neg else 0
    gws = [max(4, int(round(gh * _DIAL_DIGIT_TEMPLATES[ch][1]))) for ch in digits]
    total_w = minus_w + (gap if is_neg else 0) + sum(gws) + max(0, len(digits) - 1) * gap
    cur_x = int(round(cx - total_w * 0.5))
    top_y = int(round(cy - gh * 0.5))
    # Dark backing box around digits
    frame[max(0, top_y - 4) : min(H, top_y + gh + 4), max(0, cur_x - 4) : min(W, cur_x + total_w + 4)] = (18, 20, 24)
    if is_neg:
        my0 = top_y + gh // 2 - 1
        frame[my0 : my0 + 3, cur_x : cur_x + minus_w] = (245, 245, 245)
        cur_x += minus_w + gap
    for ch, gw in zip(digits, gws):
        tpl, _ = _DIAL_DIGIT_TEMPLATES[ch]
        ys = np.clip(np.round(np.linspace(0, 11, gh)).astype(int), 0, 11)
        xs = np.clip(np.round(np.linspace(0, 7, gw)).astype(int), 0, 7)
        bmp = tpl[np.ix_(ys, xs)]
        patch = frame[top_y : top_y + gh, cur_x : cur_x + gw]
        patch[bmp] = (245, 245, 245)
        cur_x += gw + gap


def test_over_90_angle_dial_ocr_disambiguation_and_reverse_facing_physics_equivalence():
    """Verify v2.9.1 >90° Angle Dial OCR disambiguation (`106°` right vs `112°` left) AND exact
    physical equivalence of reverse-facing (`反身倒挂`: `100°` reverse == `80°` forward!)."""
    from tnt_calc.ballistic_ai import (
        _resolve_forward_angle_bounds,
        _resolve_reverse_world_angle_bounds,
        plan_reverse_ballistic_turn,
        read_angle_dial_state,
        read_dial_center_number,
    )
    from tnt_calc.physics import solve_force_for_angle

    # 1. Right-facing dial pitched past vertical at 106° (ray sits LEFT of 12 o'clock!)
    f_r106 = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    _paint_synthetic_dial_with_center_digits(f_r106, facing="right", dial_angle_deg=106.0, sector_min_deg=74.0, sector_max_deg=107.0)
    assert read_dial_center_number(f_r106) == 106
    d_r106 = read_angle_dial_state(f_r106)
    assert d_r106.facing == "right"
    assert d_r106.angle_deg is not None and abs(d_r106.angle_deg - 106.0) <= 1.2
    assert d_r106.sector_min_deg is not None and abs(d_r106.sector_min_deg - 74.0) <= 2.0
    assert d_r106.sector_max_deg is not None and abs(d_r106.sector_max_deg - 107.0) <= 2.0
    fwd_r106 = _resolve_forward_angle_bounds(d_r106)
    assert fwd_r106 is not None and 74 <= fwd_r106[0] <= 76 and fwd_r106[1] == 86

    # 2. Left-facing dial pitched completely past vertical [96°..118°] at 112° (ray sits RIGHT of 12 o'clock!)
    f_l112 = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    _paint_synthetic_dial_with_center_digits(f_l112, facing="left", dial_angle_deg=112.0, sector_min_deg=96.0, sector_max_deg=118.0)
    assert read_dial_center_number(f_l112) == 112
    d_l112 = read_angle_dial_state(f_l112)
    assert d_l112.facing == "left"
    assert d_l112.angle_deg is not None and abs(d_l112.angle_deg - 112.0) <= 1.2
    assert _resolve_forward_angle_bounds(d_l112) is None  # Cannot fire forward when sector_min > 88.5°!
    rev_b = _resolve_reverse_world_angle_bounds(d_l112)
    assert rev_b is not None and 60 <= rev_b[0] <= 65 and 80 <= rev_b[1] <= 85

    # 3. Reverse-facing physical equivalence: 100° back-facing == 80° forward under non-zero wind!
    params = PhysicsParams()
    d_back_100 = AngleDialState(facing="left", angle_deg=100.0, sector_min_deg=99.2, sector_max_deg=100.8, confidence=1.0)
    rplan = plan_reverse_ballistic_turn(
        dx=6.8,
        dy=1.2,
        wind_eff=-3.5,
        dial=d_back_100,
        params=params,
        det=None,
        facing_sign=1,
    )
    assert rplan is not None
    assert rplan.use_reverse_facing is True
    assert rplan.target_angle_deg == 80
    assert rplan.target_dial_deg == 100
    fwd_sol = solve_force_for_angle(6.8, 1.2, -3.5, 80.0, params)
    assert fwd_sol is not None
    assert abs(rplan.target_force - fwd_sol.force) <= 0.15


def test_reverse_facing_execution_direct_back_facing_and_downhill_flip_probe():
    """End-to-end closed-loop reverse-facing (`反身倒挂`) tests:
    A. Already facing away (`left`, enemy on `right`) with `> 90°` sector `[86°..118°]` -> keeps back-facing
       with 0 facing flips, servos Angle Dial past 90° to `180 - target_world`, and lands on enemy!
    B. Facing enemy (`right`) on a steep downhill slope `[5°..31°]` blocked by a hill, where turning left
       flips slope to `[86°..118°]` -> probes back-facing ONCE, discovers clean `反身倒挂` over the hill,
       stays left, servos to `> 90°`, and hits enemy cleanly!
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    params = PhysicsParams()

    class _ReverseDialSimDriver(_SimulatedBallisticBattleDriver):
        def __init__(self, *, init_facing: str, right_sector: Tuple[float, float], left_sector: Tuple[float, float], init_ang: float) -> None:
            super().__init__(stamina=240)
            self.facing = init_facing
            self.right_sector = right_sector
            self.left_sector = left_sector
            self.sector_min_deg, self.sector_max_deg = right_sector if init_facing == "right" else left_sector
            self.angle_deg = init_ang
            self.rage_ready = False
            self.turn_flips = 0

        def capture_frame(self) -> np.ndarray:
            f = super().capture_frame()
            _paint_synthetic_dial_with_center_digits(
                f,
                facing=self.facing,
                dial_angle_deg=self.angle_deg,
                sector_min_deg=self.sector_min_deg,
                sector_max_deg=self.sector_max_deg,
            )
            return f

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            from tnt_calc.ballistic_ai import BTN_FACE_LEFT, BTN_FACE_RIGHT

            prev_f = self.facing
            ok, pt = super().touch_hold_norm(rx, ry, duration_ms=duration_ms)
            if abs(rx - BTN_FACE_RIGHT[0]) < 0.03 and abs(ry - BTN_FACE_RIGHT[1]) < 0.03:
                if prev_f != "right":
                    self.turn_flips += 1
                self.sector_min_deg, self.sector_max_deg = self.right_sector
                self.angle_deg = float(np.clip(self.angle_deg, self.sector_min_deg, self.sector_max_deg))
            elif abs(rx - BTN_FACE_LEFT[0]) < 0.03 and abs(ry - BTN_FACE_LEFT[1]) < 0.03:
                if prev_f != "left":
                    self.turn_flips += 1
                self.sector_min_deg, self.sector_max_deg = self.left_sector
                self.angle_deg = float(np.clip(self.angle_deg, self.sector_min_deg, self.sector_max_deg))
            return (ok, pt)

    # Scenario A: already facing left (away from right-side enemy), left sector [88°..118°]
    det_open = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=185.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=np.zeros((198, 318), dtype=bool),
        terrain_scale=1.0,
        dx=7.3,
        dy=0.0,
        facing=1,
        wind_dir=1,
        wind_mag=2.0,
        pass_visible=True,
    )
    sim_a = _ReverseDialSimDriver(init_facing="left", right_sector=(5.0, 31.0), left_sector=(88.0, 118.0), init_ang=112.0)
    ex_a = BallisticTurnExecutor(
        driver=sim_a,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_ultimate=False, allow_slope_walk=False, allow_flight_escape=False, step_delay_s=0.01),
    )
    rep_a = ex_a.execute_turn(sim_a.capture_frame(), det_open, match_team="red")
    assert rep_a.fired is True
    assert rep_a.reverse_facing is True
    assert sim_a.facing == "left"
    assert sim_a.turn_flips == 0  # ZERO wasted turns!
    assert sim_a.angle_deg > 92.0  # Servoed past 90°!
    assert rep_a.achieved_angle_deg is not None
    assert abs(rep_a.achieved_angle_deg - (180.0 - sim_a.angle_deg)) <= 1.2
    hit_a = landing_x(rep_a.achieved_angle_deg, rep_a.planned_force or 0.0, 0.0, 2.0, params)
    assert hit_a is not None and abs(hit_a[0] - 7.3) <= 0.35

    # Scenario B: facing enemy right on steep downhill slope [5°..31°], hill blocks low shots ->
    # probe flips left ONCE to [88°..118°], unlocks clean reverse high-lob over the hill!
    mask_hill = np.zeros((198, 318), dtype=bool)
    mask_hill[145:192, 20:290] = True
    mask_hill[95:146, 120:145] = True  # Mid-height hill blocking all [5°..31°] low shots, cleared by 65°..82° lob!
    det_hill = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=185.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_hill,
        terrain_scale=1.0,
        dx=7.3,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )
    sim_b = _ReverseDialSimDriver(init_facing="right", right_sector=(5.0, 31.0), left_sector=(88.0, 118.0), init_ang=22.0)
    ex_b = BallisticTurnExecutor(
        driver=sim_b,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_ultimate=False, allow_slope_walk=False, allow_flight_escape=False, step_delay_s=0.01),
    )
    rep_b = ex_b.execute_turn(sim_b.capture_frame(), det_hill, match_team="red")
    assert rep_b.fired is True
    assert rep_b.reverse_facing is True
    assert sim_b.facing == "left"
    assert sim_b.turn_flips == 1
    assert sim_b.angle_deg > 92.0
    assert rep_b.telemetry["plan"]["is_dig_shot"] is False


def test_flight_escape_v291_refuses_high_ground_breakable_cover_and_steep_shoulder_while_escaping_deep_pit():
    """Verify v2.9.1 flight trigger & landing-pad safety hardening:
    1. High ground (`dy=-0.6`) behind ordinary breakable cover -> MUST NOT fly (attack/22 instead!).
    2. Steep cliff shoulder landing pad (~42° slope) -> `_trace_flight_landing` strictly REJECTS it!
    3. Deep narrow pit (`dy=+6.2`) with 2px closing-artifact bridge at pit mouth -> `pit_escape=True`
       clears the pit mouth and lands safely on the flat high plateau!
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver
    from tnt_calc.battle_learning import _trace_flight_landing

    params = PhysicsParams()

    # 1. High ground (`dy=-0.6`) with ordinary breakable cover (not indestructible) -> NO flight!
    mask_hi = np.zeros((198, 318), dtype=bool)
    mask_hi[110:192, 30:290] = True
    mask_hi[45:112, 125:165] = True  # Thick ordinary breakable cover (~2.7u)
    det_hi = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=106.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=220.0, y=115.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_hi,
        terrain_scale=1.0,
        dx=9.6,
        dy=-0.6,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )
    sim_hi = _SimulatedBallisticBattleDriver(stamina=240)
    sim_hi.facing = "right"
    sim_hi.sector_min_deg, sim_hi.sector_max_deg, sim_hi.angle_deg = 30.0, 62.0, 42.0
    sim_hi.rage_ready = False

    orig_cap = sim_hi.capture_frame

    def _cap_with_flight() -> np.ndarray:
        f = orig_cap()
        _paint_flight_button(f, lit=True)
        return f

    sim_hi.capture_frame = _cap_with_flight  # type: ignore[method-assign]
    ex_hi = BallisticTurnExecutor(
        driver=sim_hi,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_ultimate=False, allow_slope_walk=False, allow_flight_escape=True, step_delay_s=0.01),
    )
    rep_hi = ex_hi.execute_turn(sim_hi.capture_frame(), det_hi, match_team="red")
    assert rep_hi.fired is True
    assert rep_hi.flight_used is False  # Stays on high ground and digs/attacks!

    # 2. Steep ~45° shoulder slope landing pad -> REJECTED by slope flatness guard!
    mask_slope = np.zeros((198, 318), dtype=bool)
    mask_slope[148:192, 40:95] = True  # Launch pad
    for x_col in range(110, 220):
        surf_y = min(190, 90 + (x_col - 110))  # 45° sheer cliff slope!
        mask_slope[surf_y:192, x_col] = True
    det_slope = FrameDetection(
        self_dot=DotCandidate(x=68.0, y=144.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=248.0, y=144.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_slope,
        terrain_scale=1.0,
        dx=12.0,
        dy=0.0,
        facing=1,
    )
    fp = get_flight_physics_params(12.0)
    slope_hits = [
        _trace_flight_landing(det_slope, angle_deg=float(a), force=float(f), facing_sign=1, flight_params=fp, ppu_x=15.0, ppu_y=15.0)
        for a in range(35, 76, 5)
        for f in (26, 32, 38, 44, 50)
    ]
    assert all(h is None for h in slope_hits)

    # 3. Deep pit with thin closing-artifact bridge at pit mouth (`t > 0.28s`, `rise_u ≈ 2.2`):
    #    - `pit_escape=False` rejects it (`None`);
    #    - `pit_escape=True` clears the thin pit-mouth artifact onto the flat high plateau;
    #    - A genuinely thick solid roof (`>= 4` climb samples) is STILL rejected even with `pit_escape=True`!
    mask_pit = np.zeros((198, 318), dtype=bool)
    mask_pit[165:192, 55:115] = True   # Deep pit floor
    mask_pit[118:131, 70:120] = True   # Thin pit-mouth bridge (`rise_u ≈ 2.0..2.8`, 1-2 climb samples)
    mask_pit[110:192, 130:275] = True  # Wide flat safe high plateau!
    det_pit = FrameDetection(
        self_dot=DotCandidate(x=80.0, y=161.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=245.0, y=106.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_pit,
        terrain_scale=1.0,
        dx=11.0,
        dy=+3.7,
        facing=1,
    )
    esc_no_grace = plan_flight_escape(
        det=det_pit, wind_eff=0.0, a_lo=62, a_hi=74, req_facing_sign=1, attack_params=params, pit_escape=False
    )
    esc_with_grace = plan_flight_escape(
        det=det_pit, wind_eff=0.0, a_lo=62, a_hi=74, req_facing_sign=1, attack_params=params, pit_escape=True, allow_elev_escape=True
    )
    assert esc_no_grace is None
    assert esc_with_grace is not None
    assert esc_with_grace.land_xy_orig[0] >= 135.0
    assert esc_with_grace.land_xy_orig[1] <= 115.0

    # Genuine thick solid overhead roof MUST still be rejected even with `pit_escape=True`!
    mask_roof = mask_pit.copy()
    mask_roof[70:136, 60:128] = True
    det_roof = FrameDetection(
        self_dot=det_pit.self_dot,
        enemy_dot=det_pit.enemy_dot,
        box_width=det_pit.box_width,
        box_height=det_pit.box_height,
        viewport_aspect=det_pit.viewport_aspect,
        minimap_bounds=det_pit.minimap_bounds,
        terrain_mask=mask_roof,
        terrain_scale=1.0,
        dx=11.0,
        dy=+3.7,
        facing=1,
    )
    assert plan_flight_escape(
        det=det_roof, wind_eff=0.0, a_lo=62, a_hi=74, req_facing_sign=1, attack_params=params, pit_escape=True, allow_elev_escape=True
    ) is None


def _paint_top_hud_bars(frame: np.ndarray, *, blue_frac: float, red_frac: float) -> None:
    """Paint synthetic Top-Center 1v1/2v2 HUD HP bars matching TNT Q7 layout."""
    H, W, _ = frame.shape
    y1, y2 = int(round(0.0535 * H)), int(round(0.0615 * H))
    ay1, ay2 = int(round(0.0420 * H)), int(round(0.0500 * H))
    for frac, (x1f, x2f) in ((blue_frac, (0.330, 0.422)), (red_frac, (0.606, 0.698))):
        x1, x2 = int(round(x1f * W)), int(round(x2f * W))
        frame[ay1:ay2, x1:x2] = (52, 86, 118)  # Translucent slate-blue nameplate above bar
        frame[y1:y2, x1:x2] = (46, 56, 68)     # Empty dark bar track
        fw = int(round((x2 - x1) * max(0.0, min(1.0, frac))))
        if fw > 0:
            frame[y1:y2, x1 : x1 + fw] = (45, 220, 88)


def test_top_hud_hp_reader_and_enemy_heal_guard_v2100():
    """Verify v2.10.0 Top-Center dual-team HP reader + enemy-heal non-blacklist guard."""
    from tnt_calc.battle_learning import read_enemy_hp_ratio, read_top_hud_hp_ratios

    # Uniform/non-HUD frames must cleanly return None (so BattleInfo fallback works!)
    assert read_top_hud_hp_ratios(np.full((720, 1280, 3), 40, dtype=np.uint8)) is None
    assert read_top_hud_hp_ratios(np.full((720, 1280, 3), (45, 220, 88), dtype=np.uint8)) is None

    # Real Top-HUD bars: blue on left, red on right
    f1 = np.full((720, 1280, 3), 55, dtype=np.uint8)
    _paint_top_hud_bars(f1, blue_frac=0.88, red_frac=0.92)
    bars1 = read_top_hud_hp_ratios(f1)
    assert bars1 is not None
    assert abs(bars1[0] - 0.88) <= 0.03 and abs(bars1[1] - 0.92) <= 0.03
    assert abs((read_enemy_hp_ratio(f1, "blue") or 0.0) - 0.92) <= 0.03
    assert abs((read_enemy_hp_ratio(f1, "red") or 0.0) - 0.88) <= 0.03

    # Enemy HP drop -> confirmed hit!
    f2 = np.full((720, 1280, 3), 55, dtype=np.uint8)
    _paint_top_hud_bars(f2, blue_frac=0.88, red_frac=0.54)
    det_dummy = FrameDetection(
        self_dot=DotCandidate(x=80.0, y=140.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=200.0, y=140.0, score=9.0, ring_ratio=1.0),
        minimap_bounds=(10, 2, 308, 194),
    )
    snap = ShotOutcomeSnapshot(
        turn_idx=1,
        angle_deg=74.0,
        force=60.0,
        dx=8.0,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=1,
        was_dig_shot=False,
        was_flight=False,
        was_ultimate=False,
        enemy_hp_before=read_enemy_hp_ratio(f1, "blue"),
        self_xy_norm=(0.25, 0.72),
        hit_point_norm=None,
        hit_patch_solid_ratio=None,
        map_fingerprint="0" * 40,
    )
    mem_hit: Dict[str, Any] = {}
    ev_hit = evaluate_previous_shot(last_shot=snap, cur_frame=f2, cur_det=det_dummy, match_team="blue", match_memory=mem_hit)
    assert ev_hit is not None and ev_hit.outcome == "hit" and ev_hit.hp_drop >= 0.30

    # Enemy heals (+20% HP via Medkit) -> MUST return `enemy_healed` and NEVER blacklist angle!
    f_heal = np.full((720, 1280, 3), 55, dtype=np.uint8)
    _paint_top_hud_bars(f_heal, blue_frac=0.88, red_frac=0.75)
    snap_heal = ShotOutcomeSnapshot(
        turn_idx=2,
        angle_deg=74.0,
        force=60.0,
        dx=8.0,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=1,
        was_dig_shot=False,
        was_flight=False,
        was_ultimate=False,
        enemy_hp_before=read_enemy_hp_ratio(f2, "blue"),
        self_xy_norm=(0.25, 0.72),
        hit_point_norm=None,
        hit_patch_solid_ratio=None,
        map_fingerprint="0" * 40,
    )
    mem_heal: Dict[str, Any] = {}
    ev_heal = evaluate_previous_shot(last_shot=snap_heal, cur_frame=f_heal, cur_det=det_dummy, match_team="blue", match_memory=mem_heal)
    assert ev_heal is not None and ev_heal.outcome == "enemy_healed"
    assert not mem_heal.get("blocked_angle_bands")


def test_digit_9_and_91_left_disambiguation_and_reverse_clamp_fallback_v2100():
    """Verify v2.10.0:
    1. Digit `9` OCR (`39`, `59`, `91`) + `91°` left-facing quadrant disambiguation (`phi_ray=89°`).
    2. Reverse-facing servoing clamped `<= 90.5°` NEVER forfeits the turn — flips back to forward & fires!
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver
    from tnt_calc.ballistic_ai import BTN_FACE_LEFT, BTN_FACE_RIGHT, read_angle_dial_state, read_dial_center_number

    # 1. `91°` facing left (phi_ray = 89°, err_l=0 vs err_r=2): MUST read `facing='left', angle≈91°`!
    f_91 = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    _paint_synthetic_dial_with_center_digits(f_91, facing="left", dial_angle_deg=91.0, sector_min_deg=49.0, sector_max_deg=92.0)
    assert read_dial_center_number(f_91) == 91
    d_91 = read_angle_dial_state(f_91)
    assert d_91.facing == "left"
    assert d_91.angle_deg is not None and abs(d_91.angle_deg - 91.0) <= 1.2

    for exp_val in (39, 59, 79):
        f_d = np.full((1080, 1920, 3), 42, dtype=np.uint8)
        _paint_synthetic_dial_with_center_digits(f_d, facing="right", dial_angle_deg=float(exp_val), sector_min_deg=20.0, sector_max_deg=82.0)
        assert read_dial_center_number(f_d) == exp_val

    # 2. Reverse-facing servo clamped at 84° (`<= 90.5°`): MUST flip back to `req_facing="right"` and fire!
    class _ClampedReverseDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__(stamina=240)
            self.facing = "left"
            self.sector_min_deg = 65.0
            self.sector_max_deg = 107.0
            self.angle_deg = 84.0  # Starts at 84° and must servo UP to >90°; mechanical clamp keeps it at 84°!
            self.rage_ready = False
            self.servo_clamped = False

        def capture_frame(self) -> np.ndarray:
            f = super().capture_frame()
            _paint_synthetic_dial_with_center_digits(
                f,
                facing=self.facing,
                dial_angle_deg=self.angle_deg,
                sector_min_deg=self.sector_min_deg,
                sector_max_deg=self.sector_max_deg,
            )
            return f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            if self.facing == "left" and not self.servo_clamped:
                # Simulate unexpected mechanical stop clamping back dial down to 84°!
                self.angle_deg = 84.0
                self.servo_clamped = True
                return (True, (0, 0))
            return super().tap_norm(rx, ry)

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            from tnt_calc.ballistic_ai import BTN_ANGLE_DOWN, BTN_ANGLE_UP

            if self.facing == "left" and (
                (abs(rx - BTN_ANGLE_UP[0]) < 0.03 and abs(ry - BTN_ANGLE_UP[1]) < 0.03)
                or (abs(rx - BTN_ANGLE_DOWN[0]) < 0.03 and abs(ry - BTN_ANGLE_DOWN[1]) < 0.03)
            ):
                self.angle_deg = 84.0
                self.servo_clamped = True
                return (True, (0, 0))
            ok, pt = super().touch_hold_norm(rx, ry, duration_ms=duration_ms)
            if abs(rx - BTN_FACE_RIGHT[0]) < 0.03 and abs(ry - BTN_FACE_RIGHT[1]) < 0.03:
                self.sector_min_deg, self.sector_max_deg = 25.0, 65.0
                self.angle_deg = 45.0
            elif abs(rx - BTN_FACE_LEFT[0]) < 0.03 and abs(ry - BTN_FACE_LEFT[1]) < 0.03:
                self.sector_min_deg, self.sector_max_deg = 65.0, 107.0
            return (ok, pt)

    sim = _ClampedReverseDriver()
    det = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=185.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=np.zeros((198, 318), dtype=bool),
        terrain_scale=1.0,
        dx=7.3,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_ultimate=False, allow_slope_walk=False, allow_flight_escape=False, step_delay_s=0.01),
    )
    rep = ex.execute_turn(sim.capture_frame(), det, match_team="red")
    assert rep.fired is True
    assert rep.reverse_facing is False
    assert sim.facing == "right"


def test_tight_clearance_clean_tier2_and_descending_self_blast_and_oob_cap_v2100():
    """Verify v2.10.0:
    1. Tier-2 `微隙直击`: un-dilated clear trajectory with 1px dilated graze stays `is_dig_shot=False`
       (fires double +43% instead of wasting +2!).
    2. Descending return onto own floating island (`my > sy` after apex) IS caught by `check_trajectory_obstruction`.
    3. Out-of-bounds trajectories cap `solid_distance_units` cleanly (never 4050.85!).
    """
    from tnt_calc.physics import ShotSolution, solve_force_for_angle
    from tnt_calc.vision import check_trajectory_obstruction

    params = PhysicsParams()

    # 1. Narrow 2px-gap window: un-dilated trajectory is 100% clear, 2px-dilated mask grazes 1px -> `微隙直击`!
    mask_gap = np.zeros((198, 318), dtype=bool)
    det_gap = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=195.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_gap,
        terrain_scale=1.0,
        dx=8.0,
        dy=0.0,
        facing=1,
    )
    sol45 = solve_force_for_angle(8.0, 0.0, 0.0, 45.0, params)
    assert sol45 is not None
    base_obs = check_trajectory_obstruction(det_gap, sol45, 8.0, 0.0, 0.0, params, num_points=160)
    # Build a diagonal tight corridor along the ascending 45° arc (`idx=40`): un-dilated 45° clears
    # cleanly with zero solid hit, while 2px dilation grazes 1-3 corner samples (<= 0.40u) -> `微隙直击`!
    px_i, py_i = int(round(base_obs.minimap_points[40][0])), int(round(base_obs.minimap_points[40][1]))
    mask_gap[0 : py_i - 1, px_i] = True
    mask_gap[py_i + 3 : 198, px_i] = True
    dial_45 = AngleDialState(facing="right", angle_deg=45.0, sector_min_deg=42.0, sector_max_deg=48.0, confidence=1.0)
    plan_tight = plan_ballistic_turn(dx=8.0, dy=0.0, wind_eff=0.0, dial=dial_45, params=params, det=det_gap, facing_sign=1)
    assert plan_tight is not None
    assert plan_tight.is_dig_shot is False
    assert plan_tight.tier_tag == "微隙直击"

    # 2. Floating island self-blast check: steep low-power shot descending back through own floor IS blocked!
    mask_isl = np.zeros((198, 318), dtype=bool)
    mask_isl[56:66, 70:110] = True  # Floating yellow diamond right under self_dot (80, 54)!
    det_isl = FrameDetection(
        self_dot=DotCandidate(x=80.0, y=54.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=98.0, y=175.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask_isl,
        terrain_scale=1.0,
        dx=1.2,
        dy=-7.8,
        facing=1,
    )
    sol_drop = solve_force_for_angle(1.2, -7.8, -5.0, 78.0, params)
    assert sol_drop is not None
    obs_drop = check_trajectory_obstruction(det_isl, sol_drop, 1.2, -7.8, -5.0, params, num_points=160)
    assert obs_drop.blocked is True

    # 3. OOB trajectory (exits right/bottom edge) caps `solid_distance_units` cleanly (never 4050.85!)
    sol_oob = ShotSolution("OOB", 20.0, 98.0, 6.0, 4.0, 20.0, 0.2, 0.2)
    obs_oob = check_trajectory_obstruction(det_gap, sol_oob, 8.0, 0.0, 0.0, params, num_points=160)
    assert obs_oob.out_of_bounds is True
    assert obs_oob.solid_distance_units < 60.0


def test_v2120_power_bar_red_bg_immunity_and_calibrator_physical_bounds():
    """Verify v2.12.0 Fix 4:
    1. Red map cloth bleeding through ONLY the lower half of the empty translucent power bar
       (e.g. ChineseKnot 77..84%) never extends `power_mark` past the real full-height crimson fill (76%).
    2. `PowerChargeCalibrator` keeps `offset_ms >= 20ms`, caps single-shot offset steps to `<= 45ms`,
       and rejects `> 6.5` force outlier jumps once warmed up (`samples >= 5`).
    """
    from tnt_calc.match_recorder import _scan_power_bar_patch

    pb = np.full((38, 800, 3), (85, 92, 96), dtype=np.uint8)
    # Real translucent crimson last-shot bar from 0..76% across BOTH upper & lower halves
    fill_end = int(round(0.76 * 799))
    pb[:, : fill_end + 1] = (160, 35, 36)
    # Red ChineseKnot cloth bleeding ONLY through lower half from 77..86% while upper half stays neutral grey
    pb[20:, fill_end + 1 : int(round(0.86 * 799))] = (155, 28, 34)
    pf, pm = _scan_power_bar_patch(pb, strict_red_tick=True)
    assert pf == 0.0
    assert pm is not None and 75.0 <= pm <= 77.0

    # Calibrator physical bounds & outlier immunity
    cal = PowerChargeCalibrator(ms_per_force=51.25, offset_ms=145.0)
    for f_val in (30.0, 45.0, 60.0, 75.0, 50.0):
        cal.observe_actual_force(target_force=f_val, held_ms=int(round(145.0 + 51.25 * f_val)), actual_force=f_val)
    assert cal.samples == 5
    off_before = cal.offset_ms
    # Outlier +7.1 jump (like ChineseKnot 76.6 -> 83.7) must be completely rejected!
    cal.observe_actual_force(target_force=76.6, held_ms=4083, actual_force=83.7)
    assert cal.offset_ms == pytest.approx(off_before)
    # Even repeated +5.0 bias steps cannot push offset_ms below physical floor 20.0ms or jump > 45ms/shot!
    cal.observe_actual_force(target_force=70.0, held_ms=3732, actual_force=75.0)
    assert abs(cal.offset_ms - off_before) <= 45.5
    assert cal.offset_ms >= 20.0
    cal_low = PowerChargeCalibrator(ms_per_force=51.25, offset_ms=50.0)
    for _ in range(5):
        cal_low.observe_actual_force(target_force=70.0, held_ms=3638, actual_force=75.0)
    assert cal_low.offset_ms == pytest.approx(20.0)


def test_v2120_inworld_hp_dedup_offscreen_guard_and_single_phantom_enemy_jump():
    """Verify v2.12.0 Fixes 2 & 3:
    1. Overlapping blue/red in-world HP bars at the exact same character deduplicate to the stronger team.
    2. Off-screen confirmed minimap enemy blocks bogus `inworld_hybrid` dy overwrite & low-score `inworld_both`.
    3. Single-candidate (`len(enemy_list) == 1`) phantom enemy teleport `> 5.5` units is rejected cleanly.
    """
    from tnt_calc.hud_detectors import InWorldHpBar
    from tnt_calc.vision import apply_inworld_hp_fusion

    # 1. Cross-team overlap dedup
    det1 = FrameDetection(
        box_rect=(60.0, 40.0, 260.0, 160.0),
        box_width=200.0,
        box_height=120.0,
        viewport_aspect=16.0 / 9.0,
        blue_dots=[DotCandidate(x=156.0, y=118.0, score=8.5, ring_ratio=1.0)],
        red_dots=[],
    )
    ib_same = InWorldHpBar(team="blue", body_rx=0.48, body_ry=0.59, bar_rx=0.49, bar_ry=0.69, span_ratio=0.95, score=4.3)
    ir_same = InWorldHpBar(team="red", body_rx=0.482, body_ry=0.593, bar_rx=0.492, bar_ry=0.693, span_ratio=0.90, score=3.37)
    d_dedup = apply_inworld_hp_fusion(det1, inworld_blue=ib_same, inworld_red=ir_same, self_team="blue")
    assert d_dedup.inworld_self_norm is not None
    assert d_dedup.inworld_enemy_norm is None
    assert d_dedup.enemy_dot is None  # Did NOT synthesize phantom red dot right on top of self!

    # 2. Off-screen enemy blocks bogus inworld_hybrid dy overwrite
    det2 = FrameDetection(
        box_rect=(136.0, 4.0, 342.0, 126.0),
        box_width=206.0,
        box_height=122.0,
        viewport_aspect=16.0 / 9.0,
        red_dots=[DotCandidate(x=240.0, y=53.0, score=10.3, ring_ratio=1.0)],
        blue_dots=[DotCandidate(x=451.0, y=99.0, score=10.5, ring_ratio=1.0)],
    )
    ir_self = InWorldHpBar(team="red", body_rx=0.50, body_ry=0.40, bar_rx=0.50, bar_ry=0.48, span_ratio=0.95, score=4.2)
    ib_bogus = InWorldHpBar(team="blue", body_rx=0.62, body_ry=0.25, bar_rx=0.62, bar_ry=0.33, span_ratio=0.60, score=3.4)
    d_off = apply_inworld_hp_fusion(det2, inworld_blue=ib_bogus, inworld_red=ir_self, self_team="red")
    assert d_off.inworld_enemy_norm is None
    assert d_off.dy is not None and d_off.dy < -2.0  # Preserved true minimap dy ~ -2.5 instead of +0.80!

    # 3. Single-candidate phantom jump guard
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    ex = BallisticTurnExecutor(
        driver=_SimulatedBallisticBattleDriver(),  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(),
    )
    det_jump = FrameDetection(
        self_dot=DotCandidate(x=100.0, y=120.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=160.0, y=120.0, score=6.8, ring_ratio=0.45),
        blue_dots=[DotCandidate(x=100.0, y=120.0, score=9.5, ring_ratio=1.0)],
        red_dots=[DotCandidate(x=160.0, y=120.0, score=6.8, ring_ratio=0.45)],
        box_width=200.0,
        box_height=112.0,
        dx=3.6,
        dy=0.0,
        facing=1,
    )
    mm_mem = {"last_enemy_xy": (300.0, 120.0), "last_dx": 12.0, "last_facing": 1}
    det_ref = ex._refine_detection_with_match_memory(det_jump, "blue", mm_mem)
    assert det_ref.enemy_dot is None and det_ref.dx is None


def test_v2120_hp_source_guard_dig_ineffective_and_muzzle_wall_band():
    """Verify v2.12.0 Fix 6:
    1. Mismatched HP sources (`battle_info` vs `top_hud`) return `unknown` rather than fake heal/hit.
    2. Two consecutive zero-damage dig turns emit `dig_ineffective` + `BlockedAngleBand`.
    3. Non-ceiling low/mid `invisible_obstacle` (`45°`) blocks downward `[35..52°]` so next turn climbs UP!
    """
    from tnt_calc.battle_learning import ShotOutcomeSnapshot, evaluate_previous_shot

    # Paint a synthetic frame with crisp top-center HUD HP bars (blue=0.80, red=0.90)
    f_hud = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    y1, y2 = int(round(0.0535 * 1080)), int(round(0.0615 * 1080))
    lx1, lx2 = int(round(0.330 * 1920)), int(round(0.422 * 1920))
    rx1, rx2 = int(round(0.606 * 1920)), int(round(0.698 * 1920))
    f_hud[y1:y2, lx1 : lx1 + int((lx2 - lx1) * 0.80)] = (40, 210, 50)
    f_hud[y1:y2, rx1 : rx1 + int((rx2 - rx1) * 0.90)] = (40, 210, 50)

    det_clear = FrameDetection(
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=np.zeros((198, 318), dtype=bool),
        terrain_scale=1.0,
    )

    # 1. Mismatched HP source -> cleanly returns `unknown` (never confuses BattleInfo 0.16 vs TopHUD 0.80!)
    snap_mismatch = ShotOutcomeSnapshot(
        turn_idx=1, angle_deg=45.0, force=50.0, dx=10.0, dy=0.0, wind_eff=0.0, facing_sign=1,
        was_dig_shot=False, was_flight=False, was_ultimate=False,
        enemy_hp_before=0.16, enemy_hp_source="battle_info",
        self_xy_norm=(0.25, 0.50), hit_point_norm=None, hit_patch_solid_ratio=None,
    )
    ev_m = evaluate_previous_shot(last_shot=snap_mismatch, cur_frame=f_hud, cur_det=det_clear, match_team="red", match_memory={})
    assert ev_m is not None and ev_m.outcome == "unknown"

    # 2. Consecutive zero-damage dig turns -> 2nd turn escalates to `dig_ineffective` with BlockedAngleBand
    mem_dig: dict = {}
    snap_dig = ShotOutcomeSnapshot(
        turn_idx=1, angle_deg=73.0, force=85.0, dx=11.5, dy=0.5, wind_eff=0.0, facing_sign=-1,
        was_dig_shot=True, was_flight=False, was_ultimate=False,
        enemy_hp_before=0.80, enemy_hp_source="top_hud",
        self_xy_norm=(0.75, 0.50), hit_point_norm=(0.50, 0.50), hit_patch_solid_ratio=0.30,
    )
    ev1 = evaluate_previous_shot(last_shot=snap_dig, cur_frame=f_hud, cur_det=det_clear, match_team="red", match_memory=mem_dig)
    assert ev1 is not None and ev1.outcome == "unknown" and mem_dig["consec_zero_dmg_digs"] == 1
    ev2 = evaluate_previous_shot(last_shot=snap_dig, cur_frame=f_hud, cur_det=det_clear, match_team="red", match_memory=mem_dig)
    assert ev2 is not None and ev2.outcome == "dig_ineffective" and ev2.new_band is not None
    assert len(mem_dig["blocked_angle_bands"]) == 1

    # 3. Non-ceiling low/mid invisible_obstacle (`45°`) creates upward-biased muzzle-wall band blocking `39°` too!
    mem_muz: dict = {}
    snap_low = ShotOutcomeSnapshot(
        turn_idx=1, angle_deg=45.0, force=50.0, dx=12.0, dy=-2.5, wind_eff=0.0, facing_sign=1,
        was_dig_shot=False, was_flight=False, was_ultimate=False,
        enemy_hp_before=0.80, enemy_hp_source="top_hud",
        self_xy_norm=(0.40, 0.40), hit_point_norm=None, hit_patch_solid_ratio=None,
    )
    ev_low = evaluate_previous_shot(last_shot=snap_low, cur_frame=f_hud, cur_det=det_clear, match_team="red", match_memory=mem_muz)
    assert ev_low is not None and ev_low.outcome == "invisible_obstacle" and ev_low.new_band is not None
    assert ev_low.new_band.matches(39.0, 1, 0.40, 0.40) is True   # Blocks ducking downward into the wall!
    assert ev_low.new_band.matches(45.0, 1, 0.40, 0.40) is True
    assert ev_low.new_band.matches(58.0, 1, 0.40, 0.40) is False  # Leaves higher climb angles open!


def test_v2120_reverse_probe_stuck_facing_and_team_self_heal(monkeypatch):
    """Verify v2.12.0 Fixes 1 & 5:
    1. `_probe_reverse_facing_if_beneficial` never returns stale `req_facing` dial when flip-back fails.
    2. `SniperAutoFarmer._lock_self_team_on_turn` self-heals a stale confidence-3 lock when BattleInfo row0
       and top golden border / viewport box both confirm the opposite team.
    """
    from tnt_calc.auto_farm import AutoFarmConfig, SniperAutoFarmer
    from tnt_calc.hud_detectors import BattleInfoRow
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    # 1. Reverse probe flip-back stuck on `left` must NEVER return stale `dial.facing == 'right'`!
    class _StuckLeftDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__()
            self.right_tries = 0

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 100):
            # Allows turning LEFT (back_facing), ignores RIGHT (simulates slope jam)
            if rx < 0.14:
                self.facing = "left"
                self.angle_deg = 88.0
                self.sector_min_deg = 85.0
                self.sector_max_deg = 92.0  # Unreachable for dx=11.6, dy=7.7 -> triggers flip-back!
            else:
                self.right_tries += 1
            return (True, "ok")

    sim = _StuckLeftDriver()
    sim.facing = "right"
    sim.angle_deg = -5.0
    sim.sector_min_deg = -14.0
    sim.sector_max_deg = 28.0
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(),
        turn_cfg=BallisticTurnConfig(step_delay_s=0.01, use_ultimate=False),
    )
    dial_init = AngleDialState(facing="right", angle_deg=-5.0, sector_min_deg=-14.0, sector_max_deg=28.0, confidence=1.0)
    _, dial_out, plan_out = ex._probe_reverse_facing_if_beneficial(
        sim.capture_frame(),
        FrameDetection(),
        dial_init,
        None,
        dx=11.6,
        dy=7.7,
        wind_eff=-7.6,
        req_facing_sign=1,
        req_facing="right",
        indestructible_zones=(),
        blocked_angle_bands=(),
    )
    assert sim.right_tries == 3
    assert plan_out is None
    assert dial_out.facing == "left"  # Must reflect live facing, NEVER stale "right"!

    # 2. Tier-3 team lock self-healing when stale 'red' contradicts live BattleInfo row0='blue' + viewport box
    farmer = SniperAutoFarmer(driver=None, config=AutoFarmConfig())  # type: ignore[arg-type]
    farmer._match_team = "red"
    farmer._match_team_locked = True
    farmer._match_team_confidence = 3
    monkeypatch.setattr(
        "tnt_calc.auto_farm.detect_battle_info_rows",
        lambda _f: [
            BattleInfoRow(team="blue", ry=0.14, tap_rx=0.89, hp_green_frac=0.9, badge_strength=0.8),
            BattleInfoRow(team="red", ry=0.23, tap_rx=0.89, hp_green_frac=0.6, badge_strength=0.8),
        ],
    )
    monkeypatch.setattr("tnt_calc.auto_farm.detect_active_turn_team_from_top_bar", lambda _f: "blue")
    det_vp = FrameDetection(
        box_rect=(100.0, 4.0, 328.0, 137.0),
        blue_dots=[DotCandidate(x=216.0, y=71.0, score=10.0, ring_ratio=1.0)],
        red_dots=[DotCandidate(x=454.0, y=222.0, score=9.0, ring_ratio=1.0)],
    )
    farmer._lock_self_team_on_turn(np.zeros((1080, 1920, 3), dtype=np.uint8), det_vp)
    assert farmer._match_team == "blue"


def test_v2130_easiest_breach_dig_selection_prefers_thin_single_barrier_and_respects_bands():
    """Verify v2.13.0 easiest-to-breach dig engine:
    1. `check_trajectory_obstruction` accurately reports `first_segment_units`, `max_segment_units`,
       `segment_count`, and `first_hit_dist_units`.
    2. `plan_ballistic_turn` picks the thinnest, easiest-to-punch-through trajectory instead of hammering
       a thick wall (even when cur_angle starts right on the thick wall!).
    3. `dig_candidates` respects `blocked_angle_bands` and pivots away from blacklisted thick angles.
    """
    from tnt_calc.physics import solve_force_for_angle
    from tnt_calc.vision import check_trajectory_obstruction

    params = PhysicsParams()
    mask = np.zeros((198, 318), dtype=bool)
    # Floor
    mask[150:190, 10:308] = True
    # Giant thick rock mountain blocking low/mid angles (y=105..150, x=125..190 -> ~4.3u thick!)
    mask[105:150, 125:190] = True
    # Thin upper spire tip blocking ALL mid/high angles (y=2..105, x=154..160 -> only ~0.45u thin!)
    mask[2:105, 154:160] = True

    det = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=148.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=245.0, y=148.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask,
        terrain_scale=1.0,
        dx=11.33,
        dy=0.0,
        facing=1,
    )

    # Check segment metrics on low angle (thick mountain) vs mid-high angle (thin spire tip)
    sol_low = solve_force_for_angle(11.33, 0.0, 0.0, 32.0, params)
    sol_hi = solve_force_for_angle(11.33, 0.0, 0.0, 56.0, params)
    assert sol_low is not None and sol_hi is not None
    obs_low = check_trajectory_obstruction(det, sol_low, 11.33, 0.0, 0.0, params, num_points=160)
    obs_hi = check_trajectory_obstruction(det, sol_hi, 11.33, 0.0, 0.0, params, num_points=160)
    assert obs_low.blocked and obs_low.segment_count >= 1
    assert obs_low.first_segment_units > 2.2
    assert obs_hi.blocked and obs_hi.segment_count == 1
    assert obs_hi.first_segment_units < 1.0
    assert obs_low.first_hit_dist_units > 2.0

    # Planner starts aimed at 32° (thick mountain belly!) inside [25°..62°] -> MUST pivot up to thin spire tip!
    dial = AngleDialState(facing="right", angle_deg=32.0, sector_min_deg=25.0, sector_max_deg=62.0, confidence=1.0)
    plan = plan_ballistic_turn(dx=11.33, dy=0.0, wind_eff=0.0, dial=dial, params=params, det=det, facing_sign=1)
    assert plan is not None and plan.is_dig_shot is True
    assert plan.target_angle_deg >= 42  # Pivoted to thin spire tip instead of thick mountain belly at 32°!
    assert plan.obstacle_thickness_units <= 0.65

    # Blacklist that chosen dig angle -> `dig_candidates` MUST respect blocked_angle_bands and pivot away!
    self_n = minimap_point_to_norm((75.0, 148.0), det.minimap_bounds)
    assert self_n is not None
    band = BlockedAngleBand(
        angle_deg=float(plan.target_angle_deg),
        half_width_deg=6.5,
        facing_sign=1,
        self_nx=self_n[0],
        self_ny=self_n[1],
        misses=2,
    )
    plan2 = plan_ballistic_turn(
        dx=11.33, dy=0.0, wind_eff=0.0, dial=dial, params=params, det=det, facing_sign=1, blocked_angle_bands=[band]
    )
    assert plan2 is not None
    assert abs(plan2.target_angle_deg - plan.target_angle_deg) >= 6


def test_v2130_probability_gated_onnx_fusion_blocks_confident_sky_classic_fp(monkeypatch):
    """Verify v2.13.0 probability-gated fusion:
    - Confident ONNX open sky (`solid_prob < 0.25`) suppresses noisy classic-mask background false positives.
    - Borderline ONNX thin ropes/platforms (`0.25 <= solid_prob < 0.58`) are still rescued when classic agrees.
    """
    from tnt_calc import minimap_seg, vision

    H, W = 120, 200
    mm = np.full((H, W, 3), (0.45, 0.68, 0.90), dtype=np.float32)  # Blue sky
    mm[90:112, 10:190] = (0.18, 0.14, 0.10)  # Crisp dark ground with sharp sky edge
    bnds = (4, 4, W - 4, H - 4)

    classic = np.zeros((H, W), dtype=bool)
    classic[20:45, 30:70] = True   # Fake noisy cloud in confident open sky
    classic[70:76, 80:140] = True  # Thin rope bridge where ONNX is borderline (p=0.35)

    solid_p = np.full((H, W), 0.05, dtype=np.float32)
    solid_p[90:112, 10:190] = 0.90  # Confident ONNX ground
    solid_p[70:76, 80:140] = 0.35   # Borderline thin rope
    ceil_p = np.zeros((H, W), dtype=np.float32)

    monkeypatch.setattr(vision, "build_terrain_mask", lambda *a, **kw: (classic.copy(), bnds))
    monkeypatch.setattr(minimap_seg, "predict_minimap_probs", lambda *a, **kw: (solid_p, ceil_p))

    fused, _, _, src = vision.build_terrain_and_ceiling_masks(mm, None, [], [], bounds=bnds, use_onnx=True)
    assert src == "onnx_hybrid"
    assert not fused[25:40, 35:65].any()       # Confident-sky classic FP completely blocked!
    assert fused[71:75, 85:135].all()          # Borderline thin rope rescued cleanly!
    assert fused[94:108, 20:180].all()         # Confident ONNX ground intact!


def test_v2130_facing_sync_rescue_prevents_firing_backwards_when_probe_stuck():
    """Verify v2.13.0 facing sync rescue: when reverse probe fails to flip back (`dial.facing != req_facing`),
    `execute_turn` force-flips back before servoing, or switches to a valid reverse plan rather than firing backwards!
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    class _HeavyFlipDriver(_SimulatedBallisticBattleDriver):
        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80):
            # Simulates sticky slope where short right taps (<140ms) fail, but forceful >=150ms sync succeeds!
            if abs(rx - 0.2216) < 0.03 and duration_ms < 140:
                return (True, (425, 860))
            return super().touch_hold_norm(rx, ry, duration_ms=duration_ms)

    sim = _HeavyFlipDriver(stamina=240)
    sim.facing = "left"
    sim.angle_deg = 88.0
    sim.sector_min_deg = 85.0
    sim.sector_max_deg = 92.0  # Stuck on wrong facing (`left`) while enemy is to the RIGHT!
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(step_delay_s=0.01, use_ultimate=False, allow_slope_walk=False),
    )
    det = FrameDetection(
        self_dot=DotCandidate(x=80.0, y=90.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=180.0, y=90.0, score=9.0, ring_ratio=1.0),
        box_width=142.8,
        dx=8.4,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        wind_conf=0.9,
    )
    # Force-flip sync (`155ms >= 140ms`) must turn the character to `right` and fire cleanly!
    rep = ex.execute_turn(sim.capture_frame(), det, match_team="blue")
    assert rep.fired is True
    assert sim.facing == "right"


def test_v2150_dial_ocr_1080p_square_font_and_adb_hold_5600ms_and_ocean_power_bar():
    """Verify v2.15.0 core sensor & actuator fixes:
    1. Area-pooled Angle Dial center OCR reads crisp 1080p square 7-segment digits `93`, `95`, `124`
       accurately (eliminating live 1080p `2->0 / 3->9 / 9->0` misreads that broke `>90°` facing!).
    2. `AdbDriver.touch_hold` allows up to 5600ms (no 5000ms / 94.1 force truncation on 95..99.5 shots!).
    3. `_scan_power_bar_patch` reads translucent crimson fills accurately over bright cyan shark-ocean
       waves (lower half `r-g ~ 44, r-b ~ 28`) while staying immune to red-only lower-edge cloth.
    """
    from tnt_calc.adb_driver import AdbDriver
    from tnt_calc.ballistic_ai import DIAL_CENTER_XY, _DIAL_DIGIT_TEMPLATES, read_dial_center_number
    from tnt_calc.match_recorder import _scan_power_bar_patch

    # 1. Synthetic crisp 1920x1080 dial center rendering for `124`, `95`, `93`
    def _render_1080p_dial_num(num_str: str) -> np.ndarray:
        H, W = 1080, 1920
        frame = np.full((H, W, 3), (45, 55, 65), dtype=np.uint8)
        cx, cy = int(round(DIAL_CENTER_XY[0] * W)), int(round(DIAL_CENTER_XY[1] * H))
        gh = 24
        widths = [8 if ch == "1" else 19 for ch in num_str]
        gap = 5
        tot_w = sum(widths) + gap * (len(widths) - 1)
        x_cur = cx - tot_w // 2
        y0 = cy - gh // 2
        # Dark outline halo behind digits
        frame[y0 - 3 : y0 + gh + 3, x_cur - 4 : x_cur + tot_w + 4] = (18, 22, 28)
        for ch, gw in zip(num_str, widths):
            tpl, _ = _DIAL_DIGIT_TEMPLATES[ch]
            for py in range(gh):
                tr = min(11, int(py * 12 / gh))
                for px in range(gw):
                    tc = min(7, int(px * 8 / gw))
                    if tpl[tr, tc]:
                        frame[y0 + py, x_cur + px] = (242, 244, 246)
            x_cur += gw + gap
        return frame

    for expected in (124, 95, 93, 29, 32, 42, 59):
        assert read_dial_center_number(_render_1080p_dial_num(str(expected))) == expected

    # 2. AdbDriver.touch_hold preserves 5250ms (was previously truncated to 5000ms -> 94.1 force!)
    drv = AdbDriver()
    drv.serial = "emulator-5554"
    sent_args: List[List[str]] = []

    def _fake_run(args, timeout=3.0, text=True):
        sent_args.append(list(args))
        return (0, "", "")

    drv._run = _fake_run  # type: ignore[method-assign]
    assert drv.touch_hold(1680, 910, duration_ms=5250) is True
    assert sent_args and sent_args[0][-1] == "5250"

    # 3. Ocean wave lower-half attenuation inside crimson power bar still reads ~50.0 (not 36!)
    pb = np.full((26, 600, 3), (45, 95, 115), dtype=np.uint8)
    fill_end = int(round(0.50 * 599))
    pb[:13, : fill_end + 1] = (128, 66, 76)   # Upper half strong crimson
    pb[13:, : fill_end + 1] = (116, 71, 87)   # Lower half over bright cyan ocean wave (`r-g=45, r-b=29`)
    pf, pm = _scan_power_bar_patch(pb, strict_red_tick=True)
    assert pf == 0.0
    assert pm is not None and 48.5 <= pm <= 51.5


def test_v2150_temporal_self_dot_teleport_guard_rejects_clock_sparkle():
    """Verify v2.15.0 Fix 5: when no Flight occurred on the previous turn, an impossible >5u 1-turn
    `self_dot` teleport (e.g. Clock map blue rim sparkle when real dot blinked dim) is rejected cleanly.
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    sim = _SimulatedBallisticBattleDriver()
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(),
    )
    mem = {"turn_counter": 5, "last_self_xy": (75.0, 61.0), "last_enemy_xy": (324.0, 181.0), "last_facing": 1, "last_dx": 13.6}

    # Single phantom self_dot jumping 11.8u right to (291, 54) -> must be rejected!
    det_jump = FrameDetection(
        self_dot=DotCandidate(x=291.0, y=54.0, score=7.9, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=324.0, y=181.0, score=7.6, ring_ratio=1.0),
        blue_dots=[DotCandidate(x=291.0, y=54.0, score=7.9, ring_ratio=1.0)],
        red_dots=[DotCandidate(x=324.0, y=181.0, score=7.6, ring_ratio=1.0)],
        box_width=216.0,
        dx=1.85,
        dy=-6.5,
        facing=1,
    )
    refined = ex._refine_detection_with_match_memory(det_jump, "blue", mem)
    assert refined.self_dot is None
    assert refined.dx is None

    # After an actual Flight turn (`last_flight_turn == turn_counter`), large self relocation IS allowed!
    mem_fly = dict(mem, last_flight_turn=5)
    det_fly = FrameDetection(
        self_dot=DotCandidate(x=291.0, y=54.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=324.0, y=181.0, score=9.0, ring_ratio=1.0),
        blue_dots=[DotCandidate(x=291.0, y=54.0, score=9.0, ring_ratio=1.0)],
        red_dots=[DotCandidate(x=324.0, y=181.0, score=9.0, ring_ratio=1.0)],
        box_width=216.0,
        dx=1.85,
        dy=-6.5,
        facing=1,
    )
    refined_fly = ex._refine_detection_with_match_memory(det_fly, "blue", mem_fly)
    assert refined_fly.self_dot is not None
    assert refined_fly.dx == pytest.approx(1.85)


def test_v2150_low_angle_invisible_obstacle_jumps_over_and_all_banned_promotes_dig():
    """Verify v2.15.0 Fix 6:
    1. Low-angle (`25°`) invisible obstacle miss bans upward `[17°..41°]` (not stopping at `32°`!),
       and a 2nd low miss expands up to `58°` so the AI jumps straight to High Lob instead of climbing +8°/turn.
    2. When even the winning clean angle hits an active blacklist band with >=2 misses from this spot,
       `plan_ballistic_turn` promotes to dig mode (`is_dig_shot=True`) to blast through unsegmented barriers.
    """
    params = PhysicsParams()
    mask = np.zeros((198, 318), dtype=bool)
    det = FrameDetection(
        self_dot=DotCandidate(x=75.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=245.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=mask,
        terrain_scale=1.0,
        dx=11.33,
        dy=0.0,
        facing=1,
    )
    self_n = minimap_point_to_norm((75.0, 140.0), det.minimap_bounds)
    assert self_n is not None

    # Build minimal frame with unchanged enemy HP on top HUD
    from tnt_calc.battle_learning import read_enemy_hp_ratio_with_source

    f_hp = np.zeros((720, 1280, 3), dtype=np.uint8)
    f_hp[34:48, 725:895] = (50, 220, 80)  # Right team (enemy) green bar
    hp_init, hp_src = read_enemy_hp_ratio_with_source(f_hp, "blue")
    assert hp_init is not None and hp_init > 0.5
    mem: Dict[str, Any] = {}
    snap1 = ShotOutcomeSnapshot(
        turn_idx=1,
        angle_deg=25.0,
        force=48.7,
        dx=11.33,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=1,
        was_dig_shot=False,
        was_flight=False,
        was_ultimate=False,
        enemy_hp_before=hp_init,
        self_xy_norm=self_n,
        hit_point_norm=None,
        hit_patch_solid_ratio=None,
        enemy_hp_source=hp_src,
    )
    ev1 = evaluate_previous_shot(
        last_shot=snap1,
        cur_frame=f_hp,
        cur_det=det,
        match_team="blue",
        match_memory=mem,
    )
    assert ev1 is not None and ev1.outcome == "invisible_obstacle"
    bands = mem["blocked_angle_bands"]
    assert len(bands) == 1
    # Must block `33°` too (`25+4 ± 12 = [17..41]`), preventing the old `25 -> 33 -> 41` creep!
    assert bands[0].matches(33.0, 1, self_n[0], self_n[1]) is True

    # If ALL clean angles in narrow sector [20°..35°] are blacklisted with >=2 misses -> promote to dig!
    bands[0].misses = 2
    dial_narrow = AngleDialState(facing="right", angle_deg=25.0, sector_min_deg=20.0, sector_max_deg=35.0, confidence=1.0)
    plan_dig = plan_ballistic_turn(
        dx=11.33,
        dy=0.0,
        wind_eff=0.0,
        dial=dial_narrow,
        params=params,
        det=det,
        facing_sign=1,
        blocked_angle_bands=bands,
    )
    assert plan_dig is not None
    assert plan_dig.is_dig_shot is True


def test_v2150_failed_flight_anti_repeat_and_reverse_respects_blacklist():
    """Verify v2.15.0 Fixes 4 & 7:
    1. A wall-slam failed flight (`err_norm >= 0.14`, `moved_norm <= 0.10`) is recorded in `failed_flights`
       so subsequent turns skip the same failed takeoff angle ±14° (and cap at 2 fails per spot).
    2. Pre-turn reverse-facing shortcut (`Scenario A`) skips blacklisted reverse angles and flips to forward!
    """
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    # 1. Wall-slam flight recording in evaluate_previous_shot
    det_after = FrameDetection(
        self_dot=DotCandidate(x=240.0, y=150.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=70.0, y=150.0, score=9.5, ring_ratio=1.0),
        minimap_bounds=(10, 2, 308, 194),
    )
    start_n = minimap_point_to_norm((248.0, 150.0), det_after.minimap_bounds)
    assert start_n is not None
    mem: Dict[str, Any] = {}
    snap_fly = ShotOutcomeSnapshot(
        turn_idx=6,
        angle_deg=57.0,
        force=32.0,
        dx=12.0,
        dy=0.0,
        wind_eff=0.0,
        facing_sign=-1,
        was_dig_shot=False,
        was_flight=True,
        was_ultimate=False,
        enemy_hp_before=1.0,
        self_xy_norm=start_n,
        hit_point_norm=None,
        hit_patch_solid_ratio=None,
        flight_expected_norm=(0.45, 0.55),  # Expected to fly far left, actually moved only ~0.027!
    )
    ev = evaluate_previous_shot(
        last_shot=snap_fly,
        cur_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
        cur_det=det_after,
        match_team="blue",
        match_memory=mem,
    )
    assert ev is not None and ev.outcome == "flight_landed"
    assert len(mem.get("failed_flights", [])) == 1
    assert mem["failed_flights"][0]["angle_deg"] == pytest.approx(57.0)

    # 2. Scenario A reverse-facing shortcut MUST NOT reuse a blacklisted reverse angle (`78°`)!
    from tnt_calc.ballistic_ai import BTN_FACE_LEFT

    sim = _SimulatedBallisticBattleDriver(stamina=240)
    sim.facing = "right"  # Facing AWAY from left enemy (`req_facing='left'`)
    sim.angle_deg = 70.0
    sim.sector_min_deg = 62.0
    sim.sector_max_deg = 103.0  # Only reverse world angles 77°..85° reachable without turning!

    orig_hold = sim.touch_hold_norm

    def _turn_to_left(rx: float, ry: float, duration_ms: int = 80):
        ok, pt = orig_hold(rx, ry, duration_ms=duration_ms)
        if abs(rx - BTN_FACE_LEFT[0]) < 0.03 and abs(ry - BTN_FACE_LEFT[1]) < 0.03:
            sim.facing = "left"
            sim.sector_min_deg, sim.sector_max_deg = 25.0, 68.0
            sim.angle_deg = 45.0
        return (ok, pt)

    sim.touch_hold_norm = _turn_to_left  # type: ignore[method-assign]
    det_rev = FrameDetection(
        self_dot=DotCandidate(x=260.0, y=140.0, score=9.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=90.0, y=140.0, score=9.5, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=np.zeros((198, 318), dtype=bool),
        terrain_scale=1.0,
        dx=11.33,
        dy=0.0,
        facing=-1,
        wind_dir=0,
        wind_mag=0.0,
    )
    sn_r = minimap_point_to_norm((260.0, 140.0), det_rev.minimap_bounds)
    assert sn_r is not None
    # Blacklist the entire reverse high band `77..85°` (like m120 t03 -> t04!)
    mem_rev: Dict[str, Any] = {
        "blocked_angle_bands": [
            BlockedAngleBand(angle_deg=80.0, half_width_deg=6.0, facing_sign=-1, self_nx=sn_r[0], self_ny=sn_r[1], misses=1)
        ]
    }
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(step_delay_s=0.01, use_ultimate=False, allow_slope_walk=False, allow_flight_escape=False),
    )
    rep = ex.execute_turn(sim.capture_frame(), det_rev, match_team="blue", match_memory=mem_rev)
    assert rep.fired is True
    assert rep.reverse_facing is False  # Refused blacklisted 78° reverse shot and turned cleanly to forward!
    assert sim.facing == "left"
