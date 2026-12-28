# -*- coding: utf-8 -*-
"""Unit & integration tests for v2.9.0 online battle learning, indestructible obstacles,
TNT Flight Skill safe escape (wind-immune Q7 fitted physics), and terrain-piercing Ultimate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
    # Map: self at (60, 145) in a pocket; giant indestructible wall at x=98..122 rising to y=18..150
    # blocking all [28°..65°] shots; wide safe flat deck at x=135..260, y=148..190; enemy at (245, 145).
    mask = np.zeros((198, 318), dtype=bool)
    mask[148:192, 30:100] = True     # Left pocket ground
    mask[18:192, 98:118] = True      # Tall indestructible wall blocking low/mid shots (top cleared by high flight!)
    mask[148:192, 118:285] = True    # Wide safe plateau on right side!
    # Wait: leave open sky above wall at y=0..42 so a high flight arc clears y=42 and lands safely on x=145..210!
    mask[:44, 98:118] = False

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
        wind_dir=-1,
        wind_mag=5.0,
        pass_visible=True,
    )
    # Mark upper + lower face of the steel wall as confirmed indestructible!
    wall_zones = [
        IndestructibleZone(
            nx=minimap_point_to_norm((104.0, 82.0), det.minimap_bounds)[0],  # type: ignore[index]
            ny=minimap_point_to_norm((104.0, 82.0), det.minimap_bounds)[1],  # type: ignore[index]
            radius=0.16,
            confirmations=2,
        ),
        IndestructibleZone(
            nx=minimap_point_to_norm((104.0, 128.0), det.minimap_bounds)[0],  # type: ignore[index]
            ny=minimap_point_to_norm((104.0, 128.0), det.minimap_bounds)[1],  # type: ignore[index]
            radius=0.16,
            confirmations=2,
        ),
    ]

    class _FlightSimDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__(stamina=240)
            self.facing = "right"
            self.sector_min_deg = 25.0
            self.sector_max_deg = 72.0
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
