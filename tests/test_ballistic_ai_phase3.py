# -*- coding: utf-8 -*-
"""Phase 3 TDD tests: True Ballistic AI (全程真弹道 AI 强杀), Angle Dial visual servoing,
all-in prop/ultimate stacking, closed-loop power-bar calibration, and smart loadout coordination.
"""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS

import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from tnt_calc.account_vault import AccountVault
from tnt_calc.ballistic_ai import (
    BTN_ANGLE_DOWN,
    BTN_ANGLE_UP,
    BTN_FACE_LEFT,
    BTN_FACE_RIGHT,
    BTN_FIRE,
    BTN_ULTIMATE_RAGE,
    DIAL_CENTER_XY,
    SKILL_SLOT_XYS,
    AngleDialState,
    BallisticTurnConfig,
    BallisticTurnExecutor,
    PowerChargeCalibrator,
    classify_skill_bar_slots,
    detect_ultimate_ready,
    plan_ballistic_turn,
    read_angle_dial_state,
)
from tnt_calc.loadout_inspector import LoadoutInspector
from tnt_calc.match_recorder import estimate_power_bar_state
from tnt_calc.physics import PhysicsParams, impact_times, position_at
from tnt_calc.profiles import AppConfig
from tnt_calc.server_registry import BUILTIN_SERVER_QSEVEN, ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.styles import APP_STYLESHEET
from tnt_calc.vision import DotCandidate, FrameDetection


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def _landing_range(angle_deg: float, force: float, dy: float, wind_eff: float, params: PhysicsParams) -> Optional[float]:
    t_down, _ = impact_times(angle_deg, force, dy, params)
    if t_down is None:
        return None
    x_hit, _ = position_at(t_down, angle_deg, force, wind_eff, params)
    return x_hit


def _render_synthetic_battle_hud(
    *,
    facing: str = "right",
    angle_deg: float = 35.0,
    sector_min_deg: float = 22.0,
    sector_max_deg: float = 52.0,
    gold_charge_force: float = 0.0,
    crimson_last_force: Optional[float] = None,
    rage_ready: bool = True,
    active_slots: Tuple[str, ...] = ("damage_boost", "extra_shots", "trident", "empty", "empty", "empty"),
    dimmed_slots: Tuple[int, ...] = (),
) -> np.ndarray:
    """Render a realistic 1920x1080 TNT battle HUD with Angle Dial sector/ray, 6 skill slots, Rage, and 0..100 Power Bar."""
    H, W = 1080, 1920
    img = np.full((H, W, 3), (48, 62, 86), dtype=np.uint8)

    # 1. Angle Dial at (0.1453, 0.7963): red sector wedge + white dotted aiming ray
    cx, cy = DIAL_CENTER_XY[0] * W, DIAL_CENTER_XY[1] * H
    yy, xx = np.ogrid[:H, :W]
    dx = xx - cx
    dy = cy - yy
    rad = np.sqrt(dx * dx + dy * dy)
    side_mask = (dx >= 0) if facing == "right" else (dx <= 0)
    ang_map = np.degrees(np.arctan2(dy, np.maximum(1e-3, np.abs(dx))))
    wedge = (
        side_mask
        & (rad >= 0.082 * H)
        & (rad <= 0.152 * H)
        & (ang_map >= sector_min_deg)
        & (ang_map <= sector_max_deg)
    )
    img[wedge] = (225, 42, 24)

    # Draw 10 bright white aiming dots along `angle_deg`
    th = math.radians(angle_deg)
    sgn = 1.0 if facing == "right" else -1.0
    for r_frac in np.linspace(0.042, 0.145, 10):
        px = int(round(cx + sgn * (r_frac * H) * math.cos(th)))
        py = int(round(cy - (r_frac * H) * math.sin(th)))
        img[max(0, py - 2) : min(H, py + 3), max(0, px - 2) : min(W, px + 3)] = (252, 252, 252)

    # 2. Skill Bar 6 slots
    for idx, (sx, sy) in enumerate(SKILL_SLOT_XYS):
        kind = active_slots[idx] if idx < len(active_slots) else "empty"
        x1, x2 = int((sx - 0.024) * W), int((sx + 0.024) * W)
        y1, y2 = int((sy - 0.036) * H), int((sy + 0.036) * H)
        img[y1:y2, x1:x2] = (54, 82, 98)  # Teal empty background
        scale = 0.52 if idx in dimmed_slots else 1.0
        if kind == "damage_boost":
            # Crimson arrow + gold 43% label with crisp internal glyph strokes
            img[y1 + 10 : y2 - 22, x1 + 20 : x2 - 20] = tuple(int(c * scale) for c in (215, 48, 56))
            img[y2 - 22 : y2 - 8, x1 + 14 : x2 - 14] = tuple(int(c * scale) for c in (226, 178, 54))
            img[y1 + 16 : y2 - 12 : 6, x1 + 16 : x2 - 16] = (24, 28, 34)
        elif kind == "extra_shots":
            # Warm gold double chevron +2 with crisp internal glyph strokes
            img[y1 + 12 : y2 - 10, x1 + 16 : x2 - 16] = tuple(int(c * scale) for c in (225, 168, 55))
            img[y1 + 18 : y2 - 14 : 6, x1 + 18 : x2 - 18] = (24, 28, 34)
        elif kind == "trident":
            # Electric cyan-blue x3 trident with crisp internal glyph strokes
            img[y1 + 10 : y2 - 10, x1 + 16 : x2 - 16] = tuple(int(c * scale) for c in (38, 168, 242))
            img[y1 + 16 : y2 - 14 : 6, x1 + 18 : x2 - 18] = (20, 28, 38)

    # 3. Ultimate Rage button at (0.785, 0.785)
    ux, uy = int(BTN_ULTIMATE_RAGE[0] * W), int(BTN_ULTIMATE_RAGE[1] * H)
    if rage_ready:
        img[uy - 44 : uy + 44, ux - 44 : ux + 44] = (246, 166, 38)
    else:
        img[uy - 44 : uy + 44, ux - 44 : ux + 44] = (72, 76, 82)

    # 4. Real 1080p 0..100 Power Bar ruler at x=[0.2586..0.7252], y=[0.920..0.956]
    px0, px1 = int(round(0.2586 * W)), int(round(0.7252 * W))
    py0, py1 = int(round(0.920 * H)), int(round(0.956 * H))
    img[py0 - 2 : py1 + 2, px0 - 3 : px0] = (32, 172, 232)   # Left cyan 0 border
    img[py0 - 4 : py1 + 4, px1 : px1 + 3] = (205, 24, 28)    # Right red 100 tick
    img[py0:py1, px0:px1] = (44, 42, 46)
    bar_w = px1 - px0
    if crimson_last_force is not None and crimson_last_force > 0:
        cx_end = px0 + int(round(min(100.0, crimson_last_force) / 100.0 * (bar_w - 1)))
        img[py0 + 2 : py1 - 2, px0 : cx_end + 1] = (146, 48, 45)
    if gold_charge_force > 0:
        gx_end = px0 + int(round(min(100.0, gold_charge_force) / 100.0 * (bar_w - 1)))
        img[py0 + 2 : py1 - 2, px0 : gx_end + 1] = (249, 196, 84)

    return img


# =============================================================================
# 1. Real 1080p Power Bar, Angle Dial Sector/Ray, Skill Slots & Ultimate Vision
# =============================================================================


def test_real_power_bar_reads_both_live_gold_fill_and_persistent_crimson_bar():
    f_charging = _render_synthetic_battle_hud(gold_charge_force=32.5, crimson_last_force=10.0)
    fill, _ = estimate_power_bar_state(f_charging)
    assert abs(fill - 32.5) <= 1.2

    f_after_shot = _render_synthetic_battle_hud(gold_charge_force=0.0, crimson_last_force=59.6)
    fill2, mark2 = estimate_power_bar_state(f_after_shot)
    assert fill2 == 0.0
    assert mark2 is not None and abs(mark2 - 59.6) <= 1.2


def test_angle_dial_skill_bar_and_ultimate_detectors():
    f = _render_synthetic_battle_hud(
        facing="left",
        angle_deg=51.0,
        sector_min_deg=37.0,
        sector_max_deg=67.0,
        rage_ready=True,
        dimmed_slots=(1,),
    )
    dial = read_angle_dial_state(f)
    assert dial.facing == "left"
    assert dial.angle_deg is not None and abs(dial.angle_deg - 51.0) <= 1.0
    assert dial.sector_min_deg is not None and abs(dial.sector_min_deg - 37.0) <= 1.5
    assert dial.sector_max_deg is not None and abs(dial.sector_max_deg - 67.0) <= 1.5

    ult_ok, ult_glow = detect_ultimate_ready(f)
    assert ult_ok is True and ult_glow >= 0.20

    f_no_ult = _render_synthetic_battle_hud(rage_ready=False)
    assert detect_ultimate_ready(f_no_ult)[0] is False

    slots = classify_skill_bar_slots(f)
    assert len(slots) == 6
    assert slots[0].kind == "damage_boost" and slots[0].available is True
    assert slots[1].kind == "extra_shots" and slots[1].available is False  # Dimmed!
    assert slots[2].kind == "trident" and slots[2].available is True
    assert slots[3].kind == "empty" and slots[3].available is False


# =============================================================================
# 2. Slope-Constrained Shot Planner & Tactical Prop Selection
# =============================================================================


def test_plan_ballistic_turn_respects_red_sector_and_adapts_trident_by_range():
    params = PhysicsParams()
    # Uphill slope sector [38°, 66°]: planner MUST pick an angle strictly within [38°, 66°]
    dial_slope = AngleDialState(
        facing="right",
        angle_deg=50.0,
        sector_min_deg=37.5,
        sector_max_deg=66.5,
        confidence=0.95,
    )

    # Close range (dx=7.2 距): enables trident (×3) and picks reachable angle inside [38..66]
    plan_close = plan_ballistic_turn(
        dx=7.2,
        dy=0.4,
        wind_eff=-1.5,
        dial=dial_slope,
        params=params,
        det=None,
    )
    assert plan_close is not None
    assert 38 <= plan_close.target_angle_deg <= 66
    assert plan_close.use_trident is True
    # Verify physics accuracy: computed force hits dx=7.2 within 0.05 距!
    hit_x = _landing_range(float(plan_close.target_angle_deg), plan_close.target_force, 0.4, -1.5, params)
    assert hit_x is not None and abs(hit_x - 7.2) < 0.08

    # Long range (dx=17.5 距): disables wide-spreading trident so +2 & 43% focus all damage on target
    plan_far = plan_ballistic_turn(
        dx=17.5,
        dy=-0.8,
        wind_eff=2.0,
        dial=dial_slope,
        params=params,
        det=None,
    )
    assert plan_far is not None
    assert 38 <= plan_far.target_angle_deg <= 66
    assert plan_far.use_trident is False


# =============================================================================
# 3. Closed-Loop Power Calibrator & End-to-End Physics Hit Verification
# =============================================================================


def test_power_calibrator_adapts_online_to_emulator_touch_overhead():
    cal = PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0)
    assert cal.hold_ms_for_force(60.0) == 3000

    # Suppose emulator swipe overhead causes 3000ms hold to actually charge to 62.0 force (+2.0 overshoot = +100ms)
    for _ in range(3):
        held = cal.hold_ms_for_force(60.0)
        simulated_actual = (held + 100.0) / 50.0
        cal.observe_actual_force(target_force=60.0, held_ms=held, actual_force=simulated_actual)

    compensated_ms = cal.hold_ms_for_force(60.0)
    compensated_actual = (compensated_ms + 100.0) / 50.0
    assert abs(compensated_actual - 60.0) <= 0.5


class _SimulatedBallisticBattleDriver:
    """Closed-loop 1920x1080 battle physics simulator for end-to-end turn execution testing."""

    def __init__(self, *, stamina: int = 220) -> None:
        self.facing = "left"  # Wrong initial facing (enemy is to the right!)
        self.angle_deg = 28.0
        self.sector_min_deg = 20.0
        self.sector_max_deg = 54.0
        self.stamina = int(stamina)
        self.skill_costs = {0: 80, 1: 110, 2: 90}  # 43%增伤=80, +2连发=110, ×3三叉=90
        self.walk_moves: List[Tuple[str, int]] = []
        self.last_crimson_force: Optional[float] = None
        self.rage_ready = True
        self.props_tapped: List[int] = []
        self.ult_tapped = False
        self.fired_hold_ms: Optional[int] = None

    def capture_frame(self) -> np.ndarray:
        dimmed = tuple(idx for idx, cost in self.skill_costs.items() if self.stamina < cost)
        return _render_synthetic_battle_hud(
            facing=self.facing,
            angle_deg=self.angle_deg,
            sector_min_deg=self.sector_min_deg,
            sector_max_deg=self.sector_max_deg,
            crimson_last_force=self.last_crimson_force,
            rage_ready=self.rage_ready and not self.ult_tapped,
            dimmed_slots=dimmed,
        )

    def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
        if abs(rx - BTN_ANGLE_UP[0]) < 0.03 and abs(ry - BTN_ANGLE_UP[1]) < 0.03:
            self.angle_deg = min(self.sector_max_deg, self.angle_deg + 1.0)
        elif abs(rx - BTN_ANGLE_DOWN[0]) < 0.03 and abs(ry - BTN_ANGLE_DOWN[1]) < 0.03:
            self.angle_deg = max(self.sector_min_deg, self.angle_deg - 1.0)
        elif abs(rx - BTN_ULTIMATE_RAGE[0]) < 0.04 and abs(ry - BTN_ULTIMATE_RAGE[1]) < 0.04:
            self.ult_tapped = True
        else:
            for idx, (sx, sy) in enumerate(SKILL_SLOT_XYS):
                if abs(rx - sx) < 0.03 and abs(ry - sy) < 0.04:
                    cost = self.skill_costs.get(idx, 999)
                    if self.stamina >= cost:
                        self.stamina -= cost
                        self.props_tapped.append(idx)
                    break
        return (True, (int(rx * 1920), int(ry * 1080)))

    def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
        if abs(rx - BTN_FACE_RIGHT[0]) < 0.03 and abs(ry - BTN_FACE_RIGHT[1]) < 0.03:
            self.facing = "right"
            if duration_ms >= 180:
                self.walk_moves.append(("right", duration_ms))
                self.stamina = max(0, self.stamina - int(round(duration_ms * 0.08)))
        elif abs(rx - BTN_FACE_LEFT[0]) < 0.03 and abs(ry - BTN_FACE_LEFT[1]) < 0.03:
            self.facing = "left"
            if duration_ms >= 180:
                self.walk_moves.append(("left", duration_ms))
                self.stamina = max(0, self.stamina - int(round(duration_ms * 0.08)))
        elif abs(rx - BTN_ANGLE_UP[0]) < 0.03 and abs(ry - BTN_ANGLE_UP[1]) < 0.03:
            self.angle_deg = min(self.sector_max_deg, self.angle_deg + duration_ms / 55.0)
        elif abs(rx - BTN_ANGLE_DOWN[0]) < 0.03 and abs(ry - BTN_ANGLE_DOWN[1]) < 0.03:
            self.angle_deg = max(self.sector_min_deg, self.angle_deg - duration_ms / 55.0)
        elif abs(rx - BTN_FIRE[0]) < 0.05 and abs(ry - BTN_FIRE[1]) < 0.06:
            self.fired_hold_ms = duration_ms
            self.last_crimson_force = min(100.0, max(1.0, duration_ms / 50.0))
        return (True, (int(rx * 1920), int(ry * 1080)))


def test_ballistic_turn_executor_hits_target_accurately_with_full_prop_burst():
    params = PhysicsParams()
    sim = _SimulatedBallisticBattleDriver()
    cal = PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0)
    executor = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=cal,
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=True, step_delay_s=0.01),
    )

    # Enemy is 8.4 距 to the right (+1), 0.5 距 higher, against headwind -2.0
    det = FrameDetection(
        self_dot=DotCandidate(x=80.0, y=90.0, score=7.0, ring_ratio=0.9),
        enemy_dot=DotCandidate(x=180.0, y=84.0, score=7.0, ring_ratio=0.9),
        box_width=142.8,
        dx=8.4,
        dy=0.5,
        facing=1,
        wind_dir=-1,
        wind_mag=2.0,
        wind_conf=0.85,
        pass_visible=True,
    )

    rep = executor.execute_turn(sim.capture_frame(), det, match_team="red")
    assert rep.fired is True
    assert sim.facing == "right"           # Flipped from 'left' -> 'right' toward enemy!
    assert sim.ult_tapped is True          # Activated glowing Ultimate Rage!
    assert rep.ultimate_used is True
    assert sim.props_tapped == []          # Ultimate skips all stamina props to avoid wasting stamina!
    assert rep.props_used == []
    assert sim.last_crimson_force is not None

    # Physics ODE hit verification: actual dial angle + actual charged force lands on enemy (dx=8.4, dy=0.5)!
    wind_eff = (-1 * 2.0) * 1  # -2.0 headwind
    actual_range = _landing_range(sim.angle_deg, sim.last_crimson_force, 0.5, wind_eff, params)
    assert actual_range is not None
    assert abs(actual_range - 8.4) <= 0.35


def test_direct_unobstructed_hit_uses_double_damage_boost_only_never_extra_shots():
    """Live PvP rule:
    1. When enemy is directly hittable without obstacle blocking (`is_dig_shot=False`) at either
       close range (`dx=8.4`) or mid/long range (`dx=18.5`), stack double `+43%增伤` ONLY (`[0, 0]`)
       and NEVER waste `+2连发`.
    2. When Ultimate Rage is ready (`rage_ready=True`), cast Ultimate directly with ZERO stamina props,
       even if an obstacle exists or `use_all_in_props=True`.
    """
    params = PhysicsParams()

    # Case 1: Close & long unobstructed direct hits without Ultimate -> strictly ["+43%增伤", "+43%增伤"]
    for dx_val in (8.4, 18.5):
        sim = _SimulatedBallisticBattleDriver(stamina=310)
        sim.rage_ready = False
        sim.facing = "right"
        sim.sector_min_deg, sim.sector_max_deg, sim.angle_deg = 25.0, 75.0, 48.0
        ex = BallisticTurnExecutor(
            driver=sim,  # type: ignore[arg-type]
            params=params,
            calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
            turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=True, step_delay_s=0.01),
        )
        det = FrameDetection(
            self_dot=DotCandidate(x=60.0, y=100.0, score=7.5, ring_ratio=0.95),
            enemy_dot=DotCandidate(x=60.0 + dx_val * 12.0, y=100.0, score=7.5, ring_ratio=0.95),
            box_width=144.0,
            dx=dx_val,
            dy=0.0,
            facing=1,
            wind_dir=0,
            wind_mag=0.0,
            wind_conf=0.9,
            pass_visible=True,
        )
        rep = ex.execute_turn(sim.capture_frame(), det, match_team="blue")
        assert rep.fired is True
        assert rep.ultimate_used is False
        assert rep.props_used == ["+43%增伤", "+43%增伤"], f"dx={dx_val} got {rep.props_used}"
        assert sim.props_tapped == [0, 0]

    # Case 2: Ultimate ready on a BLOCKED shot -> MUST HOLD Ultimate and breach obstacle first with `22` (`+2连发` × 2),
    # then once unobstructed on Turn 2, fire Ultimate directly with ZERO stamina props!
    t_wall = np.zeros((198, 420), dtype=bool)
    t_wall[121:145, 30:360] = True
    t_wall[20:122, 75:102] = True
    det_blk = FrameDetection(
        self_dot=DotCandidate(x=50.0, y=120.0, score=7.5, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=260.0, y=120.0, score=7.5, ring_ratio=0.95),
        box_width=180.0,
        box_height=108.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 2, 415, 194),
        terrain_mask=t_wall,
        terrain_scale=1.0,
        dx=14.0,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        wind_conf=0.9,
        pass_visible=True,
    )
    sim_ult = _SimulatedBallisticBattleDriver(stamina=260)
    sim_ult.rage_ready = True
    sim_ult.facing = "right"
    sim_ult.sector_min_deg, sim_ult.sector_max_deg, sim_ult.angle_deg = 22.0, 52.0, 38.0
    ex_ult = BallisticTurnExecutor(
        driver=sim_ult,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=True, allow_slope_walk=False, step_delay_s=0.01),
    )
    rep_t1 = ex_ult.execute_turn(sim_ult.capture_frame(), det_blk, match_team="blue")
    assert rep_t1.fired is True
    assert rep_t1.ultimate_used is False and sim_ult.ult_tapped is False
    assert rep_t1.props_used == ["+2连发", "+2连发"]
    assert sim_ult.props_tapped == [1, 1]

    # Turn 2: Wall is now blasted open (`t_open` has floor only) + stamina refilled + Rage still ready -> cast Ultimate!
    t_open = np.zeros((198, 420), dtype=bool)
    t_open[121:145, 30:360] = True
    from dataclasses import replace

    det_open = replace(det_blk, terrain_mask=t_open)
    sim_ult.stamina = 260
    sim_ult.props_tapped.clear()
    rep_t2 = ex_ult.execute_turn(sim_ult.capture_frame(), det_open, match_team="blue")
    assert rep_t2.fired is True
    assert rep_t2.ultimate_used is True and sim_ult.ult_tapped is True
    assert rep_t2.props_used == [] and sim_ult.props_tapped == []
    assert sim_ult.stamina == 260  # Zero stamina wasted on Ultimate!


# =============================================================================
# 4. Smart Loadout Skip & UI Dual-Tactic Selector
# =============================================================================


def test_loadout_skips_all_bag_swaps_in_ballistic_ai_mode_and_dedicated_battle_tab_exists(tmp_path: Path, monkeypatch):
    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    reg = ServerRegistry(path=tmp_path / "state.json")
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    # Playing to WIN (`ballistic_ai`) must NEVER open the bag to equip weak drop gear (镜片/蔚蓝之星) or self-harm chalice!
    filtered = LoadoutInspector.effective_rules_for_combat_mode(q7.required_equipments, "ballistic_ai")
    assert filtered == []

    from tnt_calc.ui.battle_ai_panel import BattleAiPanel
    from tnt_calc.ui.main_window import MainWindow

    cfg = AppConfig()
    b_panel = BattleAiPanel(cfg)
    b_panel.show()
    app.processEvents()
    assert not hasattr(b_panel, "sp_power_slope")
    assert not hasattr(b_panel, "sp_power_offset")
    farm_cfg = b_panel.build_combat_config()
    assert farm_cfg.combat_mode == "ballistic_ai"
    assert farm_cfg.power_ms_per_force == 51.25
    assert farm_cfg.power_offset_ms >= 140.0
    b_panel.close()

    win = MainWindow()
    win._farm_scanned_once = True
    win._battle_scanned_once = True
    win.show()
    app.processEvents()
    init_sz = (win.width(), win.height())
    assert init_sz == (MainWindow.UNIFIED_WIDTH, MainWindow.UNIFIED_HEIGHT)

    # Switch across all 3 top-level tabs: 辅助 (0) -> 对战 (1) -> 挂机 (2) -> 辅助 (0), unified size throughout!
    win._switch_mode("battle")
    app.processEvents()
    assert win.btn_nav_battle.isChecked()
    assert (win.width(), win.height()) == init_sz

    win._switch_mode("farm")
    app.processEvents()
    assert win.btn_nav_farm.isChecked()
    assert (win.width(), win.height()) == init_sz

    win._switch_mode("assist")
    app.processEvents()
    assert win.btn_nav_assist.isChecked()
    assert (win.width(), win.height()) == init_sz
    win.close()
    app.processEvents()


def test_undimmed_extra_shots_slot_never_misclassified_as_damage_boost_and_dimmed_enemy_turn_rejected():
    """Regression test for live 19:48:24 bug where full-brightness `+2 连发` (Slot 1) was misclassified
    as `'damage_boost'`, causing the AI to tap `+43%` twice instead of `+2 连发 + +43%`!
    """
    # 1. Synthetic un-dimmed HUD: Slot 0 = damage_boost, Slot 1 = extra_shots, Slot 2 = trident
    f_lit = _render_synthetic_battle_hud(dimmed_slots=())
    slots_lit = classify_skill_bar_slots(f_lit)
    assert slots_lit[0].kind == "damage_boost" and slots_lit[0].available is True
    assert slots_lit[1].kind == "extra_shots" and slots_lit[1].available is True
    assert slots_lit[2].kind == "trident" and slots_lit[2].available is True

    # 2. Real 1080p/900p own-turn vs enemy-turn screenshots if present
    from PySide6.QtGui import QImage

    def _load_jpg(p: Path) -> np.ndarray:
        qi = QImage(str(p)).convertToFormat(QImage.Format_RGB888)
        w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
        return np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()

    p_own = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_135415_624/screens/scr_000020_battle.jpg")
    if p_own.exists():
        sl_own = classify_skill_bar_slots(_load_jpg(p_own))
        assert sl_own[0].kind == "damage_boost" and sl_own[0].available is True
        assert sl_own[1].kind == "extra_shots" and sl_own[1].available is True
        assert sl_own[2].kind == "trident" and sl_own[2].available is True

    p_dim = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_135415_624/screens/scr_000100_battle.jpg")
    if p_dim.exists():
        sl_dim = classify_skill_bar_slots(_load_jpg(p_dim))
        assert sl_dim[0].available is False
        assert sl_dim[1].available is False
        assert sl_dim[2].available is False


def test_near_muzzle_obstacle_triggers_high_lob_bypass_or_double_shot_bunker_buster():
    """Regression test for live 19:48:24 obstacle failure:
    1. An obstacle standing 0.55 距 (~9 px on minimap) directly in front of our character MUST be detected
       (not swallowed by a 16px `clr_sq` blind spot!).
    2. When weapon sector max is 62° so NO angle can clear the wall, `plan_ballistic_turn` MUST flag
       `is_dig_shot=True` (`穿山破掩体`), and `BallisticTurnExecutor` MUST stack `[+2连发, +43%增伤]`
       so Volley 1 breaks the obstacle and Volley 2 hits the enemy!
    3. When weapon sector max is 80° so high angles clear the wall, `plan_ballistic_turn` MUST arch
       safely OVER the wall (`高抛越障`, with shell-radius margin, not 1px grazing!) and still use `+2连发 + +43%增伤`!
    """
    params = PhysicsParams()
    # Minimap setup: 12 units = 180 px (15 px / unit). Self at (50, 120), Enemy at (323, 108) -> dx=18.2, dy=+0.8
    t_mask = np.zeros((198, 420), dtype=bool)
    # Tall front obstacle wall at x = 58..63 (`+8..13 px` = `0.53..0.87 距` right in front of self_dot!),
    # rising up to y = 96 (blocks angles up to ~63°, while high throws >= 68° arch cleanly above y=96!)
    t_mask[96:135, 58:64] = True

    det_obs = FrameDetection(
        self_dot=DotCandidate(x=50.0, y=120.0, score=7.5, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=323.0, y=108.0, score=7.5, ring_ratio=0.95),
        box_width=180.0,
        box_height=108.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 2, 415, 194),
        terrain_mask=t_mask,
        terrain_scale=1.0,
        dx=18.2,
        dy=0.8,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        wind_conf=0.9,
        pass_visible=True,
    )

    # Case A: Restricted weapon sector [33°..62°] -> wall blocks ALL angles -> MUST detect `is_dig_shot=True`!
    dial_capped = AngleDialState(facing="right", angle_deg=45.0, sector_min_deg=32.5, sector_max_deg=62.5, confidence=1.0)
    plan_dig = plan_ballistic_turn(dx=18.2, dy=0.8, wind_eff=0.0, dial=dial_capped, params=params, det=det_obs)
    assert plan_dig is not None
    assert plan_dig.is_dig_shot is True
    assert plan_dig.tier_tag == "穿山破掩体"

    # Execute turn on blocked shot -> MUST prioritize `+2连发` (`Slot 1`) + `+43%增伤` (`Slot 0`), NEVER `[+43%, +43%]`!
    sim = _SimulatedBallisticBattleDriver()
    sim.facing = "right"
    sim.sector_min_deg = 32.5
    sim.sector_max_deg = 62.5
    sim.angle_deg = 45.0
    executor = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=False, step_delay_s=0.01),
    )
    rep_dig = executor.execute_turn(sim.capture_frame(), det_obs, match_team="blue")
    assert rep_dig.fired is True
    assert "+2连发" in rep_dig.props_used
    assert rep_dig.props_used[0] == "+2连发"
    assert 1 in sim.props_tapped  # Slot 1 (+2 连发) was tapped!

    # Case B: Wide weapon sector [30°..82°] -> MUST bypass obstacle with safe High Lob (`>= 67°`, `is_dig_shot=False`)!
    dial_high = AngleDialState(facing="right", angle_deg=45.0, sector_min_deg=30.0, sector_max_deg=82.0, confidence=1.0)
    plan_over = plan_ballistic_turn(dx=18.2, dy=0.8, wind_eff=0.0, dial=dial_high, params=params, det=det_obs)
    assert plan_over is not None
    assert plan_over.is_dig_shot is False
    assert plan_over.target_angle_deg >= 66
    assert "越障" in plan_over.tier_tag or plan_over.tier_tag == "高抛"


# =============================================================================
# 5. Weapon-Specific Sector Priority, Slope Walk Repositioning & Stamina Combos
# =============================================================================


def test_weapon_allowed_angle_sector_including_negative_downhill_and_cached_sector_span():
    """Different weapons & downhill slopes can restrict allowed angles to negative/low sectors
    (e.g. [-18°, +1°]) or high-only sectors (e.g. [58°, 84°]). `plan_ballistic_turn` MUST respect
    the weapon's allowed angle range strictly, including `<= 2°` when shooting downhill (`dy < 0`),
    and anchor around `dial.angle_deg` if the red wedge flickers out for 1 frame (`scr_000030`).
    """
    params = PhysicsParams()

    # 1. Low-angle weapon tilted downhill: allowed sector [-18.5°, +1.5°], enemy below at dx=7.5, dy=-4.2
    dial_downhill = AngleDialState(
        facing="right",
        angle_deg=-6.0,
        sector_min_deg=-18.5,
        sector_max_deg=1.5,
        confidence=1.0,
    )
    plan_down = plan_ballistic_turn(dx=7.5, dy=-4.2, wind_eff=0.0, dial=dial_downhill, params=params)
    assert plan_down is not None
    assert -18 <= plan_down.target_angle_deg <= 1

    # 2. Transient 1-frame missing sector (`sector_min_deg=None`, `angle_deg=72.1°` as in real `scr_000030_battle.jpg`)
    # MUST anchor around `angle_deg=72.1°` (e.g. [57..86]), NEVER clamp to [18..65]!
    dial_transient = AngleDialState(
        facing="left",
        angle_deg=72.1,
        sector_min_deg=None,
        sector_max_deg=None,
        confidence=0.75,
    )
    plan_trans = plan_ballistic_turn(
        dx=11.0,
        dy=0.0,
        wind_eff=0.0,
        dial=dial_transient,
        params=params,
        known_weapon_span_deg=30.0,
    )
    assert plan_trans is not None
    assert plan_trans.target_angle_deg >= 60


def test_thick_obstacle_uses_double_extra_shots_and_stamina_driven_free_combo():
    """Thick obstacles (`solid_distance_units >= 0.95` 距) MUST trigger consecutive double `+2 连发`
    (`["+2连发", "+2连发"]`), and when stamina permits a 3rd skill (high-stamina PvP gear keeping `43%` lit),
    chain `["+2连发", "+2连发", "+43%增伤"]` automatically! Also verify real stamina-depleted `scr_000054`
    marks ALL 3 dimmed slots `available=False`.
    """
    from PySide6.QtGui import QImage

    p_depleted = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_135415_624/screens/scr_000054_battle.jpg")
    if p_depleted.exists():
        qi = QImage(str(p_depleted)).convertToFormat(QImage.Format_RGB888)
        w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
        arr54 = np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()
        sl54 = classify_skill_bar_slots(arr54)
        assert sl54[0].available is False
        assert sl54[1].available is False
        assert sl54[2].available is False

    params = PhysicsParams()
    # Minimap: 12 units = 180 px (15 px/unit). Thick bunker wall from x=75..102 (`27 px = 1.80 距` thick!),
    # towering all the way to y=20 so no angle can arch over it.
    t_thick = np.zeros((198, 420), dtype=bool)
    t_thick[121:145, 30:360] = True   # flat floor so no adjacent slope exists
    t_thick[20:122, 75:102] = True    # 1.80 距 thick bunker wall

    det_thick = FrameDetection(
        self_dot=DotCandidate(x=50.0, y=120.0, score=7.5, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=260.0, y=120.0, score=7.5, ring_ratio=0.95),
        box_width=180.0,
        box_height=108.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 2, 415, 194),
        terrain_mask=t_thick,
        terrain_scale=1.0,
        dx=14.0,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        wind_conf=0.9,
        pass_visible=True,
    )
    dial = AngleDialState(facing="right", angle_deg=38.0, sector_min_deg=22.0, sector_max_deg=52.0, confidence=1.0)
    plan_thick = plan_ballistic_turn(dx=14.0, dy=0.0, wind_eff=0.0, dial=dial, params=params, det=det_thick)
    assert plan_thick is not None
    assert plan_thick.is_dig_shot is True
    assert plan_thick.obstacle_thickness_units >= 0.95
    assert plan_thick.tier_tag == "双连发破厚障"

    # Case 1: Standard 220-stamina build -> spends 110 + 110 = 220 stamina on TWO `+2连发` (`[1, 1]`)!
    sim_std = _SimulatedBallisticBattleDriver(stamina=220)
    sim_std.facing = "right"
    sim_std.sector_min_deg, sim_std.sector_max_deg, sim_std.angle_deg = 22.0, 52.0, 38.0
    ex_std = BallisticTurnExecutor(
        driver=sim_std,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=False, allow_slope_walk=False, step_delay_s=0.01),
    )
    rep_std = ex_std.execute_turn(sim_std.capture_frame(), det_thick, match_team="blue")
    assert rep_std.fired is True
    assert rep_std.props_used == ["+2连发", "+2连发"]
    assert sim_std.props_tapped == [1, 1]

    # Case 2: High-stamina Q7 PvP gear (310 stamina) -> `43%` stays LIT after `+2 + +2`, so chains `["+2连发", "+2连发", "+43%增伤"]`!
    sim_high = _SimulatedBallisticBattleDriver(stamina=310)
    sim_high.facing = "right"
    sim_high.sector_min_deg, sim_high.sector_max_deg, sim_high.angle_deg = 22.0, 52.0, 38.0
    ex_high = BallisticTurnExecutor(
        driver=sim_high,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=False, allow_slope_walk=False, step_delay_s=0.01),
    )
    rep_high = ex_high.execute_turn(sim_high.capture_frame(), det_thick, match_team="blue")
    assert rep_high.fired is True
    assert rep_high.props_used == ["+2连发", "+2连发", "+43%增伤"]
    assert sim_high.props_tapped == [1, 1, 0]


def test_slope_reposition_walks_onto_adjacent_slope_when_flat_weapon_sector_cannot_clear():
    """When the current weapon angle sector on flat ground (`[20°, 50°]`) cannot clear a tall front wall
    (which requires `>= 62°`), and an adjacent uphill ramp exists to the right while a cliff drop-off lies
    to the left, the AI MUST walk onto the right-hand uphill ramp (never off the left cliff!), read the
    newly tilted weapon sector (`[42°, 72°]`), and fire a clean unobstructed high-angle shot!
    """
    from tnt_calc.ballistic_ai import estimate_slope_reposition_direction

    params = PhysicsParams()
    # Minimap: 15 px / unit. Self stands at (60, 120) on a small flat ledge x=56..63, y=121..140:
    # - To the LEFT (x < 56): sheer cliff abyss (all air)!
    # - To the RIGHT (x = 64..76): safe uphill ramp rising from y=121 up to y=109 (tilts right-facing muzzle UP +22°)!
    # - Further right at x = 92..98: tall obstacle wall rising up to y=78 (blocks <= 56°, cleared cleanly by >= 64°)!
    t_slope = np.zeros((198, 420), dtype=bool)
    t_slope[121:145, 56:64] = True
    for x in range(64, 78):
        y_top = 121 - (x - 63)  # smooth 45° uphill ramp rising toward the right
        t_slope[y_top:145, x] = True
    t_slope[107:145, 78:340] = True
    t_slope[78:108, 94:100] = True  # wall blocking flat [20..50] sector

    det_flat = FrameDetection(
        self_dot=DotCandidate(x=60.0, y=120.0, score=7.5, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=270.0, y=106.0, score=7.5, ring_ratio=0.95),
        box_width=180.0,
        box_height=108.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 2, 415, 194),
        terrain_mask=t_slope,
        terrain_scale=1.0,
        dx=14.0,
        dy=0.93,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        wind_conf=0.9,
        pass_visible=True,
    )

    # Verify direction estimator refuses left cliff and selects right (+1) uphill ramp when needing higher angle (+1)
    walk_dir = estimate_slope_reposition_direction(det_flat, req_facing_sign=1, need_angle_delta=15.0)
    assert walk_dir == "right"

    class _SlopeSimDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__(stamina=260)
            self.facing = "right"
            self.self_x = 60.0
            self.self_y = 120.0
            self.sector_min_deg = 20.0
            self.sector_max_deg = 50.0
            self.angle_deg = 40.0

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            res = super().touch_hold_norm(rx, ry, duration_ms)
            if abs(rx - BTN_FACE_RIGHT[0]) < 0.03 and duration_ms >= 180:
                # Walking right climbs onto the uphill ramp -> shifts weapon sector from [20..50] to [42..72]!
                self.self_x = 69.0
                self.self_y = 114.0
                self.sector_min_deg = 42.0
                self.sector_max_deg = 72.0
                self.angle_deg = float(np.clip(self.angle_deg + 22.0, self.sector_min_deg, self.sector_max_deg))
            return res

        def analyze_live(self, _frame: np.ndarray) -> FrameDetection:
            from dataclasses import replace

            dx_new = abs(270.0 - self.self_x) / 15.0
            dy_new = (self.self_y - 106.0) / 15.0
            return replace(
                det_flat,
                self_dot=DotCandidate(x=self.self_x, y=self.self_y, score=7.5, ring_ratio=0.95),
                dx=dx_new,
                dy=dy_new,
            )

    sim_slope = _SlopeSimDriver()
    ex_slope = BallisticTurnExecutor(
        driver=sim_slope,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(
            use_all_in_props=True,
            use_ultimate=False,
            allow_slope_walk=True,
            slope_walk_ms=300,
            step_delay_s=0.01,
        ),
        analyze_fn=sim_slope.analyze_live,
    )
    rep_slope = ex_slope.execute_turn(sim_slope.capture_frame(), det_flat, match_team="blue")
    assert rep_slope.fired is True
    assert len(sim_slope.walk_moves) >= 1 and sim_slope.walk_moves[0][0] == "right"
    assert rep_slope.planned_angle_deg is not None and rep_slope.planned_angle_deg >= 60
    assert rep_slope.props_used == ["+43%增伤", "+43%增伤"]
    assert "+2连发" not in rep_slope.props_used


def test_battle_ai_panel_has_no_clutter_banners_and_exposes_slope_walk_toggle(monkeypatch):
    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    from PySide6.QtWidgets import QLabel
    from tnt_calc.ui.battle_ai_panel import BattleAiPanel

    panel = BattleAiPanel(AppConfig())
    panel.show()
    app.processEvents()

    all_texts = [lbl.text() for lbl in panel.findChildren(QLabel)]
    assert not any("全力争胜（绝不开包换差装）" in t for t in all_texts)
    assert not any("主力装备保护" in t for t in all_texts)
    assert hasattr(panel, "chk_slope_walk")
    cfg = panel.build_combat_config()
    assert cfg.ballistic_allow_slope_walk is True
    panel.close()
    app.processEvents()


# =============================================================================
# 6. v2.7.0 Live PvP Forensics Regressions (Dial Ray-First, Anti-Reverse, 22->Ult, Cold-Boot PvP)
# =============================================================================


def test_ray_first_angle_dial_immune_to_red_sausage_and_adjacent_red_background():
    """Regression for 134838 Sausage & 124624 Mario Fire Flower: giant red terrain behind the right
    semicircle of the Angle Dial must NEVER flip `facing` away from the crisp left white aiming ray
    nor bloat the red weapon sector to 150°!
    """
    f = _render_synthetic_battle_hud(
        facing="left",
        angle_deg=57.0,
        sector_min_deg=52.0,
        sector_max_deg=84.0,
    )
    H, W, _ = f.shape
    cx, cy = int(DIAL_CENTER_XY[0] * W), int(DIAL_CENTER_XY[1] * H)
    # Paint a giant bright reddish sausage occupying the ENTIRE right half of the dial!
    f[cy - 170 : cy + 40, cx + 5 : cx + 220] = (208, 86, 66)
    # Also paint a warm reddish-orange cloud along the bottom-left edge of the dial (outer ring only)
    f[cy + 55 : cy + 165, cx - 170 : cx - 40] = (195, 92, 65)

    dial = read_angle_dial_state(f)
    assert dial.facing == "left"
    assert dial.angle_deg is not None and abs(dial.angle_deg - 57.0) <= 1.2
    assert dial.sector_min_deg is not None and dial.sector_max_deg is not None
    assert 49.0 <= dial.sector_min_deg <= 55.0
    assert 81.0 <= dial.sector_max_deg <= 86.0
    assert (dial.sector_max_deg - dial.sector_min_deg) <= 38.0


def test_anti_wrong_direction_inworld_prepend_offviewport_reject_and_facing_verify():
    """Regression for 134052_T1, 140226_T2, and 124903_T2 opposite-direction shots:
    1. `apply_inworld_hp_fusion` prepends confirmed in-world self position even when a far-away
       stray decoy dot exists outside `box_rect`!
    2. `BallisticTurnExecutor` rejects stray off-viewport `self_dot` decoys and falls back to
       `match_memory['last_facing']` instead of blindly firing right (`+1`)!
    3. If facing fails to flip after 3 nudges, `execute_turn` aborts (`fired=False`) instead of firing backwards!
    """
    from tnt_calc.hud_detectors import InWorldHpBar
    from tnt_calc.vision import apply_inworld_hp_fusion

    # 1. In-world self HP bar overrides far-away stray red speck outside box_rect (140226_T2 pattern!)
    det = FrameDetection(
        blue_dots=[DotCandidate(x=100.0, y=100.0, score=7.5, ring_ratio=0.95)],
        red_dots=[DotCandidate(x=80.0, y=155.0, score=5.5, ring_ratio=0.6)],  # stray off-viewport speck to LEFT of enemy!
        box_rect=(200.0, 50.0, 360.0, 145.0),
        box_width=160.0,
        box_height=95.0,
        viewport_aspect=16.0 / 9.0,
    )
    iw_self = InWorldHpBar(team="red", body_rx=0.50, body_ry=0.58, bar_rx=0.514, bar_ry=0.678, span_ratio=1.0, score=4.35)
    apply_inworld_hp_fusion(det, inworld_blue=None, inworld_red=iw_self, self_team="red", units_per_screen=12.0)
    assert det.self_dot is not None and 250.0 <= det.self_dot.x <= 310.0
    assert det.facing == -1  # Enemy (x=100) is strictly to our LEFT!

    # 2. Match-memory fallback preserves last confirmed LEFT facing when minimap enemy is temporarily absent
    params = PhysicsParams()
    sim = _SimulatedBallisticBattleDriver(stamina=240)
    sim.rage_ready = False
    sim.facing = "right"
    sim.sector_min_deg, sim.sector_max_deg, sim.angle_deg = 35.0, 67.0, 45.0
    det_missing = FrameDetection(
        self_dot=DotCandidate(x=30.0, y=100.0, score=5.0, ring_ratio=0.6),  # off-viewport stray!
        enemy_dot=DotCandidate(x=90.0, y=100.0, score=7.0, ring_ratio=0.9),
        box_rect=(220.0, 50.0, 360.0, 140.0),
        box_width=140.0,
        dx=5.1,
        dy=0.0,
        facing=1,  # wrong direction from off-viewport stray!
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )
    mem = {"last_dx": 9.4, "last_dy": 0.5, "last_facing": -1}
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=False, step_delay_s=0.01),
    )
    rep = ex.execute_turn(sim.capture_frame(), det_missing, match_team="red", match_memory=mem)
    assert rep.fired is True
    assert sim.facing == "left"  # Rejected off-viewport stray + used match_memory LEFT!

    # 3. Stuck facing guard: if driver refuses to flip facing, NEVER fire backwards!
    class _StuckFacingDriver(_SimulatedBallisticBattleDriver):
        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            if abs(rx - BTN_FACE_LEFT[0]) < 0.03:
                return (True, (0, 0))  # Refuse to flip!
            return super().touch_hold_norm(rx, ry, duration_ms)

    sim_stuck = _StuckFacingDriver(stamina=240)
    sim_stuck.facing = "right"
    det_left = FrameDetection(
        self_dot=DotCandidate(x=280.0, y=100.0, score=8.0, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=140.0, y=100.0, score=8.0, ring_ratio=0.95),
        box_rect=(200.0, 50.0, 360.0, 140.0),
        box_width=160.0,
        dx=10.5,
        dy=0.0,
        facing=-1,
        pass_visible=True,
    )
    ex_stuck = BallisticTurnExecutor(
        driver=sim_stuck,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(step_delay_s=0.01),
    )
    rep_stuck = ex_stuck.execute_turn(sim_stuck.capture_frame(), det_left, match_team="red")
    assert rep_stuck.fired is False
    assert rep_stuck.reason == "facing_flip_failed"
    assert sim_stuck.fired_hold_ms is None


def test_close_uphill_shot_calibrator_outlier_guard_and_dimmed_phantom_turn_block():
    """Regressions for:
    1. Close uphill shot (`dx=3.39, dy=+4.03`, `133352_T1`) picks high-margin angle/force (<55力) instead of 55°/85力!
    2. `PowerChargeCalibrator` rejects ±16力 false crimson glitches without corrupting `offset_ms`!
    3. `SniperAutoFarmer._is_ballistic_turn_actionable()` rejects dimmed post-Ultimate / victory frames!
    """
    from tnt_calc.auto_farm import SniperAutoFarmer

    params = PhysicsParams()
    dial = AngleDialState(facing="left", angle_deg=53.0, sector_min_deg=48.5, sector_max_deg=80.5, confidence=1.0)
    plan = plan_ballistic_turn(dx=3.39, dy=4.03, wind_eff=-2.0, dial=dial, params=params, det=None)
    assert plan is not None
    assert plan.target_angle_deg >= 63
    assert plan.target_force <= 48.0

    # Calibrator rejects ±16力 glitch (`134746_T3` / `135521_T3`)
    cal = PowerChargeCalibrator(ms_per_force=50.0, offset_ms=215.0)
    cal.observe_actual_force(target_force=14.0, held_ms=887, actual_force=31.6, prev_force=17.3)
    cal.observe_actual_force(target_force=25.4, held_ms=1464, actual_force=8.9, prev_force=25.0)
    assert cal.offset_ms == 215.0 and cal.samples == 0

    # Actionable turn gate rejects dimmed post-Ultimate/victory frames while allowing live turns
    f_dim = _render_synthetic_battle_hud(rage_ready=False, dimmed_slots=(0, 1, 2))
    f_live = _render_synthetic_battle_hud(rage_ready=False, dimmed_slots=())
    assert SniperAutoFarmer._is_ballistic_turn_actionable(f_dim) is False
    assert SniperAutoFarmer._is_ballistic_turn_actionable(f_live) is True


def test_battle_ai_panel_full_lifecycle_zero_start_without_bag_swap(tmp_path: Path, monkeypatch):
    """Verify `⚔ 对战` can launch from zero emulator (cold boot -> login -> create 1v1 room -> battle)
    via `TaskOrchestrator`, shares `ServerRegistry` & `AccountVault` with `🤖 挂机`, and NEVER checks bag/loadout!
    """
    from tnt_calc.task_orchestrator import TaskOrchestrator
    from tnt_calc.ui.battle_ai_panel import BattleAiPanel

    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    acc = vault.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="pvp_user", password="secret")

    cfg = AppConfig(pvp_emulator_index=0, pvp_server_id=BUILTIN_SERVER_QSEVEN, pvp_account_id=acc.account_id)
    panel = BattleAiPanel(cfg, registry=reg, vault=vault)
    panel.show()
    app.processEvents()

    pipe_cfg, job = panel.build_single_pipeline_job()
    assert job is not None
    assert job.server_id == BUILTIN_SERVER_QSEVEN
    assert job.account_id == acc.account_id
    assert pipe_cfg.combat_mode == "ballistic_ai"
    assert pipe_cfg.auto_boot_emulator is True
    assert pipe_cfg.auto_launch_and_login is True
    assert pipe_cfg.auto_enter_hall_create_room is True
    assert pipe_cfg.verify_and_equip_loadout is False
    assert pipe_cfg.auto_daily_signin is False
    assert pipe_cfg.respect_daily_quota is False

    # Drive full zero-start orchestration with deterministic hooks and verify exact stage sequence
    stages: List[str] = []

    class _PvpHooks:
        def ensure_emulator(self, idx: int) -> bool:
            stages.append(f"boot:{idx}")
            return True

        def login_account(self, srv, a, pwd: str) -> bool:
            stages.append(f"login:{srv.server_id}:{a.username}")
            return True

        def check_loadout(self, srv) -> bool:
            stages.append("BUG_LOADOUT_CALLED")
            return True

        def enter_arena_room(self, srv) -> bool:
            stages.append(f"room:{srv.server_id}")
            return True

        def farm_matches(self, srv, target: int, on_one) -> Tuple[str, int]:
            stages.append(f"battle:{target}")
            on_one()
            return ("DONE", 1)

        def finish_cleanup(self, idx, pkg, act) -> None:
            stages.append(f"cleanup:{act}")

    orch = TaskOrchestrator(reg, vault, pipe_cfg, test_hooks=_PvpHooks())
    assert orch.run_jobs_sync([job]) is True
    assert stages == ["boot:0", "login:qseven:pvp_user", "room:qseven", "battle:1"]
    assert "BUG_LOADOUT_CALLED" not in stages

    panel.close()
    app.processEvents()


def test_high_angle_dial_80_85_deg_and_servo_unverified_guard():
    """Regressions for v2.7.0 Match 2 (`80°`) and Match 4 (`83°`) Angle Dial blind spots:
    1. `read_angle_dial_state` cleanly reads `80°`, `83°`, and low `6°` rays despite the 4 cardinal white arrows!
    2. `_servo_angle_closed_loop` never returns a stale pre-hold angle (`52°`) if a post-hold frame loses the ray!
    """
    for deg_true in (6.0, 80.0, 83.0):
        f = _render_synthetic_battle_hud(
            facing="right",
            angle_deg=deg_true,
            sector_min_deg=max(-10.0, deg_true - 28.0),
            sector_max_deg=min(87.0, deg_true + 4.0),
        )
        # Stamp realistic white cardinal triangles (▲ ▼ ◀ ▶) at true HUD positions (rad=0.130..0.148*H)
        H, W, _ = f.shape
        cx, cy = int(round(DIAL_CENTER_XY[0] * W)), int(round(DIAL_CENTER_XY[1] * H))
        f[cy - int(0.146 * H) : cy - int(0.134 * H), cx - int(0.015 * H) : cx + int(0.015 * H)] = (245, 245, 245)
        f[cy + int(0.134 * H) : cy + int(0.146 * H), cx - int(0.015 * H) : cx + int(0.015 * H)] = (245, 245, 245)
        f[cy - int(0.012 * H) : cy + int(0.012 * H), cx - int(0.146 * H) : cx - int(0.130 * H)] = (245, 245, 245)
        f[cy - int(0.012 * H) : cy + int(0.012 * H), cx + int(0.130 * H) : cx + int(0.146 * H)] = (245, 245, 245)
        st = read_angle_dial_state(f)
        assert st.facing == "right"
        assert st.angle_deg is not None, f"Dial went blind at {deg_true}°!"
        assert abs(st.angle_deg - deg_true) <= 1.8, f"Expected ~{deg_true}°, got {st.angle_deg}°"

    # Servo unverified guard: if post-hold frame temporarily blanks the dial, never return stale 52°!
    f_start = _render_synthetic_battle_hud(facing="right", angle_deg=52.0, sector_min_deg=48.0, sector_max_deg=82.0)
    f_blank = np.full_like(f_start, 35)

    class _BlankAfterHoldDriver:
        def __init__(self) -> None:
            self.holds = 0

        def capture_frame(self):
            return f_start if self.holds == 0 else f_blank

        def touch_hold_norm(self, rx, ry, duration_ms=100):
            self.holds += 1
            return (True, "")

        def tap_norm(self, rx, ry):
            return (True, "")

    drv = _BlankAfterHoldDriver()
    ex = BallisticTurnExecutor(
        driver=drv,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(),
        turn_cfg=BallisticTurnConfig(step_delay_s=0.01),
    )
    _, ach = ex._servo_angle_closed_loop(f_start, target_deg=80)
    assert drv.holds == 1  # Stopped after 1 hold instead of jamming blindly 3 times into the ceiling!
    assert ach is None     # Never lies with stale pre-hold 52°!


def test_power_calibrator_2param_online_slope_and_offset_convergence():
    """Verify 2-parameter online (slope, offset) adaptation converges across 18..86力 within < 0.5力 MAE."""
    true_slope, true_offset = 51.4, 152.0
    cal = PowerChargeCalibrator(ms_per_force=50.0, offset_ms=240.0)
    prev = None
    for target_f in (20.0, 82.0, 35.0, 86.0, 18.0, 78.0, 45.0, 85.0):
        held = cal.hold_ms_for_force(target_f)
        actual_f = (held - true_offset) / true_slope
        cal.observe_actual_force(target_force=target_f, held_ms=held, actual_force=actual_f, prev_force=prev)
        prev = actual_f
    assert cal.samples == 8
    assert 50.8 <= cal.ms_per_force <= 52.0
    for check_f in (20.0, 50.0, 85.0):
        pred_actual = (cal.hold_ms_for_force(check_f) - true_offset) / true_slope
        assert abs(pred_actual - check_f) <= 0.55


def test_inworld_aspect_guard_match_memory_ring_guard_and_pulsing_dot_halo_clear():
    """Regressions for v2.7.0 Match 2/6 (`apply_inworld_hp_fusion` invalid-aspect overwrite),
    Match 7 (`match_memory` crater speck hijack), and pulsing-dot radius-9px terrain dome!
    """
    from tnt_calc.hud_detectors import InWorldHpBar
    from tnt_calc.vision import DotCandidate, FrameDetection, apply_inworld_hp_fusion, build_terrain_mask

    # 1. Match 2/6 guard: distorted 2.35-aspect box must NOT overwrite crisp real score=8.7 dot
    real_self = DotCandidate(x=172.8, y=24.7, score=8.74, ring_ratio=1.0)
    real_enemy = DotCandidate(x=51.0, y=98.5, score=9.87, ring_ratio=1.0)
    det_bad_box = FrameDetection(
        box_rect=(145.0, 124.0, 260.0, 173.0),  # ar = 2.35 (invalid interior box!)
        box_width=115.0,
        box_height=49.0,
        viewport_aspect=16.0 / 9.0,
        red_dots=[real_self],
        blue_dots=[real_enemy],
        self_dot=real_self,
        enemy_dot=real_enemy,
    )
    iw_r = InWorldHpBar(team="red", body_rx=0.505, body_ry=0.28, bar_rx=0.519, bar_ry=0.38, span_ratio=0.97, score=4.36)
    apply_inworld_hp_fusion(det_bad_box, inworld_blue=None, inworld_red=iw_r, self_team="red")
    assert det_bad_box.self_dot is real_self
    assert det_bad_box.dy is not None and det_bad_box.dy < -5.0

    # 2. Match 7 guard: weak ring_ratio=0.45 crater speck near stale match_memory must NOT beat crisp real enemy
    ex = BallisticTurnExecutor(
        driver=None,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(),
    )
    self_d = DotCandidate(x=303.0, y=109.0, score=8.98, ring_ratio=1.0)
    real_e = DotCandidate(x=117.6, y=144.1, score=8.43, ring_ratio=0.81)
    fake_e = DotCandidate(x=256.0, y=118.0, score=5.40, ring_ratio=0.45)
    det_m7 = FrameDetection(
        box_rect=(121.0, 33.0, 318.0, 151.0),
        box_width=197.0,
        box_height=118.0,
        viewport_aspect=16.0 / 9.0,
        red_dots=[self_d],
        blue_dots=[real_e, fake_e],
        self_dot=self_d,
        enemy_dot=real_e,
        dx=11.3,
        dy=-2.0,
        facing=-1,
    )
    ex._refine_detection_with_match_memory(det_m7, "red", {"last_enemy_xy": (256.0, 118.0)})
    assert det_m7.enemy_dot is real_e
    assert det_m7.dx > 10.0

    # 3. Large pulsing radius-6.5px ringed player dot on open sky leaves ZERO stone-dome halo above head
    mm = np.full((198, 320, 3), [0.55, 0.78, 0.92], dtype=np.float32)  # bright open blue sky
    mm[125:, :] = [0.42, 0.30, 0.16]  # flat brown ground
    mm[124:127, :] = [0.05, 0.05, 0.05]  # dark ground top outline
    yy, xx = np.mgrid[:198, :320]
    d_r = np.hypot(xx - 240.0, yy - 118.0)
    mm[(d_r >= 4.4) & (d_r <= 6.5)] = [0.04, 0.04, 0.04]  # large pulsing jet-black outline ring!
    mm[d_r < 4.4] = [0.95, 0.22, 0.20]
    p_dot = DotCandidate(x=240.0, y=118.0, score=9.0, ring_ratio=1.0)
    tmask, _ = build_terrain_mask(mm, None, [], [p_dot], bounds=(5, 2, 314, 195))
    # Entire open sky right above our head (`y=102..116, x=230..250`) must be 100% clear!
    assert not bool(tmask[102:117, 230:251].any()), "Phantom stone-dome halo appeared above pulsing player dot!"


def test_overhead_ceiling_detection_distinguishes_pirate_roof_from_eiffel_spire():
    """v2.7.2 regression: broad top-anchored hanging ceiling canopies (Pirate Ship / cave roof) MUST
    trigger `detect_overhead_ceiling() == True`, while bottom-up pointed spires (Eiffel Tower pyramid)
    and open-sky maps MUST return `False` so open-sky high lobs are never falsely blocked.
    """
    from tnt_calc.vision import detect_overhead_ceiling

    # 1. Pirate-Ship-style hanging roof canopy (broad at top y=10..78, open corridor y=79..112, wheel y=113..150)
    t_pirate = np.zeros((198, 318), dtype=bool)
    t_pirate[10:78, 105:195] = True       # broad hanging skull canopy (top_w=90 >= bot_w=90)
    t_pirate[114:155, 130:170] = True     # lower golden ship wheel in the middle
    t_pirate[142:190, 40:275] = True      # lower deck floor
    det_pirate = FrameDetection(
        self_dot=DotCandidate(x=240.0, y=138.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=75.0, y=138.0, score=9.0, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=t_pirate,
        terrain_scale=1.0,
        dx=11.0,
        dy=0.0,
        facing=-1,
    )
    has_c, bot_y, cov = detect_overhead_ceiling(det_pirate)
    assert has_c is True
    assert 70.0 <= bot_y <= 82.0
    assert cov >= 0.40

    # 2. Eiffel-Tower-style pointed bottom-up spire (narrow top needle widening downward: top_w < 0.78 * bot_w)
    t_eiffel = np.zeros((198, 318), dtype=bool)
    for y in range(20, 92):
        half_w = max(4, int(round(4 + (y - 20) * 0.38)))
        t_eiffel[y, 155 - half_w : 155 + half_w + 1] = True
    t_eiffel[100:185, 115:196] = True     # wide tower base underneath
    det_eiffel = FrameDetection(
        self_dot=DotCandidate(x=85.0, y=155.0, score=8.0, ring_ratio=0.9),
        enemy_dot=DotCandidate(x=230.0, y=145.0, score=8.0, ring_ratio=0.9),
        box_width=170.0,
        box_height=100.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(30, 2, 290, 194),
        terrain_mask=t_eiffel,
        terrain_scale=1.0,
        dx=10.2,
        dy=0.7,
        facing=1,
    )
    has_e, _, _ = detect_overhead_ceiling(det_eiffel)
    assert has_e is False, "Pointed bottom-up spire (Eiffel Tower shape) must NOT be misclassified as a ceiling!"

    # 3. Open-sky map with only low ground returns False
    t_open = np.zeros((198, 318), dtype=bool)
    t_open[142:190, 20:300] = True
    det_open = FrameDetection(
        self_dot=DotCandidate(x=240.0, y=138.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=75.0, y=138.0, score=9.0, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=t_open,
        terrain_scale=1.0,
        dx=11.0,
        dy=0.0,
        facing=-1,
    )
    assert detect_overhead_ceiling(det_open)[0] is False


def test_overhead_ceiling_blocks_top_exit_threads_corridor_and_slope_walks_out_of_dot_hole():
    """v2.7.2 regression for Pirate Ship (`auto_match_20261228_163337_656_19`):
    1. Exiting top minimap border (`my < by1`) at 79° is marked `ceiling_blocked=True, out_of_bounds=True`
       on roofed maps, while open-sky maps still permit high-lob arcs above `by1`.
    2. With middle corridor open around ~44°..52°, BOTH `smart_siege` and `high_lob` pick a centered
       clean `穿隙半抛`/`穿隙平射` shot instead of smashing the hanging ceiling.
    3. When trapped on a steep uphill dome slope (`[64°..86°]`) with a cleared radius-8px dot hole
       directly under `self_dot`, `_compute_needed_slope_angle_delta` demands a negative angle shift
       AND `estimate_slope_reposition_direction` skips the cleared hole onto adjacent flat deck!
    """
    from tnt_calc.ballistic_ai import estimate_slope_reposition_direction
    from tnt_calc.physics import solve_force_for_angle
    from tnt_calc.vision import check_trajectory_obstruction, detect_overhead_ceiling

    params = PhysicsParams()
    # Canonical 1:1 minimap: ppu_x = 180 / 12 = 15 px/u.
    # self=(240, 145), enemy=(75, 145) -> dx = 165 / 15 = 11.0 距, dy = 0.0, facing = -1 (left).
    t_roof = np.zeros((198, 318), dtype=bool)
    # Hanging Pirate-Skull roof across center y=10..88 (leaves open middle corridor y=89..112!)
    t_roof[10:89, 105:210] = True
    # Lower ship-wheel hump at center y=115..160 (blocks flat shots <= 38°)
    t_roof[115:165, 138:178] = True
    # Sloped dome under self (x=228..252, rising uphill to the left) flattening into flat deck at x=204..228!
    t_roof[138:180, 200:230] = True  # flat crest deck to the left (slope=0°)
    for x in range(230, 260):
        y_top = 138 + int(round((x - 230) * 0.45))  # steep uphill slope facing left (~+24°)
        t_roof[y_top:180, x] = True
    # Simulate `build_terrain_mask`'s cleared dot-suppression hole (r=8px) around self=(240, 145)
    yy, xx = np.ogrid[:198, :318]
    t_roof[((xx - 240) ** 2 + (yy - 145) ** 2) <= 8**2] = False
    t_roof[146:180, 50:105] = True

    det_roof = FrameDetection(
        self_dot=DotCandidate(x=240.0, y=145.0, score=9.2, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=75.0, y=145.0, score=9.2, ring_ratio=1.0),
        box_width=180.0,
        box_height=105.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=t_roof,
        terrain_scale=1.0,
        dx=11.0,
        dy=0.0,
        facing=-1,
    )
    ceil_info = detect_overhead_ceiling(det_roof)
    assert ceil_info[0] is True

    # 1. 79° exits above top border -> strictly blocked & flagged ceiling_blocked on roofed map, clean on open sky
    sol_79 = solve_force_for_angle(11.0, 0.0, 0.0, 79.0, params, max_force=98.5)
    assert sol_79 is not None
    obs_79_roof = check_trajectory_obstruction(det_roof, sol_79, 11.0, 0.0, 0.0, params, overhead_ceiling=ceil_info)
    assert obs_79_roof.blocked is True
    assert obs_79_roof.out_of_bounds is True
    assert obs_79_roof.ceiling_blocked is True

    t_open = t_roof.copy()
    t_open[0:100, :] = False  # remove ceiling -> pure open sky
    det_open = FrameDetection(
        self_dot=det_roof.self_dot,
        enemy_dot=det_roof.enemy_dot,
        box_width=det_roof.box_width,
        box_height=det_roof.box_height,
        viewport_aspect=det_roof.viewport_aspect,
        minimap_bounds=det_roof.minimap_bounds,
        terrain_mask=t_open,
        terrain_scale=1.0,
        dx=11.0,
        dy=0.0,
        facing=-1,
    )
    obs_79_open = check_trajectory_obstruction(det_open, sol_79, 11.0, 0.0, 0.0, params)
    assert obs_79_open.blocked is False and obs_79_open.out_of_bounds is False

    # 2. When corridor angles are reachable ([38°..75°]), BOTH smart_siege & high_lob thread the middle gap!
    dial_flat = AngleDialState(facing="left", angle_deg=55.0, sector_min_deg=38.0, sector_max_deg=75.0, confidence=1.0)
    for style in ("smart_siege", "high_lob"):
        p_flat = plan_ballistic_turn(dx=11.0, dy=0.0, wind_eff=0.0, dial=dial_flat, params=params, det=det_roof, tactic_style=style)
        assert p_flat is not None
        assert p_flat.is_dig_shot is False
        assert p_flat.obstruction.ceiling_blocked is False
        assert p_flat.tier_tag in ("穿隙半抛", "穿隙平射")
        assert 40 <= p_flat.target_angle_deg <= 54

    # 3. When trapped uphill at [64°..86°], NEVER pick 79° top-exiter; demand negative angle shift & walk left!
    dial_trap = AngleDialState(facing="left", angle_deg=79.0, sector_min_deg=64.0, sector_max_deg=86.0, confidence=1.0)
    p_trap = plan_ballistic_turn(dx=11.0, dy=0.0, wind_eff=0.0, dial=dial_trap, params=params, det=det_roof)
    assert p_trap is not None
    assert p_trap.is_dig_shot is True
    assert p_trap.obstruction.out_of_bounds is False  # rejected 79° out-of-top-border!

    ex = BallisticTurnExecutor(driver=None, params=params, calibrator=PowerChargeCalibrator())  # type: ignore[arg-type]
    need_delta = ex._compute_needed_slope_angle_delta(
        dx=11.0, dy=0.0, wind_eff=0.0, dial=dial_trap, det=det_roof, cur_plan=p_trap
    )
    assert need_delta <= -10.0
    walk_dir = estimate_slope_reposition_direction(
        det_roof,
        req_facing_sign=-1,
        need_angle_delta=need_delta,
        cur_slope_hint_deg=float(dial_trap.sector_min_deg - 42.0),
    )
    assert walk_dir == "left"


def test_unreachable_headwind_high_sector_demands_lower_angle_walks_right_and_never_fires_85_deg():
    """v2.8.1 regression for Penguin Submarine Turn 2 (`auto_match_20261228_192829_397_01`):
    1. Facing right on a steep uphill sector `[68°..86°]` at long headwind range (`dx=23.14, dy=-0.18,
       wind_eff=-4.2`), ALL angles in `[69°..85°]` are out of range (`cur_plan is None`), while lower
       angles (`~60°`) are reachable (even if partially obstructed as `dig_shot`)!
       `_compute_needed_slope_angle_delta` MUST return NEGATIVE (`< 0`, lower angle), NEVER `+16°`!
    2. Even at extreme distance (`dx=36, wind_eff=-6`) where `hypo_plan` is ALSO `None`, the physics
       `landing_x` scan MUST still demand lowering angle (`< 0`) and extreme fallback inside `[70°..85°]`
       MUST pick `70°` (`w_lo`, farthest reach) rather than `85°` straight up into the sky!
    3. On Penguin-Submarine-like left-edge terrain (wall/edge to left, downhill valley to right),
       `estimate_slope_reposition_direction` MUST pick `"right"`.
    """
    from tnt_calc.ballistic_ai import _best_range_angle_in_sector, estimate_slope_reposition_direction

    params = PhysicsParams()
    # Minimap 198x318, self near left edge at (45, 91), downhill valley to the right, tall penguin dome ahead
    t_sub = np.zeros((198, 318), dtype=bool)
    t_sub[92:165, 38:52] = True
    for x in range(52, 70):
        y_top = 92 + int(round((x - 52) * 0.40))  # smooth downhill slope to the right (lowers right-facing sector!)
        t_sub[y_top:165, x] = True
    t_sub[99:165, 70:290] = True
    # Tall dome ahead at x=66..95 rising up to y=42 so 60° clips its rim (`is_dig_shot=True` in hypo_plan!)
    t_sub[42:105, 66:96] = True

    det_sub = FrameDetection(
        self_dot=DotCandidate(x=45.0, y=91.0, score=10.5, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=271.0, y=93.0, score=10.1, ring_ratio=1.0),
        box_width=117.3,
        box_height=69.3,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(37, 2, 274, 168),
        terrain_mask=t_sub,
        terrain_scale=1.0,
        dx=23.14,
        dy=-0.18,
        facing=1,
        wind_dir=-1,
        wind_mag=4.2,
    )
    dial_steep = AngleDialState(facing="right", angle_deg=68.9, sector_min_deg=68.0, sector_max_deg=86.0, confidence=1.0)
    cur_plan = plan_ballistic_turn(dx=23.14, dy=-0.18, wind_eff=-4.2, dial=dial_steep, params=params, det=det_sub)
    assert cur_plan is None  # All [69..85] out of range in -4.2 headwind!

    ex = BallisticTurnExecutor(driver=None, params=params, calibrator=PowerChargeCalibrator())  # type: ignore[arg-type]
    need = ex._compute_needed_slope_angle_delta(
        dx=23.14, dy=-0.18, wind_eff=-4.2, dial=dial_steep, det=det_sub, cur_plan=cur_plan
    )
    assert need <= -5.0, f"Expected negative (lower-angle) delta, got {need}"

    walk_dir = estimate_slope_reposition_direction(
        det_sub, req_facing_sign=1, need_angle_delta=need, cur_slope_hint_deg=26.0
    )
    assert walk_dir == "right"

    # Extreme out-of-range case where even ±30° hypo_plan is None: still demands lowering angle & picks w_lo!
    need_ext = ex._compute_needed_slope_angle_delta(
        dx=36.0, dy=-0.18, wind_eff=-6.0, dial=dial_steep, det=det_sub, cur_plan=None
    )
    assert need_ext <= -10.0
    fb = _best_range_angle_in_sector(23.14, -0.18, -4.2, 70, 85, params, max_force=98.5)
    assert fb is not None
    assert fb[0] == 70 and fb[1] >= 95.0


def test_slope_walk_closed_loop_reverses_when_step1_worsens_live_angle_sector():
    """Closed-loop self-correction: if step 1 walks in a direction that actually worsens the live
    angle dial (`[68°..86°]` -> `[71°..86°]` when lowering angle is required), and the opposite
    direction has verified safe ground, `_maybe_reposition_on_slope` MUST automatically reverse
    direction on step 2 and unlock the reachable shot!
    """
    params = PhysicsParams()
    t_both = np.zeros((198, 318), dtype=bool)
    # Trick minimap: make LEFT slope high-on-left / low-on-right (downhill when facing right!) so step 1 picks "left",
    # while BOTH sides have safe walkable ground
    t_both[120:170, 30:290] = True
    for x in range(110, 146):
        y_top = 120 - int(round((146 - x) * 0.30))
        t_both[y_top:170, x] = True

    det_both = FrameDetection(
        self_dot=DotCandidate(x=150.0, y=119.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=280.0, y=119.0, score=9.0, ring_ratio=1.0),
        box_width=67.5,
        box_height=40.0,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(10, 2, 308, 194),
        terrain_mask=t_both,
        terrain_scale=1.0,
        dx=23.1,
        dy=0.0,
        facing=1,
        wind_dir=-1,
        wind_mag=4.2,
        pass_visible=True,
    )

    class _ReverseHealDriver(_SimulatedBallisticBattleDriver):
        def __init__(self) -> None:
            super().__init__(stamina=280)
            self.facing = "right"
            self.sector_min_deg = 68.0
            self.sector_max_deg = 86.0
            self.angle_deg = 69.0

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            res = super().touch_hold_norm(rx, ry, duration_ms)
            if abs(rx - BTN_FACE_LEFT[0]) < 0.03 and duration_ms >= 180:
                # Walking left actually WORSENS sector from [68..86] to [71..86]!
                self.sector_min_deg = 71.0
                self.sector_max_deg = 86.0
                self.angle_deg = 72.0
            elif abs(rx - BTN_FACE_RIGHT[0]) < 0.03 and duration_ms >= 180:
                # Reversing to walk right unlocks [50..68]!
                self.sector_min_deg = 50.0
                self.sector_max_deg = 68.0
                self.angle_deg = 60.0
            return res

        def analyze_live(self, _frame: np.ndarray) -> FrameDetection:
            return det_both

    sim = _ReverseHealDriver()
    logs: List[str] = []
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(
            use_all_in_props=True,
            use_ultimate=False,
            allow_slope_walk=True,
            slope_walk_ms=280,
            step_delay_s=0.01,
        ),
        on_log=logs.append,
        analyze_fn=sim.analyze_live,
    )
    rep = ex.execute_turn(sim.capture_frame(), det_both, match_team="red")
    assert rep.fired is True
    assert len(sim.walk_moves) >= 2
    assert sim.walk_moves[0][0] == "left"
    assert sim.walk_moves[1][0] == "right"
    assert any("自动调头向右" in m for m in logs)
    assert rep.planned_angle_deg is not None and 50 <= rep.planned_angle_deg <= 65


def test_stop_event_aborts_before_firing_shot():
    """Pressing F4 stop mid-turn must abort cleanly BEFORE pressing the fire button."""
    import threading

    params = PhysicsParams()
    stop_ev = threading.Event()
    sim = _SimulatedBallisticBattleDriver(stamina=240)
    sim.facing = "right"
    sim.sector_min_deg, sim.sector_max_deg, sim.angle_deg = 20.0, 68.0, 22.0
    sim.rage_ready = False

    orig_hold = sim.touch_hold_norm

    def _hold_and_stop(rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
        res = orig_hold(rx, ry, duration_ms)
        # User hits F4 stop right after angle adjustment begins!
        stop_ev.set()
        return res

    sim.touch_hold_norm = _hold_and_stop  # type: ignore[method-assign]
    det = FrameDetection(
        self_dot=DotCandidate(x=100.0, y=120.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=240.0, y=120.0, score=9.0, ring_ratio=1.0),
        box_rect=(40.0, 40.0, 220.0, 160.0),
        box_width=180.0,
        dx=9.3,
        dy=0.0,
        facing=1,
        wind_dir=0,
        wind_mag=0.0,
        pass_visible=True,
    )
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=params,
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(tactic_style="high_lob", step_delay_s=0.01),
        stop_event=stop_ev,
    )
    rep = ex.execute_turn(sim.capture_frame(), det, match_team="red")
    assert rep.fired is False
    assert rep.reason == "stopped"
    assert sim.fired_hold_ms is None


def test_v2172_upgraded_46pct_damage_boost_and_slot3_medkit_isolation():
    """Regression test for v2.17.2:
    1. Upgraded damage-boost icons (`46%`, `50%`, etc.) carry heavy golden text/border (`gold_amber ~= 0.46`)
       on top of the crimson arrow (`true_crimson ~= 0.19`). Slot 0 MUST still classify as `damage_boost`
       (both lit and dimmed), NEVER `extra_shots` (which caused unobstructed turns to fire plain `平A`).
    2. Battlefield pickup items in Slots 3..5 (especially a red-cross Medical Kit `医疗包` in Slot 3 or blue
       Freeze item in Slot 4) MUST strictly classify as `other`, NEVER `damage_boost` / `trident`, so the AI
       taps Slot 0 twice for real double damage boost and NEVER consumes Slot 3's Medical Kit!
    """
    f = _render_synthetic_battle_hud(
        facing="left",
        angle_deg=59.0,
        sector_min_deg=47.0,
        sector_max_deg=84.0,
        rage_ready=False,
        active_slots=("damage_boost", "extra_shots", "trident", "empty", "empty", "empty"),
    )
    H, W = f.shape[:2]

    # Paint realistic upgraded 46% icon in Slot 0: upper crimson arrow + heavy bright gold 46% lower half/border
    sx0, sy0 = SKILL_SLOT_XYS[0]
    x1, x2 = int(round((sx0 - 0.020) * W)), int(round((sx0 + 0.020) * W))
    y1, y2 = int(round((sy0 - 0.028) * H)), int(round((sy0 + 0.028) * H))
    f[y1:y2, x1:x2] = (232, 188, 42)  # Heavy bright gold background/text (~55% gold_amber)
    ph = y2 - y1
    pw = x2 - x1
    # Upper crimson arrow occupying ~20% of full patch (~36% of upper half)
    f[y1 + 2 : y1 + int(ph * 0.50), x1 + int(pw * 0.22) : x1 + int(pw * 0.72)] = (224, 34, 36)
    f[y1 + 4 : y2 - 4 : 5, x1 + 4 : x2 - 4] = (26, 28, 34)  # Crisp internal strokes

    # Paint a bright white + crimson-red Medical Kit (`医疗包`) in Slot 3 and cyan Freeze prop in Slot 4
    sx3, sy3 = SKILL_SLOT_XYS[3]
    mx1, mx2 = int(round((sx3 - 0.020) * W)), int(round((sx3 + 0.020) * W))
    my1, my2 = int(round((sy3 - 0.028) * H)), int(round((sy3 + 0.028) * H))
    f[my1:my2, mx1:mx2] = (242, 244, 246)  # White medical box
    f[my1 + 4 : my1 + int((my2 - my1) * 0.60), mx1 + 8 : mx2 - 8] = (220, 28, 36)  # Big crimson red cross!
    f[my1 + 5 : my2 - 5 : 6, mx1 + 6 : mx2 - 6] = (32, 32, 36)

    sx4, sy4 = SKILL_SLOT_XYS[4]
    fx1, fx2 = int(round((sx4 - 0.020) * W)), int(round((sx4 + 0.020) * W))
    fy1, fy2 = int(round((sy4 - 0.028) * H)), int(round((sy4 + 0.028) * H))
    f[fy1:fy2, fx1:fx2] = (32, 175, 245)  # Blue pickup item
    f[fy1 + 5 : fy2 - 5 : 6, fx1 + 6 : fx2 - 6] = (22, 30, 42)

    slots = classify_skill_bar_slots(f)
    assert slots[0].kind == "damage_boost" and slots[0].available is True, f"got slot0={slots[0]}"
    assert slots[1].kind == "extra_shots" and slots[1].available is True, f"got slot1={slots[1]}"
    assert slots[2].kind == "trident" and slots[2].available is True, f"got slot2={slots[2]}"
    assert slots[3].kind == "other", f"Slot 3 Medkit must be 'other', got {slots[3]}"
    assert slots[4].kind == "other", f"Slot 4 pickup must be 'other', got {slots[4]}"
    assert slots[5].kind == "empty"

    # Dimmed (post-shot / stamina-depleted) 46% in Slot 0 must also stay `damage_boost` with `available=False`
    f_dim = np.clip(f.astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
    slots_dim = classify_skill_bar_slots(f_dim)
    assert slots_dim[0].kind == "damage_boost" and slots_dim[0].available is False, f"got dim slot0={slots_dim[0]}"
    assert slots_dim[3].kind == "other" and slots_dim[3].available is False

    # End-to-end verification: unobstructed turn taps Slot 0 TWICE and NEVER taps Slot 3 (Medkit)!
    tapped_slots: List[int] = []

    class _Recording46Driver:
        def __init__(self, frame_u8: np.ndarray):
            self._frame = frame_u8
            self.fired_ms: Optional[int] = None

        def capture_frame(self) -> np.ndarray:
            return self._frame.copy()

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            for i, (sx, sy) in enumerate(SKILL_SLOT_XYS):
                if abs(rx - sx) < 0.02 and abs(ry - sy) < 0.03:
                    tapped_slots.append(i)
            return (True, (int(rx * W), int(ry * H)))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 80) -> Tuple[bool, Tuple[int, int]]:
            if rx > 0.80 and ry > 0.72:
                self.fired_ms = duration_ms
            return (True, (int(rx * W), int(ry * H)))

    drv = _Recording46Driver(f)
    det = FrameDetection(
        self_dot=DotCandidate(x=425.0, y=160.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=255.0, y=163.0, score=10.0, ring_ratio=1.0),
        box_rect=(321.0, 95.0, 492.0, 196.0),
        box_width=171.0,
        dx=11.9,
        dy=-0.3,
        facing=-1,
        wind_dir=1,
        wind_mag=5.7,
        pass_visible=True,
    )
    ex = BallisticTurnExecutor(
        driver=drv,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(ms_per_force=51.25, offset_ms=160.0),
        turn_cfg=BallisticTurnConfig(tactic_style="smart_siege", step_delay_s=0.01),
    )
    rep = ex.execute_turn(f, det, match_team="blue")
    assert rep.fired is True
    assert rep.props_used == ["+43%增伤", "+43%增伤"]
    assert tapped_slots == [0, 0], f"Expected two taps on Slot 0 (46%), got {tapped_slots}"
    assert 3 not in tapped_slots, "MUST NEVER tap Slot 3 (Medical Kit)!"




