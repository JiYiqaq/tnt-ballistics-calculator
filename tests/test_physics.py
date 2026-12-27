# -*- coding: utf-8 -*-
"""Regression & accuracy tests for TNT ballistic solver and calibration."""

from __future__ import annotations

import math
from pathlib import Path

from tnt_calc.calibration import (
    CalibrationSample,
    calibrate_full_params,
    calibrate_wind_accel,
    evaluate_reference_table,
)
from tnt_calc.physics import (
    PhysicsParams,
    landing_x,
    recommend_shots,
    sample_trajectory,
    solve_force_for_angle,
)
from tnt_calc.profiles import AppConfig, ServerProfile
from tnt_calc.reference_table import iter_reference_points


def test_reference_table_completeness():
    pts = iter_reference_points()
    assert len(pts) == 300


def test_default_model_accuracy_against_300_point_table():
    params = PhysicsParams()
    mae, rmse, max_e, within_02, total = evaluate_reference_table(params)
    assert total == 300
    assert mae < 0.12, f"MAE too high: {mae}"
    assert rmse < 0.17, f"RMSE too high: {rmse}"
    assert max_e < 0.85, f"MaxErr too high: {max_e}"
    assert within_02 >= 250, f"Too few points within 0.2 force: {within_02}/{total}"


def test_elevation_and_wind_roundtrip():
    params = PhysicsParams(wind_accel=0.032)
    cases = [
        (10.0, 0.0, 0.0, 65.0),
        (12.0, 2.5, 2.0, 65.0),     # 低打高 + 顺风
        (12.0, -3.0, -2.5, 50.0),   # 高打低 + 逆风
        (6.0, 1.8, -3.5, 45.0),     # 近距打高 + 强逆风
        (22.0, -1.5, 3.0, 37.0),    # 远距打低 + 顺风
        (1.5, 0.5, 0.0, 30.0),      # 极近距
    ]
    for dx, dy, w, ang in cases:
        sol = solve_force_for_angle(dx, dy, w, ang, params)
        assert sol is not None, f"Failed to solve case {(dx, dy, w, ang)}"
        assert 0.0 < sol.force <= 100.0
        # Verify forward simulation actually lands at dx within 1e-3
        x_off = min(dx * 0.5, params.x_offset) if dx <= params.x_offset else params.x_offset
        hit = landing_x(ang, sol.force, dy, w, params, branch=sol.branch, x_offset_override=x_off)
        assert hit is not None
        assert abs(hit[0] - dx) < 1e-3, f"Landing mismatch: {hit[0]} vs {dx}"
        # Trajectory sampling starts at (0,0) and ends at (dx, dy)
        traj = sample_trajectory(sol, dx, dy, w, params, num_points=40)
        assert traj[0] == (0.0, 0.0)
        assert traj[-1] == (dx, dy)
        assert max(p[1] for p in traj) >= max(0.0, dy) - 1e-6


def test_tnt_95_power_2_5_wind_equals_one_degree():
    """Verify default TNT wind_accel satisfies: at F≈95 high throw, ±2.5 wind == ±1°."""
    params = PhysicsParams()
    for d in (10.0, 12.0, 15.0):
        ang0 = 90.0 - d
        s0 = solve_force_for_angle(d, 0.0, 0.0, ang0, params)
        s_tail = solve_force_for_angle(d, 0.0, +2.5, ang0 + 1.0, params)
        s_head = solve_force_for_angle(d, 0.0, -2.5, ang0 - 1.0, params)
        assert s0 and s_tail and s_head
        assert abs(s_tail.force - s0.force) < 0.35, f"d={d} tail drift: {s_tail.force} vs {s0.force}"
        assert abs(s_head.force - s0.force) < 0.35, f"d={d} head drift: {s_head.force} vs {s0.force}"


def test_wind_direction_physics_sign():
    """Tailwind should reduce required force; headwind should increase it."""
    params = PhysicsParams(wind_accel=0.032)
    s_zero = solve_force_for_angle(10.0, 0.0, 0.0, 65.0, params)
    s_tail = solve_force_for_angle(10.0, 0.0, +2.0, 65.0, params)
    s_head = solve_force_for_angle(10.0, 0.0, -2.0, 65.0, params)
    assert s_zero and s_tail and s_head
    assert s_tail.force < s_zero.force < s_head.force


def test_vacuum_fallback_exactness():
    params = PhysicsParams(gravity=1.0, v_scale=0.1, v_offset=0.0, drag=0.0, x_offset=0.0, wind_accel=0.0)
    # In vacuum: range = v0^2 * sin(2*theta) / g => for theta=45, d=16 => v0=4 => F=40
    sol = solve_force_for_angle(16.0, 0.0, 0.0, 45.0, params)
    assert sol is not None
    assert abs(sol.force - 40.0) < 1e-4


def test_recommend_shots_returns_sorted_strategies():
    params = PhysicsParams()
    recs = recommend_shots(10.0, 0.0, 1.5, 10.0, 85.0, params, custom_angle=62.0)
    assert len(recs) >= 5
    assert recs[0].tag == "自定义"
    assert abs(recs[0].angle_deg - 62.0) < 1e-6
    assert all(0.0 < s.force <= 100.0 for s in recs)


def test_single_shot_wind_calibration_exact_recovery():
    true_params = PhysicsParams(wind_accel=0.0195)
    base_params = PhysicsParams(wind_accel=0.0320)  # wrong initial guess
    samples = []
    for ang, f, w, dy in [(65.0, 55.0, 3.0, 0.0), (50.0, 60.0, -2.5, 1.2)]:
        hit = landing_x(ang, f, dy, w, true_params)
        assert hit is not None
        samples.append(CalibrationSample(target_dx=10.0, dy=dy, wind_eff=w, angle_deg=ang, force=f, actual_dx=hit[0]))
    report = calibrate_wind_accel(samples, base_params)
    assert abs(report.params.wind_accel - true_params.wind_accel) < 1e-5
    assert report.mae_dx < 1e-4


def test_full_calibration_recovers_modified_server_physics():
    true_params = PhysicsParams(
        gravity=1.0, v_scale=0.084, v_offset=0.02, drag=0.065, x_offset=0.25, wind_accel=0.022
    )
    init_params = PhysicsParams()
    shots = [
        (37.0, 30.0, 0.0, 0.0),
        (37.0, 65.0, 0.0, 0.0),
        (65.0, 45.0, 0.0, 0.0),
        (65.0, 80.0, 0.0, 0.0),
        (20.0, 55.0, 0.0, 0.0),
        (75.0, 70.0, 0.0, 0.0),
        (65.0, 60.0, 2.5, 0.0),
        (50.0, 55.0, -3.0, 1.0),
    ]
    samples = []
    for ang, f, w, dy in shots:
        hit = landing_x(ang, f, dy, w, true_params)
        assert hit is not None
        samples.append(CalibrationSample(target_dx=hit[0], dy=dy, wind_eff=w, angle_deg=ang, force=f, actual_dx=hit[0]))
    report = calibrate_full_params(samples, init_params, fit_wind=True)
    assert report.mae_dx < 0.05
    assert abs(report.params.wind_accel - true_params.wind_accel) < 0.002


def test_profile_persistence_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "profiles.json"
    cfg = AppConfig()
    cfg.active_profile = "TNT Q-Seven（私服可标定档）"
    cfg.calibrated_screen_px = 960.0
    cfg.upsert_profile(ServerProfile("测试自定义档", "测试", PhysicsParams(wind_accel=0.015), builtin=False))
    cfg.save(cfg_path)

    loaded = AppConfig.load(cfg_path)
    assert loaded.active_profile == "TNT Q-Seven（私服可标定档）"
    assert loaded.calibrated_screen_px == 960.0
    assert abs(loaded.get_profile("测试自定义档").params.wind_accel - 0.015) < 1e-9
    assert loaded.delete_profile("测试自定义档") is True


def test_frozen_app_dir_resolves_beside_executable(monkeypatch, tmp_path: Path):
    import sys
    from tnt_calc.profiles import get_app_dir

    fake_exe = tmp_path / "TNT弹道计算器.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert get_app_dir() == tmp_path

