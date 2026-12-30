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


def test_dev_parent_anchoring_unifies_onedir_exe_with_parent_dist_data(monkeypatch, tmp_path: Path):
    import sys
    from tnt_calc.account_vault import AccountVault
    from tnt_calc.profiles import (
        AppConfig,
        get_app_dir,
        get_exe_dir,
        get_user_data_dir,
        is_dev_unlimited_recording,
    )
    from tnt_calc.server_registry import ServerRegistry

    dist_dir = tmp_path / "dist"
    app_sub = dist_dir / "TNT弹道计算器"
    app_sub.mkdir(parents=True)
    fake_exe = app_sub / "TNT弹道计算器.exe"
    fake_exe.write_bytes(b"")
    (dist_dir / "dev_unlimited.flag").write_text("dev\n", encoding="utf-8")

    # Seed existing developer vault, server state & config inside parent dist/
    vault0 = AccountVault(path=dist_dir / "automation_vault.json")
    vault0.add_or_update_account(server_id="qseven", username="dev_user", password="secret_pw")
    vault0.save()
    cfg0 = AppConfig()
    cfg0.self_team = "red"
    cfg0.save(dist_dir / "profiles.json")
    reg0 = ServerRegistry(path=dist_dir / "automation_state.json")
    reg0.record_scanned_packages("inst0", ["com.qsevenstar.game.u50"])
    reg0.save()

    monkeypatch.delenv("TNT_DATA_DIR", raising=False)
    monkeypatch.delenv("TNT_DEV_UNLIMITED", raising=False)
    monkeypatch.delenv("TNT_PURE_RELEASE", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert get_exe_dir() == app_sub
    assert get_app_dir() == dist_dir
    assert get_user_data_dir() == dist_dir
    assert is_dev_unlimited_recording() is True

    # Default loaders automatically attach to parent dist/ without any manual copying
    loaded_vault = AccountVault.load()
    assert loaded_vault.path == dist_dir / "automation_vault.json"
    assert len(loaded_vault.list_accounts("qseven")) == 1
    assert loaded_vault.get_password("qseven:dev_user") == "secret_pw"

    loaded_cfg = AppConfig.load()
    assert loaded_cfg.self_team == "red"

    loaded_reg = ServerRegistry.load()
    assert loaded_reg.path == dist_dir / "automation_state.json"
    assert loaded_reg.scanned_packages.get("inst0") == ["com.qsevenstar.game.u50"]


def test_end_user_persistent_data_dir_auto_migration_and_portable_override(monkeypatch, tmp_path: Path):
    import sys
    from tnt_calc.account_vault import AccountVault
    from tnt_calc.profiles import AppConfig, get_app_dir, get_user_data_dir

    local_app = tmp_path / "local_appdata"
    v216_dir = tmp_path / "v216" / "TNT弹道计算器"
    v217_dir = tmp_path / "v217" / "TNT弹道计算器"
    v216_dir.mkdir(parents=True)
    v217_dir.mkdir(parents=True)
    exe_216 = v216_dir / "TNT弹道计算器.exe"
    exe_217 = v217_dir / "TNT弹道计算器.exe"
    exe_216.write_bytes(b"")
    exe_217.write_bytes(b"")

    # Seed legacy end-user vault & config beside v2.16.0 exe
    legacy_vault = AccountVault(path=v216_dir / "automation_vault.json")
    legacy_vault.add_or_update_account(server_id="qseven", username="player1", password="pw1")
    legacy_vault.save()
    legacy_cfg = AppConfig()
    legacy_cfg.angle_min = 22.0
    legacy_cfg.save(v216_dir / "profiles.json")

    monkeypatch.delenv("TNT_DATA_DIR", raising=False)
    monkeypatch.delenv("TNT_DEV_UNLIMITED", raising=False)
    monkeypatch.delenv("TNT_PURE_RELEASE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_216))

    expected_persist = local_app / "TNTBallisticsCalculator"
    # Bulky logs stay in unpacked exe folder; lightweight user configs persist in LOCALAPPDATA
    assert get_app_dir() == v216_dir
    assert get_user_data_dir() == expected_persist

    # First load migrates non-destructively from v216_dir -> LOCALAPPDATA
    v_loaded = AccountVault.load()
    c_loaded = AppConfig.load()
    assert v_loaded.path == expected_persist / "automation_vault.json"
    assert v_loaded.get_password("qseven:player1") == "pw1"
    assert c_loaded.angle_min == 22.0
    assert (v216_dir / "automation_vault.json").is_file()  # legacy file preserved untouched

    # Upgrading to a brand-new v2.17 folder seamlessly inherits encrypted accounts & settings!
    monkeypatch.setattr(sys, "executable", str(exe_217))
    assert get_app_dir() == v217_dir
    assert get_user_data_dir() == expected_persist
    v_up = AccountVault.load()
    c_up = AppConfig.load()
    assert v_up.get_password("qseven:player1") == "pw1"
    assert c_up.angle_min == 22.0

    # Explicit portable.flag beside exe opts back into exe-local configs
    (v217_dir / "portable.flag").write_text("portable\n", encoding="utf-8")
    assert get_user_data_dir() == v217_dir

    # Parent migration strictly requires legacy single-file `TNT弹道计算器.exe` in parent
    fresh_local = tmp_path / "local_appdata_2"
    monkeypatch.setenv("LOCALAPPDATA", str(fresh_local))
    stray_parent = tmp_path / "stray_parent"
    stray_sub = stray_parent / "TNT弹道计算器"
    stray_sub.mkdir(parents=True)
    stray_exe = stray_sub / "TNT弹道计算器.exe"
    stray_exe.write_bytes(b"")
    (stray_parent / "profiles.json").write_text('{"self_team": "red"}', encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(stray_exe))
    assert AppConfig.load().self_team == "blue"  # ignored because parent has no legacy exe

    # When parent DOES contain legacy single-file exe, one-time migration succeeds
    (stray_parent / "TNT弹道计算器.exe").write_bytes(b"")
    assert AppConfig.load().self_team == "red"

