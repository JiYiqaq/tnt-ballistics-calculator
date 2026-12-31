# -*- coding: utf-8 -*-
"""Read-only parity dataset exporter for `crates/tnt-core`.

Imports the untouched Python v2.17.2 modules from the repository root and emits
deterministic golden inputs/outputs into `rust/golden/core_golden.json` so the
Rust implementation can assert strict numerical & behavioral equivalence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tnt_calc.calibration import (
    CalibrationSample,
    calibrate_full_params,
    calibrate_wind_accel,
    evaluate_reference_table,
)
from tnt_calc.physics import (
    PhysicsParams,
    ShotSolution,
    apex_time_and_height,
    impact_times,
    landing_x,
    position_at,
    recommend_shots,
    sample_trajectory,
    solve_angle_for_target_force,
    solve_force_for_angle,
    velocity_at,
)
from tnt_calc.profiles import AppConfig, build_default_profiles
from tnt_calc.reference_table import iter_reference_points
from tnt_calc.server_registry import build_builtin_servers
from tnt_calc.version import APP_VERSION


def _sol_to_dict(sol: ShotSolution | None) -> dict | None:
    if sol is None:
        return None
    return {
        "label": sol.label,
        "angle_deg": sol.angle_deg,
        "force": sol.force,
        "flight_time": sol.flight_time,
        "apex_y": sol.apex_y,
        "impact_angle_deg": sol.impact_angle_deg,
        "wind_drift_per_05": sol.wind_drift_per_05,
        "force_sensitivity": sol.force_sensitivity,
        "branch": sol.branch,
        "tag": sol.tag,
    }


def main() -> None:
    default_params = PhysicsParams()
    strong_wind_params = PhysicsParams(wind_accel=0.032)
    vacuum_params = PhysicsParams(
        gravity=1.0,
        v_scale=0.1,
        v_offset=0.0,
        drag=0.0,
        x_offset=0.0,
        wind_accel=0.0,
    )

    param_sets = {
        "default": default_params,
        "strong_wind": strong_wind_params,
        "vacuum": vacuum_params,
    }

    kinematics_cases = []
    for pname, params in param_sets.items():
        for angle, force, wind, dy, t in [
            (65.0, 55.0, 0.0, 0.0, 2.5),
            (65.0, 55.0, 3.0, 1.5, 4.0),
            (45.0, 70.0, -3.5, -2.0, 3.2),
            (20.0, 40.0, 2.0, 0.5, 1.8),
            (-10.0, 50.0, 1.5, -3.0, 1.2),
            (80.0, 95.0, -4.0, 2.0, 6.0),
        ]:
            px, py = position_at(t, angle, force, wind, params)
            vx, vy = velocity_at(t, angle, force, wind, params)
            t_ap, y_ap = apex_time_and_height(angle, force, params)
            t_down, t_up = impact_times(angle, force, dy, params)
            lx_down = landing_x(angle, force, dy, wind, params, branch="descending")
            lx_up = landing_x(angle, force, dy, wind, params, branch="ascending")
            kinematics_cases.append(
                {
                    "params": pname,
                    "t": t,
                    "angle_deg": angle,
                    "force": force,
                    "wind_eff": wind,
                    "dy": dy,
                    "position": [px, py],
                    "velocity": [vx, vy],
                    "apex": [t_ap, y_ap],
                    "impact_times": [t_down, t_up],
                    "landing_down": list(lx_down) if lx_down is not None else None,
                    "landing_up": list(lx_up) if lx_up is not None else None,
                }
            )

    solve_cases = []
    raw_solve_inputs = [
        ("default", 10.0, 0.0, 0.0, 65.0, 100.0, True),
        ("default", 12.0, 0.0, 2.5, 79.0, 100.0, True),
        ("default", 12.0, 0.0, -2.5, 77.0, 100.0, True),
        ("default", 15.0, 2.0, -4.0, 70.0, 100.0, True),
        ("default", 0.25, 0.0, 0.0, 45.0, 100.0, True),     # dx <= x_offset
        ("default", 1.5, 0.5, 0.0, 30.0, 100.0, True),      # ultra-close
        ("default", 8.0, -2.5, 2.0, -5.0, 100.0, True),     # downhill negative launch angle
        ("default", 4.0, 2.5, 0.0, 40.0, 100.0, True),      # ascending branch candidate
        ("default", 4.0, 2.5, 0.0, 40.0, 100.0, False),     # disallow ascending
        ("default", 45.0, 0.0, -5.0, 65.0, 100.0, True),    # unreachable
        ("strong_wind", 10.0, 0.0, 0.0, 65.0, 100.0, True),
        ("strong_wind", 12.0, 2.5, 2.0, 65.0, 100.0, True),
        ("strong_wind", 12.0, -3.0, -2.5, 50.0, 100.0, True),
        ("strong_wind", 6.0, 1.8, -3.5, 45.0, 100.0, True),
        ("strong_wind", 22.0, -1.5, 3.0, 37.0, 100.0, True),
        ("strong_wind", 10.0, 0.0, -4.5, 75.0, 100.0, True), # strong headwind unimodal check
        ("vacuum", 16.0, 0.0, 0.0, 45.0, 100.0, True),
        ("vacuum", 12.0, 3.0, 0.0, 60.0, 100.0, True),
    ]
    for pname, dx, dy, wind, ang, max_f, allow_asc in raw_solve_inputs:
        params = param_sets[pname]
        sol = solve_force_for_angle(dx, dy, wind, ang, params, max_force=max_f, allow_ascending=allow_asc)
        traj = sample_trajectory(sol, dx, dy, wind, params, num_points=16) if sol is not None else None
        solve_cases.append(
            {
                "params": pname,
                "dx": dx,
                "dy": dy,
                "wind_eff": wind,
                "angle_deg": ang,
                "max_force": max_f,
                "allow_ascending": allow_asc,
                "solution": _sol_to_dict(sol),
                "trajectory_16": [[p[0], p[1]] for p in traj] if traj is not None else None,
            }
        )

    recommend_cases = []
    for pname, dx, dy, wind, a_min, a_max, custom in [
        ("default", 10.0, 0.0, 1.5, 10.0, 85.0, 62.0),
        ("default", 16.0, 1.2, -2.0, 15.0, 75.0, None),
        ("default", 8.0, -1.0, 0.0, 22.0, 33.0, None),      # narrow weapon angle fallback
        ("strong_wind", 12.0, 0.5, -3.0, 10.0, 85.0, 55.0),
    ]:
        params = param_sets[pname]
        recs = recommend_shots(dx, dy, wind, a_min, a_max, params, custom_angle=custom)
        target_hi = solve_angle_for_target_force(dx, dy, wind, 95.0, a_min, a_max, params, prefer_high=True)
        target_lo = solve_angle_for_target_force(dx, dy, wind, 55.0, a_min, a_max, params, prefer_high=False)
        recommend_cases.append(
            {
                "params": pname,
                "dx": dx,
                "dy": dy,
                "wind_eff": wind,
                "angle_min": a_min,
                "angle_max": a_max,
                "custom_angle": custom,
                "target_high_95": _sol_to_dict(target_hi),
                "target_low_55": _sol_to_dict(target_lo),
                "recommendations": [_sol_to_dict(s) for s in recs],
            }
        )

    # Reference table evaluation
    mae, rmse, max_e, within_02, total = evaluate_reference_table(default_params)

    # Wind calibration golden case
    true_wind_p = PhysicsParams(wind_accel=0.0195)
    wind_samples = []
    for ang, f, w, dy in [(65.0, 55.0, 3.0, 0.0), (50.0, 60.0, -2.5, 1.2)]:
        hit = landing_x(ang, f, dy, w, true_wind_p)
        assert hit is not None
        wind_samples.append(
            CalibrationSample(target_dx=10.0, dy=dy, wind_eff=w, angle_deg=ang, force=f, actual_dx=hit[0])
        )
    wind_rep = calibrate_wind_accel(wind_samples, PhysicsParams(wind_accel=0.032))

    # Full calibration golden case
    true_full_p = PhysicsParams(
        gravity=1.0, v_scale=0.084, v_offset=0.02, drag=0.065, x_offset=0.25, wind_accel=0.022
    )
    full_samples = []
    for ang, f, w, dy in [
        (37.0, 30.0, 0.0, 0.0),
        (37.0, 65.0, 0.0, 0.0),
        (65.0, 45.0, 0.0, 0.0),
        (65.0, 80.0, 0.0, 0.0),
        (20.0, 55.0, 0.0, 0.0),
        (75.0, 70.0, 0.0, 0.0),
        (65.0, 60.0, 2.5, 0.0),
        (50.0, 55.0, -3.0, 1.0),
    ]:
        hit = landing_x(ang, f, dy, w, true_full_p)
        assert hit is not None
        full_samples.append(
            CalibrationSample(target_dx=hit[0], dy=dy, wind_eff=w, angle_deg=ang, force=f, actual_dx=hit[0])
        )
    full_rep = calibrate_full_params(full_samples, PhysicsParams(), fit_wind=True)

    payload = {
        "python_baseline_version": APP_VERSION,
        "param_sets": {k: v.to_dict() for k, v in param_sets.items()},
        "reference_table_count": len(iter_reference_points()),
        "reference_table_eval": {
            "mae": mae,
            "rmse": rmse,
            "max_err": max_e,
            "within_02": within_02,
            "total": total,
        },
        "kinematics_cases": kinematics_cases,
        "solve_cases": solve_cases,
        "recommend_cases": recommend_cases,
        "wind_calibration": {
            "base_params": PhysicsParams(wind_accel=0.032).to_dict(),
            "samples": [s.__dict__ for s in wind_samples],
            "expected_params": wind_rep.params.to_dict(),
            "mae_dx": wind_rep.mae_dx,
            "rmse_dx": wind_rep.rmse_dx,
            "max_err_dx": wind_rep.max_err_dx,
        },
        "full_calibration": {
            "initial_params": PhysicsParams().to_dict(),
            "samples": [s.__dict__ for s in full_samples],
            "expected_params": full_rep.params.to_dict(),
            "mae_dx": full_rep.mae_dx,
            "rmse_dx": full_rep.rmse_dx,
            "max_err_dx": full_rep.max_err_dx,
        },
        "default_profiles_count": len(build_default_profiles()),
        "default_profile_names": [p.name for p in build_default_profiles()],
        "builtin_server_ids": [s.server_id for s in build_builtin_servers()],
        "default_active_profile": AppConfig().active_profile,
    }

    out_path = REPO_ROOT / "rust" / "golden" / "core_golden.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
