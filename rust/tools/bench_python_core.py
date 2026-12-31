# -*- coding: utf-8 -*-
"""Apples-to-apples physics micro-benchmark for Python v2.17.2 vs Rust `tnt-core`."""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tnt_calc.calibration import _eval_ref_cached, evaluate_reference_table
from tnt_calc.physics import PhysicsParams, _solve_force_cached, recommend_shots, solve_force_for_angle


def main() -> None:
    params = PhysicsParams()
    windy = PhysicsParams(wind_accel=0.032)

    # 1. Cold (uncached) 300-point table evaluation (5 rounds = 1,500 solves)
    t0 = time.perf_counter()
    res = None
    for _ in range(5):
        _eval_ref_cached.cache_clear()
        _solve_force_cached.cache_clear()
        res = evaluate_reference_table(params)
    ref_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    # 2. Cold (uncached) mixed solves (2,000 solves; vary dx slightly to bypass LRU cache)
    cases = [
        (10.0, 0.0, 0.0, 65.0),
        (12.0, 2.5, 2.0, 65.0),
        (12.0, -3.0, -2.5, 50.0),
        (6.0, 1.8, -3.5, 45.0),
        (22.0, -1.5, 3.0, 37.0),
        (10.0, 0.0, -4.5, 75.0),
    ]
    _solve_force_cached.cache_clear()
    t1 = time.perf_counter()
    hits = 0
    for i in range(2000):
        dx, dy, w, ang = cases[i % len(cases)]
        sol = solve_force_for_angle(dx + i * 1e-6, dy, w, ang, windy, max_force=100.0)
        if sol is not None:
            hits += 1
    solve_us = (time.perf_counter() - t1) * 1e6 / 2000.0

    # 3. Cold `recommend_shots` strategy search (50 calls)
    t2 = time.perf_counter()
    total_recs = 0
    for i in range(50):
        _solve_force_cached.cache_clear()
        recs = recommend_shots(12.0 + i * 1e-5, 0.5, -2.5, 10.0, 85.0, params, custom_angle=62.0)
        total_recs += len(recs)
    rec_us = (time.perf_counter() - t2) * 1e6 / 50.0

    assert res is not None
    print(f"300pt_table_eval: {ref_ms:.3f} ms/round (MAE={res[0]:.5f}, RMSE={res[1]:.5f}, within_0.2={res[3]}/{res[4]})")
    print(f"mixed_solve_force: {solve_us:.2f} us/solve (hits={hits})")
    print(f"recommend_shots: {rec_us:.2f} us/call (avg_strategies={total_recs / 50.0:.1f})")


if __name__ == "__main__":
    main()
