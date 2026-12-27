# -*- coding: utf-8 -*-
"""Ballistic parameter calibration: exact closed-form wind solver & full-model fitter."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from .physics import (
    PhysicsParams,
    _effective_x_offset,
    impact_times,
    landing_x,
    solve_force_for_angle,
)
from .reference_table import iter_reference_points


@dataclass
class CalibrationSample:
    """One recorded test shot for server physics calibration."""

    target_dx: float     # 原本瞄准的水平屏距
    dy: float            # 高度差（正=敌高我低，负=敌低我高）
    wind_eff: float      # 有效顺风（顺风为正，逆风为负）
    angle_deg: float     # 实际发射角度
    force: float         # 实际发射力度 (0..100)
    actual_dx: float     # 实际炮弹落点的水平屏距（= target_dx + 偏远量）
    note: str = ""


@dataclass
class CalibrationReport:
    """Summary of a calibration fit."""

    params: PhysicsParams
    sample_count: int
    mae_dx: float
    rmse_dx: float
    max_err_dx: float
    message: str


def _wind_basis(t: float, wind_eff: float, drag: float) -> float:
    """Linear coefficient C such that x(t) = x_zero_wind(t) + wind_accel * C."""
    if abs(wind_eff) < 1e-9 or t <= 0.0:
        return 0.0
    if drag <= 1e-7:
        return 0.5 * wind_eff * t * t
    return (wind_eff / drag) * (t - (1.0 - math.exp(-drag * t)) / drag)


def calibrate_wind_accel(
    samples: Sequence[CalibrationSample],
    base_params: PhysicsParams,
) -> CalibrationReport:
    """Closed-form exact least-squares estimation of wind_accel from windy shots.

    Because flight time t_hit depends only on vertical motion (not horizontal wind),
    landing_x is strictly linear in wind_accel:
        x_actual = x_zero_wind + wind_accel * C(t_hit, wind_eff, drag)
    """
    num = 0.0
    den = 0.0
    used_samples: List[Tuple[CalibrationSample, float, float]] = []

    for s in samples:
        if abs(s.wind_eff) < 1e-4:
            continue
        x_off = _effective_x_offset(s.actual_dx if s.actual_dx > 0 else s.target_dx, base_params.x_offset)
        t_down, t_up = impact_times(s.angle_deg, s.force, s.dy, base_params)
        t_hit = t_down if t_down is not None else t_up
        if t_hit is None:
            continue
        res0 = landing_x(
            s.angle_deg, s.force, s.dy, 0.0, base_params,
            branch="descending" if t_down is not None else "ascending",
            x_offset_override=x_off,
        )
        if res0 is None:
            continue
        x0, _ = res0
        c = _wind_basis(t_hit, s.wind_eff, base_params.drag)
        if abs(c) < 1e-9:
            continue
        num += c * (s.actual_dx - x0)
        den += c * c
        used_samples.append((s, x0, c))

    if not used_samples or den <= 1e-12:
        raise ValueError("需要至少 1 条有效的有风实测记录（风速不为 0 且弹道可达目标高度）。")

    kw = max(0.0, num / den)
    new_params = PhysicsParams(**base_params.to_dict())
    new_params.wind_accel = kw

    errs = [abs((x0 + kw * c) - s.actual_dx) for s, x0, c in used_samples]
    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    max_e = max(errs)

    # Also compute equivalent 95-power high-throw wind-per-degree for intuitive TNT verification
    equiv_wind_per_deg = 0.0
    x_80_0 = landing_x(80.0, 95.0, 0.0, 0.0, new_params)
    x_81_0 = landing_x(81.0, 95.0, 0.0, 0.0, new_params)
    x_81_w1 = landing_x(81.0, 95.0, 0.0, 1.0, new_params)
    if x_80_0 and x_81_0 and x_81_w1 and abs(x_81_w1[0] - x_81_0[0]) > 1e-6:
        equiv_wind_per_deg = (x_80_0[0] - x_81_0[0]) / (x_81_w1[0] - x_81_0[0])

    extra = (
        f"，95力高抛下约 {equiv_wind_per_deg:.2f} 风 = 1°"
        if equiv_wind_per_deg > 0.01
        else ""
    )
    msg = (
        f"风力系数标定完成：k_w = {kw:.5f}（基于 {len(used_samples)} 条有风样本"
        f"{extra}，落点平均残差 {mae:.2f} 距）"
    )
    return CalibrationReport(
        params=new_params,
        sample_count=len(used_samples),
        mae_dx=mae,
        rmse_dx=rmse,
        max_err_dx=max_e,
        message=msg,
    )


def _nelder_mead(
    fn: Callable[[List[float]], float],
    x0: List[float],
    steps: List[float],
    max_iter: int = 1200,
    tol: float = 1e-9,
) -> Tuple[List[float], float]:
    """Dependency-free Nelder-Mead simplex optimizer."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        pt = list(x0)
        pt[i] += steps[i]
        simplex.append(pt)
    vals = [fn(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + (centroid[j] - simplex[-1][j]) for j in range(n)]
        vr = fn(xr)
        if vals[0] <= vr < vals[-2]:
            simplex[-1], vals[-1] = xr, vr
        elif vr < vals[0]:
            xe = [centroid[j] + 2.0 * (xr[j] - centroid[j]) for j in range(n)]
            ve = fn(xe)
            if ve < vr:
                simplex[-1], vals[-1] = xe, ve
            else:
                simplex[-1], vals[-1] = xr, vr
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            vc = fn(xc)
            if vc < vals[-1]:
                simplex[-1], vals[-1] = xc, vc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(n)]
                    vals[i] = fn(simplex[i])

    return simplex[0], vals[0]


def calibrate_full_params(
    samples: Sequence[CalibrationSample],
    initial_params: PhysicsParams,
    fit_wind: bool = True,
) -> CalibrationReport:
    """Fit (v_scale, v_offset, drag, x_offset) + optimal wind_accel to recorded shots.

    Uses variable projection: for any candidate (v_scale, v_offset, drag, x_offset),
    wind_accel is solved analytically in closed form when fit_wind=True and windy samples exist.
    """
    if len(samples) < 4:
        raise ValueError("全参数拟合至少需要 4 条不同距离/角度的实测样本（建议 6~10 条，含无风与有风）。")

    has_wind = fit_wind and any(abs(s.wind_eff) >= 1e-4 for s in samples)

    def build_params(vec: List[float]) -> Optional[PhysicsParams]:
        a, b, k, xoff = vec
        if a <= 0.005 or a > 1.0 or k < 0.0 or k > 2.0 or abs(b) > 5.0 or abs(xoff) > 3.0:
            return None
        p = PhysicsParams(**initial_params.to_dict())
        p.v_scale = a
        p.v_offset = b
        p.drag = k
        p.x_offset = xoff
        if has_wind:
            num = 0.0
            den = 0.0
            for s in samples:
                if abs(s.wind_eff) < 1e-4:
                    continue
                t_down, t_up = impact_times(s.angle_deg, s.force, s.dy, p)
                t_hit = t_down if t_down is not None else t_up
                if t_hit is None:
                    continue
                xo = _effective_x_offset(s.actual_dx if s.actual_dx > 0 else s.target_dx, p.x_offset)
                res0 = landing_x(
                    s.angle_deg, s.force, s.dy, 0.0, p,
                    branch="descending" if t_down is not None else "ascending",
                    x_offset_override=xo,
                )
                if res0 is None:
                    continue
                c = _wind_basis(t_hit, s.wind_eff, p.drag)
                num += c * (s.actual_dx - res0[0])
                den += c * c
            if den > 1e-12:
                p.wind_accel = max(0.0, num / den)
        return p

    def loss(vec: List[float]) -> float:
        p = build_params(vec)
        if p is None:
            return 1e9
        total = 0.0
        for s in samples:
            xo = _effective_x_offset(s.actual_dx if s.actual_dx > 0 else s.target_dx, p.x_offset)
            res = landing_x(s.angle_deg, s.force, s.dy, s.wind_eff, p, x_offset_override=xo)
            if res is None:
                res = landing_x(s.angle_deg, s.force, s.dy, s.wind_eff, p, branch="ascending", x_offset_override=xo)
            if res is None:
                total += 100.0
            else:
                diff = res[0] - s.actual_dx
                total += diff * diff
        return total / len(samples)

    x0 = [
        initial_params.v_scale,
        initial_params.v_offset,
        initial_params.drag,
        initial_params.x_offset,
    ]
    steps = [0.008, 0.05, 0.015, 0.1]
    best_vec, _ = _nelder_mead(loss, x0, steps, max_iter=1500)
    fitted = build_params(best_vec) or initial_params

    errs: List[float] = []
    for s in samples:
        xo = _effective_x_offset(s.actual_dx if s.actual_dx > 0 else s.target_dx, fitted.x_offset)
        res = landing_x(s.angle_deg, s.force, s.dy, s.wind_eff, fitted, x_offset_override=xo)
        if res is None:
            res = landing_x(s.angle_deg, s.force, s.dy, s.wind_eff, fitted, branch="ascending", x_offset_override=xo)
        errs.append(abs((res[0] - s.actual_dx) if res is not None else 10.0))

    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    max_e = max(errs)
    msg = (
        f"全参数拟合完成（{len(samples)} 条样本）："
        f"v_scale={fitted.v_scale:.5f}, v_offset={fitted.v_offset:.4f}, "
        f"drag={fitted.drag:.5f}, x_off={fitted.x_offset:.3f}, k_w={fitted.wind_accel:.5f} | "
        f"落点 MAE={mae:.3f} 距, RMSE={rmse:.3f} 距"
    )
    return CalibrationReport(
        params=fitted,
        sample_count=len(samples),
        mae_dx=mae,
        rmse_dx=rmse,
        max_err_dx=max_e,
        message=msg,
    )


@functools.lru_cache(maxsize=64)
def _eval_ref_cached(
    gravity: float, v_scale: float, v_offset: float, drag: float, x_offset: float
) -> Tuple[float, float, float, int, int]:
    params = PhysicsParams(
        gravity=gravity, v_scale=v_scale, v_offset=v_offset, drag=drag, x_offset=x_offset, wind_accel=0.0
    )
    pts = iter_reference_points()
    errs: List[float] = []
    for dist, ang, ref_f in pts:
        sol = solve_force_for_angle(dist, 0.0, 0.0, ang, params, max_force=115.0)
        if sol is None:
            errs.append(10.0)
        else:
            errs.append(abs(sol.force - ref_f))
    n = len(errs)
    mae = sum(errs) / n
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    max_e = max(errs)
    within_02 = sum(1 for e in errs if e <= 0.2)
    return (mae, rmse, max_e, within_02, n)


def evaluate_reference_table(params: PhysicsParams) -> Tuple[float, float, float, int, int]:
    """Compare model predictions against all 300 entries of the uploaded zero-wind table.

    Returns (mae_force, rmse_force, max_err_force, within_02_count, total_count).
    """
    return _eval_ref_cached(
        round(params.gravity, 8),
        round(params.v_scale, 8),
        round(params.v_offset, 8),
        round(params.drag, 8),
        round(params.x_offset, 8),
    )
