# -*- coding: utf-8 -*-
"""2D ballistic physics solver for TNT-style artillery games.

Governing ODE (isotropic linear air drag + gravity + constant horizontal wind):
    x''(t) = wind_accel * wind_eff - drag * x'(t)
    y''(t) = -gravity - drag * y'(t)

Initial launch speed mapping:
    v0 = v_scale * F + v_offset

Horizontal launch/hitbox offset x_offset accounts for muzzle + target hitbox width
observed in the 300-point TNT reference table (MAE = 0.105 force across 10°–85°).
"""

from __future__ import annotations

from functools import lru_cache
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class PhysicsParams:
    """Calibrated ballistic physics parameters (distance unit = 1 屏距)."""

    gravity: float = 1.0
    v_scale: float = 0.078303
    v_offset: float = 0.045329
    drag: float = 0.089870
    x_offset: float = 0.343373
    wind_accel: float = 0.006800  # 腾讯 TNT 实测基准：95力高抛下 2.5风 = 1°
    units_per_screen: float = 12.0  # 默认 1 屏 = 12 距（腾讯原版 TNT 标准，可切 10 距 / 20 距）

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "PhysicsParams":
        valid = {k: float(data[k]) for k in cls.__dataclass_fields__ if k in data}
        return cls(**valid)


@dataclass
class ShotSolution:
    """Computed firing solution for a specific angle or strategy."""

    label: str
    angle_deg: float
    force: float
    flight_time: float
    apex_y: float
    impact_angle_deg: float
    wind_drift_per_05: float  # 风力变化 +0.5 造成的水平落点偏移（距）
    force_sensitivity: float  # 力度变化 +1.0 造成的水平落点偏移（距）
    branch: str = "descending"  # "descending" or "ascending"
    tag: str = ""  # e.g. "推荐", "最省力", "最抗风", "高抛", "半抛"

    @property
    def is_valid_power(self) -> bool:
        return 0.0 < self.force <= 100.0


def _effective_x_offset(dx: float, x_offset: float) -> float:
    """Prevent negative required flight distance for ultra-close targets."""
    if dx <= 0.0 or x_offset <= 0.0:
        return 0.0
    if dx <= x_offset:
        return 0.5 * dx
    return x_offset


def position_at(
    t: float,
    angle_deg: float,
    force: float,
    wind_eff: float,
    params: PhysicsParams,
    x_offset_override: Optional[float] = None,
) -> Tuple[float, float]:
    """Return projectile position (x, y) at time t >= 0 in firing frame."""
    v0 = params.v_scale * force + params.v_offset
    if v0 <= 0.0:
        return (0.0, 0.0)
    th = math.radians(angle_deg)
    vx0 = v0 * math.cos(th)
    vy0 = v0 * math.sin(th)
    aw = params.wind_accel * wind_eff
    g = params.gravity
    k = params.drag
    x0 = params.x_offset if x_offset_override is None else x_offset_override

    if k <= 1e-7:
        x = x0 + vx0 * t + 0.5 * aw * t * t
        y = vy0 * t - 0.5 * g * t * t
        return (x, y)

    e = math.exp(-k * t)
    one_minus_e = 1.0 - e
    x = x0 + (vx0 / k) * one_minus_e + (aw / k) * (t - one_minus_e / k)
    y = ((vy0 + g / k) / k) * one_minus_e - (g / k) * t
    return (x, y)


def velocity_at(
    t: float,
    angle_deg: float,
    force: float,
    wind_eff: float,
    params: PhysicsParams,
) -> Tuple[float, float]:
    """Return projectile velocity (vx, vy) at time t >= 0."""
    v0 = params.v_scale * force + params.v_offset
    if v0 <= 0.0:
        return (0.0, 0.0)
    th = math.radians(angle_deg)
    vx0 = v0 * math.cos(th)
    vy0 = v0 * math.sin(th)
    aw = params.wind_accel * wind_eff
    g = params.gravity
    k = params.drag

    if k <= 1e-7:
        return (vx0 + aw * t, vy0 - g * t)

    e = math.exp(-k * t)
    vx = vx0 * e + (aw / k) * (1.0 - e)
    vy = (vy0 + g / k) * e - g / k
    return (vx, vy)


def apex_time_and_height(
    angle_deg: float,
    force: float,
    params: PhysicsParams,
) -> Tuple[float, float]:
    """Return (t_apex, y_apex) for the trajectory."""
    v0 = params.v_scale * force + params.v_offset
    if v0 <= 0.0:
        return (0.0, 0.0)
    vy0 = v0 * math.sin(math.radians(angle_deg))
    if vy0 <= 0.0:
        return (0.0, 0.0)
    g = params.gravity
    k = params.drag
    if k <= 1e-7:
        t_ap = vy0 / g
        return (t_ap, 0.5 * vy0 * vy0 / g)
    t_ap = math.log(1.0 + k * vy0 / g) / k
    # Exact identity: ((vy0 + g/k)/k) * (1 - exp(-k*t_ap)) == vy0 / k
    y_ap = (vy0 - g * t_ap) / k
    return (t_ap, y_ap)


def _solve_impact_time_drag(
    vy0: float,
    dy: float,
    g: float,
    k: float,
    want_down: bool,
    want_up: bool,
) -> Tuple[Optional[float], Optional[float]]:
    """Fast inline Newton-Bisection impact time solver for isotropic linear drag (k > 1e-7)."""
    if vy0 > 0.0:
        t_ap = math.log(1.0 + k * vy0 / g) / k
        y_ap = (vy0 - g * t_ap) / k
    else:
        t_ap = 0.0
        y_ap = 0.0

    if dy > y_ap + 1e-9:
        return (None, None)

    gk = g / k
    B = vy0 + gk
    A = B / k
    exp = math.exp

    t_down: Optional[float] = None
    if want_down:
        if abs(dy - y_ap) <= 1e-9 and t_ap > 1e-6:
            t_down = t_ap
        else:
            lo = t_ap
            # Tight upper bracket via vacuum-scaled step
            drop = max(0.0, y_ap - dy)
            step = max(0.5, math.sqrt(2.0 * drop / g) * 1.25 + 0.5)
            hi = lo + step
            f_hi = A * (1.0 - exp(-k * hi)) - gk * hi - dy
            while f_hi > 0.0 and hi < 200.0:
                lo = hi
                hi += step
                step *= 1.6
                f_hi = A * (1.0 - exp(-k * hi)) - gk * hi - dy
            if f_hi <= 0.0:
                # Start Newton near vacuum drop time for 3-5 iteration quadratic convergence
                t = lo + math.sqrt(2.0 * drop / g) if drop > 0.0 else 0.5 * (lo + hi)
                if not (lo < t < hi):
                    t = 0.5 * (lo + hi)
                for _ in range(32):
                    e = exp(-k * t)
                    fv = A * (1.0 - e) - gk * t - dy
                    if abs(fv) < 1e-11 or (hi - lo) < 1e-11:
                        break
                    if fv > 0.0:
                        lo = t
                    else:
                        hi = t
                    dv = B * e - gk
                    t_new = t - fv / dv if abs(dv) > 1e-12 else 0.5 * (lo + hi)
                    if not (lo < t_new < hi):
                        t_new = 0.5 * (lo + hi)
                    t = t_new
                if t > 1e-6:
                    t_down = t

    t_up: Optional[float] = None
    if want_up and dy > 1e-7 and t_ap > 1e-6 and y_ap >= dy:
        lo_u, hi_u = 0.0, t_ap
        t = t_ap * (1.0 - math.sqrt(max(0.0, 1.0 - dy / max(1e-12, y_ap))))
        if not (lo_u < t < hi_u):
            t = 0.5 * (lo_u + hi_u)
        for _ in range(32):
            e = exp(-k * t)
            fv = A * (1.0 - e) - gk * t - dy
            if abs(fv) < 1e-11 or (hi_u - lo_u) < 1e-11:
                break
            if fv < 0.0:
                lo_u = t
            else:
                hi_u = t
            dv = B * e - gk
            t_new = t - fv / dv if abs(dv) > 1e-12 else 0.5 * (lo_u + hi_u)
            if not (lo_u < t_new < hi_u):
                t_new = 0.5 * (lo_u + hi_u)
            t = t_new
        if t > 1e-6:
            t_up = t

    return (t_down, t_up)


def impact_times(
    angle_deg: float,
    force: float,
    dy: float,
    params: PhysicsParams,
) -> Tuple[Optional[float], Optional[float]]:
    """Solve y(t) = dy for t > 0.

    Returns (t_descending, t_ascending). Either may be None if unreachable.
    """
    v0 = params.v_scale * force + params.v_offset
    if v0 <= 0.0:
        return (None, None)
    vy0 = v0 * math.sin(math.radians(angle_deg))
    g = params.gravity
    k = params.drag

    if k <= 1e-7:
        # -0.5*g*t^2 + vy0*t - dy = 0  =>  g*t^2 - 2*vy0*t + 2*dy = 0
        disc = vy0 * vy0 - 2.0 * g * dy
        if disc < 0.0:
            return (None, None)
        sq = math.sqrt(disc)
        t_down = (vy0 + sq) / g
        t_up = (vy0 - sq) / g
        return (t_down if t_down > 1e-6 else None, t_up if t_up > 1e-6 else None)

    return _solve_impact_time_drag(vy0, dy, g, k, want_down=True, want_up=True)


def landing_x(
    angle_deg: float,
    force: float,
    dy: float,
    wind_eff: float,
    params: PhysicsParams,
    branch: str = "descending",
    x_offset_override: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Return (x_hit, t_hit) for the chosen branch, or None if unreachable."""
    v0 = params.v_scale * force + params.v_offset
    if v0 <= 0.0:
        return None
    th = math.radians(angle_deg)
    cos_th = math.cos(th)
    sin_th = math.sin(th)
    vx0 = v0 * cos_th
    vy0 = v0 * sin_th
    g = params.gravity
    k = params.drag
    aw = params.wind_accel * wind_eff
    x0 = params.x_offset if x_offset_override is None else x_offset_override

    if k <= 1e-7:
        disc = vy0 * vy0 - 2.0 * g * dy
        if disc < 0.0:
            return None
        sq = math.sqrt(disc)
        t_hit = (vy0 + sq) / g if branch == "descending" else (vy0 - sq) / g
        if t_hit <= 1e-6:
            return None
        x_hit = x0 + vx0 * t_hit + 0.5 * aw * t_hit * t_hit
        return (x_hit, t_hit)

    want_down = branch == "descending"
    t_down, t_up = _solve_impact_time_drag(vy0, dy, g, k, want_down=want_down, want_up=not want_down)
    t_hit = t_down if want_down else t_up
    if t_hit is None:
        return None
    one_minus_e = 1.0 - math.exp(-k * t_hit)
    x_hit = x0 + (vx0 / k) * one_minus_e + (aw / k) * (t_hit - one_minus_e / k)
    return (x_hit, t_hit)


def _min_force_for_height_scalar(
    sin_th: float,
    dy: float,
    g: float,
    k: float,
    v_scale: float,
    v_offset: float,
) -> float:
    """Minimum force F >= 0.1 required to reach vertical elevation dy (exact Newton in ~5 iters)."""
    if dy <= 0.0:
        return 0.1
    if sin_th <= 1e-5 or v_scale <= 1e-12:
        return 1e9
    vy_vac = math.sqrt(2.0 * g * dy)
    if k <= 1e-7:
        vy_req = vy_vac
    else:
        # Solve y_ap(vy) = (vy - (g/k)*ln(1 + k*vy/g)) / k = dy; strictly convex & increasing.
        # dy_ap / dvy = vy / (g + k*vy). Start from vacuum lower bound vy_vac.
        vy = vy_vac * (1.0 + 0.35 * k * vy_vac / g)
        gk = g / k
        log = math.log
        for _ in range(18):
            f_val = (vy - gk * log(1.0 + k * vy / g)) / k - dy
            if abs(f_val) < 1e-11:
                break
            deriv = vy / (g + k * vy)
            if deriv <= 1e-12:
                break
            vy_next = vy - f_val / deriv
            if vy_next <= vy_vac * 0.5:
                vy_next = 0.5 * (vy + vy_vac)
            vy = vy_next
        vy_req = vy
    f_req = (vy_req / sin_th - v_offset) / v_scale
    if f_req > 160.0:
        return 1e9
    return max(0.1, f_req)


def _min_force_for_height(angle_deg: float, dy: float, params: PhysicsParams) -> float:
    """Minimum force F >= 0.1 required to reach vertical elevation dy."""
    return _min_force_for_height_scalar(
        math.sin(math.radians(angle_deg)),
        dy,
        params.gravity,
        params.drag,
        params.v_scale,
        params.v_offset,
    )


def _refine_bracket(eval_fn, lo: float, hi: float, elo: float, ehi: float) -> float:
    """Safeguarded Illinois/secant-bisection root refinement on a sign-changing bracket [lo, hi]."""
    for _ in range(36):
        if (hi - lo) < 1e-8:
            break
        # Secant proposal inside bracket; fall back to midpoint when poorly conditioned
        denom = ehi - elo
        if abs(denom) > 1e-14:
            cand = lo - elo * (hi - lo) / denom
            margin = 0.05 * (hi - lo)
            if not (lo + margin < cand < hi - margin):
                cand = 0.5 * (lo + hi)
        else:
            cand = 0.5 * (lo + hi)
        em = eval_fn(cand)
        if em is None:
            cand = 0.5 * (lo + hi)
            em = eval_fn(cand)
            if em is None:
                lo = cand
                continue
        if abs(em) < 1e-9:
            return cand
        if (elo < 0.0 < em) or (elo > 0.0 > em):
            hi = cand
            ehi = em
        else:
            lo = cand
            elo = em
    return 0.5 * (lo + hi)


@lru_cache(maxsize=4096)
def _solve_force_cached(
    dx: float,
    dy: float,
    wind_eff: float,
    angle_deg: float,
    max_force: float,
    allow_ascending: bool,
    g: float,
    v_scale: float,
    v_offset: float,
    k: float,
    x_offset: float,
    wind_accel: float,
) -> Optional[Tuple[float, float, float, float, float, float, str]]:
    """Cached pure-scalar ballistic force solver returning immutable solution metrics."""
    if dx <= 1e-4:
        return None

    x_off = _effective_x_offset(dx, x_offset)
    th = math.radians(angle_deg)
    cos_th = math.cos(th)
    sin_th = math.sin(th)
    f_min = _min_force_for_height_scalar(sin_th, dy, g, k, v_scale, v_offset)
    if f_min > max_force:
        return None

    aw = wind_accel * wind_eff
    exp = math.exp
    sqrt = math.sqrt

    def _landing_fast(f_val: float, want_down: bool, aw_val: float) -> Optional[Tuple[float, float]]:
        v0 = v_scale * f_val + v_offset
        if v0 <= 0.0:
            return None
        vx0 = v0 * cos_th
        vy0 = v0 * sin_th
        if k <= 1e-7:
            disc = vy0 * vy0 - 2.0 * g * dy
            if disc < 0.0:
                return None
            sq = sqrt(disc)
            t_hit = (vy0 + sq) / g if want_down else (vy0 - sq) / g
            if t_hit <= 1e-6:
                return None
            return (x_off + vx0 * t_hit + 0.5 * aw_val * t_hit * t_hit, t_hit)
        t_down, t_up = _solve_impact_time_drag(vy0, dy, g, k, want_down=want_down, want_up=not want_down)
        t_hit = t_down if want_down else t_up
        if t_hit is None:
            return None
        one_minus_e = 1.0 - exp(-k * t_hit)
        x_hit = x_off + (vx0 / k) * one_minus_e + (aw_val / k) * (t_hit - one_minus_e / k)
        return (x_hit, t_hit)

    def _eval_err(f_val: float, want_down: bool) -> Optional[float]:
        res = _landing_fast(f_val, want_down, aw)
        return None if res is None else (res[0] - dx)

    def _find_lowest_root(want_down: bool) -> Optional[float]:
        eval_f = lambda fv: _eval_err(fv, want_down)
        # Strict monotonicity for descending branch under tailwind/zero-wind with non-negative launch angle
        # (negative angles shooting downhill with tailwind can be non-monotonic as t_down shrinks with F)
        if want_down and aw >= 0.0 and sin_th >= 0.0 and cos_th >= -1e-9:
            e_lo = eval_f(f_min)
            e_hi = eval_f(max_force)
            if e_lo is None or e_hi is None:
                return None
            if abs(e_lo) < 1e-4:
                return f_min
            if e_lo > 0.0 or e_hi < 0.0:
                return None
            return _refine_bracket(eval_f, f_min, max_force, e_lo, e_hi)

        # Headwind or ascending branch: coarse 16-step scan stopping at the VERY FIRST root (lowest force),
        # plus golden-section unimodal peak check if all samples stay below 0 near max range.
        n_steps = 16
        f_prev = f_min
        e_prev = eval_f(f_prev)
        if e_prev is not None and abs(e_prev) < 1e-4:
            return f_prev

        fs: List[float] = [f_prev]
        es: List[Optional[float]] = [e_prev]
        span = max_force - f_min
        for i in range(1, n_steps + 1):
            f_cur = f_min + span * (i / n_steps)
            e_cur = eval_f(f_cur)
            fs.append(f_cur)
            es.append(e_cur)
            if e_prev is not None and e_cur is not None:
                if abs(e_cur) < 1e-4:
                    return f_cur
                if (e_prev < 0.0 < e_cur) or (e_prev > 0.0 > e_cur):
                    return _refine_bracket(eval_f, f_prev, f_cur, e_prev, e_cur)
            f_prev, e_prev = f_cur, e_cur

        # Unimodal peak check: catch narrow max-range windows strictly between adjacent coarse grid nodes
        best_i = -1
        best_e = -1e18
        for i, ev in enumerate(es):
            if ev is not None and ev > best_e:
                best_e = ev
                best_i = i
        if best_i >= 0 and best_e < 0.0 and best_e > -3.5:
            a_p = fs[max(0, best_i - 1)]
            b_p = fs[min(n_steps, best_i + 1)]
            if b_p > a_p + 1e-4:
                inv_phi = 0.6180339887498949
                c_p = b_p - inv_phi * (b_p - a_p)
                d_p = a_p + inv_phi * (b_p - a_p)
                ec = eval_f(c_p)
                ed = eval_f(d_p)
                for _ in range(14):
                    if (ec is not None and ec >= 0.0) or (ed is not None and ed >= 0.0):
                        break
                    if (ec if ec is not None else -1e18) < (ed if ed is not None else -1e18):
                        a_p = c_p
                        c_p = d_p
                        ec = ed
                        d_p = a_p + inv_phi * (b_p - a_p)
                        ed = eval_f(d_p)
                    else:
                        b_p = d_p
                        d_p = c_p
                        ed = ec
                        c_p = b_p - inv_phi * (b_p - a_p)
                        ec = eval_f(c_p)
                peak_f = c_p if (ec if ec is not None else -1e18) >= (ed if ed is not None else -1e18) else d_p
                peak_e = ec if peak_f == c_p else ed
                if peak_e is not None and peak_e >= 0.0:
                    left_f = fs[max(0, best_i - 1)]
                    left_e = es[max(0, best_i - 1)]
                    if left_e is not None and left_e < 0.0:
                        return _refine_bracket(eval_f, left_f, peak_f, left_e, peak_e)
                    return peak_f
        return None

    want_down = True
    chosen_branch = "descending"
    best_f = _find_lowest_root(True)
    if best_f is None and allow_ascending and dy > 0.0:
        best_f = _find_lowest_root(False)
        want_down = False
        chosen_branch = "ascending"

    if best_f is None:
        return None

    hit = _landing_fast(best_f, want_down, aw)
    if hit is None:
        return None
    x_hit, t_hit = hit

    v0 = v_scale * best_f + v_offset
    vx0 = v0 * cos_th
    vy0 = v0 * sin_th
    if vy0 <= 0.0:
        y_ap = 0.0
    elif k <= 1e-7:
        y_ap = 0.5 * vy0 * vy0 / g
    else:
        t_ap = math.log(1.0 + k * vy0 / g) / k
        y_ap = (vy0 - g * t_ap) / k

    if k <= 1e-7:
        vx_imp = vx0 + aw * t_hit
        vy_imp = vy0 - g * t_hit
    else:
        e_hit = exp(-k * t_hit)
        vx_imp = vx0 * e_hit + (aw / k) * (1.0 - e_hit)
        vy_imp = (vy0 + g / k) * e_hit - g / k
    imp_ang = math.degrees(math.atan2(vy_imp, max(1e-9, abs(vx_imp))))

    # Sensitivity analysis: wind +0.5 drift & force +1.0 drift
    aw_p05 = wind_accel * (wind_eff + 0.5)
    if k <= 1e-7:
        x_w = x_off + vx0 * t_hit + 0.5 * aw_p05 * t_hit * t_hit
    else:
        one_minus_e = 1.0 - exp(-k * t_hit)
        x_w = x_off + (vx0 / k) * one_minus_e + (aw_p05 / k) * (t_hit - one_minus_e / k)
    wind_drift = x_w - x_hit

    df = 0.5
    hit_f = _landing_fast(best_f + df, want_down, aw)
    force_sens = ((hit_f[0] - x_hit) / df) if hit_f is not None else 0.0

    return (
        best_f,
        t_hit,
        max(y_ap, dy, 0.0),
        imp_ang,
        wind_drift,
        force_sens,
        chosen_branch,
    )


def solve_force_for_angle(
    dx: float,
    dy: float,
    wind_eff: float,
    angle_deg: float,
    params: PhysicsParams,
    max_force: float = 100.0,
    allow_ascending: bool = True,
    label: str = "",
) -> Optional[ShotSolution]:
    """Solve required force F in (0, max_force] to hit (dx, dy) at fixed angle_deg.

    Uses safeguarded Newton-Bisection + unimodal peak bracketing with LRU caching
    so strong headwind non-monotonicity is handled reliably at sub-millisecond speed.
    """
    res = _solve_force_cached(
        float(dx),
        float(dy),
        float(wind_eff),
        float(angle_deg),
        float(max_force),
        bool(allow_ascending),
        float(params.gravity),
        float(params.v_scale),
        float(params.v_offset),
        float(params.drag),
        float(params.x_offset),
        float(params.wind_accel),
    )
    if res is None:
        return None
    best_f, t_hit, apex_y, imp_ang, wind_drift, force_sens, chosen_branch = res
    return ShotSolution(
        label=label or f"{angle_deg:.0f}° 定角",
        angle_deg=angle_deg,
        force=best_f,
        flight_time=t_hit,
        apex_y=apex_y,
        impact_angle_deg=imp_ang,
        wind_drift_per_05=wind_drift,
        force_sensitivity=force_sens,
        branch=chosen_branch,
    )


def sample_trajectory(
    solution: ShotSolution,
    dx: float,
    dy: float,
    wind_eff: float,
    params: PhysicsParams,
    num_points: int = 96,
) -> List[Tuple[float, float]]:
    """Sample smooth (x, y) trajectory curve from launcher (0,0) to target (dx,dy).

    Visually distributes x_offset symmetrically (muzzle launch -> target hitbox) so
    the curve starts at the launcher marker and terminates cleanly on the target marker.
    """
    t_end = solution.flight_time
    if t_end <= 1e-6:
        return [(0.0, 0.0), (dx, dy)]
    v0 = params.v_scale * solution.force + params.v_offset
    if v0 <= 0.0:
        return [(0.0, 0.0), (dx, dy)]

    x_off = _effective_x_offset(dx, params.x_offset)
    th = math.radians(solution.angle_deg)
    vx0 = v0 * math.cos(th)
    vy0 = v0 * math.sin(th)
    aw = params.wind_accel * wind_eff
    g = params.gravity
    k = params.drag

    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    inv_n = 1.0 / float(num_points)
    if k <= 1e-7:
        half_aw = 0.5 * aw
        half_g = 0.5 * g
        for i in range(1, num_points):
            frac = i * inv_n
            t = t_end * frac
            pts.append((vx0 * t + half_aw * t * t + x_off * frac, vy0 * t - half_g * t * t))
    else:
        inv_k = 1.0 / k
        vx_k = vx0 * inv_k
        aw_k = aw * inv_k
        gk = g * inv_k
        y_coef = (vy0 + gk) * inv_k
        exp = math.exp
        for i in range(1, num_points):
            frac = i * inv_n
            t = t_end * frac
            one_minus_e = 1.0 - exp(-k * t)
            x_vis = vx_k * one_minus_e + aw_k * (t - one_minus_e * inv_k) + x_off * frac
            y_raw = y_coef * one_minus_e - gk * t
            pts.append((x_vis, y_raw))
    pts.append((dx, dy))
    return pts


def solve_angle_for_target_force(
    dx: float,
    dy: float,
    wind_eff: float,
    target_force: float,
    angle_min: float,
    angle_max: float,
    params: PhysicsParams,
    prefer_high: bool = True,
    label: str = "",
) -> Optional[ShotSolution]:
    """Find integer angle in [angle_min, angle_max] whose required force is closest to target_force."""
    a_lo = max(1, int(math.ceil(angle_min)))
    a_hi = min(89, int(math.floor(angle_max)))
    if a_lo > a_hi:
        return None

    best_sol: Optional[ShotSolution] = None
    best_diff = 1e9
    angles_scan = range(a_hi, a_lo - 1, -1) if prefer_high else range(a_lo, a_hi + 1)

    for ang in angles_scan:
        if prefer_high and ang < 50:
            continue
        sol = solve_force_for_angle(dx, dy, wind_eff, float(ang), params, max_force=100.0, label=label)
        if sol is None:
            continue
        diff = abs(sol.force - target_force)
        if diff < best_diff:
            best_diff = diff
            best_sol = sol
    # Allow fallback across full range if prefer_high found nothing
    if best_sol is None and prefer_high:
        for ang in range(a_hi, a_lo - 1, -1):
            sol = solve_force_for_angle(dx, dy, wind_eff, float(ang), params, max_force=100.0, label=label)
            if sol is None:
                continue
            diff = abs(sol.force - target_force)
            if diff < best_diff:
                best_diff = diff
                best_sol = sol
    if best_sol is not None and label:
        best_sol.label = label
    return best_sol


def recommend_shots(
    dx: float,
    dy: float,
    wind_eff: float,
    angle_min: float,
    angle_max: float,
    params: PhysicsParams,
    custom_angle: Optional[float] = None,
) -> List[ShotSolution]:
    """Generate a curated list of actionable firing strategies for the current situation."""
    results: List[ShotSolution] = []
    seen_angles = set()

    def add_if_valid(sol: Optional[ShotSolution], force_keep: bool = False) -> None:
        if sol is None:
            return
        key = round(sol.angle_deg, 1)
        if not force_keep and key in seen_angles:
            return
        seen_angles.add(key)
        results.append(sol)

    # 1. Custom angle (always top if provided)
    if custom_angle is not None:
        c_sol = solve_force_for_angle(
            dx, dy, wind_eff, custom_angle, params, max_force=100.0,
            label=f"自定义 {custom_angle:.1f}°"
        )
        if c_sol is not None:
            c_sol.tag = "自定义"
            add_if_valid(c_sol, force_keep=True)

    # 2. Classic High-Throw (高抛 ~95力)
    high_sol = solve_angle_for_target_force(
        dx, dy, wind_eff, target_force=95.0,
        angle_min=max(angle_min, 58.0), angle_max=angle_max,
        params=params, prefer_high=True, label="高抛打法 (~95力)"
    )
    if high_sol is not None and 78.0 <= high_sol.force <= 100.0:
        high_sol.tag = "高抛"
        add_if_valid(high_sol)

    # 3. Classic Half-Throw (半抛 ~60力)
    half_sol = solve_angle_for_target_force(
        dx, dy, wind_eff, target_force=60.0,
        angle_min=max(angle_min, 48.0), angle_max=angle_max,
        params=params, prefer_high=True, label="半抛打法 (~60力)"
    )
    if half_sol is not None and 48.0 <= half_sol.force <= 74.0:
        half_sol.tag = "半抛"
        add_if_valid(half_sol)

    # 4. Standard fixed-angle playstyles
    presets = [
        (65.0, "65° 经典"),
        (50.0, "50° 中抛"),
        (45.0, "45° 标准"),
        (37.0, "37° 远射/省力"),
        (30.0, "30° 低抛抗风"),
        (20.0, "20° 平射"),
    ]
    for ang, name in presets:
        if angle_min <= ang <= angle_max:
            sol = solve_force_for_angle(dx, dy, wind_eff, ang, params, max_force=100.0, label=name)
            add_if_valid(sol)

    # 5. If none of the presets hit (e.g. narrow weapon angle range), scan whole [angle_min, angle_max]
    if len(results) <= (1 if custom_angle is not None else 0):
        best_any: Optional[ShotSolution] = None
        for ang in range(max(1, int(math.ceil(angle_min))), min(89, int(math.floor(angle_max))) + 1):
            sol = solve_force_for_angle(dx, dy, wind_eff, float(ang), params, max_force=100.0, label=f"{ang}° 可行解")
            if sol is not None and (best_any is None or sol.force < best_any.force):
                best_any = sol
        add_if_valid(best_any)

    # Mark lowest-force and lowest-wind-drift tags among non-custom solutions
    non_custom = [r for r in results if r.tag != "自定义"]
    if non_custom:
        min_f_sol = min(non_custom, key=lambda s: s.force)
        if not min_f_sol.tag:
            min_f_sol.tag = "省力"
        min_w_sol = min(non_custom, key=lambda s: abs(s.wind_drift_per_05))
        if abs(wind_eff) >= 0.3 and min_w_sol is not min_f_sol and not min_w_sol.tag:
            min_w_sol.tag = "抗风"

    return results
