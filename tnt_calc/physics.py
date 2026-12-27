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
    gk = g / k
    y_ap = ((vy0 + gk) / k) * (1.0 - math.exp(-k * t_ap)) - gk * t_ap
    return (t_ap, y_ap)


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

    t_ap, y_ap = apex_time_and_height(angle_deg, force, params)
    if dy > y_ap + 1e-9:
        return (None, None)

    gk = g / k
    A = (vy0 + gk) / k

    def y_val(t: float) -> float:
        return A * (1.0 - math.exp(-k * t)) - gk * t - dy

    def y_der(t: float) -> float:
        return (vy0 + gk) * math.exp(-k * t) - gk

    # Descending root: t >= t_ap where y_val(t) decreases monotonically from y_ap - dy >= 0 to -inf
    t_down: Optional[float] = None
    if abs(dy - y_ap) <= 1e-9 and t_ap > 1e-6:
        t_down = t_ap
    else:
        lo = t_ap
        # Find bracket hi > lo such that y_val(hi) <= 0
        step = max(0.5, (vy0 + math.sqrt(max(0.0, vy0 * vy0 - 2.0 * g * min(0.0, dy)))) / g)
        hi = lo + step
        while y_val(hi) > 0.0 and hi < 200.0:
            lo = hi
            hi += step
            step *= 1.6
        if y_val(hi) <= 0.0:
            # Hybrid Newton-Bisection for guaranteed fast convergence
            t = 0.5 * (lo + hi)
            for _ in range(40):
                fv = y_val(t)
                if abs(fv) < 1e-11 or (hi - lo) < 1e-11:
                    break
                if fv > 0.0:
                    lo = t
                else:
                    hi = t
                dv = y_der(t)
                t_new = t - fv / dv if abs(dv) > 1e-12 else 0.5 * (lo + hi)
                if not (lo < t_new < hi):
                    t_new = 0.5 * (lo + hi)
                t = t_new
            if t > 1e-6:
                t_down = t

    # Ascending root: only exists if dy > 0 and t_ap > 0 (y_val(0) = -dy < 0, y_val(t_ap) = y_ap - dy >= 0)
    t_up: Optional[float] = None
    if dy > 1e-7 and t_ap > 1e-6 and y_ap >= dy:
        lo_u, hi_u = 0.0, t_ap
        for _ in range(40):
            mid = 0.5 * (lo_u + hi_u)
            if y_val(mid) < 0.0:
                lo_u = mid
            else:
                hi_u = mid
            if (hi_u - lo_u) < 1e-11:
                break
        t_cand = 0.5 * (lo_u + hi_u)
        if t_cand > 1e-6:
            t_up = t_cand

    return (t_down, t_up)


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
    t_down, t_up = impact_times(angle_deg, force, dy, params)
    t_hit = t_down if branch == "descending" else t_up
    if t_hit is None:
        return None
    x_hit, _ = position_at(t_hit, angle_deg, force, wind_eff, params, x_offset_override)
    return (x_hit, t_hit)


def _min_force_for_height(angle_deg: float, dy: float, params: PhysicsParams) -> float:
    """Minimum force F >= 0.1 required to reach vertical elevation dy."""
    if dy <= 0.0:
        return 0.1
    sin_th = math.sin(math.radians(angle_deg))
    if sin_th <= 1e-5:
        return 1e9
    lo, hi = 0.1, 160.0
    if apex_time_and_height(angle_deg, hi, params)[1] < dy:
        return 1e9
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if apex_time_and_height(angle_deg, mid, params)[1] < dy:
            lo = mid
        else:
            hi = mid
    return hi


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

    Uses multi-bracket root search so strong headwind non-monotonicity is handled reliably.
    """
    if dx <= 1e-4:
        return None

    x_off = _effective_x_offset(dx, params.x_offset)
    f_min = _min_force_for_height(angle_deg, dy, params)
    if f_min > max_force:
        return None

    def eval_err(f_val: float, br: str) -> Optional[float]:
        res = landing_x(angle_deg, f_val, dy, wind_eff, params, branch=br, x_offset_override=x_off)
        if res is None:
            return None
        return res[0] - dx

    def find_roots(br: str) -> List[float]:
        # Fast exact monotonic path when tailwind/zero-wind and non-elevated target
        if br == "descending" and wind_eff >= 0.0 and dy <= 0.0:
            e_lo = eval_err(f_min, br)
            e_hi = eval_err(max_force, br)
            if e_lo is None or e_hi is None:
                return []
            if abs(e_lo) < 1e-4:
                return [f_min]
            if e_lo > 0.0 or e_hi < 0.0:
                return []
            lo, hi = f_min, max_force
            for _ in range(38):
                mid = 0.5 * (lo + hi)
                em = eval_err(mid, br)
                if em is None:
                    lo = mid
                    continue
                if abs(em) < 1e-8 or (hi - lo) < 1e-7:
                    return [mid]
                if em < 0.0:
                    lo = mid
                else:
                    hi = mid
            return [0.5 * (lo + hi)]

        n_steps = 80
        roots: List[float] = []
        f_prev = f_min
        e_prev = eval_err(f_prev, br)
        if e_prev is not None and abs(e_prev) < 1e-4:
            roots.append(f_prev)
        for i in range(1, n_steps + 1):
            f_cur = f_min + (max_force - f_min) * (i / n_steps)
            e_cur = eval_err(f_cur, br)
            if e_prev is not None and e_cur is not None:
                if e_prev == 0.0:
                    roots.append(f_prev)
                elif (e_prev < 0.0 < e_cur) or (e_prev > 0.0 > e_cur):
                    lo, hi = f_prev, f_cur
                    elo = e_prev
                    for _ in range(44):
                        mid = 0.5 * (lo + hi)
                        em = eval_err(mid, br)
                        if em is None:
                            lo = mid
                            continue
                        if abs(em) < 1e-9 or (hi - lo) < 1e-8:
                            lo = hi = mid
                            break
                        if (elo < 0.0 < em) or (elo > 0.0 > em):
                            hi = mid
                        else:
                            lo = mid
                            elo = em
                    roots.append(0.5 * (lo + hi))
            f_prev, e_prev = f_cur, e_cur
        return roots

    chosen_branch = "descending"
    roots = find_roots("descending")
    if not roots and allow_ascending and dy > 0.0:
        roots = find_roots("ascending")
        chosen_branch = "ascending"

    if not roots:
        return None

    # Prefer the lowest valid force (shorter flight time & less wind drift)
    best_f = min(roots)
    hit = landing_x(angle_deg, best_f, dy, wind_eff, params, branch=chosen_branch, x_offset_override=x_off)
    if hit is None:
        return None
    x_hit, t_hit = hit
    _, y_ap = apex_time_and_height(angle_deg, best_f, params)
    vx_imp, vy_imp = velocity_at(t_hit, angle_deg, best_f, wind_eff, params)
    imp_ang = math.degrees(math.atan2(vy_imp, max(1e-9, abs(vx_imp))))

    # Sensitivity analysis: wind +0.5 drift & force +1.0 drift
    hit_w = landing_x(angle_deg, best_f, dy, wind_eff + 0.5, params, branch=chosen_branch, x_offset_override=x_off)
    wind_drift = (hit_w[0] - x_hit) if hit_w is not None else 0.0

    df = 0.5
    hit_f = landing_x(angle_deg, best_f + df, dy, wind_eff, params, branch=chosen_branch, x_offset_override=x_off)
    force_sens = ((hit_f[0] - x_hit) / df) if hit_f is not None else 0.0

    return ShotSolution(
        label=label or f"{angle_deg:.0f}° 定角",
        angle_deg=angle_deg,
        force=best_f,
        flight_time=t_hit,
        apex_y=max(y_ap, dy, 0.0),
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
    x_off = _effective_x_offset(dx, params.x_offset)
    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, num_points + 1):
        frac = i / num_points
        t = t_end * frac
        x_raw, y_raw = position_at(t, solution.angle_deg, solution.force, wind_eff, params, x_offset_override=0.0)
        # Linearly blend x_offset over trajectory so start=(0,0) and end=(dx,dy)
        x_vis = x_raw + x_off * frac
        pts.append((x_vis, y_raw))
    pts[-1] = (dx, dy)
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
