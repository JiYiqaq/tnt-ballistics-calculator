//! 2D ballistic physics solver for TNT-style artillery games.
//!
//! Governing ODE (isotropic linear air drag + gravity + constant horizontal wind):
//! - `x''(t) = wind_accel * wind_eff - drag * x'(t)`
//! - `y''(t) = -gravity - drag * y'(t)`
//!
//! Initial launch speed mapping:
//! - `v0 = v_scale * F + v_offset`

use serde::{Deserialize, Serialize};

/// Calibrated ballistic physics parameters (distance unit = 1 屏距).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsParams {
    pub gravity: f64,
    pub v_scale: f64,
    pub v_offset: f64,
    pub drag: f64,
    pub x_offset: f64,
    /// Tencent TNT baseline: at 95 force high-throw, 2.5 wind == 1°.
    pub wind_accel: f64,
    /// Default 1 screen = 12 units (can switch to 10 or 20).
    pub units_per_screen: f64,
}

impl Default for PhysicsParams {
    fn default() -> Self {
        Self {
            gravity: 1.0,
            v_scale: 0.078_303,
            v_offset: 0.045_329,
            drag: 0.089_870,
            x_offset: 0.343_373,
            wind_accel: 0.006_800,
            units_per_screen: 12.0,
        }
    }
}

/// Trajectory impact branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShotBranch {
    Descending,
    Ascending,
}

impl ShotBranch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Descending => "descending",
            Self::Ascending => "ascending",
        }
    }
}

/// Computed firing solution for a specific angle or strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShotSolution {
    pub label: String,
    pub angle_deg: f64,
    pub force: f64,
    pub flight_time: f64,
    pub apex_y: f64,
    pub impact_angle_deg: f64,
    /// Horizontal landing drift (in units) for +0.5 wind change.
    pub wind_drift_per_05: f64,
    /// Horizontal landing drift (in units) for +1.0 force change.
    pub force_sensitivity: f64,
    pub branch: ShotBranch,
    pub tag: String,
}

impl ShotSolution {
    /// Returns true if the required force lies strictly within `(0, 100]`.
    pub fn is_valid_power(&self) -> bool {
        self.force > 0.0 && self.force <= 100.0
    }
}

/// Prevent negative required flight distance for ultra-close targets.
#[inline]
pub fn effective_x_offset(dx: f64, x_offset: f64) -> f64 {
    if dx <= 0.0 || x_offset <= 0.0 {
        0.0
    } else if dx <= x_offset {
        0.5 * dx
    } else {
        x_offset
    }
}

/// Return projectile position `(x, y)` at time `t >= 0` in firing frame.
pub fn position_at(
    t: f64,
    angle_deg: f64,
    force: f64,
    wind_eff: f64,
    params: &PhysicsParams,
    x_offset_override: Option<f64>,
) -> (f64, f64) {
    let v0 = params.v_scale * force + params.v_offset;
    if v0 <= 0.0 {
        return (0.0, 0.0);
    }
    let th = angle_deg.to_radians();
    let vx0 = v0 * th.cos();
    let vy0 = v0 * th.sin();
    let aw = params.wind_accel * wind_eff;
    let g = params.gravity;
    let k = params.drag;
    let x0 = x_offset_override.unwrap_or(params.x_offset);

    if k <= 1e-7 {
        let x = x0 + vx0 * t + 0.5 * aw * t * t;
        let y = vy0 * t - 0.5 * g * t * t;
        return (x, y);
    }

    let e = (-k * t).exp();
    let one_minus_e = 1.0 - e;
    let x = x0 + (vx0 / k) * one_minus_e + (aw / k) * (t - one_minus_e / k);
    let y = ((vy0 + g / k) / k) * one_minus_e - (g / k) * t;
    (x, y)
}

/// Return projectile velocity `(vx, vy)` at time `t >= 0`.
pub fn velocity_at(
    t: f64,
    angle_deg: f64,
    force: f64,
    wind_eff: f64,
    params: &PhysicsParams,
) -> (f64, f64) {
    let v0 = params.v_scale * force + params.v_offset;
    if v0 <= 0.0 {
        return (0.0, 0.0);
    }
    let th = angle_deg.to_radians();
    let vx0 = v0 * th.cos();
    let vy0 = v0 * th.sin();
    let aw = params.wind_accel * wind_eff;
    let g = params.gravity;
    let k = params.drag;

    if k <= 1e-7 {
        return (vx0 + aw * t, vy0 - g * t);
    }

    let e = (-k * t).exp();
    let vx = vx0 * e + (aw / k) * (1.0 - e);
    let vy = (vy0 + g / k) * e - g / k;
    (vx, vy)
}

/// Return `(t_apex, y_apex)` for the trajectory.
pub fn apex_time_and_height(angle_deg: f64, force: f64, params: &PhysicsParams) -> (f64, f64) {
    let v0 = params.v_scale * force + params.v_offset;
    if v0 <= 0.0 {
        return (0.0, 0.0);
    }
    let vy0 = v0 * angle_deg.to_radians().sin();
    if vy0 <= 0.0 {
        return (0.0, 0.0);
    }
    let g = params.gravity;
    let k = params.drag;
    if k <= 1e-7 {
        let t_ap = vy0 / g;
        return (t_ap, 0.5 * vy0 * vy0 / g);
    }
    let t_ap = (1.0 + k * vy0 / g).ln() / k;
    let y_ap = (vy0 - g * t_ap) / k;
    (t_ap, y_ap)
}

#[inline]
fn solve_impact_time_drag(
    vy0: f64,
    dy: f64,
    g: f64,
    k: f64,
    want_down: bool,
    want_up: bool,
) -> (Option<f64>, Option<f64>) {
    let (t_ap, y_ap) = if vy0 > 0.0 {
        let tap = (1.0 + k * vy0 / g).ln() / k;
        (tap, (vy0 - g * tap) / k)
    } else {
        (0.0, 0.0)
    };

    if dy > y_ap + 1e-9 {
        return (None, None);
    }

    let gk = g / k;
    let b = vy0 + gk;
    let a = b / k;

    let mut t_down = None;
    if want_down {
        if (dy - y_ap).abs() <= 1e-9 && t_ap > 1e-6 {
            t_down = Some(t_ap);
        } else {
            let mut lo = t_ap;
            let drop = (y_ap - dy).max(0.0);
            let mut step = (2.0 * drop / g).sqrt().mul_add(1.25, 0.5).max(0.5);
            let mut hi = lo + step;
            let mut f_hi = a * (1.0 - (-k * hi).exp()) - gk * hi - dy;
            while f_hi > 0.0 && hi < 200.0 {
                lo = hi;
                hi += step;
                step *= 1.6;
                f_hi = a * (1.0 - (-k * hi).exp()) - gk * hi - dy;
            }
            if f_hi <= 0.0 {
                let mut t = if drop > 0.0 {
                    lo + (2.0 * drop / g).sqrt()
                } else {
                    0.5 * (lo + hi)
                };
                if !(lo < t && t < hi) {
                    t = 0.5 * (lo + hi);
                }
                for _ in 0..32 {
                    let e = (-k * t).exp();
                    let fv = a * (1.0 - e) - gk * t - dy;
                    if fv.abs() < 1e-11 || (hi - lo) < 1e-11 {
                        break;
                    }
                    if fv > 0.0 {
                        lo = t;
                    } else {
                        hi = t;
                    }
                    let dv = b * e - gk;
                    let mut t_new = if dv.abs() > 1e-12 {
                        t - fv / dv
                    } else {
                        0.5 * (lo + hi)
                    };
                    if !(lo < t_new && t_new < hi) {
                        t_new = 0.5 * (lo + hi);
                    }
                    t = t_new;
                }
                if t > 1e-6 {
                    t_down = Some(t);
                }
            }
        }
    }

    let mut t_up = None;
    if want_up && dy > 1e-7 && t_ap > 1e-6 && y_ap >= dy {
        let mut lo_u = 0.0;
        let mut hi_u = t_ap;
        let mut t = t_ap * (1.0 - (1.0 - dy / y_ap.max(1e-12)).max(0.0).sqrt());
        if !(lo_u < t && t < hi_u) {
            t = 0.5 * (lo_u + hi_u);
        }
        for _ in 0..32 {
            let e = (-k * t).exp();
            let fv = a * (1.0 - e) - gk * t - dy;
            if fv.abs() < 1e-11 || (hi_u - lo_u) < 1e-11 {
                break;
            }
            if fv < 0.0 {
                lo_u = t;
            } else {
                hi_u = t;
            }
            let dv = b * e - gk;
            let mut t_new = if dv.abs() > 1e-12 {
                t - fv / dv
            } else {
                0.5 * (lo_u + hi_u)
            };
            if !(lo_u < t_new && t_new < hi_u) {
                t_new = 0.5 * (lo_u + hi_u);
            }
            t = t_new;
        }
        if t > 1e-6 {
            t_up = Some(t);
        }
    }

    (t_down, t_up)
}

/// Solve `y(t) = dy` for `t > 0`, returning `(t_descending, t_ascending)`.
pub fn impact_times(
    angle_deg: f64,
    force: f64,
    dy: f64,
    params: &PhysicsParams,
) -> (Option<f64>, Option<f64>) {
    let v0 = params.v_scale * force + params.v_offset;
    if v0 <= 0.0 {
        return (None, None);
    }
    let vy0 = v0 * angle_deg.to_radians().sin();
    let g = params.gravity;
    let k = params.drag;

    if k <= 1e-7 {
        let disc = vy0 * vy0 - 2.0 * g * dy;
        if disc < 0.0 {
            return (None, None);
        }
        let sq = disc.sqrt();
        let t_down = (vy0 + sq) / g;
        let t_up = (vy0 - sq) / g;
        return (
            (t_down > 1e-6).then_some(t_down),
            (t_up > 1e-6).then_some(t_up),
        );
    }

    solve_impact_time_drag(vy0, dy, g, k, true, true)
}

/// Return `(x_hit, t_hit)` for the chosen branch, or `None` if unreachable.
pub fn landing_x(
    angle_deg: f64,
    force: f64,
    dy: f64,
    wind_eff: f64,
    params: &PhysicsParams,
    branch: ShotBranch,
    x_offset_override: Option<f64>,
) -> Option<(f64, f64)> {
    let v0 = params.v_scale * force + params.v_offset;
    if v0 <= 0.0 {
        return None;
    }
    let th = angle_deg.to_radians();
    let vx0 = v0 * th.cos();
    let vy0 = v0 * th.sin();
    let g = params.gravity;
    let k = params.drag;
    let aw = params.wind_accel * wind_eff;
    let x0 = x_offset_override.unwrap_or(params.x_offset);
    let want_down = branch == ShotBranch::Descending;

    if k <= 1e-7 {
        let disc = vy0 * vy0 - 2.0 * g * dy;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let t_hit = if want_down {
            (vy0 + sq) / g
        } else {
            (vy0 - sq) / g
        };
        if t_hit <= 1e-6 {
            return None;
        }
        let x_hit = x0 + vx0 * t_hit + 0.5 * aw * t_hit * t_hit;
        return Some((x_hit, t_hit));
    }

    let (t_down, t_up) = solve_impact_time_drag(vy0, dy, g, k, want_down, !want_down);
    let t_hit = if want_down { t_down } else { t_up }?;
    let one_minus_e = 1.0 - (-k * t_hit).exp();
    let x_hit = x0 + (vx0 / k) * one_minus_e + (aw / k) * (t_hit - one_minus_e / k);
    Some((x_hit, t_hit))
}

#[inline]
fn min_force_for_height_scalar(
    sin_th: f64,
    dy: f64,
    g: f64,
    k: f64,
    v_scale: f64,
    v_offset: f64,
) -> f64 {
    if dy <= 0.0 {
        return 0.1;
    }
    if sin_th <= 1e-5 || v_scale <= 1e-12 {
        return 1e9;
    }
    let vy_vac = (2.0 * g * dy).sqrt();
    let vy_req = if k <= 1e-7 {
        vy_vac
    } else {
        let mut vy = vy_vac * (1.0 + 0.35 * k * vy_vac / g);
        let gk = g / k;
        for _ in 0..18 {
            let f_val = (vy - gk * (1.0 + k * vy / g).ln()) / k - dy;
            if f_val.abs() < 1e-11 {
                break;
            }
            let deriv = vy / (g + k * vy);
            if deriv <= 1e-12 {
                break;
            }
            let mut vy_next = vy - f_val / deriv;
            if vy_next <= vy_vac * 0.5 {
                vy_next = 0.5 * (vy + vy_vac);
            }
            vy = vy_next;
        }
        vy
    };
    let f_req = (vy_req / sin_th - v_offset) / v_scale;
    if f_req > 160.0 {
        return 1e9;
    }
    f_req.max(0.1)
}

#[inline]
fn refine_bracket<F>(eval_fn: &F, mut lo: f64, mut hi: f64, mut elo: f64, mut ehi: f64) -> f64
where
    F: Fn(f64) -> Option<f64>,
{
    for _ in 0..36 {
        if (hi - lo) < 1e-8 {
            break;
        }
        let denom = ehi - elo;
        let mut cand = if denom.abs() > 1e-14 {
            let proposed = lo - elo * (hi - lo) / denom;
            let margin = 0.05 * (hi - lo);
            if lo + margin < proposed && proposed < hi - margin {
                proposed
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        let em = match eval_fn(cand) {
            Some(v) => v,
            None => {
                cand = 0.5 * (lo + hi);
                match eval_fn(cand) {
                    Some(v) => v,
                    None => {
                        lo = cand;
                        continue;
                    }
                }
            }
        };
        if em.abs() < 1e-9 {
            return cand;
        }
        if (elo < 0.0 && em > 0.0) || (elo > 0.0 && em < 0.0) {
            hi = cand;
            ehi = em;
        } else {
            lo = cand;
            elo = em;
        }
    }
    0.5 * (lo + hi)
}

/// Solve required force `F` in `(0, max_force]` to hit `(dx, dy)` at fixed `angle_deg`.
#[allow(clippy::too_many_arguments)]
pub fn solve_force_for_angle(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    angle_deg: f64,
    params: &PhysicsParams,
    max_force: f64,
    allow_ascending: bool,
    label: Option<&str>,
) -> Option<ShotSolution> {
    if dx <= 1e-4 {
        return None;
    }

    let g = params.gravity;
    let v_scale = params.v_scale;
    let v_offset = params.v_offset;
    let k = params.drag;
    let x_off = effective_x_offset(dx, params.x_offset);

    let th = angle_deg.to_radians();
    let cos_th = th.cos();
    let sin_th = th.sin();
    let f_min = min_force_for_height_scalar(sin_th, dy, g, k, v_scale, v_offset);
    if f_min > max_force {
        return None;
    }

    let aw = params.wind_accel * wind_eff;

    let landing_fast = |f_val: f64, want_down: bool, aw_val: f64| -> Option<(f64, f64)> {
        let v0 = v_scale * f_val + v_offset;
        if v0 <= 0.0 {
            return None;
        }
        let vx0 = v0 * cos_th;
        let vy0 = v0 * sin_th;
        if k <= 1e-7 {
            let disc = vy0 * vy0 - 2.0 * g * dy;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            let t_hit = if want_down {
                (vy0 + sq) / g
            } else {
                (vy0 - sq) / g
            };
            if t_hit <= 1e-6 {
                return None;
            }
            return Some((x_off + vx0 * t_hit + 0.5 * aw_val * t_hit * t_hit, t_hit));
        }
        let (t_down, t_up) = solve_impact_time_drag(vy0, dy, g, k, want_down, !want_down);
        let t_hit = if want_down { t_down } else { t_up }?;
        let one_minus_e = 1.0 - (-k * t_hit).exp();
        let x_hit = x_off + (vx0 / k) * one_minus_e + (aw_val / k) * (t_hit - one_minus_e / k);
        Some((x_hit, t_hit))
    };

    let find_lowest_root = |want_down: bool| -> Option<f64> {
        let eval_f = |fv: f64| -> Option<f64> { landing_fast(fv, want_down, aw).map(|(x, _)| x - dx) };

        if want_down && aw >= 0.0 && sin_th >= 0.0 && cos_th >= -1e-9 {
            let e_lo = eval_f(f_min)?;
            let e_hi = eval_f(max_force)?;
            if e_lo.abs() < 1e-4 {
                return Some(f_min);
            }
            if e_lo > 0.0 || e_hi < 0.0 {
                return None;
            }
            return Some(refine_bracket(&eval_f, f_min, max_force, e_lo, e_hi));
        }

        const N_STEPS: usize = 16;
        let mut f_prev = f_min;
        let mut e_prev = eval_f(f_prev);
        if let Some(ev) = e_prev {
            if ev.abs() < 1e-4 {
                return Some(f_prev);
            }
        }

        let mut fs = [0.0_f64; N_STEPS + 1];
        let mut es = [None::<f64>; N_STEPS + 1];
        fs[0] = f_prev;
        es[0] = e_prev;
        let span = max_force - f_min;

        for i in 1..=N_STEPS {
            let f_cur = f_min + span * (i as f64 / N_STEPS as f64);
            let e_cur = eval_f(f_cur);
            fs[i] = f_cur;
            es[i] = e_cur;
            if let (Some(ep), Some(ec)) = (e_prev, e_cur) {
                if ec.abs() < 1e-4 {
                    return Some(f_cur);
                }
                if (ep < 0.0 && ec > 0.0) || (ep > 0.0 && ec < 0.0) {
                    return Some(refine_bracket(&eval_f, f_prev, f_cur, ep, ec));
                }
            }
            f_prev = f_cur;
            e_prev = e_cur;
        }

        // Unimodal peak check for narrow max-range headwind windows.
        let mut best_i: Option<usize> = None;
        let mut best_e = -1e18_f64;
        for (i, ev) in es.iter().enumerate() {
            if let Some(v) = *ev {
                if v > best_e {
                    best_e = v;
                    best_i = Some(i);
                }
            }
        }
        if let Some(bi) = best_i {
            if best_e < 0.0 && best_e > -3.5 {
                let left_idx = bi.saturating_sub(1);
                let right_idx = (bi + 1).min(N_STEPS);
                let mut a_p = fs[left_idx];
                let mut b_p = fs[right_idx];
                if b_p > a_p + 1e-4 {
                    const INV_PHI: f64 = 0.618_033_988_749_894_9;
                    let mut c_p = b_p - INV_PHI * (b_p - a_p);
                    let mut d_p = a_p + INV_PHI * (b_p - a_p);
                    let mut ec = eval_f(c_p);
                    let mut ed = eval_f(d_p);
                    for _ in 0..14 {
                        if ec.is_some_and(|v| v >= 0.0) || ed.is_some_and(|v| v >= 0.0) {
                            break;
                        }
                        if ec.unwrap_or(-1e18) < ed.unwrap_or(-1e18) {
                            a_p = c_p;
                            c_p = d_p;
                            ec = ed;
                            d_p = a_p + INV_PHI * (b_p - a_p);
                            ed = eval_f(d_p);
                        } else {
                            b_p = d_p;
                            d_p = c_p;
                            ed = ec;
                            c_p = b_p - INV_PHI * (b_p - a_p);
                            ec = eval_f(c_p);
                        }
                    }
                    let (peak_f, peak_e) = if ec.unwrap_or(-1e18) >= ed.unwrap_or(-1e18) {
                        (c_p, ec)
                    } else {
                        (d_p, ed)
                    };
                    if let Some(pe) = peak_e {
                        if pe >= 0.0 {
                            let left_f = fs[left_idx];
                            if let Some(le) = es[left_idx] {
                                if le < 0.0 {
                                    return Some(refine_bracket(&eval_f, left_f, peak_f, le, pe));
                                }
                            }
                            return Some(peak_f);
                        }
                    }
                }
            }
        }
        None
    };

    let mut want_down = true;
    let mut chosen_branch = ShotBranch::Descending;
    let mut best_f = find_lowest_root(true);
    if best_f.is_none() && allow_ascending && dy > 0.0 {
        best_f = find_lowest_root(false);
        want_down = false;
        chosen_branch = ShotBranch::Ascending;
    }
    let best_f = best_f?;

    let (x_hit, t_hit) = landing_fast(best_f, want_down, aw)?;

    let v0 = v_scale * best_f + v_offset;
    let vx0 = v0 * cos_th;
    let vy0 = v0 * sin_th;
    let y_ap = if vy0 <= 0.0 {
        0.0
    } else if k <= 1e-7 {
        0.5 * vy0 * vy0 / g
    } else {
        let t_ap = (1.0 + k * vy0 / g).ln() / k;
        (vy0 - g * t_ap) / k
    };

    let (vx_imp, vy_imp) = if k <= 1e-7 {
        (vx0 + aw * t_hit, vy0 - g * t_hit)
    } else {
        let e_hit = (-k * t_hit).exp();
        (vx0 * e_hit + (aw / k) * (1.0 - e_hit), (vy0 + g / k) * e_hit - g / k)
    };
    let imp_ang = vy_imp.atan2(vx_imp.abs().max(1e-9)).to_degrees();

    let aw_p05 = params.wind_accel * (wind_eff + 0.5);
    let x_w = if k <= 1e-7 {
        x_off + vx0 * t_hit + 0.5 * aw_p05 * t_hit * t_hit
    } else {
        let one_minus_e = 1.0 - (-k * t_hit).exp();
        x_off + (vx0 / k) * one_minus_e + (aw_p05 / k) * (t_hit - one_minus_e / k)
    };
    let wind_drift = x_w - x_hit;

    let df = 0.5;
    let force_sens = landing_fast(best_f + df, want_down, aw)
        .map(|(xf, _)| (xf - x_hit) / df)
        .unwrap_or(0.0);

    let resolved_label = match label {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => format!("{angle_deg:.0}° 定角"),
    };

    Some(ShotSolution {
        label: resolved_label,
        angle_deg,
        force: best_f,
        flight_time: t_hit,
        apex_y: y_ap.max(dy).max(0.0),
        impact_angle_deg: imp_ang,
        wind_drift_per_05: wind_drift,
        force_sensitivity: force_sens,
        branch: chosen_branch,
        tag: String::new(),
    })
}

/// Sample smooth `(x, y)` trajectory curve from launcher `(0, 0)` to target `(dx, dy)`.
pub fn sample_trajectory(
    solution: &ShotSolution,
    dx: f64,
    dy: f64,
    wind_eff: f64,
    params: &PhysicsParams,
    num_points: usize,
) -> Vec<(f64, f64)> {
    let t_end = solution.flight_time;
    if t_end <= 1e-6 || num_points == 0 {
        return vec![(0.0, 0.0), (dx, dy)];
    }
    let v0 = params.v_scale * solution.force + params.v_offset;
    if v0 <= 0.0 {
        return vec![(0.0, 0.0), (dx, dy)];
    }

    let x_off = effective_x_offset(dx, params.x_offset);
    let th = solution.angle_deg.to_radians();
    let vx0 = v0 * th.cos();
    let vy0 = v0 * th.sin();
    let aw = params.wind_accel * wind_eff;
    let g = params.gravity;
    let k = params.drag;

    let mut pts = Vec::with_capacity(num_points + 1);
    pts.push((0.0, 0.0));
    let inv_n = 1.0 / (num_points as f64);

    if k <= 1e-7 {
        let half_aw = 0.5 * aw;
        let half_g = 0.5 * g;
        for i in 1..num_points {
            let frac = (i as f64) * inv_n;
            let t = t_end * frac;
            pts.push((
                vx0 * t + half_aw * t * t + x_off * frac,
                vy0 * t - half_g * t * t,
            ));
        }
    } else {
        let inv_k = 1.0 / k;
        let vx_k = vx0 * inv_k;
        let aw_k = aw * inv_k;
        let gk = g * inv_k;
        let y_coef = (vy0 + gk) * inv_k;
        for i in 1..num_points {
            let frac = (i as f64) * inv_n;
            let t = t_end * frac;
            let one_minus_e = 1.0 - (-k * t).exp();
            let x_vis = vx_k * one_minus_e + aw_k * (t - one_minus_e * inv_k) + x_off * frac;
            let y_raw = y_coef * one_minus_e - gk * t;
            pts.push((x_vis, y_raw));
        }
    }
    pts.push((dx, dy));
    pts
}

/// Find integer angle in `[angle_min, angle_max]` whose required force is closest to `target_force`.
#[allow(clippy::too_many_arguments)]
pub fn solve_angle_for_target_force(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    target_force: f64,
    angle_min: f64,
    angle_max: f64,
    params: &PhysicsParams,
    prefer_high: bool,
    label: Option<&str>,
) -> Option<ShotSolution> {
    let a_lo = (angle_min.ceil() as i32).max(1);
    let a_hi = (angle_max.floor() as i32).min(89);
    if a_lo > a_hi {
        return None;
    }

    let mut best_sol: Option<ShotSolution> = None;
    let mut best_diff = 1e9_f64;

    if prefer_high {
        for ang in (a_lo..=a_hi).rev() {
            if ang < 50 {
                continue;
            }
            if let Some(sol) =
                solve_force_for_angle(dx, dy, wind_eff, f64::from(ang), params, 100.0, true, label)
            {
                let diff = (sol.force - target_force).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_sol = Some(sol);
                }
            }
        }
        if best_sol.is_none() {
            for ang in (a_lo..=a_hi).rev() {
                if let Some(sol) = solve_force_for_angle(
                    dx,
                    dy,
                    wind_eff,
                    f64::from(ang),
                    params,
                    100.0,
                    true,
                    label,
                ) {
                    let diff = (sol.force - target_force).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best_sol = Some(sol);
                    }
                }
            }
        }
    } else {
        for ang in a_lo..=a_hi {
            if let Some(sol) =
                solve_force_for_angle(dx, dy, wind_eff, f64::from(ang), params, 100.0, true, label)
            {
                let diff = (sol.force - target_force).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_sol = Some(sol);
                }
            }
        }
    }

    if let (Some(sol), Some(lbl)) = (&mut best_sol, label) {
        if !lbl.is_empty() {
            sol.label = lbl.to_string();
        }
    }
    best_sol
}

/// Generate a curated list of actionable firing strategies for the current situation.
pub fn recommend_shots(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    angle_min: f64,
    angle_max: f64,
    params: &PhysicsParams,
    custom_angle: Option<f64>,
) -> Vec<ShotSolution> {
    let mut results: Vec<ShotSolution> = Vec::new();
    let mut seen_angles: Vec<i64> = Vec::new();

    fn add_if_valid(
        results: &mut Vec<ShotSolution>,
        seen_angles: &mut Vec<i64>,
        sol: Option<ShotSolution>,
        force_keep: bool,
    ) {
        if let Some(s) = sol {
            let key = (s.angle_deg * 10.0).round() as i64;
            if !force_keep && seen_angles.contains(&key) {
                return;
            }
            if !seen_angles.contains(&key) {
                seen_angles.push(key);
            }
            results.push(s);
        }
    }

    // 1. Custom angle (always top if provided)
    if let Some(c_ang) = custom_angle {
        let lbl = format!("自定义 {c_ang:.1}°");
        if let Some(mut c_sol) =
            solve_force_for_angle(dx, dy, wind_eff, c_ang, params, 100.0, true, Some(&lbl))
        {
            c_sol.tag = "自定义".to_string();
            add_if_valid(&mut results, &mut seen_angles, Some(c_sol), true);
        }
    }

    // 2. Classic High-Throw (~95 force)
    if let Some(mut high_sol) = solve_angle_for_target_force(
        dx,
        dy,
        wind_eff,
        95.0,
        angle_min.max(58.0),
        angle_max,
        params,
        true,
        Some("高抛打法 (~95力)"),
    ) {
        if (78.0..=100.0).contains(&high_sol.force) {
            high_sol.tag = "高抛".to_string();
            add_if_valid(&mut results, &mut seen_angles, Some(high_sol), false);
        }
    }

    // 3. Classic Half-Throw (~60 force)
    if let Some(mut half_sol) = solve_angle_for_target_force(
        dx,
        dy,
        wind_eff,
        60.0,
        angle_min.max(48.0),
        angle_max,
        params,
        true,
        Some("半抛打法 (~60力)"),
    ) {
        if (48.0..=74.0).contains(&half_sol.force) {
            half_sol.tag = "半抛".to_string();
            add_if_valid(&mut results, &mut seen_angles, Some(half_sol), false);
        }
    }

    // 4. Standard fixed-angle playstyles
    const PRESETS: [(f64, &str); 6] = [
        (65.0, "65° 经典"),
        (50.0, "50° 中抛"),
        (45.0, "45° 标准"),
        (37.0, "37° 远射/省力"),
        (30.0, "30° 低抛抗风"),
        (20.0, "20° 平射"),
    ];
    for (ang, name) in PRESETS {
        if angle_min <= ang && ang <= angle_max {
            let sol = solve_force_for_angle(dx, dy, wind_eff, ang, params, 100.0, true, Some(name));
            add_if_valid(&mut results, &mut seen_angles, sol, false);
        }
    }

    // 5. Fallback scan for narrow weapon angle ranges
    let custom_base = usize::from(custom_angle.is_some());
    if results.len() <= custom_base {
        let a_lo = (angle_min.ceil() as i32).max(1);
        let a_hi = (angle_max.floor() as i32).min(89);
        let mut best_any: Option<ShotSolution> = None;
        for ang in a_lo..=a_hi {
            let lbl = format!("{ang}° 可行解");
            if let Some(sol) = solve_force_for_angle(
                dx,
                dy,
                wind_eff,
                f64::from(ang),
                params,
                100.0,
                true,
                Some(&lbl),
            ) {
                let better = best_any
                    .as_ref()
                    .is_none_or(|cur| sol.force < cur.force);
                if better {
                    best_any = Some(sol);
                }
            }
        }
        add_if_valid(&mut results, &mut seen_angles, best_any, false);
    }

    // Mark lowest-force and lowest-wind-drift tags among non-custom solutions
    let non_custom_indices: Vec<usize> = results
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| (r.tag != "自定义").then_some(idx))
        .collect();

    if !non_custom_indices.is_empty() {
        let min_f_idx = non_custom_indices
            .iter()
            .copied()
            .min_by(|&a, &b| {
                results[a]
                    .force
                    .partial_cmp(&results[b].force)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if results[min_f_idx].tag.is_empty() {
            results[min_f_idx].tag = "省力".to_string();
        }
        let min_w_idx = non_custom_indices
            .iter()
            .copied()
            .min_by(|&a, &b| {
                results[a]
                    .wind_drift_per_05
                    .abs()
                    .partial_cmp(&results[b].wind_drift_per_05.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if wind_eff.abs() >= 0.3 && min_w_idx != min_f_idx && results[min_w_idx].tag.is_empty() {
            results[min_w_idx].tag = "抗风".to_string();
        }
    }

    results
}
