//! Ballistic parameter calibration: exact closed-form wind solver & Nelder-Mead full-model fitter.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::physics::{
    effective_x_offset, impact_times, landing_x, solve_force_for_angle, PhysicsParams, ShotBranch,
};
use crate::reference_table::iter_reference_points;

/// Errors raised during ballistic parameter calibration.
#[derive(Debug, Error)]
pub enum CalibrationError {
    #[error("需要至少 1 条有效的有风实测记录（风速不为 0 且弹道可达目标高度）。")]
    InsufficientWindSamples,
    #[error("全参数拟合至少需要 4 条不同距离/角度的实测样本（建议 6~10 条，含无风与有风）。")]
    InsufficientFullSamples,
}

/// One recorded test shot for server physics calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Intended horizontal target distance (units).
    pub target_dx: f64,
    /// Target elevation relative to launcher (`+` target higher, `-` target lower).
    pub dy: f64,
    /// Effective tailwind (`+` tailwind, `-` headwind).
    pub wind_eff: f64,
    /// Actual launch angle (degrees).
    pub angle_deg: f64,
    /// Actual launch force `(0..100]`.
    pub force: f64,
    /// Actual observed impact horizontal distance (units).
    pub actual_dx: f64,
    #[serde(default)]
    pub note: String,
}

/// Summary of a calibration fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub params: PhysicsParams,
    pub sample_count: usize,
    pub mae_dx: f64,
    pub rmse_dx: f64,
    pub max_err_dx: f64,
    pub message: String,
}

/// Evaluation metrics against the verified 300-point zero-wind reference table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReferenceTableEval {
    pub mae_force: f64,
    pub rmse_force: f64,
    pub max_err_force: f64,
    pub within_02_count: usize,
    pub total_count: usize,
}

#[inline]
fn wind_basis(t: f64, wind_eff: f64, drag: f64) -> f64 {
    if wind_eff.abs() < 1e-9 || t <= 0.0 {
        return 0.0;
    }
    if drag <= 1e-7 {
        return 0.5 * wind_eff * t * t;
    }
    (wind_eff / drag) * (t - (1.0 - (-drag * t).exp()) / drag)
}

/// Closed-form exact least-squares estimation of `wind_accel` from windy shots.
pub fn calibrate_wind_accel(
    samples: &[CalibrationSample],
    base_params: &PhysicsParams,
) -> Result<CalibrationReport, CalibrationError> {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut used: Vec<(&CalibrationSample, f64, f64)> = Vec::new();

    for s in samples {
        if s.wind_eff.abs() < 1e-4 {
            continue;
        }
        let ref_dx = if s.actual_dx > 0.0 {
            s.actual_dx
        } else {
            s.target_dx
        };
        let x_off = effective_x_offset(ref_dx, base_params.x_offset);
        let (t_down, t_up) = impact_times(s.angle_deg, s.force, s.dy, base_params);
        let (t_hit, branch) = match (t_down, t_up) {
            (Some(td), _) => (td, ShotBranch::Descending),
            (None, Some(tu)) => (tu, ShotBranch::Ascending),
            (None, None) => continue,
        };
        let Some((x0, _)) = landing_x(
            s.angle_deg,
            s.force,
            s.dy,
            0.0,
            base_params,
            branch,
            Some(x_off),
        ) else {
            continue;
        };
        let c = wind_basis(t_hit, s.wind_eff, base_params.drag);
        if c.abs() < 1e-9 {
            continue;
        }
        num += c * (s.actual_dx - x0);
        den += c * c;
        used.push((s, x0, c));
    }

    if used.is_empty() || den <= 1e-12 {
        return Err(CalibrationError::InsufficientWindSamples);
    }

    let kw = (num / den).max(0.0);
    let mut new_params = *base_params;
    new_params.wind_accel = kw;

    let mut sum_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_e = 0.0_f64;
    for (s, x0, c) in &used {
        let e = ((x0 + kw * c) - s.actual_dx).abs();
        sum_err += e;
        sum_sq += e * e;
        if e > max_e {
            max_e = e;
        }
    }
    let n = used.len() as f64;
    let mae = sum_err / n;
    let rmse = (sum_sq / n).sqrt();

    let mut equiv_wind_per_deg = 0.0_f64;
    if let (Some((x80, _)), Some((x81, _)), Some((x81_w1, _))) = (
        landing_x(80.0, 95.0, 0.0, 0.0, &new_params, ShotBranch::Descending, None),
        landing_x(81.0, 95.0, 0.0, 0.0, &new_params, ShotBranch::Descending, None),
        landing_x(81.0, 95.0, 0.0, 1.0, &new_params, ShotBranch::Descending, None),
    ) {
        if (x81_w1 - x81).abs() > 1e-6 {
            equiv_wind_per_deg = (x80 - x81) / (x81_w1 - x81);
        }
    }

    let extra = if equiv_wind_per_deg > 0.01 {
        format!("，95力高抛下约 {equiv_wind_per_deg:.2} 风 = 1°")
    } else {
        String::new()
    };
    let message = format!(
        "风力系数标定完成：k_w = {kw:.5}（基于 {} 条有风样本{extra}，落点平均残差 {mae:.2} 距）",
        used.len()
    );

    Ok(CalibrationReport {
        params: new_params,
        sample_count: used.len(),
        mae_dx: mae,
        rmse_dx: rmse,
        max_err_dx: max_e,
        message,
    })
}

fn nelder_mead<F>(
    fn_eval: &F,
    x0: [f64; 4],
    steps: [f64; 4],
    max_iter: usize,
    tol: f64,
) -> ([f64; 4], f64)
where
    F: Fn([f64; 4]) -> f64,
{
    const N: usize = 4;
    let mut simplex = [x0; N + 1];
    for i in 0..N {
        let mut pt = x0;
        pt[i] += steps[i];
        simplex[i + 1] = pt;
    }
    let mut vals = [0.0_f64; N + 1];
    for i in 0..=N {
        vals[i] = fn_eval(simplex[i]);
    }

    for _ in 0..max_iter {
        let mut order: [usize; N + 1] = [0, 1, 2, 3, 4];
        order.sort_by(|&a, &b| {
            vals[a]
                .partial_cmp(&vals[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let old_simplex = simplex;
        let old_vals = vals;
        for (dst, &src) in order.iter().enumerate() {
            simplex[dst] = old_simplex[src];
            vals[dst] = old_vals[src];
        }
        if vals[N] - vals[0] < tol {
            break;
        }

        let mut centroid = [0.0_f64; N];
        for j in 0..N {
            let mut s = 0.0_f64;
            for pt in simplex.iter().take(N) {
                s += pt[j];
            }
            centroid[j] = s / (N as f64);
        }

        let mut xr = [0.0_f64; N];
        for j in 0..N {
            xr[j] = centroid[j] + (centroid[j] - simplex[N][j]);
        }
        let vr = fn_eval(xr);

        if vals[0] <= vr && vr < vals[N - 1] {
            simplex[N] = xr;
            vals[N] = vr;
        } else if vr < vals[0] {
            let mut xe = [0.0_f64; N];
            for j in 0..N {
                xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            }
            let ve = fn_eval(xe);
            if ve < vr {
                simplex[N] = xe;
                vals[N] = ve;
            } else {
                simplex[N] = xr;
                vals[N] = vr;
            }
        } else {
            let mut xc = [0.0_f64; N];
            for j in 0..N {
                xc[j] = centroid[j] + 0.5 * (simplex[N][j] - centroid[j]);
            }
            let vc = fn_eval(xc);
            if vc < vals[N] {
                simplex[N] = xc;
                vals[N] = vc;
            } else {
                let best = simplex[0];
                for i in 1..=N {
                    for j in 0..N {
                        simplex[i][j] = best[j] + 0.5 * (simplex[i][j] - best[j]);
                    }
                    vals[i] = fn_eval(simplex[i]);
                }
            }
        }
    }

    (simplex[0], vals[0])
}

/// Fit `(v_scale, v_offset, drag, x_offset)` + closed-form `wind_accel` to recorded shots.
pub fn calibrate_full_params(
    samples: &[CalibrationSample],
    initial_params: &PhysicsParams,
    fit_wind: bool,
) -> Result<CalibrationReport, CalibrationError> {
    if samples.len() < 4 {
        return Err(CalibrationError::InsufficientFullSamples);
    }

    let has_wind = fit_wind && samples.iter().any(|s| s.wind_eff.abs() >= 1e-4);

    let build_params = |vec: [f64; 4]| -> Option<PhysicsParams> {
        let [a, b, k, xoff] = vec;
        if a <= 0.005 || a > 1.0 || !(0.0..=2.0).contains(&k) || b.abs() > 5.0 || xoff.abs() > 3.0 {
            return None;
        }
        let mut p = *initial_params;
        p.v_scale = a;
        p.v_offset = b;
        p.drag = k;
        p.x_offset = xoff;
        if has_wind {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for s in samples {
                if s.wind_eff.abs() < 1e-4 {
                    continue;
                }
                let (t_down, t_up) = impact_times(s.angle_deg, s.force, s.dy, &p);
                let (t_hit, branch) = match (t_down, t_up) {
                    (Some(td), _) => (td, ShotBranch::Descending),
                    (None, Some(tu)) => (tu, ShotBranch::Ascending),
                    (None, None) => continue,
                };
                let ref_dx = if s.actual_dx > 0.0 {
                    s.actual_dx
                } else {
                    s.target_dx
                };
                let xo = effective_x_offset(ref_dx, p.x_offset);
                let Some((x0, _)) =
                    landing_x(s.angle_deg, s.force, s.dy, 0.0, &p, branch, Some(xo))
                else {
                    continue;
                };
                let c = wind_basis(t_hit, s.wind_eff, p.drag);
                num += c * (s.actual_dx - x0);
                den += c * c;
            }
            if den > 1e-12 {
                p.wind_accel = (num / den).max(0.0);
            }
        }
        Some(p)
    };

    let loss = |vec: [f64; 4]| -> f64 {
        let Some(p) = build_params(vec) else {
            return 1e9;
        };
        let mut total = 0.0_f64;
        for s in samples {
            let ref_dx = if s.actual_dx > 0.0 {
                s.actual_dx
            } else {
                s.target_dx
            };
            let xo = effective_x_offset(ref_dx, p.x_offset);
            let res = landing_x(
                s.angle_deg,
                s.force,
                s.dy,
                s.wind_eff,
                &p,
                ShotBranch::Descending,
                Some(xo),
            )
            .or_else(|| {
                landing_x(
                    s.angle_deg,
                    s.force,
                    s.dy,
                    s.wind_eff,
                    &p,
                    ShotBranch::Ascending,
                    Some(xo),
                )
            });
            match res {
                Some((x_hit, _)) => {
                    let diff = x_hit - s.actual_dx;
                    total += diff * diff;
                }
                None => total += 100.0,
            }
        }
        total / (samples.len() as f64)
    };

    let x0 = [
        initial_params.v_scale,
        initial_params.v_offset,
        initial_params.drag,
        initial_params.x_offset,
    ];
    let steps = [0.008, 0.05, 0.015, 0.1];
    let (best_vec, _) = nelder_mead(&loss, x0, steps, 1500, 1e-9);
    let fitted = build_params(best_vec).unwrap_or(*initial_params);

    let mut sum_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_e = 0.0_f64;
    for s in samples {
        let ref_dx = if s.actual_dx > 0.0 {
            s.actual_dx
        } else {
            s.target_dx
        };
        let xo = effective_x_offset(ref_dx, fitted.x_offset);
        let res = landing_x(
            s.angle_deg,
            s.force,
            s.dy,
            s.wind_eff,
            &fitted,
            ShotBranch::Descending,
            Some(xo),
        )
        .or_else(|| {
            landing_x(
                s.angle_deg,
                s.force,
                s.dy,
                s.wind_eff,
                &fitted,
                ShotBranch::Ascending,
                Some(xo),
            )
        });
        let e = res.map(|(x, _)| (x - s.actual_dx).abs()).unwrap_or(10.0);
        sum_err += e;
        sum_sq += e * e;
        if e > max_e {
            max_e = e;
        }
    }

    let n = samples.len() as f64;
    let mae = sum_err / n;
    let rmse = (sum_sq / n).sqrt();
    let message = format!(
        "全参数拟合完成（{} 条样本）：v_scale={:.5}, v_offset={:.4}, drag={:.5}, x_off={:.3}, k_w={:.5} | 落点 MAE={mae:.3} 距, RMSE={rmse:.3} 距",
        samples.len(),
        fitted.v_scale,
        fitted.v_offset,
        fitted.drag,
        fitted.x_offset,
        fitted.wind_accel,
    );

    Ok(CalibrationReport {
        params: fitted,
        sample_count: samples.len(),
        mae_dx: mae,
        rmse_dx: rmse,
        max_err_dx: max_e,
        message,
    })
}

/// Compare model predictions against all 300 entries of the verified zero-wind TNT table.
pub fn evaluate_reference_table(params: &PhysicsParams) -> ReferenceTableEval {
    let eval_params = PhysicsParams {
        wind_accel: 0.0,
        ..*params
    };
    let pts = iter_reference_points();
    let mut sum_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_e = 0.0_f64;
    let mut within_02 = 0usize;

    for pt in &pts {
        let e = match solve_force_for_angle(
            pt.distance,
            0.0,
            0.0,
            pt.angle_deg,
            &eval_params,
            115.0,
            true,
            None,
        ) {
            Some(sol) => (sol.force - pt.force).abs(),
            None => 10.0,
        };
        sum_err += e;
        sum_sq += e * e;
        if e > max_e {
            max_e = e;
        }
        if e <= 0.2 {
            within_02 += 1;
        }
    }

    let n = pts.len();
    let nf = n as f64;
    ReferenceTableEval {
        mae_force: sum_err / nf,
        rmse_force: (sum_sq / nf).sqrt(),
        max_err_force: max_e,
        within_02_count: within_02,
        total_count: n,
    }
}
