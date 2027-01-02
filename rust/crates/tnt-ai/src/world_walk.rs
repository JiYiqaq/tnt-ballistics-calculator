//! Wide-band Main-Screen Multi-Step Slope-Walk Planner (`plan_world_slope_walk`) with
//! Multi-Turn Positional Investment Scoring (`V_now + V_future - risk_time`).
//!
//! Scans the entire visible main-screen ground curve left (`→ 2%`) and right (`→ 98%`)
//! up to 100% of current stamina, pre-computes the predicted post-walk weapon angle sector
//! `[old_lo + Δθ(x), old_hi + Δθ(x)]` and shifted `(dx, dy, self_dot)` at every reachable stop,
//! runs full ballistic obstruction simulation at each stop, and invests up to full stamina
//! whenever relocating unlocks multi-turn unobstructed fire or a free full-rage Ultimate.

use serde::{Deserialize, Serialize};
use tnt_core::physics::PhysicsParams;
use tnt_vision::{analyze_terrain_foundation, FrameDetection, WorldSurfaceProfile};

use crate::dial_ocr::AngleDialState;
use crate::pit_strategy::{assess_self_void_danger, SelfVoidDanger};
use crate::planner::{
    is_forward_sector_past_vertical, plan_ballistic_turn, resolve_allowed_angle_bounds,
    resolve_raw_sector_bounds, BallisticShotPlan, PlanOptions,
};

/// Result of wide-band main-screen multi-step walk planning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldWalkPlan {
    pub walk_dir: String, // "left" or "right"
    /// Signed horizontal walk distance in normalized screen width (`+` right, `-` left).
    pub target_dx_screen_norm: f64,
    /// Predicted launch-angle sector shift (`+` more elevation, `-` flatter).
    pub predicted_delta_deg: f64,
    pub predicted_sector_lo: i32,
    pub predicted_sector_hi: i32,
    pub estimated_stamina_cost: f64,
    /// True when the plan deliberately invests >=65% of current stamina for multi-turn positional gain.
    pub uses_full_stamina_investment: bool,
    pub unlocks_clean_shot: bool,
    pub stay_score: f64,
    pub best_score: f64,
    pub expected_plan: BallisticShotPlan,
    pub reason: String,
}

/// Inputs bundled cleanly for `plan_world_slope_walk`.
pub struct WorldWalkInput<'a> {
    pub profile: &'a WorldSurfaceProfile,
    pub det: &'a FrameDetection,
    pub dial: &'a AngleDialState,
    pub cur_plan: Option<&'a BallisticShotPlan>,
    pub dx: f64,
    pub dy: f64,
    pub wind_eff: f64,
    pub req_facing_sign: i32,
    pub cur_stamina: f64,
    pub ult_ready: bool,
    pub ult_pierces_terrain: bool,
    /// Empirical stamina fraction consumed per 1.0 full screen width walked (default ~6.0, online-calibrated).
    pub stamina_per_norm_x: f64,
    pub observed_weapon_span_deg: Option<f64>,
    pub params: &'a PhysicsParams,
    pub opts: &'a PlanOptions<'a>,
}

fn is_clean_shot(p: &BallisticShotPlan) -> bool {
    !p.is_dig_shot
        && !p.indestructible_blocked
        && !p.obstruction.ceiling_blocked
        && !p.obstruction.out_of_bounds
}

/// Evaluate `Total(x) = V_now(x) + V_future(x) + V_survival(x) - time_risk(x)` at a candidate stop.
#[allow(clippy::too_many_arguments)]
fn score_position_multi_turn(
    plan_opt: Option<&BallisticShotPlan>,
    pred_lo: i32,
    pred_hi: i32,
    slope_dst_deg: f64,
    dx_abs_norm: f64,
    ground_thickness_px: f64,
    cliff_margin_norm: f64,
    void_danger: SelfVoidDanger,
    cur_stamina: f64,
    stamina_cost: f64,
    ult_ready: bool,
    ult_pierces_terrain: bool,
) -> f64 {
    let rem_stam = (cur_stamina - stamina_cost).max(0.0);
    let mut v_now = -60.0f64;
    let mut v_future = -55.0f64;

    if let Some(p) = plan_opt {
        let clean = is_clean_shot(p);
        let trapped = p.indestructible_blocked
            || p.obstruction.ceiling_blocked
            || p.obstruction.out_of_bounds;

        if clean {
            // Immediate value: unobstructed attack + remaining firepower (or free 0-stamina Ultimate!)
            v_now = 45.0;
            if ult_ready {
                v_now += 35.0;
            } else if rem_stam >= 0.72 {
                v_now += 22.0;
            } else if rem_stam >= 0.38 {
                v_now += 12.0;
            }
            // Prefer reasonable force over 97+ risky full-power shots
            v_now -= 0.25 * (p.target_force - 84.0).max(0.0);

            // Multi-turn positional dividend: next 2-3 turns start with 100% stamina from this clear vantage!
            v_future = 65.0;
            // Sector comfort margin (survives next-turn wind flips without getting re-blocked)
            let ang = p.target_angle_deg;
            let margin_lo = (ang - pred_lo).max(0) as f64;
            let margin_hi = (pred_hi - ang).max(0) as f64;
            let min_margin = margin_lo.min(margin_hi);
            v_future += (min_margin * 1.1).min(10.0);
            if slope_dst_deg.abs() <= 22.0 && pred_hi <= 86 {
                v_future += 4.0;
            } else if slope_dst_deg.abs() >= 38.0 {
                v_future -= 6.0;
            }
        } else if trapped {
            if ult_ready && ult_pierces_terrain && pred_lo <= 86 {
                v_now = 50.0;
                v_future = -25.0;
            } else {
                v_now = -35.0;
                v_future = -45.0;
            }
        } else {
            // Destructible dig shot
            let thick = p.obstacle_thickness_units.clamp(0.0, 5.0);
            v_now = 18.0 - 8.5 * thick;
            if rem_stam >= 0.72 {
                v_now += 12.0;
            } else if rem_stam >= 0.38 {
                v_now += 6.0;
            }
            // Future turns still face digging unless thin
            v_future = (16.0 - 9.0 * thick).max(-28.0);
        }
    }

    // Foundation, cliff & void-survival safety: escaping an imminent pit-drop out of the map
    // outweighs normal single-turn stamina savings!
    let mut safety = match void_danger {
        SelfVoidDanger::Critical => -95.0,
        SelfVoidDanger::Caution => -38.0,
        SelfVoidDanger::None => 0.0,
    };
    if ground_thickness_px >= 6.0 {
        safety += 4.0;
    } else if ground_thickness_px < 3.0 {
        safety -= 10.0;
    }
    if cliff_margin_norm >= 0.030 {
        safety += 4.0;
    } else if dx_abs_norm > 0.01 && cliff_margin_norm < 0.015 {
        safety -= 12.0;
    }

    // Small walk distance tie-breaker: among equally strong spots, pick closer & faster stop
    let time_risk = 14.0 * dx_abs_norm;
    v_now + v_future + safety - time_risk
}

fn shift_detection_self_dot(
    det: &FrameDetection,
    dx_screen_norm: f64,
    dy_screen_norm: f64,
) -> FrameDetection {
    let mut cloned = det.clone();
    if let (Some(ref mut sd), Some(bw)) = (cloned.self_dot.as_mut(), det.box_width) {
        if bw > 20.0 {
            let bh = det.box_height.unwrap_or(bw / 1.7778);
            // Active 5:3 stage spans 0.94 of 16:9 screen width
            let mm_dx = (dx_screen_norm / 0.94) * bw;
            // dy_screen_norm > 0 means higher up on screen -> smaller minimap y
            let mm_dy = -dy_screen_norm * bh;
            sd.x += mm_dx;
            sd.y += mm_dy;
            if let Some((mx1, my1, mx2, my2)) = det.minimap_bounds {
                sd.x = sd.x.clamp(mx1 as f64 + 1.0, mx2 as f64 - 1.0);
                sd.y = sd.y.clamp(my1 as f64 + 1.0, my2 as f64 - 1.0);
            }
        }
    }
    cloned
}

/// Scan the full visible main-screen ground curve left & right (up to 100% current stamina)
/// and return the optimal multi-step walk target if relocating strictly improves multi-turn value.
pub fn plan_world_slope_walk(inp: &WorldWalkInput<'_>) -> Option<WorldWalkPlan> {
    let profile = inp.profile;
    if profile.points.len() < 5 {
        return None;
    }

    let (raw_lo, raw_hi) = resolve_raw_sector_bounds(inp.dial, inp.observed_weapon_span_deg)
        .unwrap_or_else(|| resolve_allowed_angle_bounds(inp.dial, inp.observed_weapon_span_deg));
    let cur_past_90 = is_forward_sector_past_vertical(inp.dial, inp.observed_weapon_span_deg);

    // Locate current point in profile for exact baseline thickness, cliff margin & void-fall risk
    let cur_pt = profile
        .points
        .iter()
        .min_by(|a, b| a.dx_screen_norm.abs().total_cmp(&b.dx_screen_norm.abs()))?;

    let ups = inp.params.units_per_screen.max(1.0);
    let cur_self_found = inp
        .det
        .self_dot
        .as_ref()
        .and_then(|sd| analyze_terrain_foundation(inp.det, (sd.x, sd.y), ups));
    let (cur_void_danger, _) = assess_self_void_danger(
        inp.det,
        cur_self_found.as_ref(),
        inp.opts.indestructible_zones,
        Some(cur_pt.ground_thickness_px),
        Some(cur_pt.cliff_margin_norm),
    );

    // Quick no-op check: only stay put automatically if BOTH attack is comfortable AND footing is void-safe!
    if cur_void_danger == SelfVoidDanger::None {
        if let Some(cp) = inp.cur_plan {
            if is_clean_shot(cp) && !cur_past_90 {
                let margin = (cp.target_angle_deg - raw_lo).min(raw_hi - cp.target_angle_deg);
                if margin >= 4 && raw_hi <= 84 && cp.target_force <= 88.0 {
                    return None;
                }
            }
        }
    }

    let f_sgn = if inp.req_facing_sign >= 0 { 1.0 } else { -1.0 };
    let cur_slope = profile.foot_slope_deg_right * f_sgn;

    let stay_score = score_position_multi_turn(
        inp.cur_plan,
        raw_lo,
        raw_hi,
        cur_slope,
        0.0,
        cur_pt.ground_thickness_px,
        cur_pt.cliff_margin_norm,
        cur_void_danger,
        inp.cur_stamina,
        0.0,
        inp.ult_ready,
        inp.ult_pierces_terrain,
    );

    // Reachable distance using up to 100% of current stamina (zero artificial 55% cutoff!)
    let stam_rate = inp.stamina_per_norm_x.clamp(2.0, 14.0);
    let max_walk_norm = ((inp.cur_stamina.clamp(0.08, 1.0)) / stam_rate).clamp(0.04, 0.42);
    let aspect = inp
        .det
        .viewport_aspect
        .filter(|&a| (1.2..=2.4).contains(&a))
        .unwrap_or(16.0 / 9.0);
    let v_ups = ups / aspect;

    let mut best: Option<WorldWalkPlan> = None;
    let mut best_score = stay_score;

    // Sample candidate stops every 3 grid cols (~14px @ 1080p, ~0.0075 screen width) across BOTH directions
    let mut last_eval_x: Option<usize> = None;
    for pt in &profile.points {
        let abs_dx = pt.dx_screen_norm.abs();
        if abs_dx < 0.014 || abs_dx > max_walk_norm {
            continue;
        }
        // Never intentionally target a HUD-occluded destination column or razor cliff tip
        if pt.is_hud_occluded || pt.cliff_margin_norm < 0.010 {
            continue;
        }
        if let Some(lx) = last_eval_x {
            if pt.grid_x.abs_diff(lx) < 3 {
                continue;
            }
        }
        last_eval_x = Some(pt.grid_x);

        let dst_slope = pt.slope_deg_right * f_sgn;
        let delta_theta = (dst_slope - cur_slope).clamp(-55.0, 55.0);
        let pred_lo = (raw_lo as f64 + delta_theta).round() as i32;
        let pred_hi = (raw_hi as f64 + delta_theta).round() as i32;

        // Update physical (dx, dy) from exact main-screen pixel displacement
        // Walking toward enemy (dx_screen_norm * f_sgn > 0) reduces horizontal distance dx.
        // Never overshoot past a close enemy (which would flip required facing mid-walk!).
        let raw_dx_new = inp.dx - (pt.dx_screen_norm / 0.94) * f_sgn * ups;
        if inp.dx >= 0.8 && raw_dx_new < 0.6 {
            continue;
        }
        let dx_new = raw_dx_new.max(0.35);
        // Climbing higher (dy_screen_norm > 0) makes enemy relatively lower (dy = enemy_y - self_y decreases)
        let dy_new = inp.dy - pt.dy_screen_norm * v_ups;

        let sim_dial = AngleDialState {
            facing: inp.dial.facing.clone(),
            angle_deg: Some(0.5 * (pred_lo + pred_hi) as f64),
            sector_min_deg: Some(pred_lo as f64),
            sector_max_deg: Some(pred_hi as f64),
            confidence: 1.0,
        };
        let det_sim = shift_detection_self_dot(inp.det, pt.dx_screen_norm, pt.dy_screen_norm);
        let mut sim_opts = inp.opts.clone();
        sim_opts.det = Some(&det_sim);

        let cand_plan = plan_ballistic_turn(
            dx_new,
            dy_new,
            inp.wind_eff,
            &sim_dial,
            inp.params,
            &sim_opts,
        );
        let cand_self_found = det_sim
            .self_dot
            .as_ref()
            .and_then(|sd| analyze_terrain_foundation(&det_sim, (sd.x, sd.y), ups));
        let (cand_void_danger, _) = assess_self_void_danger(
            &det_sim,
            cand_self_found.as_ref(),
            inp.opts.indestructible_zones,
            Some(pt.ground_thickness_px),
            Some(pt.cliff_margin_norm),
        );
        let stam_cost = (abs_dx * stam_rate).clamp(0.0, inp.cur_stamina);
        let sc = score_position_multi_turn(
            cand_plan.as_ref(),
            pred_lo,
            pred_hi,
            dst_slope,
            abs_dx,
            pt.ground_thickness_px,
            pt.cliff_margin_norm,
            cand_void_danger,
            inp.cur_stamina,
            stam_cost,
            inp.ult_ready,
            inp.ult_pierces_terrain,
        );

        if sc > best_score {
            if let Some(cp) = cand_plan {
                best_score = sc;
                let walk_dir = if pt.dx_screen_norm > 0.0 {
                    "right".to_string()
                } else {
                    "left".to_string()
                };
                let full_invest = stam_cost >= 0.65 * inp.cur_stamina;
                let unlocks_clean = is_clean_shot(&cp);
                let escaped_void = cur_void_danger > cand_void_danger;
                let reason = if escaped_void && cur_void_danger == SelfVoidDanger::Critical {
                    format!(
                        "🛡 濒临被坑出图自救：投入约 {:.0}% 体力向{}撤离 {:.1}% 屏宽至厚实安全地基！",
                        stam_cost * 100.0,
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0
                    )
                } else if escaped_void {
                    format!(
                        "🛡 脱离底空薄地预警：向{}移位 {:.1}% 屏宽至安全厚地防被坑",
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0
                    )
                } else if unlocks_clean && inp.ult_ready {
                    format!(
                        "主画面广域预演：向{}位移 {:.1}% 屏宽（估改角 {:+.0}°→[{}°..{}°]）解锁无障免费必杀！",
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0,
                        delta_theta,
                        pred_lo,
                        pred_hi
                    )
                } else if unlocks_clean && full_invest {
                    format!(
                        "多回合阵位投资：投入约 {:.0}% 体力向{}多步移位 {:.1}% 屏宽（估改角 {:+.0}°→[{}°..{}°]），换取本回合平A+后续多回合畅通无阻！",
                        stam_cost * 100.0,
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0,
                        delta_theta,
                        pred_lo,
                        pred_hi
                    )
                } else if unlocks_clean {
                    format!(
                        "主画面广域预演：向{}位移 {:.1}% 屏宽（估改角 {:+.0}°→[{}°..{}°]）解锁无障直击（剩体力约 {:.0}%）",
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0,
                        delta_theta,
                        pred_lo,
                        pred_hi,
                        (inp.cur_stamina - stam_cost).max(0.0) * 100.0
                    )
                } else {
                    format!(
                        "主画面广域预演：向{}位移 {:.1}% 屏宽（估改角 {:+.0}°→[{}°..{}°]）大幅改善射界与障碍厚度",
                        if walk_dir == "right" { "右" } else { "左" },
                        abs_dx * 100.0,
                        delta_theta,
                        pred_lo,
                        pred_hi
                    )
                };

                best = Some(WorldWalkPlan {
                    walk_dir,
                    target_dx_screen_norm: pt.dx_screen_norm,
                    predicted_delta_deg: delta_theta,
                    predicted_sector_lo: pred_lo,
                    predicted_sector_hi: pred_hi,
                    estimated_stamina_cost: stam_cost,
                    uses_full_stamina_investment: full_invest,
                    unlocks_clean_shot: unlocks_clean,
                    stay_score,
                    best_score: sc,
                    expected_plan: cp,
                    reason,
                });
            }
        }
    }

    // Require clear net improvement so we never jitter for trivial noise;
    // when we ALREADY have a clean shot and zero void danger, demand a stronger +18.0 gain.
    let min_gain = if cur_void_danger == SelfVoidDanger::None
        && inp.cur_plan.is_some_and(is_clean_shot)
    {
        18.0
    } else {
        10.0
    };
    best.filter(|b| b.best_score >= b.stay_score + min_gain)
}
