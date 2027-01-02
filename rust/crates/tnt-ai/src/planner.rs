//! Ballistic shot planner, reverse-facing (`反身倒挂 >90°`) solver, max-reach fallback,
//! and cliff-safe terrain slope repositioning estimator.

use serde::{Deserialize, Serialize};
use tnt_core::physics::{
    apex_time_and_height, landing_x, position_at, solve_force_for_angle, PhysicsParams, ShotBranch,
    ShotSolution,
};
use tnt_vision::{
    check_trajectory_obstruction, detect_overhead_ceiling, dilate_sep, FrameDetection,
    ObstructionResult,
};

use crate::dial_ocr::AngleDialState;
use crate::memory::{minimap_point_to_norm, BlockedAngleBand, IndestructibleZone};

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Selected optimal reachable shot + tactical prop recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallisticShotPlan {
    /// Physical world launch angle toward enemy (`-35..88`).
    pub target_angle_deg: i32,
    pub target_force: f64,
    pub solution: ShotSolution,
    pub obstruction: ObstructionResult,
    pub use_trident: bool,
    pub is_dig_shot: bool,
    pub tier_tag: String,
    pub obstacle_thickness_units: f64,
    pub indestructible_blocked: bool,
    /// True = back to enemy, firing at dial angle `180 - target_angle_deg` (`> 90°`).
    pub use_reverse_facing: bool,
}

impl BallisticShotPlan {
    pub fn target_dial_deg(&self) -> i32 {
        if self.use_reverse_facing {
            180 - self.target_angle_deg
        } else {
            self.target_angle_deg
        }
    }
}

/// Tactical & timing parameters for `BallisticTurnExecutor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallisticTurnConfig {
    pub use_all_in_props: bool,
    pub use_ultimate: bool,
    pub ult_pierces_terrain: bool,
    /// `"smart_siege" | "high_lob"`
    pub tactic_style: String,
    pub allow_slope_walk: bool,
    pub allow_flight_escape: bool,
    pub slope_walk_ms: i32,
    pub thick_obstacle_units: f64,
    pub known_weapon_span_deg: Option<f64>,
    pub trident_max_dx: f64,
    pub turn_nudge_ms: i32,
    pub angle_hold_ms_per_deg: f64,
    pub step_delay_s: f64,
    /// Weapon crater sizing strategy: `"auto"` (online self-calibrating), `"heavy_dig"`, `"balanced"`, `"light_dps"`.
    #[serde(default = "default_weapon_crater_mode")]
    pub weapon_crater_mode: String,
}

fn default_weapon_crater_mode() -> String {
    "auto".to_string()
}

impl Default for BallisticTurnConfig {
    fn default() -> Self {
        Self {
            use_all_in_props: true,
            use_ultimate: true,
            ult_pierces_terrain: false,
            tactic_style: "smart_siege".to_string(),
            allow_slope_walk: true,
            allow_flight_escape: true,
            slope_walk_ms: 300,
            thick_obstacle_units: 0.65,
            known_weapon_span_deg: None,
            trident_max_dx: 9.0,
            turn_nudge_ms: 95,
            angle_hold_ms_per_deg: 55.0,
            step_delay_s: 0.16,
            weapon_crater_mode: default_weapon_crater_mode(),
        }
    }
}

/// Optional planner inputs bundled cleanly to avoid excessive argument counts.
#[derive(Debug, Clone)]
pub struct PlanOptions<'a> {
    pub det: Option<&'a FrameDetection>,
    pub trident_max_dx: f64,
    pub tactic_style: &'a str,
    pub known_weapon_span_deg: Option<f64>,
    pub thick_obstacle_units: f64,
    pub indestructible_zones: &'a [IndestructibleZone],
    pub blocked_angle_bands: &'a [BlockedAngleBand],
    pub facing_sign: Option<i32>,
    pub angle_bounds_override: Option<(i32, i32)>,
    /// True when aiming for an enemy void pit-drop -> prefers steep vertical high-lob drill trajectories!
    pub prefer_high_lob_drill: bool,
    /// Optional hard force ceiling (e.g. `Some(49.5)` under `力度制约50` DEBUFF so shots never bounce back).
    pub max_force_override: Option<f64>,
}

impl<'a> Default for PlanOptions<'a> {
    fn default() -> Self {
        Self {
            det: None,
            trident_max_dx: 9.0,
            tactic_style: "smart_siege",
            known_weapon_span_deg: None,
            thick_obstacle_units: 0.95,
            indestructible_zones: &[],
            blocked_angle_bands: &[],
            facing_sign: None,
            angle_bounds_override: None,
            prefer_high_lob_drill: false,
            max_force_override: None,
        }
    }
}

/// Resolve strictly forward (`<= 86°`) world launch angle bounds `[a_lo, a_hi]`.
pub fn resolve_forward_angle_bounds(
    dial: &AngleDialState,
    known_weapon_span_deg: Option<f64>,
) -> Option<(i32, i32)> {
    if let (Some(s_min), Some(s_max)) = (dial.sector_min_deg, dial.sector_max_deg) {
        if (s_max - s_min) >= 5.0 {
            if s_min > 88.5 {
                return None;
            }
            let a_lo = ((s_min + 0.3).ceil() as i32).max(-38);
            let a_hi = ((s_max - 0.3).floor() as i32).min(86);
            if a_lo > a_hi {
                if s_min <= 87.5 {
                    let clamped = (s_min.round() as i32).clamp(-38, 86);
                    return Some((clamped, clamped));
                }
                return None;
            }
            return Some((a_lo, a_hi));
        }
    }

    if let Some(ang) = dial.angle_deg {
        let span = known_weapon_span_deg.unwrap_or(30.0).clamp(12.0, 56.0);
        let half = 0.5 * span;
        let est_lo = ang - half;
        let est_hi = ang + half;
        if est_lo > 88.5 {
            return None;
        }
        let a_lo = (est_lo.round() as i32).max(-35);
        let a_hi = (est_hi.round() as i32).min(86);
        if a_lo > a_hi {
            let clamped = a_lo.clamp(-35, 86);
            return Some((clamped, clamped));
        }
        return Some((a_lo, a_hi));
    }

    Some((18, 65))
}

/// Resolve raw (unclamped) weapon angle bounds `[raw_lo, raw_hi]` directly from dial readings,
/// preserving `> 90°` sectors when standing on steep uphill slopes.
pub fn resolve_raw_sector_bounds(
    dial: &AngleDialState,
    known_weapon_span_deg: Option<f64>,
) -> Option<(i32, i32)> {
    if let (Some(s_min), Some(s_max)) = (dial.sector_min_deg, dial.sector_max_deg) {
        if (s_max - s_min) >= 5.0 {
            let lo = (s_min + 0.3).ceil() as i32;
            let hi = (s_max - 0.3).floor() as i32;
            if lo <= hi {
                return Some((lo.clamp(-45, 165), hi.clamp(-45, 165)));
            }
            let mid = s_min.round() as i32;
            return Some((mid.clamp(-45, 165), mid.clamp(-45, 165)));
        }
    }
    if let Some(ang) = dial.angle_deg {
        let span = known_weapon_span_deg.unwrap_or(30.0).clamp(12.0, 56.0);
        let half = 0.5 * span;
        let lo = ((ang - half).round() as i32).clamp(-45, 165);
        let hi = ((ang + half).round() as i32).clamp(-45, 165);
        return Some((lo.min(hi), lo.max(hi)));
    }
    None
}

/// True when the weapon's entire reachable sector in the current facing lies past vertical (`> 88.5°`),
/// meaning forward-facing fire toward the enemy is geometrically impossible without wind blowback,
/// repositioning, flight escape, or reshaping the slope.
pub fn is_forward_sector_past_vertical(
    dial: &AngleDialState,
    known_weapon_span_deg: Option<f64>,
) -> bool {
    if resolve_forward_angle_bounds(dial, known_weapon_span_deg).is_some() {
        return false;
    }
    resolve_raw_sector_bounds(dial, known_weapon_span_deg).is_some_and(|(lo, _)| lo >= 89)
}

/// Check whether solid terrain directly beneath `self_dot` is thick enough to absorb a gentle
/// low-power slope-reshaping shot without risking a floor-breach cliff fall.
pub fn has_thick_ground_under_self(det: &FrameDetection) -> bool {
    let (Some(mask), Some(sd)) = (det.terrain_mask.as_ref(), det.self_dot.as_ref()) else {
        return false;
    };
    let h_m = mask.height;
    let w_m = mask.width;
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let sx = (sd.x * scale).round() as isize;
    let sy = (sd.y * scale).round() as isize;
    let half_w = ((5.0 * scale).round() as isize).max(4);
    let y_start = (sy + ((3.0 * scale).round() as isize).max(2)).max(0) as usize;
    let y_end = (sy + ((16.0 * scale).round() as isize).max(12)).min(h_m as isize) as usize;
    let x_start = (sx - half_w).max(0) as usize;
    let x_end = (sx + half_w + 1).min(w_m as isize) as usize;
    if y_end <= y_start + 3 || x_end <= x_start + 2 {
        return false;
    }
    let mut on = 0usize;
    let mut tot = 0usize;
    for y in y_start..y_end {
        for x in x_start..x_end {
            tot += 1;
            if mask.get(y, x) {
                on += 1;
            }
        }
    }
    tot > 0 && (on as f64 / tot as f64) >= 0.72
}

/// Plan a strong-tailwind blowback shot (`angle > 90°`) strictly inside the real steep-slope sector
/// when all angles lie past vertical and strong tailwind (`wind_eff >= 3.5`) can curve the shell
/// back forward onto the enemy.
pub fn plan_over_vertical_wind_shot(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    dial: &AngleDialState,
    params: &PhysicsParams,
    opts: &PlanOptions<'_>,
) -> Option<BallisticShotPlan> {
    if wind_eff < 3.5 {
        return None;
    }
    let (raw_lo, raw_hi) = resolve_raw_sector_bounds(dial, opts.known_weapon_span_deg)?;
    let w_lo = raw_lo.max(91);
    let w_hi = raw_hi.min(135);
    if w_lo > w_hi {
        return None;
    }
    let mut wind_opts = opts.clone();
    wind_opts.trident_max_dx = 0.0;
    wind_opts.angle_bounds_override = Some((w_lo, w_hi));
    let mut plan = plan_ballistic_turn(dx, dy, wind_eff, dial, params, &wind_opts)?;
    plan.use_trident = false;
    plan.use_reverse_facing = false;
    plan.tier_tag = if plan.is_dig_shot {
        "顺风回旋破障".to_string()
    } else {
        "顺风回旋高抛".to_string()
    };
    Some(plan)
}

/// Resolve weapon's currently allowed `[a_lo, a_hi]` world launch angle bounds.
pub fn resolve_allowed_angle_bounds(
    dial: &AngleDialState,
    known_weapon_span_deg: Option<f64>,
) -> (i32, i32) {
    resolve_forward_angle_bounds(dial, known_weapon_span_deg).unwrap_or((86, 86))
}

/// Extract the `> 90°` portion of the red sector when facing AWAY from the enemy,
/// mapped to equivalent forward world launch angles (`world = 180° - dial`).
pub fn resolve_reverse_world_angle_bounds(
    dial: &AngleDialState,
    known_weapon_span_deg: Option<f64>,
) -> Option<(i32, i32)> {
    let (d_lo, d_hi) = if let (Some(s_min), Some(s_max)) =
        (dial.sector_min_deg, dial.sector_max_deg)
    {
        if (s_max - s_min) >= 5.0 {
            ((s_min + 0.5).max(93.0), (s_max - 0.5).min(165.0))
        } else {
            let ang = dial.angle_deg.filter(|&a| a >= 93.0)?;
            let half = 0.5 * known_weapon_span_deg.unwrap_or(30.0).clamp(12.0, 56.0);
            ((ang - half).max(93.0), (ang + half).min(165.0))
        }
    } else {
        let ang = dial.angle_deg.filter(|&a| a >= 93.0)?;
        let half = 0.5 * known_weapon_span_deg.unwrap_or(30.0).clamp(12.0, 56.0);
        ((ang - half).max(93.0), (ang + half).min(165.0))
    };

    if d_lo > d_hi {
        return None;
    }

    let w_lo = ((180.0 - d_hi).ceil() as i32).max(15);
    let w_hi = ((180.0 - d_lo).floor() as i32).min(87);
    (w_lo <= w_hi).then_some((w_lo, w_hi))
}

/// Return `(best_angle_deg, best_force)` inside `[a_lo, a_hi]` whose physical trajectory lands closest
/// to `(dx, dy)` when exact `solve_force_for_angle` fails across the sector.
pub fn best_range_angle_in_sector(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    a_lo: i32,
    a_hi: i32,
    params: &PhysicsParams,
    max_force: f64,
) -> Option<(i32, f64)> {
    if a_lo > a_hi {
        return None;
    }
    let mut best_ang: Option<i32> = None;
    let mut best_force = max_force;
    let mut best_err = f64::INFINITY;

    for ang in a_lo..=a_hi {
        if ang <= 2 && dy >= -0.08 {
            continue;
        }
        let ang_f = ang as f64;
        let (cand_f, err) = if let Some((x_hit, _)) =
            landing_x(ang_f, max_force, dy, wind_eff, params, ShotBranch::Descending, None)
        {
            let mut cf = max_force;
            let mut e = (x_hit - dx).abs();
            if x_hit > dx + 0.5 {
                let mut lo_f = 10.0;
                let mut hi_f = max_force;
                for _ in 0..10 {
                    let mid_f = 0.5 * (lo_f + hi_f);
                    let r_m =
                        landing_x(ang_f, mid_f, dy, wind_eff, params, ShotBranch::Descending, None);
                    if r_m.is_none_or(|(xh, _)| xh < dx) {
                        lo_f = mid_f;
                    } else {
                        hi_f = mid_f;
                    }
                }
                if let Some((xh_b, _)) =
                    landing_x(ang_f, hi_f, dy, wind_eff, params, ShotBranch::Descending, None)
                {
                    if (xh_b - dx).abs() < e {
                        cf = hi_f;
                        e = (xh_b - dx).abs();
                    }
                }
            }
            (cf, e)
        } else {
            let (t_ap, y_ap) = apex_time_and_height(ang_f, max_force, params);
            let (x_ap, _) = position_at(t_ap, ang_f, max_force, wind_eff, params, None);
            (
                max_force,
                100.0 + (dy - y_ap).abs() * 4.0 + (x_ap - dx).abs(),
            )
        };

        if err < best_err {
            best_err = err;
            best_ang = Some(ang);
            best_force = cand_f;
        }
    }

    best_ang.map(|a| (a, round_n(best_force, 1)))
}

/// Quick cliff & map-edge safety gate before walking 1 step in `dir_name` (`"left"` or `"right"`).
pub fn is_direction_walk_safe(det: &FrameDetection, dir_name: &str) -> bool {
    let (Some(mask), Some(sd)) = (det.terrain_mask.as_ref(), det.self_dot.as_ref()) else {
        return false;
    };
    if dir_name != "left" && dir_name != "right" {
        return false;
    }
    let h_m = mask.height;
    let w_m = mask.width;
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let sx = (sd.x * scale).round() as isize;
    let sy = (sd.y * scale).round() as isize;
    if !(3 <= sx && sx < (w_m as isize) - 3 && 3 <= sy && sy < (h_m as isize) - 3) {
        return false;
    }

    let bx1_c = det
        .minimap_bounds
        .map(|b| (b.0 as f64 * scale).round() as isize)
        .unwrap_or(1);
    let bx2_c = det
        .minimap_bounds
        .map(|b| (b.2 as f64 * scale).round() as isize)
        .unwrap_or((w_m as isize) - 2);
    let dir_sign: isize = if dir_name == "right" { 1 } else { -1 };
    let step_near = ((4.0 * scale).round() as isize).max(3);
    let step_far = ((13.0 * scale).round() as isize).max(step_near + 6);
    let x_a = sx + dir_sign * step_near;
    let x_b = sx + dir_sign * step_far;
    let lo_x = x_a.min(x_b);
    let hi_x = x_a.max(x_b);
    if lo_x <= bx1_c + 2 || hi_x >= bx2_c - 2 {
        return false;
    }

    let y_lo = (sy - ((8.0 * scale).round() as isize).max(6)).max(1) as usize;
    let y_hi = (sy + ((13.0 * scale).round() as isize).max(10)).min(h_m as isize) as usize;
    let lx = lo_x.max(0) as usize;
    let hx = (hi_x as usize).min(w_m.saturating_sub(1));
    if y_hi <= y_lo || hx < lx {
        return false;
    }
    let cols = hx - lx + 1;
    let mut ok_cols = 0usize;
    for col in lx..=hx {
        if (y_lo..y_hi).any(|y| mask.get(y, col)) {
            ok_cols += 1;
        }
    }
    (ok_cols as f64 / cols as f64) >= 0.70
}

/// Inspect nearby minimap terrain around `self_dot` to find a cliff-safe left/right move onto a slope.
pub fn estimate_slope_reposition_direction(
    det: &FrameDetection,
    req_facing_sign: i32,
    need_angle_delta: f64,
    cur_slope_hint_deg: Option<f64>,
) -> Option<&'static str> {
    if need_angle_delta.abs() < 1.5 {
        return None;
    }
    let mask = det.terrain_mask.as_ref()?;
    let sd = det.self_dot.as_ref()?;
    let h_m = mask.height;
    let w_m = mask.width;
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let sx = (sd.x * scale).round() as isize;
    let sy = (sd.y * scale).round() as isize;
    if !(3 <= sx && sx < (w_m as isize) - 3 && 3 <= sy && sy < (h_m as isize) - 3) {
        return None;
    }

    let surface_y = |col_x: isize, ref_y: isize| -> Option<isize> {
        if !(1 <= col_x && col_x < (w_m as isize) - 1) {
            return None;
        }
        let cx = col_x as usize;
        let head_top = (ref_y - ((12.0 * scale).round() as isize).max(10)).max(1) as usize;
        let head_bot = (ref_y - ((3.0 * scale).round() as isize).max(3))
            .max(head_top as isize + 1)
            .min(h_m as isize) as usize;
        if head_bot > head_top && (head_top..head_bot).all(|y| mask.get(y, cx)) {
            return None;
        }
        let y_lo = (ref_y - ((15.0 * scale).round() as isize).max(13)).max(1) as usize;
        let y_hi = (ref_y + ((15.0 * scale).round() as isize).max(13))
            .min((h_m as isize) - 1) as usize;
        if y_hi < y_lo {
            return None;
        }
        let mut best_y: Option<isize> = None;
        let mut best_dist = isize::MAX;
        for y in y_lo..=y_hi {
            if mask.get(y, cx) && !mask.get(y - 1, cx) {
                let d = (y as isize - ref_y).abs();
                if d < best_dist {
                    best_dist = d;
                    best_y = Some(y as isize);
                }
            }
        }
        best_y
    };

    let y_raw = surface_y(sx, sy);
    let d_probe = ((3.0 * scale).round() as isize).max(2);
    let dot_hole_r = ((8.5 * scale).round() as isize).max(6);
    let in_dot_hole =
        y_raw.is_none() || y_raw.is_some_and(|yr| yr >= sy + ((4.5 * scale).round() as isize).max(4));

    let nearest_surface =
        |dir_sign: isize, start_st: isize, max_st: isize, ref_y: isize| -> Option<(isize, isize)> {
            for st in start_st..=max_st {
                let cx = sx + dir_sign * st;
                if let Some(yc) = surface_y(cx, ref_y) {
                    return Some((cx, yc));
                }
            }
            None
        };

    let anchor_start = if in_dot_hole { dot_hole_r + 1 } else { d_probe };
    let anchor_max = dot_hole_r + ((12.0 * scale).round() as isize).max(10);
    let left_anchor = nearest_surface(-1, anchor_start, anchor_max, sy);
    let right_anchor = nearest_surface(1, anchor_start, anchor_max, sy);

    let y0 = if let (false, Some(yr)) = (in_dot_hole, y_raw) {
        yr
    } else if let (Some(la), Some(ra)) = (left_anchor, right_anchor) {
        let t_lerp = (sx - la.0) as f64 / ((ra.0 - la.0) as f64).max(1.0);
        (la.1 as f64 + t_lerp * (ra.1 - la.1) as f64).round() as isize
    } else if let Some(la) = left_anchor {
        la.1
    } else if let Some(ra) = right_anchor {
        ra.1
    } else {
        sy
    };

    let yb0 = if in_dot_hole {
        None
    } else {
        surface_y(sx - (req_facing_sign as isize) * d_probe, y0)
    };
    let yf0 = if in_dot_hole {
        None
    } else {
        surface_y(sx + (req_facing_sign as isize) * d_probe, y0)
    };
    let slope0_deg = if let (Some(yb), Some(yf)) = (yb0, yf0) {
        ((yb - yf) as f64).atan2((2 * d_probe) as f64).to_degrees()
    } else if let (Some(la), Some(ra)) = (left_anchor, right_anchor) {
        let (back_pt, front_pt) = if req_facing_sign > 0 {
            (la, ra)
        } else {
            (ra, la)
        };
        let span_px = ((front_pt.0 - back_pt.0).abs() as f64).max(2.0);
        ((back_pt.1 - front_pt.1) as f64).atan2(span_px).to_degrees()
    } else {
        cur_slope_hint_deg.unwrap_or(0.0)
    };

    let mut front_wall_close = false;
    if need_angle_delta > 0.0 {
        let fx1 = (sx + (req_facing_sign as isize) * ((5.0 * scale).round() as isize).max(4))
            .clamp(0, w_m as isize) as usize;
        let fx2 = (sx + (req_facing_sign as isize) * ((20.0 * scale).round() as isize).max(16))
            .clamp(0, w_m as isize) as usize;
        let xa = fx1.min(fx2);
        let xb = fx1.max(fx2);
        let ya = (y0 - ((22.0 * scale).round() as isize).max(16)).max(0) as usize;
        let yb = (y0 - ((4.0 * scale).round() as isize).max(3))
            .max(ya as isize + 1)
            .min(h_m as isize) as usize;
        if xb > xa {
            'wall: for y in ya..yb {
                for x in xa..xb {
                    if mask.get(y, x) {
                        front_wall_close = true;
                        break 'wall;
                    }
                }
            }
        }
    }

    let mut best_dir: Option<&'static str> = None;
    let mut best_score = 3.0f64;

    let step_near = if in_dot_hole {
        dot_hole_r + 1
    } else {
        ((4.0 * scale).round() as isize).max(3)
    };
    let step_mid = ((9.0 * scale).round() as isize).max(step_near + d_probe);
    let step_far = ((22.0 * scale).round() as isize)
        .max(step_mid + ((10.0 * scale).round() as isize).max(8));
    let step_inc = ((2.0 * scale).round() as isize).max(2);
    let max_step_dy = ((7.5 * scale).round() as isize).max(6);
    let bx1_lim = det
        .minimap_bounds
        .map(|b| (b.0 as f64 * scale).round() as isize + 2)
        .unwrap_or(2);
    let bx2_lim = det
        .minimap_bounds
        .map(|b| (b.2 as f64 * scale).round() as isize - 2)
        .unwrap_or((w_m as isize) - 3);
    let hole_grace_st = dot_hole_r + ((7.0 * scale).round() as isize).max(6);
    let init_dy_max = ((14.0 * scale).round() as isize).max(12);

    for (dir_name, dir_sign) in [("left", -1isize), ("right", 1isize)] {
        let mut y_prev = y0;
        let mut found_solid = false;
        let mut walk_pts: Vec<(isize, isize)> = Vec::new();
        let mut st = step_near;
        while st <= step_far {
            let cx = sx + dir_sign * st;
            if cx <= bx1_lim || cx >= bx2_lim {
                break;
            }
            let Some(yc) = surface_y(cx, y_prev) else {
                if in_dot_hole && !found_solid && st <= hole_grace_st {
                    st += step_inc;
                    continue;
                }
                break;
            };
            if found_solid && (yc - y_prev).abs() > max_step_dy {
                break;
            }
            if !found_solid && (yc - y0).abs() > init_dy_max {
                break;
            }
            found_solid = true;
            y_prev = yc;
            if st >= step_mid {
                walk_pts.push((cx, yc));
            }
            st += step_inc;
        }
        if walk_pts.is_empty() {
            continue;
        }
        for (x_dest, yd) in walk_pts {
            let Some(y_back) = surface_y(x_dest - (req_facing_sign as isize) * d_probe, yd) else {
                continue;
            };
            let Some(y_front) = surface_y(x_dest + (req_facing_sign as isize) * d_probe, yd) else {
                continue;
            };
            let dest_slope_deg = ((y_back - y_front) as f64)
                .atan2((2 * d_probe) as f64)
                .to_degrees();
            let tilt_delta = dest_slope_deg - slope0_deg;
            let elev_bonus = if need_angle_delta > 0.0 {
                0.8 * (y0 - yd) as f64
            } else {
                0.0
            };
            let back_bonus = if front_wall_close
                && need_angle_delta > 0.0
                && dir_sign == -(req_facing_sign as isize)
            {
                4.5
            } else {
                0.0
            };
            let utility = if need_angle_delta > 0.0 {
                tilt_delta + elev_bonus + back_bonus
            } else {
                -tilt_delta
            };
            if utility > best_score {
                best_score = utility;
                best_dir = Some(dir_name);
            }
        }
    }

    if best_dir.is_none()
        && need_angle_delta <= -8.0
        && cur_slope_hint_deg.is_some_and(|h| h >= 12.0)
    {
        let bx1_c = det
            .minimap_bounds
            .map(|b| (b.0 as f64 * scale).round() as isize)
            .unwrap_or(0);
        let bx2_c = det
            .minimap_bounds
            .map(|b| (b.2 as f64 * scale).round() as isize)
            .unwrap_or((w_m as isize) - 1);
        let edge_pad = ((0.10 * (bx2_c - bx1_c).max(1) as f64).round() as isize).max(14);
        // On a steep uphill slope (`cur_slope_hint >= 12°`), facing the enemy looks uphill
        // (frequently against a vertical cliff/tower wall), so prefer stepping downhill first
        // when a nearby wall blocks the forward side.
        let mut wall_blocks_front = false;
        {
            let fx1 = (sx + (req_facing_sign as isize) * ((3.0 * scale).round() as isize).max(2))
                .clamp(0, w_m as isize) as usize;
            let fx2 = (sx + (req_facing_sign as isize) * ((14.0 * scale).round() as isize).max(10))
                .clamp(0, w_m as isize) as usize;
            let xa = fx1.min(fx2);
            let xb = fx1.max(fx2);
            let ya = (sy - ((16.0 * scale).round() as isize).max(12)).max(0) as usize;
            let yb = (sy - ((3.0 * scale).round() as isize).max(2))
                .max(ya as isize + 1)
                .min(h_m as isize) as usize;
            if xb > xa && yb > ya {
                let mut wall_cols = 0usize;
                for x in xa..xb {
                    let solid_rows = (ya..yb).filter(|&y| mask.get(y, x)).count();
                    if (solid_rows as f64 / (yb - ya) as f64) >= 0.65 {
                        wall_cols += 1;
                    }
                }
                wall_blocks_front = wall_cols >= 2;
            }
        }
        let order: [(&'static str, isize); 2] = if wall_blocks_front {
            if req_facing_sign < 0 {
                [("right", 1), ("left", -1)]
            } else {
                [("left", -1), ("right", 1)]
            }
        } else if req_facing_sign < 0 {
            [("left", -1), ("right", 1)]
        } else {
            [("right", 1), ("left", -1)]
        };
        let y_f1 = sy.clamp(0, (h_m as isize) - 1) as usize;
        let y_f2 = (sy + ((14.0 * scale).round() as isize).max(10)).min(h_m as isize) as usize;
        for (dir_name, dir_sign) in order {
            let x_chk1 = sx + dir_sign * ((5.0 * scale).round() as isize).max(4);
            let x_chk2 = sx + dir_sign * ((15.0 * scale).round() as isize).max(12);
            let lo_x = x_chk1.min(x_chk2);
            let hi_x = x_chk1.max(x_chk2);
            if lo_x < bx1_c + edge_pad || hi_x > bx2_c - edge_pad {
                continue;
            }
            let lx = lo_x.max(0) as usize;
            let hx = (hi_x as usize).min(w_m.saturating_sub(1));
            if y_f2 > y_f1 && hx >= lx {
                let cols = hx - lx + 1;
                let ok_cols = (lx..=hx)
                    .filter(|&col| (y_f1..y_f2).any(|y| mask.get(y, col)))
                    .count();
                if (ok_cols as f64 / cols as f64) >= 0.85 {
                    return Some(dir_name);
                }
            }
        }
    }

    best_dir
}

/// Compute the optimal reachable & shell-clearance-verified `(angle_deg, force)` strictly inside
/// the weapon's allowed angle range.
pub fn plan_ballistic_turn(
    dx_in: f64,
    dy: f64,
    wind_eff: f64,
    dial: &AngleDialState,
    params: &PhysicsParams,
    opts: &PlanOptions<'_>,
) -> Option<BallisticShotPlan> {
    let dx = if dx_in <= 0.05 { 0.35 } else { dx_in };

    let (a_lo, a_hi) = if let Some(ov) = opts.angle_bounds_override {
        ov
    } else {
        resolve_forward_angle_bounds(dial, opts.known_weapon_span_deg)?
    };

    let has_terrain = opts.det.is_some_and(|d| {
        d.terrain_mask.is_some()
            && d.self_dot.is_some()
            && d.enemy_dot.is_some()
            && d.box_width.is_some()
    });

    let mut overhead_ceiling = (false, 0.0, 0.0);
    let det_shell: Option<FrameDetection> = if has_terrain {
        if let Some(d) = opts.det {
            if let Some(ref tm) = d.terrain_mask {
                overhead_ceiling = detect_overhead_ceiling(d);
                let mut cloned = d.clone();
                cloned.terrain_mask = Some(dilate_sep(tm, 2));
                Some(cloned)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let has_ceiling = overhead_ceiling.0;

    let cur_ang = dial.angle_deg.unwrap_or(0.5 * (a_lo + a_hi) as f64);
    let close_for_trident = dx <= opts.trident_max_dx;
    let eff_facing = match opts.facing_sign {
        Some(f) if f == -1 || f == 1 => f,
        _ => match dial.facing.as_deref() {
            Some("right") => 1,
            Some("left") => -1,
            _ => 1,
        },
    };
    let self_norm = opts.det.and_then(|d| {
        d.self_dot
            .as_ref()
            .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), d.minimap_bounds))
    });

    let mut raw_clean: Vec<(i32, ShotSolution, ObstructionResult)> = Vec::new();
    let mut tight_clean: Vec<(f64, i32, ShotSolution, ObstructionResult)> = Vec::new();
    let mut dig_candidates: Vec<(f64, f64, bool, i32, ShotSolution, ObstructionResult)> = Vec::new();
    let mut blocked_angles: Vec<i32> = Vec::new();

    let max_f = opts.max_force_override.unwrap_or(98.5).clamp(12.0, 98.5);
    for ang in a_lo..=a_hi {
        if ang <= 2 && dy >= -0.08 {
            continue;
        }
        let Some(sol) =
            solve_force_for_angle(dx, dy, wind_eff, ang as f64, params, max_f, false, None)
        else {
            continue;
        };
        if !(4.0..=max_f).contains(&sol.force) {
            continue;
        }
        let obs = if let Some(ref ds) = det_shell {
            check_trajectory_obstruction(
                ds,
                &sol,
                dx,
                dy,
                wind_eff,
                params,
                160,
                0,
                Some(overhead_ceiling),
            )
        } else {
            ObstructionResult {
                blocked: false,
                ..Default::default()
            }
        };

        if !obs.blocked {
            raw_clean.push((ang, sol, obs));
        } else {
            blocked_angles.push(ang);
            let raw_obs = if let (true, Some(d)) = (has_terrain, opts.det) {
                check_trajectory_obstruction(
                    d,
                    &sol,
                    dx,
                    dy,
                    wind_eff,
                    params,
                    160,
                    0,
                    Some(overhead_ceiling),
                )
            } else {
                obs.clone()
            };
            let eff_obs = if raw_obs.blocked {
                raw_obs.clone()
            } else {
                obs.clone()
            };
            let solid_u = if raw_obs.blocked {
                raw_obs.solid_distance_units
            } else {
                obs.solid_distance_units * 0.35
            };
            let first_seg_u = if raw_obs.blocked {
                raw_obs.first_segment_units
            } else {
                obs.first_segment_units * 0.35
            };
            let seg_cnt = if raw_obs.blocked {
                raw_obs.segment_count
            } else if obs.blocked {
                1
            } else {
                0
            };
            let hit_dist_u = if raw_obs.blocked {
                raw_obs.first_hit_dist_units
            } else {
                obs.first_hit_dist_units
            };
            let hit_prog = if raw_obs.blocked {
                raw_obs.hit_progress
            } else {
                obs.hit_progress
            };
            let ceil_pen = if obs.ceiling_blocked || raw_obs.ceiling_blocked {
                28.0
            } else {
                0.0
            };

            let mut hit_indestructible = false;
            if !opts.indestructible_zones.is_empty() {
                if let Some(d) = opts.det {
                    if d.minimap_bounds.is_some() {
                        let hp_pt = raw_obs.hit_point.or(obs.hit_point);
                        if let Some(hp_norm) = minimap_point_to_norm(hp_pt, d.minimap_bounds) {
                            if opts
                                .indestructible_zones
                                .iter()
                                .any(|z| z.contains_norm(hp_norm.0, hp_norm.1, 0.0))
                            {
                                hit_indestructible = true;
                            }
                        }
                    }
                }
            }

            // Tier-2 tight-clearance clean shot
            if has_terrain
                && !raw_obs.blocked
                && !obs.ceiling_blocked
                && !obs.out_of_bounds
                && !hit_indestructible
                && obs.solid_distance_units <= 0.60
            {
                let mut t_cost = obs.solid_distance_units * 8.0
                    + if sol.force > 91.5 {
                        1.4 * (sol.force - 91.5)
                    } else {
                        0.0
                    }
                    + if sol.force < 16.0 && dx > 2.5 {
                        0.8 * (16.0 - sol.force)
                    } else {
                        0.0
                    }
                    + 0.35 * sol.wind_drift_per_05.abs()
                    + 0.90 * sol.force_sensitivity.abs()
                    + 0.022 * (ang as f64 - cur_ang).abs();
                for band in opts.blocked_angle_bands {
                    if band.matches(
                        ang as f64,
                        eff_facing,
                        self_norm.map(|s| s.0),
                        self_norm.map(|s| s.1),
                    ) {
                        t_cost += 26.0 * (band.misses.min(3) as f64);
                        break;
                    }
                }
                tight_clean.push((t_cost, ang, sol.clone(), raw_obs.clone()));
            }

            let indestr_pen = if hit_indestructible { 140.0 } else { 0.0 };
            let mut dig_band_pen = 0.0;
            for band in opts.blocked_angle_bands {
                if band.matches(
                    ang as f64,
                    eff_facing,
                    self_norm.map(|s| s.0),
                    self_norm.map(|s| s.1),
                ) {
                    dig_band_pen = 35.0 * (band.misses.min(3) as f64);
                    break;
                }
            }
            let point_blank_pen = if hit_dist_u > 0.0 && hit_dist_u < 1.15 && first_seg_u >= 0.65 {
                4.2
            } else {
                0.0
            };
            let enemy_crust_bonus = if hit_prog >= 0.78
                && solid_u <= 1.25
                && !hit_indestructible
                && !(obs.ceiling_blocked || raw_obs.ceiling_blocked)
            {
                -1.5
            } else {
                0.0
            };
            let multi_wall_pen = seg_cnt.saturating_sub(1) as f64 * 2.2;
            let roof_ang_pen = if has_ceiling {
                0.15 * (ang as f64 - 56.0).max(0.0)
            } else {
                0.0
            };
            let d_cost = (if obs.out_of_bounds || raw_obs.out_of_bounds {
                500.0
            } else {
                0.0
            }) + indestr_pen
                + ceil_pen
                + dig_band_pen
                + solid_u * 6.5
                + first_seg_u * 3.0
                + multi_wall_pen
                + point_blank_pen
                + enemy_crust_bonus
                + roof_ang_pen
                + if sol.force > 92.0 {
                    0.45 * (sol.force - 92.0)
                } else {
                    0.0
                }
                + if sol.force < 18.0 && dx > 2.5 {
                    0.40 * (18.0 - sol.force)
                } else {
                    0.0
                }
                + 0.015 * (ang as f64 - cur_ang).abs();
            dig_candidates.push((d_cost, solid_u, hit_indestructible, ang, sol, eff_obs));
        }
    }

    let had_blocked = !blocked_angles.is_empty();
    if !raw_clean.is_empty() {
        let mut scored_clean: Vec<(f64, i32, ShotSolution, ObstructionResult)> =
            Vec::with_capacity(raw_clean.len());
        for (ang, sol, obs) in raw_clean {
            let mut cost = 0.0;
            if sol.force > 91.5 {
                cost += (sol.force - 91.5) * 1.4;
            } else if sol.force < 16.0 && dx > 2.5 {
                cost += (16.0 - sol.force) * 0.8;
            }
            if dy > 0.6 {
                let los_deg = dy.atan2(dx.max(0.1)).to_degrees();
                if (ang as f64) < los_deg + 14.0 {
                    cost += (los_deg + 14.0 - ang as f64) * 0.48;
                }
            }
            if dx <= 6.5 && sol.force > 62.0 {
                cost += (sol.force - 62.0) * 0.45;
            }

            let has_overhead_block =
                has_ceiling || (had_blocked && blocked_angles.iter().any(|&b| b > ang));
            if had_blocked {
                let min_gap = blocked_angles
                    .iter()
                    .map(|&b| (ang - b).abs())
                    .min()
                    .unwrap_or(99);
                if min_gap <= 1 {
                    cost += if has_overhead_block { 6.0 } else { 5.0 };
                } else if min_gap == 2 {
                    cost += if has_overhead_block { 3.0 } else { 2.4 };
                } else if min_gap == 3 {
                    cost += if has_overhead_block { 1.4 } else { 0.9 };
                } else if min_gap == 4 && has_overhead_block {
                    cost += 0.5;
                }
            }

            let wind_mag_scale = 1.0 + 0.30 * (wind_eff.abs() - 2.0).max(0.0);
            if (opts.tactic_style == "high_lob" || opts.prefer_high_lob_drill)
                && !has_overhead_block
            {
                if ang < 64 {
                    let slope_w = if opts.prefer_high_lob_drill { 0.42 } else { 0.32 };
                    cost += (64 - ang) as f64 * slope_w;
                } else {
                    cost += 0.16 * (ang - 73).abs() as f64;
                }
                if wind_eff.abs() >= 5.5 && ang >= 72 {
                    // Mild high-wind safety damping even in high-lob/drill mode to curb 10s+ drift misses
                    cost += 0.14 * (ang - 71) as f64 * ((wind_eff.abs() - 5.0) / 4.0).min(1.4);
                }
            } else {
                let wind_w = if had_blocked { 0.22 } else { 0.48 };
                cost += wind_w * wind_mag_scale * sol.wind_drift_per_05.abs()
                    + 0.90 * sol.force_sensitivity.abs();
                if !had_blocked && wind_eff.abs() >= 5.0 && ang >= 69 {
                    // Under strong wind (|w| >= 5), avoid extreme 73°..84° sky lobs when clean
                    // mid-angle arcs exist (65-match telemetry: |w|<5 hit 90.5% vs |w|>=5 hit 78.6%).
                    cost += 0.24 * (ang - 68) as f64 * ((wind_eff.abs() - 4.5) / 4.0).min(1.5);
                }
            }

            for band in opts.blocked_angle_bands {
                if band.matches(
                    ang as f64,
                    eff_facing,
                    self_norm.map(|s| s.0),
                    self_norm.map(|s| s.1),
                ) {
                    cost += 26.0 * (band.misses.min(3) as f64);
                    break;
                }
            }

            cost += 0.022 * (ang as f64 - cur_ang).abs();
            scored_clean.push((cost, ang, sol, obs));
        }

        scored_clean.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_ang, best_sol, best_obs) = scored_clean.remove(0);

        let mut all_clean_banned_misses = 0u32;
        if !opts.blocked_angle_bands.is_empty() {
            let best_hit_band = opts.blocked_angle_bands.iter().any(|b| {
                b.matches(
                    best_ang as f64,
                    eff_facing,
                    self_norm.map(|s| s.0),
                    self_norm.map(|s| s.1),
                )
            });
            if best_hit_band {
                all_clean_banned_misses = opts
                    .blocked_angle_bands
                    .iter()
                    .filter(|b| {
                        b.facing_sign == eff_facing
                            && self_norm.is_none_or(|sn| {
                                (b.self_nx - sn.0).hypot(b.self_ny - sn.1) <= 0.065
                            })
                    })
                    .map(|b| b.misses)
                    .sum();
            }
        }
        if all_clean_banned_misses >= 2 {
            return Some(BallisticShotPlan {
                target_angle_deg: best_ang,
                target_force: round_n(best_sol.force, 1),
                solution: best_sol,
                obstruction: best_obs,
                use_trident: false,
                is_dig_shot: true,
                tier_tag: "穿山破掩体".to_string(),
                obstacle_thickness_units: 0.8,
                indestructible_blocked: false,
                use_reverse_facing: false,
            });
        }

        let is_corridor_thread = best_ang < 64
            && (has_ceiling || (had_blocked && blocked_angles.iter().any(|&b| b > best_ang)));
        let tag = if is_corridor_thread {
            if best_ang >= 46 {
                "穿隙半抛"
            } else {
                "穿隙平射"
            }
        } else if had_blocked && best_ang >= 55 {
            "高抛越障"
        } else if best_ang >= 66 {
            "高抛"
        } else if best_ang >= 46 {
            "半抛"
        } else {
            "直瞄低抛"
        };

        return Some(BallisticShotPlan {
            target_angle_deg: best_ang,
            target_force: round_n(best_sol.force, 1),
            solution: best_sol,
            obstruction: best_obs,
            use_trident: close_for_trident && best_ang <= 54 && !had_blocked,
            is_dig_shot: false,
            tier_tag: tag.to_string(),
            obstacle_thickness_units: 0.0,
            indestructible_blocked: false,
            use_reverse_facing: false,
        });
    }

    if !tight_clean.is_empty() {
        tight_clean.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_ang, best_sol, best_raw_obs) = tight_clean.remove(0);
        return Some(BallisticShotPlan {
            target_angle_deg: best_ang,
            target_force: round_n(best_sol.force, 1),
            solution: best_sol,
            obstruction: best_raw_obs,
            use_trident: false,
            is_dig_shot: false,
            tier_tag: "微隙直击".to_string(),
            obstacle_thickness_units: 0.0,
            indestructible_blocked: false,
            use_reverse_facing: false,
        });
    }

    if !dig_candidates.is_empty() {
        dig_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_solid_u, best_indestr, best_ang, best_sol, best_obs) =
            dig_candidates.remove(0);
        let is_thick = best_solid_u >= opts.thick_obstacle_units;
        let tier_lbl = if best_indestr {
            "不可破坏障受阻"
        } else if is_thick {
            "双连发破厚障"
        } else {
            "穿山破掩体"
        };
        return Some(BallisticShotPlan {
            target_angle_deg: best_ang,
            target_force: round_n(best_sol.force, 1),
            solution: best_sol,
            obstruction: best_obs,
            use_trident: false,
            is_dig_shot: true,
            tier_tag: tier_lbl.to_string(),
            obstacle_thickness_units: round_n(best_solid_u, 2),
            indestructible_blocked: best_indestr,
            use_reverse_facing: false,
        });
    }

    None
}

/// Plan a classic TNT reverse-facing (`反身倒挂`) shot when facing AWAY from the enemy
/// and the weapon's red sector extends past vertical (`> 90°`).
pub fn plan_reverse_ballistic_turn(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    dial: &AngleDialState,
    params: &PhysicsParams,
    opts: &PlanOptions<'_>,
) -> Option<BallisticShotPlan> {
    let rev_bounds = resolve_reverse_world_angle_bounds(dial, opts.known_weapon_span_deg)?;
    let (w_lo, w_hi) = rev_bounds;
    let cur_world = dial
        .angle_deg
        .filter(|&a| a > 90.0)
        .map(|a| 180.0 - a)
        .unwrap_or(0.5 * (w_lo + w_hi) as f64);
    let f_sign = opts.facing_sign.unwrap_or(1);
    let sim_dial = AngleDialState {
        facing: Some(if f_sign > 0 { "right" } else { "left" }.to_string()),
        angle_deg: Some(cur_world),
        sector_min_deg: Some(w_lo as f64),
        sector_max_deg: Some(w_hi as f64),
        confidence: dial.confidence,
    };
    let mut rev_opts = opts.clone();
    rev_opts.trident_max_dx = 0.0;
    rev_opts.angle_bounds_override = Some(rev_bounds);
    let plan = plan_ballistic_turn(dx, dy, wind_eff, &sim_dial, params, &rev_opts)?;
    let rev_tag = if plan.indestructible_blocked {
        "反身倒挂不可破障"
    } else if plan.is_dig_shot {
        "反身倒挂破障"
    } else {
        "反身倒挂"
    };
    Some(BallisticShotPlan {
        target_angle_deg: plan.target_angle_deg,
        target_force: plan.target_force,
        solution: plan.solution,
        obstruction: plan.obstruction,
        use_trident: false,
        is_dig_shot: plan.is_dig_shot,
        tier_tag: rev_tag.to_string(),
        obstacle_thickness_units: plan.obstacle_thickness_units,
        indestructible_blocked: plan.indestructible_blocked,
        use_reverse_facing: true,
    })
}
