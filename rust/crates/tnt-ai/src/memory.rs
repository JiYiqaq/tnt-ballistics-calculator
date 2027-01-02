//! Online battle learning, indestructible-obstacle memory, cross-match map fingerprint
//! persistence, and cliff-safe wind-immune TNT Flight escape planner.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tnt_core::physics::{position_at, velocity_at, PhysicsParams};
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    analyze_terrain_foundation, check_world_flight_takeoff_clearance, detect_battle_info_rows,
    detect_overhead_ceiling, median_f64, DotCandidate, FrameDetection, Mask2D,
    WorldFlightTakeoffContext,
};

use crate::pit_strategy::{measure_crater_between_masks, WeaponCraterProfile};

pub const FLIGHT_V_SCALE_BASE: f64 = 0.095_386;
pub const FLIGHT_DRAG_BASE: f64 = 0.108_171;
pub const FLIGHT_REF_UNITS_PER_SCREEN: f64 = 12.0;

const FP_W: usize = 16;
const FP_H: usize = 10;
const FP_BITS: usize = FP_W * FP_H; // 160 bits
const MAX_STORE_MAPS: usize = 60;
const MAX_ZONES_PER_MAP: usize = 8;

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Return TNT Flight Skill physics scaled consistently to `units_per_screen` (always wind-immune).
pub fn get_flight_physics_params(units_per_screen: f64) -> PhysicsParams {
    let u = if units_per_screen > 1.0 {
        units_per_screen
    } else {
        FLIGHT_REF_UNITS_PER_SCREEN
    };
    let ratio = u / FLIGHT_REF_UNITS_PER_SCREEN;
    let sr = ratio.max(0.25).sqrt();
    PhysicsParams {
        gravity: 1.0,
        v_scale: FLIGHT_V_SCALE_BASE * sr,
        v_offset: 0.0,
        drag: FLIGHT_DRAG_BASE / sr,
        x_offset: 0.0,
        wind_accel: 0.0,
        units_per_screen: u,
    }
}

/// Normalized minimap region confirmed (or suspected) to resist artillery destruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndestructibleZone {
    pub nx: f64,
    pub ny: f64,
    #[serde(default = "default_zone_radius")]
    pub radius: f64,
    /// Optional horizontal half-width (in normalized minimap width) for contiguous
    /// horizontal indestructible floor/bridge decks (`0.0` falls back to circular `radius`).
    #[serde(default)]
    pub half_w: f64,
    /// True when this zone represents a proven indestructible floor/bridge deck
    /// (persists across matches from 1st triple-verified confirmation and acts as safe
    /// void-proof footing rather than a forbidden landing wall during Flight Escape).
    #[serde(default)]
    pub is_floor: bool,
    #[serde(default = "default_confirmations")]
    pub confirmations: u32,
    #[serde(default)]
    pub last_seen_ts: f64,
}

fn default_zone_radius() -> f64 {
    0.055
}

fn default_confirmations() -> u32 {
    1
}

impl Default for IndestructibleZone {
    fn default() -> Self {
        Self {
            nx: 0.0,
            ny: 0.0,
            radius: default_zone_radius(),
            half_w: 0.0,
            is_floor: false,
            confirmations: default_confirmations(),
            last_seen_ts: 0.0,
        }
    }
}

impl IndestructibleZone {
    /// Effective horizontal half-width of this zone in normalized minimap coordinates.
    #[inline]
    pub fn eff_half_w(&self) -> f64 {
        self.half_w.max(self.radius).max(0.015)
    }

    /// Stadium/capsule containment check: when `half_w > radius`, covers the full contiguous
    /// horizontal bridge span `[nx - half_w, nx + half_w]` with vertical half-thickness `radius`;
    /// otherwise behaves identically to a circle of radius `radius`.
    pub fn contains_norm(&self, x_norm: f64, y_norm: f64, pad: f64) -> bool {
        let r = (self.radius + pad).max(0.015);
        if self.half_w > self.radius {
            let core_hw = (self.half_w - self.radius).max(0.0);
            let dx_excess = ((x_norm - self.nx).abs() - core_hw).max(0.0);
            dx_excess.hypot(y_norm - self.ny) <= r
        } else {
            (x_norm - self.nx).hypot(y_norm - self.ny) <= r
        }
    }

    /// Merge another overlapping/adjacent zone into `self` (taking the horizontal interval union
    /// when either zone is a horizontal floor/bridge deck).
    pub fn merge_from(&mut self, other: &IndestructibleZone, now_ts: f64) {
        let c_old = self.confirmations;
        let w_old = c_old.min(6) as f64;
        self.is_floor |= other.is_floor;
        if self.is_floor || self.half_w > self.radius || other.half_w > other.radius {
            let lo = (self.nx - self.eff_half_w())
                .min(other.nx - other.eff_half_w())
                .clamp(0.0, 1.0);
            let hi = (self.nx + self.eff_half_w())
                .max(other.nx + other.eff_half_w())
                .clamp(0.0, 1.0);
            self.nx = round_n(0.5 * (lo + hi), 4);
            self.half_w = round_n((0.5 * (hi - lo)).clamp(self.radius, 0.44), 4);
        } else {
            self.nx = round_n((self.nx * w_old + other.nx) / (w_old + 1.0), 4);
        }
        self.ny = round_n((self.ny * w_old + other.ny) / (w_old + 1.0), 4);
        self.radius = round_n(self.radius.max(other.radius), 4);
        self.confirmations = (c_old + other.confirmations.max(1)).min(20);
        self.last_seen_ts = now_ts;
    }

    /// True if two zones overlap or lie closely adjacent on the same slab/obstacle.
    pub fn overlaps(&self, other: &IndestructibleZone, pad: f64) -> bool {
        let dy_lim = (self.radius.max(other.radius) + pad).max(0.055);
        if (self.ny - other.ny).abs() > dy_lim {
            return false;
        }
        (self.nx - other.nx).abs() <= self.eff_half_w() + other.eff_half_w() + pad
    }
}

/// Trace the contiguous horizontal floor/bridge deck directly under normalized enemy position
/// `enemy_norm = (nx, ny)` on `det.terrain_mask`, returning `(nx_center, ny_center, half_w)`.
/// Stops cleanly at void gaps, cliff edges, steep walls, or abrupt thickness changes (e.g.
/// where a thin steel bridge joins a thick destructible dirt island).
pub fn trace_contiguous_floor_span_norm(
    det: &FrameDetection,
    enemy_norm: (f64, f64),
) -> Option<(f64, f64, f64)> {
    let mask = det.terrain_mask.as_ref()?;
    let (bx1, by1, bx2, by2) = det.minimap_bounds?;
    let mm_w = (bx2.saturating_sub(bx1) as f64).max(1.0);
    let mm_h = (by2.saturating_sub(by1) as f64).max(1.0);
    let sc = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };

    let mh = mask.height as isize;
    let mw = mask.width as isize;
    let cx = ((bx1 as f64 + enemy_norm.0 * mm_w) * sc).round() as isize;
    let cy = ((by1 as f64 + enemy_norm.1 * mm_h) * sc).round() as isize;
    let x_min_b = (bx1 as f64 * sc).floor().max(0.0) as isize;
    let x_max_b = ((bx2 as f64 * sc).ceil() as isize).min(mw - 1);
    let y_min_b = (by1 as f64 * sc).floor().max(0.0) as isize;
    let y_max_b = ((by2 as f64 * sc).ceil() as isize).min(mh - 1);
    if cx < x_min_b || cx > x_max_b || cy < y_min_b || cy > y_max_b {
        return None;
    }

    // Helper: measure (y_top, thick) of the slab near expected surface `y_ref` at column `x`
    let probe_col = |x: isize, y_ref: isize, search_up: isize, search_dn: isize| -> Option<(isize, isize)> {
        if x < x_min_b || x > x_max_b {
            return None;
        }
        let y_lo = (y_ref - search_up).max(y_min_b);
        let y_hi = (y_ref + search_dn).min(y_max_b);
        let mut y_top = None;
        for y in y_lo..=y_hi {
            if mask.get(y as usize, x as usize) {
                // Walk upward if we started inside the slab (up to 6*sc) to locate true top surface
                let mut yt = y;
                let up_lim = (y - (6.0 * sc).round().max(3.0) as isize).max(y_min_b);
                while yt > up_lim && mask.get((yt - 1) as usize, x as usize) {
                    yt -= 1;
                }
                y_top = Some(yt);
                break;
            }
        }
        let yt = y_top?;
        let mut yb = yt;
        let mut gap = 0isize;
        let max_scan_dn = (yt + (48.0 * sc).round().max(24.0) as isize).min(y_max_b);
        for y in (yt + 1)..=max_scan_dn {
            if mask.get(y as usize, x as usize) {
                yb = y;
                gap = 0;
            } else {
                gap += 1;
                if gap >= 2 {
                    break;
                }
            }
        }
        Some((yt, yb - yt + 1))
    };

    // Anchor at enemy's column (allow small horizontal jitter ±2 px)
    let search_dn0 = (16.0 * sc).round().max(8.0) as isize;
    let search_up0 = (3.0 * sc).round().max(2.0) as isize;
    let mut anchor = probe_col(cx, cy, search_up0, search_dn0);
    if anchor.is_none() {
        for dx in [1, -1, 2, -2] {
            if let Some(a) = probe_col(cx + dx, cy, search_up0, search_dn0) {
                anchor = Some(a);
                break;
            }
        }
    }
    let (y_top0, thick0) = anchor?;

    let max_reach_px = (0.34 * mm_w * sc).round().max(12.0) as isize;
    let step_dy_lim = (4.0 * sc).round().max(2.0) as isize;
    let total_dy_lim = (10.0 * sc).round().max(5.0) as isize;
    let thick_tol = ((0.55 * thick0 as f64).max(6.0 * sc)).round() as isize;
    let col_srch = (5.0 * sc).round().max(3.0) as isize;

    let crawl_dir = |dir: isize| -> isize {
        let mut best_x = cx;
        let mut prev_yt = y_top0;
        let mut miss_streak = 0isize;
        for step in 1..=max_reach_px {
            let x = cx + dir * step;
            if x < x_min_b || x > x_max_b {
                break;
            }
            if let Some((yt, th)) = probe_col(x, prev_yt, col_srch, col_srch) {
                if (yt - prev_yt).abs() <= step_dy_lim
                    && (yt - y_top0).abs() <= total_dy_lim
                    && (th - thick0).abs() <= thick_tol
                {
                    best_x = x;
                    prev_yt = yt;
                    miss_streak = 0;
                    continue;
                }
            }
            miss_streak += 1;
            if miss_streak >= 2 {
                break;
            }
        }
        best_x
    };

    let x_lo = crawl_dir(-1);
    let x_hi = crawl_dir(1);

    let nx_lo = ((x_lo as f64 / sc - bx1 as f64) / mm_w).clamp(0.0, 1.0);
    let nx_hi = ((x_hi as f64 / sc - bx1 as f64) / mm_w).clamp(0.0, 1.0);
    let nx_center = round_n(0.5 * (nx_lo + nx_hi), 4);
    let half_w = round_n((0.5 * (nx_hi - nx_lo)).clamp(0.062, 0.36), 4);
    let y_slab_mid = y_top0 as f64 + (thick0 as f64).min(12.0 * sc) * 0.45;
    let ny_center = round_n(((y_slab_mid / sc - by1 as f64) / mm_h).clamp(0.0, 1.0), 4);

    Some((nx_center, ny_center, half_w))
}

/// In-match angle band blacklisted after an allegedly clean shot produced 0 enemy damage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockedAngleBand {
    pub angle_deg: f64,
    pub half_width_deg: f64,
    pub facing_sign: i32,
    pub self_nx: f64,
    pub self_ny: f64,
    pub misses: u32,
}

impl BlockedAngleBand {
    pub fn matches(
        &self,
        angle_deg: f64,
        facing_sign: i32,
        self_nx: Option<f64>,
        self_ny: Option<f64>,
    ) -> bool {
        if facing_sign != self.facing_sign {
            return false;
        }
        if (angle_deg - self.angle_deg).abs() > self.half_width_deg {
            return false;
        }
        if let (Some(sx), Some(sy)) = (self_nx, self_ny) {
            if (sx - self.self_nx).hypot(sy - self.self_ny) > 0.095 {
                return false;
            }
        }
        true
    }
}

/// Record of a failed flight takeoff from a spot so we don't repeat wall-slam flights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailedFlight {
    pub facing_sign: i32,
    pub angle_deg: f64,
    pub self_nx: f64,
    pub self_ny: f64,
}

/// Snapshot stored at fire time and resolved on our next turn with zero extra turn latency.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShotOutcomeSnapshot {
    pub turn_idx: usize,
    pub angle_deg: f64,
    pub force: f64,
    pub dx: f64,
    pub dy: f64,
    pub wind_eff: f64,
    pub facing_sign: i32,
    pub was_dig_shot: bool,
    pub was_flight: bool,
    pub was_ultimate: bool,
    pub enemy_hp_before: Option<f64>,
    pub self_xy_norm: Option<(f64, f64)>,
    pub hit_point_norm: Option<(f64, f64)>,
    pub hit_patch_solid_ratio: Option<f64>,
    pub map_fingerprint: String,
    pub flight_expected_norm: Option<(f64, f64)>,
    pub enemy_hp_source: String,
    /// Backup BattleInfo-panel enemy HP green fraction captured before firing so shot evaluation
    /// stays apples-to-apples even if the Q7 client stops rendering the top-center enemy HP bar!
    #[serde(default)]
    pub enemy_bi_hp_before: Option<f64>,
    /// True if this shot intentionally tried to pit-drop the enemy into the void.
    #[serde(default)]
    pub was_pit_drop_shot: bool,
    /// Effective shell count fired on this turn (`1`, `3`, `5`, `9`).
    #[serde(default)]
    pub shells_fired: u32,
    /// Enemy normalized minimap coordinates before firing (used for crater measurement & indestructible-floor detection).
    #[serde(default)]
    pub enemy_xy_norm: Option<(f64, f64)>,
    /// Enemy local under-floor solid fraction before firing.
    #[serde(default)]
    pub enemy_floor_solid_before: Option<f64>,
    /// Physics `units_per_screen` active on this turn.
    #[serde(default)]
    pub units_per_screen: f64,
    /// Runtime-only pre-shot minimap terrain mask for exact online crater diffing.
    #[serde(skip)]
    pub pre_terrain_mask: Option<Mask2D>,
    #[serde(skip)]
    pub pre_minimap_bounds: Option<(usize, usize, usize, usize)>,
    #[serde(skip)]
    pub pre_terrain_scale: f64,
}

/// Outcome summary returned when evaluating the previous shot on the following turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShotEvaluationResult {
    /// `"hit" | "enemy_healed" | "indestructible_detected" | "dig_ineffective" | "invisible_obstacle" | "flight_landed" | "unknown"`
    pub outcome: String,
    pub hp_drop: Option<f64>,
    pub summary: String,
    pub new_zone: Option<IndestructibleZone>,
    pub new_band: Option<BlockedAngleBand>,
}

/// Physical takeoff mode actually achievable on the bottom-left Angle Dial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlightTakeoffMode {
    /// Character facing direction on screen (`+1` right, `-1` left).
    pub char_facing_sign: i32,
    /// Horizontal world direction the TNT Flight trajectory actually travels (`+1` right, `-1` left).
    pub flight_dir_sign: i32,
    /// Equivalent world launch angle range `[lo, hi]` in degrees (`15..=86`).
    pub world_angle_lo: i32,
    pub world_angle_hi: i32,
    /// True when firing past `90°` (`dial_deg = 180 - world_angle`, flying behind character).
    pub use_reverse_takeoff: bool,
}

/// Verified safe TNT Flight Skill relocation shot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightEscapePlan {
    /// Actual horizontal flight direction (`"left"` or `"right"`).
    pub target_facing: String,
    /// Character facing direction required on screen before firing (`"left"` or `"right"`).
    #[serde(default)]
    pub char_facing: String,
    /// Equivalent world launch angle (`15..=86`).
    pub target_angle_deg: i32,
    /// Actual dial angle to servo to (`target_angle_deg` for forward takeoff, `180 - target_angle_deg` for reverse).
    #[serde(default)]
    pub target_dial_deg: i32,
    /// True when launching past `90°` (`> 90°` dial) without turning away from a steep slope.
    #[serde(default)]
    pub use_reverse_takeoff: bool,
    pub target_force: f64,
    pub land_xy_orig: (f64, f64),
    pub land_xy_norm: (f64, f64),
    pub unlocks_clean_attack: bool,
    pub post_land_angle_deg: Option<i32>,
    /// True when the near-field takeoff corridor was verified clear on 1080p main-screen ONNX terrain.
    #[serde(default)]
    pub world_verified: bool,
    /// Minimum grid-pixel obstacle clearance along the near-field main-screen takeoff corridor (`1 px ≈ 4.8 px @ 1080p`).
    #[serde(default)]
    pub world_clearance_grid_px: Option<f64>,
    pub score: f64,
    pub reason: String,
}

/// Per-match mutable memory carried across turns of one battle.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MatchMemory {
    pub turn_counter: usize,
    pub map_fingerprint: String,
    pub last_shot: Option<ShotOutcomeSnapshot>,
    pub last_flight_turn: Option<usize>,
    pub last_dx: Option<f64>,
    pub last_dy: Option<f64>,
    pub last_facing: Option<i32>,
    pub last_self_xy: Option<(f64, f64)>,
    pub last_enemy_xy: Option<(f64, f64)>,
    pub shots_evaluated: usize,
    pub shots_hit: usize,
    pub consec_zero_dmg_digs: u32,
    pub indestructible_zones: Vec<IndestructibleZone>,
    pub blocked_angle_bands: Vec<BlockedAngleBand>,
    pub failed_flights: Vec<FailedFlight>,
    #[serde(default)]
    pub weapon_crater: WeaponCraterProfile,
    /// Last confirmed enemy minimap dot (used to maintain lock when enemy activates Stealth/隐身).
    #[serde(default)]
    pub last_enemy_dot: Option<DotCandidate>,
    /// Consecutive turns where enemy was invisible / missing from minimap while alive.
    #[serde(default)]
    pub enemy_invisible_turns: u32,
    /// Remaining turns to treat enemy as shielded / high-mitigation (`圣盾 / 献祭·命 / 坚韧 / 冰冻`).
    #[serde(default)]
    pub enemy_mitigation_turns: u32,
    /// Consecutive turns with verified hit but zero/tiny damage (triggers pit-drop & burst-hold priority).
    #[serde(default)]
    pub enemy_mitigation_streak: u32,
    /// Consecutive turns where enemy healed (sustain/bloodsuck/Angel Heart -> boosts pit-drop priority).
    #[serde(default)]
    pub enemy_healed_streak: u32,
}

pub fn minimap_point_to_norm(
    pt_orig: Option<(f64, f64)>,
    bounds: Option<(usize, usize, usize, usize)>,
) -> Option<(f64, f64)> {
    let (px, py) = pt_orig?;
    let (bx1, by1, bx2, by2) = bounds?;
    let bw = (bx2.saturating_sub(bx1) as f64).max(1.0);
    let bh = (by2.saturating_sub(by1) as f64).max(1.0);
    let nx = (px - bx1 as f64) / bw;
    let ny = (py - by1 as f64) / bh;
    if !(-0.05..=1.05).contains(&nx) || !(-0.05..=1.05).contains(&ny) {
        return None;
    }
    Some((
        round_n(nx.clamp(0.0, 1.0), 4),
        round_n(ny.clamp(0.0, 1.0), 4),
    ))
}

/// Measure fraction of solid pixels inside a small square around `pt_norm` in `det.terrain_mask`.
pub fn measure_solid_ratio_at_norm(
    det: &FrameDetection,
    pt_norm: (f64, f64),
    radius_px: usize,
) -> Option<f64> {
    let mask = det.terrain_mask.as_ref()?;
    let (bx1, by1, bx2, by2) = det.minimap_bounds?;
    let h = mask.height;
    let w = mask.width;
    let sc = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let bw = (bx2.saturating_sub(bx1) as f64).max(1.0);
    let bh = (by2.saturating_sub(by1) as f64).max(1.0);
    let cx = ((bx1 as f64 + pt_norm.0 * bw) * sc).round() as isize;
    let cy = ((by1 as f64 + pt_norm.1 * bh) * sc).round() as isize;
    let r = ((radius_px as f64 * sc).round() as isize).max(3);
    let y1 = (cy - r).max(0) as usize;
    let y2 = (cy + r + 1).min(h as isize).max(0) as usize;
    let x1 = (cx - r).max(0) as usize;
    let x2 = (cx + r + 1).min(w as isize).max(0) as usize;
    if y2 <= y1 || x2 <= x1 {
        return None;
    }
    let mut on = 0usize;
    let mut tot = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            tot += 1;
            if mask.get(y, x) {
                on += 1;
            }
        }
    }
    (tot > 0).then_some(on as f64 / tot as f64)
}

/// Compute a 160-bit (40-hex-char) structural terrain fingerprint invariant to dots & viewport boxes.
pub fn compute_minimap_fingerprint(det: &FrameDetection) -> String {
    let (Some(mask), Some((b0, b1, b2, b3))) = (det.terrain_mask.as_ref(), det.minimap_bounds)
    else {
        return String::new();
    };
    let h = mask.height;
    let w = mask.width;
    if h == 0 || w == 0 {
        return String::new();
    }
    let sc = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let bx1 = ((b0 as f64 * sc).round() as usize).min(w.saturating_sub(1));
    let by1 = ((b1 as f64 * sc).round() as usize).min(h.saturating_sub(1));
    let bx2 = ((b2 as f64 * sc).round() as usize).clamp(bx1 + 4, w);
    let by2 = ((b3 as f64 * sc).round() as usize).clamp(by1 + 4, h);
    let rh = by2.saturating_sub(by1);
    let rw = bx2.saturating_sub(bx1);
    if rh * rw < 64 {
        return String::new();
    }

    let mut y_edges = [0usize; FP_H + 1];
    for (i, slot) in y_edges.iter_mut().enumerate() {
        *slot = ((i as f64 * rh as f64) / FP_H as f64) as usize;
    }
    let mut x_edges = [0usize; FP_W + 1];
    for (i, slot) in x_edges.iter_mut().enumerate() {
        *slot = ((i as f64 * rw as f64) / FP_W as f64) as usize;
    }

    let mut bytes = [0u8; 20]; // 160 bits = 20 bytes
    let mut bit_idx = 0usize;
    for r in 0..FP_H {
        let ya = y_edges[r];
        let yb = y_edges[r + 1].max(ya + 1).min(rh);
        for c in 0..FP_W {
            let xa = x_edges[c];
            let xb = x_edges[c + 1].max(xa + 1).min(rw);
            let mut on = 0usize;
            let mut tot = 0usize;
            for yy in ya..yb {
                for xx in xa..xb {
                    tot += 1;
                    if mask.get(by1 + yy, bx1 + xx) {
                        on += 1;
                    }
                }
            }
            if tot > 0 && (on as f64 / tot as f64) >= 0.35 {
                bytes[bit_idx / 8] |= 1u8 << (7 - (bit_idx % 8));
            }
            bit_idx += 1;
        }
    }

    let mut hex = String::with_capacity(40);
    for b in bytes {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

pub fn fingerprint_hamming(fp_a: &str, fp_b: &str) -> usize {
    if fp_a.is_empty() || fp_b.is_empty() || fp_a.len() != fp_b.len() {
        return FP_BITS;
    }
    let mut dist = 0usize;
    for (ca, cb) in fp_a.bytes().zip(fp_b.bytes()) {
        let Some(va) = hex_nibble(ca) else {
            return FP_BITS;
        };
        let Some(vb) = hex_nibble(cb) else {
            return FP_BITS;
        };
        dist += (va ^ vb).count_ones() as usize;
    }
    dist
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Read `(blue_hp_frac, red_hp_frac)` from the fixed-position Top-Center 1v1/2v2 HUD HP bars.
pub fn read_top_hud_hp_ratios(frame: &RgbFrame) -> Option<(f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 360 || frame.data.len() < h * w * 3 {
        return None;
    }
    let y1 = (0.0535 * h as f64).round() as usize;
    let y2 = ((0.0615 * h as f64).round() as usize).max(y1 + 2);
    let ay1 = (0.0420 * h as f64).round() as usize;
    let ay2 = ((0.0500 * h as f64).round() as usize).max(ay1 + 2);
    if y2 > h || ay2 > h {
        return None;
    }

    let is_active = |r: i16, g: i16, b: i16| -> bool {
        let is_grn = g > 115 && (g - r) > 25 && (g - b) > 30;
        let is_red = r > 180 && g < 85 && b < 85;
        is_grn || is_red
    };

    let mut vals = [0.0f64; 2];
    let mut any_real_bar = false;

    for (bi, &(x1f, x2f)) in [(0.330, 0.422), (0.606, 0.698)].iter().enumerate() {
        let x1 = ((x1f * w as f64).round() as usize).min(w);
        let x2 = ((x2f * w as f64).round() as usize).min(w);
        if x2.saturating_sub(x1) < 16 {
            return None;
        }
        let bw = x2 - x1;
        let bh = y2 - y1;
        let ah = ay2 - ay1;

        let mut bar_on_cols = 0usize;
        let mut abv_on_cols = 0usize;
        let mut sub_rgb = [0.0f64; 3];
        let mut abv_rgb = [0.0f64; 3];

        for fx in x1..x2 {
            let mut b_cnt = 0usize;
            for fy in y1..y2 {
                let p = (fy * w + fx) * 3;
                let r = frame.data[p] as i16;
                let g = frame.data[p + 1] as i16;
                let b = frame.data[p + 2] as i16;
                if is_active(r, g, b) {
                    b_cnt += 1;
                }
                sub_rgb[0] += r as f64;
                sub_rgb[1] += g as f64;
                sub_rgb[2] += b as f64;
            }
            if (b_cnt as f64 / bh as f64) >= 0.35 {
                bar_on_cols += 1;
            }

            let mut a_cnt = 0usize;
            for fy in ay1..ay2 {
                let p = (fy * w + fx) * 3;
                let r = frame.data[p] as i16;
                let g = frame.data[p + 1] as i16;
                let b = frame.data[p + 2] as i16;
                if is_active(r, g, b) {
                    a_cnt += 1;
                }
                abv_rgb[0] += r as f64;
                abv_rgb[1] += g as f64;
                abv_rgb[2] += b as f64;
            }
            if (a_cnt as f64 / ah as f64) >= 0.35 {
                abv_on_cols += 1;
            }
        }

        let bar_frac = bar_on_cols as f64 / bw as f64;
        let abv_frac = abv_on_cols as f64 / bw as f64;
        let sub_n = (bw * bh) as f64;
        let abv_n = (bw * ah) as f64;
        let diff = ((sub_rgb[0] / sub_n - abv_rgb[0] / abv_n).abs()
            + (sub_rgb[1] / sub_n - abv_rgb[1] / abv_n).abs()
            + (sub_rgb[2] / sub_n - abv_rgb[2] / abv_n).abs())
            / 3.0;
        if abv_frac >= 0.55 && diff < 12.0 {
            return None;
        }
        if bar_frac >= 0.04 && diff >= 8.0 {
            any_real_bar = true;
        }
        vals[bi] = round_n(bar_frac, 4);
    }

    any_real_bar.then_some((vals[0], vals[1]))
}

/// Read enemy HP green fill fraction directly from the top-right `战斗信息` panel
/// (always visible even on turns where Q7 hides the top-center enemy HP bar).
pub fn read_battle_info_enemy_hp(frame: &RgbFrame, match_team: &str) -> Option<f64> {
    if match_team != "red" && match_team != "blue" {
        return None;
    }
    let enemy_team = if match_team == "red" { "blue" } else { "red" };
    let rows = detect_battle_info_rows(frame);
    let mut enemy_rows: Vec<_> = rows
        .iter()
        .enumerate()
        .filter(|&(i, r)| i > 0 && r.team == enemy_team)
        .map(|(_, r)| r)
        .collect();
    if enemy_rows.is_empty() {
        enemy_rows = rows.iter().filter(|r| r.team == enemy_team).collect();
    }
    if enemy_rows.is_empty() {
        return None;
    }
    let sum: f64 = enemy_rows.iter().map(|r| r.hp_green_frac.max(0.0)).sum();
    Some(round_n(sum, 4))
}

/// Read `(enemy_hp_ratio, source_tag)` (`"top_hud"` or `"battle_info"`).
pub fn read_enemy_hp_ratio_with_source(
    frame: &RgbFrame,
    match_team: &str,
) -> (Option<f64>, String) {
    if match_team != "red" && match_team != "blue" {
        return (None, String::new());
    }
    if let Some((blue_hp, red_hp)) = read_top_hud_hp_ratios(frame) {
        let hp = if match_team == "blue" {
            red_hp
        } else {
            blue_hp
        };
        if hp > 0.005 {
            return (Some(hp), "top_hud".to_string());
        }
        // If top-center enemy bar reads 0.0 (e.g. Q7 hides top enemy bar after damage),
        // cross-check top-right battle_info before trusting 0.0.
        if let Some(bi_sum) = read_battle_info_enemy_hp(frame, match_team) {
            if bi_sum > 0.015 {
                return (Some(bi_sum), "battle_info".to_string());
            }
        }
        return (Some(hp), "top_hud".to_string());
    }
    if let Some(bi_sum) = read_battle_info_enemy_hp(frame, match_team) {
        return (Some(bi_sum), "battle_info".to_string());
    }
    (None, String::new())
}

pub fn read_enemy_hp_ratio(frame: &RgbFrame, match_team: &str) -> Option<f64> {
    read_enemy_hp_ratio_with_source(frame, match_team).0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MapMemoryRecord {
    updated_ts: f64,
    zones: Vec<IndestructibleZone>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StorePayload {
    schema: String,
    maps: HashMap<String, MapMemoryRecord>,
    #[serde(default)]
    weapon_crater: WeaponCraterProfile,
}

/// Thread-safe bounded cross-match persistence for confirmed indestructible obstacle zones
/// and online-calibrated weapon crater profiles.
#[derive(Debug)]
pub struct BattleMemoryStore {
    path: Option<PathBuf>,
    maps: Mutex<HashMap<String, MapMemoryRecord>>,
    weapon_crater: Mutex<WeaponCraterProfile>,
}

impl BattleMemoryStore {
    pub fn new(path: Option<PathBuf>) -> Self {
        let store = Self {
            path,
            maps: Mutex::new(HashMap::new()),
            weapon_crater: Mutex::new(WeaponCraterProfile::default()),
        };
        store.load();
        store
    }

    pub fn load(&self) {
        let Some(ref p) = self.path else {
            return;
        };
        let mut migrated = false;
        let txt = match fs::read_to_string(p) {
            Ok(s) => s,
            Err(_) => {
                // Seamless one-time migration from pre-v3.4.1 `<data_dir>/battle_logs/battle_memory.json`
                let Some(legacy) = p
                    .parent()
                    .map(|dir| dir.join("battle_logs").join("battle_memory.json"))
                    .filter(|lp| lp != p && lp.is_file())
                else {
                    return;
                };
                let Ok(s) = fs::read_to_string(&legacy) else {
                    return;
                };
                migrated = true;
                s
            }
        };
        let Ok(payload) = serde_json::from_str::<StorePayload>(&txt) else {
            return;
        };
        {
            let mut guard = self.maps.lock().unwrap();
            guard.clear();
            for (k, v) in payload.maps.into_iter().take(MAX_STORE_MAPS) {
                guard.insert(k, v);
            }
            *self.weapon_crater.lock().unwrap() = payload.weapon_crater;
        }
        if migrated {
            self.save();
        }
    }

    pub fn get_weapon_crater_profile(&self) -> WeaponCraterProfile {
        self.weapon_crater.lock().unwrap().clone()
    }

    pub fn observe_weapon_crater(
        &self,
        eroded_depth_u: f64,
        eroded_width_u: f64,
        shells_fired: u32,
    ) -> WeaponCraterProfile {
        let updated = {
            let mut g = self.weapon_crater.lock().unwrap();
            g.observe_crater(eroded_depth_u, eroded_width_u, shells_fired);
            g.clone()
        };
        self.save();
        updated
    }

    pub fn save(&self) {
        let Some(ref p) = self.path else {
            return;
        };
        let payload = {
            let mut guard = self.maps.lock().unwrap();
            if guard.len() > MAX_STORE_MAPS {
                let mut items: Vec<(String, MapMemoryRecord)> = guard.drain().collect();
                items.sort_by(|a, b| b.1.updated_ts.total_cmp(&a.1.updated_ts));
                items.truncate(MAX_STORE_MAPS);
                for (k, v) in items {
                    guard.insert(k, v);
                }
            }
            StorePayload {
                schema: "1.1".to_string(),
                maps: guard.clone(),
                weapon_crater: self.weapon_crater.lock().unwrap().clone(),
            }
        };
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json_str) = serde_json::to_string_pretty(&payload) {
            let tmp = p.with_extension("tmp");
            if fs::write(&tmp, json_str).is_ok() {
                let _ = fs::rename(&tmp, p);
            }
        }
    }

    fn find_matching_key(
        maps: &HashMap<String, MapMemoryRecord>,
        fp: &str,
        max_hamming: usize,
    ) -> Option<String> {
        if fp.is_empty() {
            return None;
        }
        if maps.contains_key(fp) {
            return Some(fp.to_string());
        }
        let mut best_k: Option<String> = None;
        let mut best_d = max_hamming + 1;
        for k in maps.keys() {
            let d = fingerprint_hamming(fp, k);
            if d < best_d {
                best_d = d;
                best_k = Some(k.clone());
            }
        }
        best_k
    }

    pub fn get_confirmed_zones(&self, fp: &str, min_confirmations: u32) -> Vec<IndestructibleZone> {
        if fp.is_empty() {
            return Vec::new();
        }
        let guard = self.maps.lock().unwrap();
        let Some(key) = Self::find_matching_key(&guard, fp, 22) else {
            return Vec::new();
        };
        let Some(rec) = guard.get(&key) else {
            return Vec::new();
        };
        rec.zones
            .iter()
            .filter(|z| z.confirmations >= min_confirmations)
            .cloned()
            .collect()
    }

    pub fn record_indestructible_zone(&self, fp: &str, zone: &IndestructibleZone) {
        if fp.is_empty() {
            return;
        }
        let now = now_unix_secs();
        {
            let mut guard = self.maps.lock().unwrap();
            let key = Self::find_matching_key(&guard, fp, 22).unwrap_or_else(|| fp.to_string());
            let rec = guard.entry(key).or_insert_with(|| MapMemoryRecord {
                updated_ts: now,
                zones: Vec::new(),
            });
            rec.updated_ts = now;
            let mut merged = false;
            for z in &mut rec.zones {
                if z.overlaps(zone, 0.045) {
                    z.merge_from(zone, now);
                    merged = true;
                    break;
                }
            }
            if !merged {
                rec.zones.push(IndestructibleZone {
                    nx: round_n(zone.nx, 4),
                    ny: round_n(zone.ny, 4),
                    radius: round_n(zone.radius, 4),
                    half_w: round_n(zone.half_w, 4),
                    is_floor: zone.is_floor,
                    confirmations: zone.confirmations.max(1),
                    last_seen_ts: now,
                });
                if rec.zones.len() > MAX_ZONES_PER_MAP {
                    rec.zones.sort_by(|a, b| {
                        b.confirmations
                            .cmp(&a.confirmations)
                            .then_with(|| b.last_seen_ts.total_cmp(&a.last_seen_ts))
                    });
                    rec.zones.truncate(MAX_ZONES_PER_MAP);
                }
            }
        }
        self.save();
    }
}

/// Compare turn N's shot snapshot against turn N+1's live HUD & minimap (zero extra delay).
pub fn evaluate_previous_shot(
    last_shot: &ShotOutcomeSnapshot,
    cur_frame: &RgbFrame,
    cur_det: &FrameDetection,
    match_team: &str,
    match_memory: &mut MatchMemory,
    memory_store: Option<&BattleMemoryStore>,
) -> ShotEvaluationResult {
    // 1. Flight relocation verification
    if last_shot.was_flight {
        let cur_self_norm = cur_det
            .self_dot
            .as_ref()
            .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), cur_det.minimap_bounds));
        let mut msg = "✈ 上回合飞行位移完成".to_string();
        if let (Some(cs), Some(exp)) = (cur_self_norm, last_shot.flight_expected_norm) {
            let err_norm = (cs.0 - exp.0).hypot(cs.1 - exp.1);
            let moved_norm = last_shot
                .self_xy_norm
                .map(|prev| (cs.0 - prev.0).hypot(cs.1 - prev.1))
                .unwrap_or(999.0);
            if err_norm >= 0.14 && moved_norm <= 0.10 {
                if let Some(prev_s) = last_shot.self_xy_norm {
                    match_memory.failed_flights.push(FailedFlight {
                        facing_sign: last_shot.facing_sign,
                        angle_deg: last_shot.angle_deg,
                        self_nx: prev_s.0,
                        self_ny: prev_s.1,
                    });
                    msg = format!(
                        "⚠ 上回合飞行疑似撞障未脱困（落点偏差 {err_norm:.3}、位移 {moved_norm:.3}），已暂避该站位 {:.0}°±14° 飞行起飞角",
                        last_shot.angle_deg
                    );
                }
            } else {
                msg = format!("✈ 上回合飞行着陆核验完成（落点归一化偏差 {err_norm:.3}）");
            }
        }
        return ShotEvaluationResult {
            outcome: "flight_landed".to_string(),
            hp_drop: None,
            summary: msg,
            new_zone: None,
            new_band: None,
        };
    }

    // 2. Measure terrain crater between pre-shot and current masks (deferring weapon-profile
    //    update until we verify the shot actually hit or dug terrain cleanly, avoiding Ultimate
    //    craters, miss noise, thin-floor truncation, and whole-island collapse outliers!)
    let mut crater_note = String::new();
    let mut candidate_indestr_floor: Option<(f64, f64)> = None;
    let mut direct_crater_at_enemy = false;
    let mut measured_crater: Option<(f64, f64, f64, u32)> = None;
    if let (Some(ref prev_mask), Some(prev_bnds)) =
        (&last_shot.pre_terrain_mask, last_shot.pre_minimap_bounds)
    {
        if let Some(imp_norm) = last_shot.hit_point_norm.or(last_shot.enemy_xy_norm) {
            let ups = if last_shot.units_per_screen > 1.0 {
                last_shot.units_per_screen
            } else {
                FLIGHT_REF_UNITS_PER_SCREEN
            };
            if let Some((depth_u, width_u, area_u2)) = measure_crater_between_masks(
                prev_mask,
                prev_bnds,
                last_shot.pre_terrain_scale,
                cur_det,
                imp_norm,
                ups,
            ) {
                let shells = last_shot.shells_fired.max(1);
                if area_u2 >= 0.10 && depth_u >= 0.14 {
                    if !last_shot.was_dig_shot {
                        direct_crater_at_enemy = true;
                    }
                    measured_crater = Some((depth_u, width_u, area_u2, shells));
                } else if last_shot.was_pit_drop_shot
                    && area_u2 < 0.08
                    && (shells >= 3 || match_memory.weapon_crater.depth_per_shell_u >= 0.35)
                {
                    if let (Some(e_norm), Some(cur_mask), Some(cur_bnds)) = (
                        last_shot.enemy_xy_norm,
                        cur_det.terrain_mask.as_ref(),
                        cur_det.minimap_bounds,
                    ) {
                        // Apples-to-apples floor solidity strictly BELOW enemy dot in prev_mask vs cur_mask
                        let sc = if cur_det.terrain_scale > 0.0 {
                            cur_det.terrain_scale
                        } else {
                            1.0
                        };
                        let mm_w = (cur_bnds.2.saturating_sub(cur_bnds.0) as f64).max(1.0);
                        let mm_h = (cur_bnds.3.saturating_sub(cur_bnds.1) as f64).max(1.0);
                        let cx = ((cur_bnds.0 as f64 + e_norm.0 * mm_w) * sc).round() as isize;
                        let cy = ((cur_bnds.1 as f64 + e_norm.1 * mm_h) * sc).round() as isize;
                        let rx = (5.0 * sc).round().max(3.0) as isize;
                        let dy1 = (2.0 * sc).round().max(1.0) as isize;
                        let dy2 = (14.0 * sc).round().max(6.0) as isize;
                        let mut prev_s = 0usize;
                        let mut cur_s = 0usize;
                        let mut tot = 0usize;
                        for dy in dy1..=dy2 {
                            let yy = cy + dy;
                            if yy < 0 || yy >= prev_mask.height as isize || yy >= cur_mask.height as isize {
                                continue;
                            }
                            for dx in -rx..=rx {
                                let xx = cx + dx;
                                if xx < 0 || xx >= prev_mask.width as isize || xx >= cur_mask.width as isize {
                                    continue;
                                }
                                tot += 1;
                                if prev_mask.get(yy as usize, xx as usize) {
                                    prev_s += 1;
                                }
                                if cur_mask.get(yy as usize, xx as usize) {
                                    cur_s += 1;
                                }
                            }
                        }
                        if tot >= 12 {
                            let prev_ratio = prev_s as f64 / tot as f64;
                            let cur_ratio = cur_s as f64 / tot as f64;
                            if prev_ratio >= 0.30 && cur_ratio >= prev_ratio - 0.06 {
                                candidate_indestr_floor =
                                    Some((e_norm.0, (e_norm.1 + 0.025).min(1.0)));
                            }
                        }
                    }
                }
            }
        }
    }

    // Helper: update online weapon crater profile ONLY on trustworthy normal-shell craters
    let mut commit_crater_learning = |confirmed_hit_or_dig: bool| {
        if !confirmed_hit_or_dig || last_shot.was_ultimate {
            return;
        }
        let Some((depth_u, width_u, _, shells)) = measured_crater else {
            return;
        };
        // Skip thin-floor breakthrough truncations and giant whole-island collapses
        if depth_u > 3.8 || width_u > 4.2 {
            return;
        }
        if last_shot.was_pit_drop_shot && depth_u < 0.55 {
            return;
        }
        if let Some(store) = memory_store {
            match_memory.weapon_crater = store.observe_weapon_crater(depth_u, width_u, shells);
        } else {
            match_memory
                .weapon_crater
                .observe_crater(depth_u, width_u, shells);
        }
        if match_memory.weapon_crater.observations <= 3
            || match_memory.weapon_crater.observations % 4 == 0
        {
            crater_note = format!(
                "｜实测弹坑({shells}发) 深{depth_u:.2}×宽{width_u:.2}距 → 武器画像[{} 单发{:.2}×{:.2}]",
                match_memory.weapon_crater.shape_tag(),
                match_memory.weapon_crater.depth_per_shell_u,
                match_memory.weapon_crater.width_per_shell_u
            );
        }
    };

    // 3. Combat shot HP delta check (with seamless apples-to-apples `battle_info` fallback when
    //    Q7 stops rendering the top-center enemy HP bar after damage!)
    let (cur_enemy_hp, cur_hp_src) = read_enemy_hp_ratio_with_source(cur_frame, match_team);
    let same_primary_src = last_shot.enemy_hp_source.is_empty()
        || cur_hp_src.is_empty()
        || last_shot.enemy_hp_source == cur_hp_src;

    let hp_pair: Option<(f64, f64, f64)> = if same_primary_src {
        match (last_shot.enemy_hp_before, cur_enemy_hp) {
            (Some(p), Some(c)) if p > 0.005 => Some((p, c, 1.0)),
            _ => None,
        }
    } else {
        // Primary sources differed (e.g. prev="top_hud", cur="battle_info") -> compare BattleInfo vs BattleInfo!
        let cur_bi = read_battle_info_enemy_hp(cur_frame, match_team);
        match (last_shot.enemy_bi_hp_before, cur_bi) {
            // Full BattleInfo green fill is ~0.23-0.25 of the row box -> scale by 4.0 to match 0..1 HP scale
            (Some(p_bi), Some(c_bi)) if p_bi > 0.004 => Some((p_bi, c_bi, 4.0)),
            _ => None,
        }
    };

    let Some((prev_hp, cur_hp, hp_scale)) = hp_pair else {
        commit_crater_learning(last_shot.was_dig_shot);
        return ShotEvaluationResult {
            outcome: "unknown".to_string(),
            hp_drop: None,
            summary: crater_note.trim_start_matches('｜').to_string(),
            new_zone: None,
            new_band: None,
        };
    };

    let hp_drop = round_n((prev_hp - cur_hp) * hp_scale, 4);
    if hp_drop >= 0.012 || (prev_hp * hp_scale > 0.01 && cur_hp * hp_scale <= 0.002) {
        commit_crater_learning(true);
        match_memory.shots_evaluated += 1;
        match_memory.shots_hit += 1;
        match_memory.consec_zero_dmg_digs = 0;
        match_memory.enemy_healed_streak = 0;
        if hp_drop < 0.045
            && cur_hp > 0.05
            && (last_shot.was_ultimate || last_shot.shells_fired >= 3)
        {
            match_memory.enemy_mitigation_streak += 1;
            match_memory.enemy_mitigation_turns = match_memory.enemy_mitigation_turns.max(2);
            crater_note.push_str("｜🛡 敌方承伤极低（疑似献祭·命高减伤/圣盾/免暴），提升坑杀优先级并防空大");
        } else if hp_drop >= 0.09 {
            match_memory.enemy_mitigation_streak = 0;
            match_memory.enemy_mitigation_turns =
                match_memory.enemy_mitigation_turns.saturating_sub(1);
        } else {
            match_memory.enemy_mitigation_turns =
                match_memory.enemy_mitigation_turns.saturating_sub(1);
        }
        // Confirmed HIT on enemy + zero erosion directly underneath -> indestructible floor proven!
        // Triple-verified (hit + multi-shell + zero floor erosion) -> persist immediately with
        // `confirmations = 2` (cross-match active from Turn 1 on future matches!) and trace the
        // contiguous horizontal bridge/deck span so moving along the same steel bridge stays covered.
        let mut indestr_floor_zone: Option<IndestructibleZone> = None;
        if let Some(floor_pt) = candidate_indestr_floor {
            let (zx, zy, zhw) = last_shot
                .enemy_xy_norm
                .and_then(|en| trace_contiguous_floor_span_norm(cur_det, en))
                .unwrap_or((floor_pt.0, floor_pt.1, 0.062));
            let now_ts = now_unix_secs();
            let zone = IndestructibleZone {
                nx: zx,
                ny: zy,
                radius: 0.062,
                half_w: zhw,
                is_floor: true,
                confirmations: 2,
                last_seen_ts: now_ts,
            };
            if let Some(existing) = match_memory
                .indestructible_zones
                .iter_mut()
                .find(|z| z.overlaps(&zone, 0.03))
            {
                existing.merge_from(&zone, now_ts);
            } else {
                match_memory.indestructible_zones.push(zone.clone());
            }
            if let Some(store) = memory_store {
                if !last_shot.map_fingerprint.is_empty() {
                    store.record_indestructible_zone(&last_shot.map_fingerprint, &zone);
                }
            }
            let span_pct = (zhw * 200.0).min(100.0);
            indestr_floor_zone = Some(zone);
            crater_note = format!(
                "｜🛡 敌方脚下受+2实弹轰击零损毁（确认不可破坏地基，横向覆盖 {span_pct:.0}% 图宽），已跨局永久记档并切回双增伤输出！"
            );
        }
        return ShotEvaluationResult {
            outcome: "hit".to_string(),
            hp_drop: Some(hp_drop),
            summary: format!("🎯 上回合命中确认（敌方血条下降 {:.1}%）{crater_note}", hp_drop * 100.0),
            new_zone: indestr_floor_zone,
            new_band: None,
        };
    }

    if hp_drop <= -0.020 {
        match_memory.consec_zero_dmg_digs = 0;
        match_memory.enemy_healed_streak += 1;
        if match_memory.enemy_healed_streak >= 2 {
            match_memory.enemy_mitigation_turns = match_memory.enemy_mitigation_turns.max(2);
        }
        return ShotEvaluationResult {
            outcome: "enemy_healed".to_string(),
            hp_drop: Some(hp_drop),
            summary: format!(
                "ℹ 敌方上回合血量回升 {:.1}%（疑似加血/吸血），不计入空炮黑名单",
                -hp_drop * 100.0
            ),
            new_zone: None,
            new_band: None,
        };
    }

    if hp_drop < 0.008 {
        match_memory.shots_evaluated += 1;

        // Case A: Dig/breach shot hitting a known obstacle point
        if last_shot.was_dig_shot {
            if let (Some(hp_norm), Some(prev_solid)) =
                (last_shot.hit_point_norm, last_shot.hit_patch_solid_ratio)
            {
                if let Some(cur_solid) = measure_solid_ratio_at_norm(cur_det, hp_norm, 6) {
                    if cur_solid >= 0.42 && cur_solid >= prev_solid - 0.12 {
                        match_memory.consec_zero_dmg_digs = 0;
                        let zone = IndestructibleZone {
                            nx: hp_norm.0,
                            ny: hp_norm.1,
                            radius: 0.058,
                            half_w: 0.0,
                            is_floor: false,
                            confirmations: 1,
                            last_seen_ts: now_unix_secs(),
                        };
                        if !match_memory
                            .indestructible_zones
                            .iter()
                            .any(|z| z.contains_norm(zone.nx, zone.ny, 0.01))
                        {
                            match_memory.indestructible_zones.push(zone.clone());
                        }
                        if let Some(store) = memory_store {
                            if !last_shot.map_fingerprint.is_empty() {
                                store.record_indestructible_zone(&last_shot.map_fingerprint, &zone);
                            }
                        }
                        return ShotEvaluationResult {
                            outcome: "indestructible_detected".to_string(),
                            hp_drop: Some(hp_drop),
                            summary: format!(
                                "🛡 检测到不可破坏障碍物！上回合破障弹撞击点 ({:.2},{:.2}) 掩体几乎未损毁（实心率 {:.2}→{:.2}）且敌方 0 掉血，已标记为无敌区，后续禁止继续傻轰 22，优先绕角或飞行脱困",
                                zone.nx, zone.ny, prev_solid, cur_solid
                            ),
                            new_zone: Some(zone),
                            new_band: None,
                        };
                    }
                }
            }

            let consec = match_memory.consec_zero_dmg_digs + 1;
            match_memory.consec_zero_dmg_digs = consec;
            if consec >= 2 {
                if let Some(self_xy) = last_shot.self_xy_norm {
                    let band = BlockedAngleBand {
                        angle_deg: last_shot.angle_deg,
                        half_width_deg: 6.5,
                        facing_sign: last_shot.facing_sign,
                        self_nx: self_xy.0,
                        self_ny: self_xy.1,
                        misses: consec,
                    };
                    let mut merged = false;
                    for b in &mut match_memory.blocked_angle_bands {
                        if b.matches(
                            band.angle_deg,
                            band.facing_sign,
                            Some(band.self_nx),
                            Some(band.self_ny),
                        ) {
                            b.misses += 1;
                            b.half_width_deg = (b.half_width_deg + 2.0).min(10.0);
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        match_memory.blocked_angle_bands.push(band.clone());
                    }
                    return ShotEvaluationResult {
                        outcome: "dig_ineffective".to_string(),
                        hp_drop: Some(hp_drop),
                        summary: format!(
                            "⚠ 连续 {consec} 回合破障弹（{:.0}°）均造成 0 伤害，疑似过厚/难穿障碍，已暂避 {:.0}°±{:.0}° 角度带以切换绕角或飞行脱困",
                            last_shot.angle_deg, band.angle_deg, band.half_width_deg
                        ),
                        new_zone: None,
                        new_band: Some(band),
                    };
                }
            }
        } else if direct_crater_at_enemy {
            // Case B0: Direct hit crater verified right at enemy's feet yet 0 HP lost!
            // In TNT this proves enemy Sacred Shield (圣盾), Frozen 1st-hit immunity (冰冻破冰0伤),
            // or invulnerability — DO NOT blacklist a valid ballistic angle band!
            match_memory.consec_zero_dmg_digs = 0;
            match_memory.enemy_mitigation_streak += 1;
            match_memory.enemy_mitigation_turns = 2;
            return ShotEvaluationResult {
                outcome: "enemy_shielded_or_frozen".to_string(),
                hp_drop: Some(hp_drop),
                summary: format!(
                    "🛡 敌方脚下已炸出实弹坑但 0 掉血（判定圣盾/冰冻破冰/无敌减伤），保留当前弹道角度不拉黑，下回合优先坑杀（无视护盾与复活）或省大招！{crater_note}"
                ),
                new_zone: None,
                new_band: None,
            };
        } else if let Some(self_xy) = last_shot.self_xy_norm {
            // Case B: Allegedly unobstructed shot yielded 0 damage
            match_memory.consec_zero_dmg_digs = 0;
            let has_ceil = cur_det.terrain_mask.is_some() && detect_overhead_ceiling(cur_det).0;
            let ang_f = last_shot.angle_deg;
            let same_spot_low_misses = match_memory
                .blocked_angle_bands
                .iter()
                .filter(|b| {
                    b.facing_sign == last_shot.facing_sign
                        && b.angle_deg <= 55.0
                        && (b.self_nx - self_xy.0).hypot(b.self_ny - self_xy.1) <= 0.065
                })
                .count();
            let (band_center, band_hw) = if ang_f <= 42.0 && !has_ceil {
                if same_spot_low_misses >= 1 {
                    let hi_ban = (ang_f + 20.0).max(58.0);
                    let lo_ban = (ang_f - 10.0).max(-10.0);
                    (0.5 * (lo_ban + hi_ban), 0.5 * (hi_ban - lo_ban))
                } else {
                    (ang_f + 4.0, 12.0)
                }
            } else if ang_f <= 64.0 && !has_ceil {
                ((ang_f - 1.5).max(10.0), 8.5)
            } else {
                (ang_f, 4.5)
            };
            let band = BlockedAngleBand {
                angle_deg: band_center,
                half_width_deg: band_hw,
                facing_sign: last_shot.facing_sign,
                self_nx: self_xy.0,
                self_ny: self_xy.1,
                misses: 1,
            };
            let mut merged = false;
            for b in &mut match_memory.blocked_angle_bands {
                if b.matches(
                    ang_f,
                    band.facing_sign,
                    Some(band.self_nx),
                    Some(band.self_ny),
                ) {
                    b.misses += 1;
                    if ang_f <= 42.0 && !has_ceil {
                        let lo_b = (b.angle_deg - b.half_width_deg).min(ang_f - 8.0);
                        let hi_b = (b.angle_deg + b.half_width_deg).max((ang_f + 18.0).max(58.0));
                        b.angle_deg = 0.5 * (lo_b + hi_b);
                        b.half_width_deg = (0.5 * (hi_b - lo_b)).min(36.0);
                    } else {
                        b.half_width_deg = (b.half_width_deg + 2.5).min(14.0);
                    }
                    merged = true;
                    break;
                }
            }
            if !merged {
                match_memory.blocked_angle_bands.push(band.clone());
            }
            return ShotEvaluationResult {
                outcome: "invisible_obstacle".to_string(),
                hp_drop: Some(hp_drop),
                summary: format!(
                    "⚠ 上回合 {:.0}° 弹道疑似受隐形障碍/偏差影响造成 0 伤害，本局已暂避该站位 {:.0}°±{:.0}° 角度带",
                    last_shot.angle_deg, band.angle_deg, band.half_width_deg
                ),
                new_zone: None,
                new_band: Some(band),
            };
        }
    }

    ShotEvaluationResult {
        outcome: "unknown".to_string(),
        hp_drop: Some(hp_drop),
        summary: String::new(),
        new_zone: None,
        new_band: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_flight_landing(
    det: &FrameDetection,
    angle_deg: f64,
    force: f64,
    facing_sign: i32,
    flight_params: &PhysicsParams,
    ppu_x: f64,
    ppu_y: f64,
    pit_escape: bool,
    world_takeoff_verified: bool,
) -> Option<(f64, f64, f64)> {
    let mask = det.terrain_mask.as_ref()?;
    let sd = det.self_dot.as_ref()?;
    let (bx1_u, by1_u, bx2_u, by2_u) = det.minimap_bounds?;
    let h = mask.height;
    let w = mask.width;
    let sc = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let bx1 = bx1_u as f64;
    let by1 = by1_u as f64;
    let bx2 = bx2_u as f64;
    let by2 = by2_u as f64;
    let mm_w = (bx2 - bx1).max(1.0);
    let mm_h = (by2 - by1).max(1.0);

    let safe_x1 = bx1 + 0.08 * mm_w;
    let safe_x2 = bx2 - 0.08 * mm_w;
    let safe_y1 = by1 + 0.05 * mm_h;
    let safe_y2 = by2 - 0.08 * mm_h;

    let sx = sd.x;
    let sy = sd.y;
    let start_y_orig = sy - (0.30 * ppu_y).max(3.0);

    let dt = 0.08f64;
    let max_t = 18.0f64;
    let mut prev_t = 0.0f64;
    let mut t = dt;
    let mut climb_solid_streak = 0usize;
    let mut climb_solid_total = 0usize;

    while t <= max_t {
        let (x_u, y_u) = position_at(t, angle_deg, force, 0.0, flight_params, None);
        let mx = sx + (facing_sign as f64) * x_u * ppu_x;
        let my = start_y_orig - y_u * ppu_y;

        if mx < bx1 + 2.0 || mx > bx2 - 2.0 || my > by2 - 2.0 {
            return None;
        }

        if my >= by1 + 1.0 {
            let cx = (mx * sc).round() as isize;
            let cy = (my * sc).round() as isize;
            let mut hit_solid = cx >= 0
                && (cx as usize) < w
                && cy >= 0
                && (cy as usize) < h
                && mask.get(cy as usize, cx as usize);

            if !hit_solid
                && t >= 0.34
                && cx >= 2
                && (cx as usize) + 2 < w
                && cy >= 2
                && (cy as usize) + 2 < h
            {
                let (_, vy_chk) = velocity_at(t, angle_deg, force, 0.0, flight_params);
                if vy_chk >= -0.05 {
                    let mut cnt = 0usize;
                    for dy_i in -1..=1 {
                        for dx_i in -1..=1 {
                            if mask.get((cy + dy_i) as usize, (cx + dx_i) as usize) {
                                cnt += 1;
                            }
                        }
                    }
                    hit_solid = (cnt as f64 / 9.0) >= 0.55;
                }
            }

            if hit_solid {
                // When high-res 1080p main-screen ONNX already verified the near-field takeoff
                // corridor (`24 px..screen edge`) is obstacle-free, safely ignore blurry minimap
                // foot-dot pixels for `t < 0.28s`; without main-screen verification, tighten the
                // blind skip down to `t < 0.16s` to reduce near-field wall collisions.
                let min_ignore_t = if world_takeoff_verified { 0.28 } else { 0.16 };
                if t < min_ignore_t {
                    prev_t = t;
                    t += dt;
                    continue;
                }
                let (_, vy) = velocity_at(t, angle_deg, force, 0.0, flight_params);
                if vy >= -0.05 {
                    let rise_u = (sy - my) / ppu_y.max(1e-3);
                    let horiz_u = (mx - sx).abs() / ppu_x.max(1e-3);
                    if !world_takeoff_verified
                        && pit_escape
                        && angle_deg >= 58.0
                        && vy > 0.15
                        && (0.0..=2.8).contains(&rise_u)
                        && horiz_u <= 2.0
                    {
                        climb_solid_streak += 1;
                        climb_solid_total += 1;
                        if climb_solid_streak <= 2 && climb_solid_total <= 3 {
                            prev_t = t;
                            t += dt;
                            continue;
                        }
                    }
                    return None;
                }

                let mut land_mx = mx;
                let mut land_my = my;
                for sub in 1..=4 {
                    let ts = prev_t + (t - prev_t) * (sub as f64 / 4.0);
                    let (xs, ys) = position_at(ts, angle_deg, force, 0.0, flight_params, None);
                    let msx = sx + (facing_sign as f64) * xs * ppu_x;
                    let msy = start_y_orig - ys * ppu_y;
                    let csx = (msx * sc).round() as isize;
                    let csy = (msy * sc).round() as isize;
                    if csx >= 0
                        && (csx as usize) < w
                        && csy >= 0
                        && (csy as usize) < h
                        && mask.get(csy as usize, csx as usize)
                    {
                        land_mx = msx;
                        land_my = msy;
                        break;
                    }
                }

                if !(safe_x1 <= land_mx
                    && land_mx <= safe_x2
                    && safe_y1 <= land_my
                    && land_my <= safe_y2)
                {
                    return None;
                }

                let dist_u = ((land_mx - sx) / ppu_x.max(1e-3))
                    .hypot((land_my - sy) / ppu_y.max(1e-3));
                if dist_u < 2.2 {
                    return None;
                }

                let lcx = (land_mx * sc).round() as isize;
                let lcy = (land_my * sc).round() as isize;
                if lcx < 0 || lcy < 0 {
                    return None;
                }
                let lcx_u = lcx as usize;
                let lcy_u = lcy as usize;
                let head_h = ((8.0 * sc).round() as usize).max(6);
                if lcy_u < head_h {
                    return None;
                }
                // Headroom check
                let hy1 = lcy_u - head_h;
                let hy2 = lcy_u.saturating_sub(1).max(hy1 + 1);
                let hx1 = lcx_u.saturating_sub(2);
                let hx2 = (lcx_u + 3).min(w);
                let mut h_on = 0usize;
                let mut h_tot = 0usize;
                for y in hy1..hy2 {
                    for x in hx1..hx2 {
                        h_tot += 1;
                        if mask.get(y, x) {
                            h_on += 1;
                        }
                    }
                }
                if h_tot == 0 || (h_on as f64 / h_tot as f64) > 0.18 {
                    return None;
                }

                // Thick ground underneath
                let foot_d = ((8.0 * sc).round() as usize).max(7);
                if lcy_u + foot_d >= h {
                    return None;
                }
                let fx1 = lcx_u.saturating_sub(3);
                let fx2 = (lcx_u + 4).min(w);
                let mut f_on = 0usize;
                let mut f_tot = 0usize;
                for y in lcy_u..(lcy_u + foot_d) {
                    for x in fx1..fx2 {
                        f_tot += 1;
                        if mask.get(y, x) {
                            f_on += 1;
                        }
                    }
                }
                if f_tot == 0 || (f_on as f64 / f_tot as f64) < 0.78 {
                    return None;
                }

                // Wide cliff-free lateral pad check
                let pad_w = ((7.0 * sc).round() as usize).max(6);
                if lcx_u < pad_w + 1 || lcx_u + pad_w >= w.saturating_sub(1) {
                    return None;
                }
                let y_pad_lo = lcy_u.saturating_sub(((5.0 * sc).round() as usize).max(4));
                let y_pad_hi = (lcy_u + ((9.0 * sc).round() as usize).max(7)).min(h);
                if y_pad_hi <= y_pad_lo {
                    return None;
                }
                let mut pad_cols_ok = 0usize;
                let pad_cols_tot = 2 * pad_w + 1;
                for col_x in (lcx_u - pad_w)..=(lcx_u + pad_w) {
                    if (y_pad_lo..y_pad_hi).any(|y| mask.get(y, col_x)) {
                        pad_cols_ok += 1;
                    }
                }
                if (pad_cols_ok as f64 / pad_cols_tot as f64) < 0.92 {
                    return None;
                }

                // Slope flatness guard
                let flank_surface_y = |x_start: usize, x_end: usize| -> Option<f64> {
                    let mut ys = Vec::new();
                    for col_x in x_start..x_end {
                        if let Some(y_hit) = (y_pad_lo..y_pad_hi).find(|&y| mask.get(y, col_x)) {
                            ys.push(y_hit as f64);
                        }
                    }
                    (!ys.is_empty()).then(|| median_f64(&ys))
                };
                let left_y = flank_surface_y(lcx_u - pad_w, lcx_u.min(lcx_u - pad_w + 3))?;
                let right_y = flank_surface_y((lcx_u + 1).max(lcx_u + pad_w - 2), lcx_u + pad_w + 1)?;
                let max_slope_dy = (6.0 * sc).max(5.0);
                if (left_y - right_y).abs() > max_slope_dy {
                    return None;
                }

                let stand_y_orig = land_my - (0.14 * ppu_y).max(1.5);
                return Some((land_mx, stand_y_orig, dist_u));
            } else {
                climb_solid_streak = 0;
            }
        } else {
            climb_solid_streak = 0;
        }
        prev_t = t;
        t += dt;
    }
    None
}

/// Search for a cliff-safe TNT Flight relocation using explicit physically achievable dial takeoff modes
/// fused with optional 1080p main-screen 7-ch ONNX near-field takeoff obstacle & clearance verification.
#[allow(clippy::too_many_arguments)]
pub fn plan_flight_escape_with_world<F>(
    det: &FrameDetection,
    wind_eff: f64,
    modes: &[FlightTakeoffMode],
    req_facing_sign: i32,
    attack_params: &PhysicsParams,
    indestructible_zones: &[IndestructibleZone],
    eval_landing_fn: Option<&F>,
    min_improvement_score: f64,
    pit_escape: bool,
    allow_elev_escape: bool,
    sector_trapped_backward: bool,
    failed_flights: &[FailedFlight],
    world_ctx: Option<&WorldFlightTakeoffContext<'_>>,
) -> Option<FlightEscapePlan>
where
    F: Fn(&FrameDetection, f64, f64, f64, i32) -> (bool, f64, Option<i32>),
{
    plan_flight_escape_with_world_capped(
        det,
        wind_eff,
        modes,
        req_facing_sign,
        attack_params,
        indestructible_zones,
        eval_landing_fn,
        min_improvement_score,
        pit_escape,
        allow_elev_escape,
        sector_trapped_backward,
        failed_flights,
        world_ctx,
        None,
    )
}

/// Same as `plan_flight_escape_with_world` with an optional hard power-bar cap (`Some(49.5)` under `力度制约50`).
#[allow(clippy::too_many_arguments)]
pub fn plan_flight_escape_with_world_capped<F>(
    det: &FrameDetection,
    wind_eff: f64,
    modes: &[FlightTakeoffMode],
    req_facing_sign: i32,
    attack_params: &PhysicsParams,
    indestructible_zones: &[IndestructibleZone],
    eval_landing_fn: Option<&F>,
    min_improvement_score: f64,
    pit_escape: bool,
    allow_elev_escape: bool,
    sector_trapped_backward: bool,
    failed_flights: &[FailedFlight],
    world_ctx: Option<&WorldFlightTakeoffContext<'_>>,
    max_force_cap: Option<f64>,
) -> Option<FlightEscapePlan>
where
    F: Fn(&FrameDetection, f64, f64, f64, i32) -> (bool, f64, Option<i32>),
{
    let sd = det.self_dot.as_ref()?;
    let ed = det.enemy_dot.as_ref()?;
    let bw = det.box_width?;
    if det.terrain_mask.is_none()
        || det.minimap_bounds.is_none()
        || bw <= 15.0
        || modes.is_empty()
    {
        return None;
    }

    let ppu_x = bw / attack_params.units_per_screen.max(1.0);
    let mut ppu_y = ppu_x;
    if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
        if bh > 12.0 && (1.1..=2.6).contains(&va) {
            let cand_y = bh / (attack_params.units_per_screen / va).max(1.0);
            if 0.55 * ppu_x <= cand_y && cand_y <= 1.50 * ppu_x {
                ppu_y = cand_y;
            }
        }
    }

    let flight_params = get_flight_physics_params(attack_params.units_per_screen);
    let ex = ed.x;
    let ey = ed.y;
    let cur_dx = det.dx.unwrap_or_else(|| (ex - sd.x).abs() / ppu_x.max(1e-3));

    const CAND_FORCES: [f64; 10] = [20.0, 26.0, 32.0, 38.0, 44.0, 50.0, 58.0, 66.0, 74.0, 82.0];
    let ang_step = if world_ctx.is_some() {
        2
    } else if pit_escape || sector_trapped_backward {
        3
    } else {
        4
    };
    let ang_cap_hi = if world_ctx.is_some() || pit_escape || sector_trapped_backward {
        85
    } else {
        82
    };

    let mut best_plan: Option<FlightEscapePlan> = None;
    let self_norm_cur = minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds);

    for mode in modes {
        let f_sign = mode.flight_dir_sign;
        if f_sign != -1 && f_sign != 1 {
            continue;
        }
        let ang_lo = mode.world_angle_lo.max(15);
        let ang_hi = mode.world_angle_hi.min(ang_cap_hi);
        if ang_lo > ang_hi {
            continue;
        }
        let mut cand_angles: Vec<i32> = (ang_lo..=ang_hi).step_by(ang_step).collect();
        if cand_angles.last().copied() != Some(ang_hi) {
            cand_angles.push(ang_hi);
        }

        let f_name = if f_sign > 0 { "right" } else { "left" };
        let char_name = if mode.char_facing_sign > 0 {
            "right"
        } else {
            "left"
        };

        for &ang in &cand_angles {
            if let Some(sn) = self_norm_cur {
                let skip_failed = failed_flights.iter().any(|ff| {
                    ff.facing_sign == f_sign
                        && (ff.angle_deg - ang as f64).abs() <= 14.0
                        && (ff.self_nx - sn.0).hypot(ff.self_ny - sn.1) <= 0.08
                });
                if skip_failed {
                    continue;
                }
            }
            let dial_deg = if mode.use_reverse_takeoff {
                180 - ang
            } else {
                ang
            };

            for &force in &CAND_FORCES {
                if let Some(cap) = max_force_cap {
                    if force > cap {
                        continue;
                    }
                }
                // Stage 1: High-res 1080p main-screen near-field obstacle & clearance gate!
                let mut world_clearance_bonus = 0.0f64;
                let mut world_descent_hit_u: Option<f64> = None;
                let mut world_min_clr: Option<f64> = None;
                if let Some(wctx) = world_ctx {
                    let clr = check_world_flight_takeoff_clearance(
                        wctx,
                        ang as f64,
                        force,
                        f_sign,
                        &flight_params,
                    );
                    if !clr.takeoff_clear {
                        continue;
                    }
                    world_descent_hit_u = clr.in_screen_descent_hit_u;
                    world_min_clr = Some(round_n(clr.min_clearance_grid_px, 2));
                    world_clearance_bonus = (clr.min_clearance_grid_px.min(6.0) * 1.25)
                        + if clr.exited_top_sky { 1.5 } else { 0.0 };
                }

                // Stage 2: Full-map minimap trajectory + landing pad & headroom verification
                let Some((lx, ly, fly_dist_u)) = trace_flight_landing(
                    det,
                    ang as f64,
                    force,
                    f_sign,
                    &flight_params,
                    ppu_x,
                    ppu_y,
                    pit_escape || sector_trapped_backward,
                    world_ctx.is_some(),
                ) else {
                    continue;
                };

                // Dual-scale cross-check: reject if a foreground obstacle on the main screen
                // intercepted the descending arc noticeably short of the minimap's intended landing pad!
                if let Some(wh_u) = world_descent_hit_u {
                    if wh_u + 1.2 < fly_dist_u {
                        continue;
                    }
                }

                let new_dx_px = ex - lx;
                let new_dx = new_dx_px.abs() / ppu_x.max(1e-3);
                let new_dy = (ly - ey) / ppu_y.max(1e-3);
                let climb_u = (sd.y - ly) / ppu_y.max(1e-3);
                if new_dx < 1.6 {
                    continue;
                }
                let Some(land_norm) = minimap_point_to_norm(Some((lx, ly)), det.minimap_bounds)
                else {
                    continue;
                };
                if indestructible_zones
                    .iter()
                    .any(|z| !z.is_floor && z.contains_norm(land_norm.0, land_norm.1, 0.01))
                {
                    continue;
                }

                let new_facing_sign = if new_dx_px >= 0.0 { 1 } else { -1 };
                let new_wind_eff = if new_facing_sign == req_facing_sign {
                    wind_eff
                } else {
                    -wind_eff
                };

                let mut det_land = det.clone();
                det_land.self_dot = Some(DotCandidate {
                    x: lx,
                    y: ly,
                    score: 10.0,
                    ring_ratio: 1.0,
                });
                det_land.dx = Some(new_dx);
                det_land.dy = Some(new_dy);
                det_land.facing = Some(new_facing_sign);

                let (unlocks_clean, attack_quality, post_ang) =
                    if let Some(eval_fn) = eval_landing_fn {
                        let (uc, aq, pa) =
                            eval_fn(&det_land, new_dx, new_dy, new_wind_eff, new_facing_sign);
                        let ok_trapped_flat = sector_trapped_backward && aq >= 14.0;
                        if !uc
                            && !ok_trapped_flat
                            && !(allow_elev_escape && climb_u >= 2.2 && aq >= 16.0)
                        {
                            continue;
                        }
                        (uc, aq, pa)
                    } else {
                        (
                            false,
                            ((cur_dx - new_dx) * 2.5).max(0.0) + (climb_u * 2.0).max(0.0),
                            None,
                        )
                    };

                if f_sign != req_facing_sign && !unlocks_clean {
                    let ok_away = if sector_trapped_backward {
                        new_dx <= cur_dx + 6.5
                    } else {
                        allow_elev_escape && climb_u >= 2.5 && new_dx <= cur_dx + 3.0
                    };
                    if !ok_away {
                        continue;
                    }
                }

                // Evaluate landing-pad structural foundation so we prefer thick/grounded (or proven
                // indestructible!) platforms and NEVER escape from one crumbling thin bridge onto
                // another destructible thin void crust!
                let land_indestr_floor = crate::pit_strategy::is_floor_indestructible_at_norm(
                    Some(land_norm),
                    indestructible_zones,
                );
                let land_found =
                    analyze_terrain_foundation(det, (lx, ly), attack_params.units_per_screen);
                let mut foundation_bonus = 0.0f64;
                if land_indestr_floor {
                    // Indestructible steel/stone floor cannot be pit-dropped beneath our feet!
                    foundation_bonus += if pit_escape { 22.0 } else { 12.0 };
                    if land_found
                        .as_ref()
                        .is_some_and(|lf| lf.cliff_edge_dist_u <= 0.45)
                    {
                        foundation_bonus -= 12.0;
                    }
                } else if let Some(ref lf) = land_found {
                    if lf.true_void_to_bottom && lf.floor_thickness_u < 1.55 {
                        if pit_escape || allow_elev_escape {
                            continue;
                        }
                        foundation_bonus -= 22.0;
                    } else if lf.grounded_to_bottom {
                        foundation_bonus += if pit_escape { 26.0 } else { 14.0 };
                    } else if !lf.true_void_to_bottom && lf.floor_thickness_u >= 2.2 {
                        foundation_bonus += 10.0;
                    }
                    if lf.cliff_edge_dist_u <= 0.55 {
                        foundation_bonus -= 14.0;
                    }
                }

                let mut score =
                    attack_quality + (climb_u * 1.8).max(0.0) + world_clearance_bonus + foundation_bonus;
                if unlocks_clean {
                    score += 40.0;
                } else if sector_trapped_backward {
                    score += 10.0;
                }
                if f_sign == req_facing_sign {
                    score += 5.0;
                }
                if (3.5..=14.0).contains(&new_dx) {
                    score += 6.0;
                }
                score -= 0.08 * (force - 60.0).max(0.0);
                score -= 0.15 * (fly_dist_u - 16.0).max(0.0);

                if score >= min_improvement_score
                    && best_plan.as_ref().is_none_or(|b| score > b.score)
                {
                    let world_tag = if world_ctx.is_some() {
                        "·主画面近场核验通过"
                    } else {
                        ""
                    };
                    let reason = if unlocks_clean {
                        if mode.use_reverse_takeoff {
                            format!("反身起飞落地解锁无障碍直击{world_tag}")
                        } else {
                            format!("落地解锁无障碍直击{world_tag}")
                        }
                    } else if sector_trapped_backward {
                        if mode.use_reverse_takeoff {
                            format!("反身起飞脱离超90°陡坡死角{world_tag}")
                        } else {
                            format!("飞行脱离超90°陡坡死角{world_tag}")
                        }
                    } else {
                        format!("深坑爬高 +{climb_u:.1}距脱困{world_tag}")
                    };
                    best_plan = Some(FlightEscapePlan {
                        target_facing: f_name.to_string(),
                        char_facing: char_name.to_string(),
                        target_angle_deg: ang,
                        target_dial_deg: dial_deg,
                        use_reverse_takeoff: mode.use_reverse_takeoff,
                        target_force: round_n(force, 1),
                        land_xy_orig: (round_n(lx, 1), round_n(ly, 1)),
                        land_xy_norm: land_norm,
                        unlocks_clean_attack: unlocks_clean,
                        post_land_angle_deg: post_ang,
                        world_verified: world_ctx.is_some(),
                        world_clearance_grid_px: world_min_clr,
                        score: round_n(score, 2),
                        reason,
                    });
                }
            }
        }
    }

    best_plan
}

/// Backward-compatible wrapper calling `plan_flight_escape_with_world` without main-screen context.
#[allow(clippy::too_many_arguments)]
pub fn plan_flight_escape_with_modes<F>(
    det: &FrameDetection,
    wind_eff: f64,
    modes: &[FlightTakeoffMode],
    req_facing_sign: i32,
    attack_params: &PhysicsParams,
    indestructible_zones: &[IndestructibleZone],
    eval_landing_fn: Option<&F>,
    min_improvement_score: f64,
    pit_escape: bool,
    allow_elev_escape: bool,
    sector_trapped_backward: bool,
    failed_flights: &[FailedFlight],
) -> Option<FlightEscapePlan>
where
    F: Fn(&FrameDetection, f64, f64, f64, i32) -> (bool, f64, Option<i32>),
{
    plan_flight_escape_with_world(
        det,
        wind_eff,
        modes,
        req_facing_sign,
        attack_params,
        indestructible_zones,
        eval_landing_fn,
        min_improvement_score,
        pit_escape,
        allow_elev_escape,
        sector_trapped_backward,
        failed_flights,
        None,
    )
}

/// Search for a cliff-safe TNT Flight relocation that escapes an indestructible/trapped spot.
#[allow(clippy::too_many_arguments)]
pub fn plan_flight_escape<F>(
    det: &FrameDetection,
    wind_eff: f64,
    a_lo: i32,
    a_hi: i32,
    req_facing_sign: i32,
    attack_params: &PhysicsParams,
    indestructible_zones: &[IndestructibleZone],
    eval_landing_fn: Option<&F>,
    min_improvement_score: f64,
    pit_escape: bool,
    allow_elev_escape: bool,
    failed_flights: &[FailedFlight],
) -> Option<FlightEscapePlan>
where
    F: Fn(&FrameDetection, f64, f64, f64, i32) -> (bool, f64, Option<i32>),
{
    let modes = [
        FlightTakeoffMode {
            char_facing_sign: req_facing_sign,
            flight_dir_sign: req_facing_sign,
            world_angle_lo: a_lo,
            world_angle_hi: a_hi,
            use_reverse_takeoff: false,
        },
        FlightTakeoffMode {
            char_facing_sign: -req_facing_sign,
            flight_dir_sign: -req_facing_sign,
            world_angle_lo: a_lo,
            world_angle_hi: a_hi,
            use_reverse_takeoff: false,
        },
    ];
    plan_flight_escape_with_modes(
        det,
        wind_eff,
        &modes,
        req_facing_sign,
        attack_params,
        indestructible_zones,
        eval_landing_fn,
        min_improvement_score,
        pit_escape,
        allow_elev_escape,
        false,
        failed_flights,
    )
}
