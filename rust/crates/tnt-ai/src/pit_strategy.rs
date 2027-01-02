//! Terrain-void tactical engine: online weapon crater size/shape profiling,
//! enemy pit-drop feasibility vs damage-boost prop selection, indestructible-floor
//! protection, and self void-fall survival risk assessment.

use serde::{Deserialize, Serialize};
use tnt_vision::{
    connected_components, FrameDetection, Mask2D, TerrainFoundationAnalysis,
};

use crate::memory::{minimap_point_to_norm, IndestructibleZone};

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Persisted & online-calibrated crater signature of the currently equipped weapon
/// (measured in physical screen units, where 12.0 units = 1 full 5:3 gameplay screen).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeaponCraterProfile {
    /// Typical vertical crater depth carved by 1 normal shell (units; standard ≈ 0.68).
    #[serde(default = "default_depth_per_shell")]
    pub depth_per_shell_u: f64,
    /// Typical horizontal crater width carved by 1 normal shell (units; standard ≈ 0.92).
    #[serde(default = "default_width_per_shell")]
    pub width_per_shell_u: f64,
    /// Number of real combat craters observed online.
    #[serde(default)]
    pub observations: u32,
    /// Consecutive shots diverging sharply from prior (triggers fast recalibration after weapon swap).
    #[serde(default)]
    pub mismatch_streak: u32,
    /// Direction of consecutive outliers (`+1` deeper, `-1` shallower, `0` neutral) so alternating noise never resets.
    #[serde(default)]
    pub mismatch_dir: i8,
}

fn default_depth_per_shell() -> f64 {
    0.68
}
fn default_width_per_shell() -> f64 {
    0.92
}

impl Default for WeaponCraterProfile {
    fn default() -> Self {
        Self {
            depth_per_shell_u: default_depth_per_shell(),
            width_per_shell_u: default_width_per_shell(),
            observations: 0,
            mismatch_streak: 0,
            mismatch_dir: 0,
        }
    }
}

impl WeaponCraterProfile {
    /// Resolve the active crater profile from the user's configured mode (`"auto"`, `"heavy_dig"`,
    /// `"balanced"`, `"light_dps"`) combined with online-learned measurements.
    pub fn resolve_for_mode(mode: &str, learned: &WeaponCraterProfile) -> Self {
        match mode.trim().to_ascii_lowercase().as_str() {
            "heavy_dig" => {
                if learned.observations >= 3 {
                    Self {
                        depth_per_shell_u: round_n(
                            (0.55 * 1.05 + 0.45 * learned.depth_per_shell_u).clamp(0.60, 1.55),
                            3,
                        ),
                        width_per_shell_u: round_n(
                            (0.55 * 1.25 + 0.45 * learned.width_per_shell_u).clamp(0.70, 1.90),
                            3,
                        ),
                        observations: learned.observations,
                        mismatch_streak: 0,
                        mismatch_dir: 0,
                    }
                } else {
                    Self {
                        depth_per_shell_u: 1.05,
                        width_per_shell_u: 1.25,
                        observations: learned.observations,
                        mismatch_streak: 0,
                        mismatch_dir: 0,
                    }
                }
            }
            "balanced" => Self {
                depth_per_shell_u: 0.68,
                width_per_shell_u: 0.92,
                observations: learned.observations,
                mismatch_streak: 0,
                mismatch_dir: 0,
            },
            "light_dps" => Self {
                depth_per_shell_u: 0.28,
                width_per_shell_u: 0.45,
                observations: learned.observations,
                mismatch_streak: 0,
                mismatch_dir: 0,
            },
            _ => {
                // "auto" (default): start balanced, seamlessly converge to exact online measurements
                Self {
                    depth_per_shell_u: learned.depth_per_shell_u.clamp(0.18, 1.60),
                    width_per_shell_u: learned.width_per_shell_u.clamp(0.25, 2.00),
                    observations: learned.observations,
                    mismatch_streak: learned.mismatch_streak,
                    mismatch_dir: learned.mismatch_dir,
                }
            }
        }
    }

    /// Human-readable crater shape & digging power label for combat logs.
    pub fn shape_tag(&self) -> &'static str {
        if self.depth_per_shell_u >= 0.90 {
            "深大坑重挖"
        } else if self.depth_per_shell_u <= 0.38 {
            "浅小坑输出"
        } else {
            let aspect = self.depth_per_shell_u / self.width_per_shell_u.max(0.15);
            if aspect >= 0.92 {
                "深窄钻坑"
            } else if aspect <= 0.65 {
                "宽浅削边"
            } else {
                "均衡中坑"
            }
        }
    }

    /// Estimate vertical terrain breach depth carved by `shells` shells arriving at `impact_angle_deg`.
    /// Steep vertical lobs (`>= 62°`) stack shells vertically; glancing flat shots lose vertical depth.
    pub fn breach_depth_u(&self, shells: u32, impact_angle_deg: f64) -> f64 {
        let s = shells.max(1) as f64;
        let ang = impact_angle_deg.abs().clamp(10.0, 90.0);
        let angle_eff = if ang >= 55.0 {
            1.0 + 0.14 * ((ang - 55.0) / 30.0).clamp(0.0, 1.0)
        } else {
            0.74 + 0.26 * ((ang - 15.0) / 40.0).clamp(0.0, 1.0)
        };
        // Stacked shells exhibit sub-linear vertical penetration (1 -> 1.0x, 3 -> 2.06x, 5 -> 2.89x, 9 -> 3.30x)
        let stack_mul = if shells >= 9 {
            3.30
        } else {
            s.powf(0.66)
        };
        self.depth_per_shell_u * stack_mul * angle_eff
    }

    /// Update the online weapon crater estimate from one real measured crater `(depth_u, width_u)`
    /// produced by `shells_fired` shells. Automatically fast-adapts when the user swaps weapons!
    pub fn observe_crater(&mut self, eroded_depth_u: f64, eroded_width_u: f64, shells_fired: u32) {
        if eroded_depth_u < 0.08 || eroded_width_u < 0.10 {
            return;
        }
        let s = shells_fired.max(1) as f64;
        let depth_norm = (eroded_depth_u / if shells_fired >= 9 { 3.30 } else { s.powf(0.66) })
            .clamp(0.18, 1.60);
        let width_norm = (eroded_width_u / s.powf(0.32)).clamp(0.25, 2.00);

        if self.observations == 0 {
            self.depth_per_shell_u = round_n(0.45 * self.depth_per_shell_u + 0.55 * depth_norm, 3);
            self.width_per_shell_u = round_n(0.45 * self.width_per_shell_u + 0.55 * width_norm, 3);
            self.observations = 1;
            self.mismatch_streak = 0;
            self.mismatch_dir = 0;
            return;
        }

        let signed_diff = depth_norm - self.depth_per_shell_u;
        let rel_diff = signed_diff.abs() / self.depth_per_shell_u.max(0.20);
        let cur_dir: i8 = if signed_diff >= 0.0 { 1 } else { -1 };
        if rel_diff >= 0.45 {
            if self.mismatch_dir == cur_dir {
                self.mismatch_streak = self.mismatch_streak.saturating_add(1);
            } else {
                self.mismatch_dir = cur_dir;
                self.mismatch_streak = 1;
            }
        } else {
            self.mismatch_streak = 0;
            self.mismatch_dir = 0;
        }

        let fast_swap = self.mismatch_streak >= 2;
        let alpha = if fast_swap {
            // Two consecutive strong deviations in the SAME direction -> user swapped weapon!
            self.mismatch_streak = 0;
            self.mismatch_dir = 0;
            0.72
        } else if self.observations < 3 {
            0.45
        } else if self.observations < 6 {
            0.24
        } else {
            0.16
        };

        let mut next_d = (1.0 - alpha) * self.depth_per_shell_u + alpha * depth_norm;
        let mut next_w = (1.0 - alpha) * self.width_per_shell_u + alpha * width_norm;
        if !fast_swap && self.observations >= 4 {
            // Bound single-frame minimap/ONNX jitter so normal play stays rock-steady
            next_d = self.depth_per_shell_u + (next_d - self.depth_per_shell_u).clamp(-0.14, 0.14);
            next_w = self.width_per_shell_u + (next_w - self.width_per_shell_u).clamp(-0.18, 0.18);
        }
        self.depth_per_shell_u = round_n(next_d.clamp(0.18, 1.60), 3);
        self.width_per_shell_u = round_n(next_w.clamp(0.25, 2.00), 3);
        self.observations = self.observations.saturating_add(1);
    }
}

/// Effective shell count fired given the turn's prop sequence (`+2连发`, `×3三叉`).
pub fn estimate_shells_fired(props_used: &[String], ultimate_used: bool) -> u32 {
    if ultimate_used {
        return 3;
    }
    let extra_cnt = props_used.iter().filter(|p| p.contains("+2")).count() as u32;
    let has_trident = props_used
        .iter()
        .any(|p| p.contains("三叉") || p.contains("×3"));
    (1 + 2 * extra_cnt) * if has_trident { 3 } else { 1 }
}

/// Check whether the terrain directly beneath a normalized minimap point `(nx, ny)` is already
/// confirmed indestructible in `indestructible_zones`.
pub fn is_floor_indestructible_at_norm(
    pt_norm: Option<(f64, f64)>,
    indestructible_zones: &[IndestructibleZone],
) -> bool {
    let Some((nx, ny)) = pt_norm else {
        return false;
    };
    indestructible_zones
        .iter()
        .any(|z| z.contains_norm(nx, (ny + 0.025).min(1.0), 0.015) || z.contains_norm(nx, ny, 0.012))
}

/// Measure actual carved terrain crater `(eroded_depth_u, eroded_width_u, eroded_area_u2)`
/// between `prev_mask` (captured before fire) and `cur_det.terrain_mask` around `impact_norm`.
pub fn measure_crater_between_masks(
    prev_mask: &Mask2D,
    prev_bounds: (usize, usize, usize, usize),
    prev_scale: f64,
    cur_det: &FrameDetection,
    impact_norm: (f64, f64),
    units_per_screen: f64,
) -> Option<(f64, f64, f64)> {
    let cur_mask = cur_det.terrain_mask.as_ref()?;
    let cur_bounds = cur_det.minimap_bounds?;
    let bw = cur_det.box_width.filter(|&w| w > 15.0)?;
    let cur_sc = if cur_det.terrain_scale > 0.0 {
        cur_det.terrain_scale
    } else {
        1.0
    };
    if prev_mask.height != cur_mask.height
        || prev_mask.width != cur_mask.width
        || (prev_scale - cur_sc).abs() > 0.12
        || prev_bounds.0.abs_diff(cur_bounds.0) > 4
        || prev_bounds.2.abs_diff(cur_bounds.2) > 4
    {
        return None;
    }

    let ups = units_per_screen.max(1.0);
    let ppu_x = (bw / ups) * cur_sc;
    let mut ppu_y = ppu_x;
    if let (Some(bh), Some(va)) = (cur_det.box_height, cur_det.viewport_aspect) {
        if bh > 12.0 && (1.1..=2.6).contains(&va) {
            let cy = (bh / (ups / va).max(1.0)) * cur_sc;
            if 0.55 * ppu_x <= cy && cy <= 1.50 * ppu_x {
                ppu_y = cy;
            }
        }
    }
    if ppu_x < 2.0 || ppu_y < 2.0 {
        return None;
    }

    let (bx1, by1, bx2, by2) = cur_bounds;
    let mm_w = (bx2.saturating_sub(bx1) as f64).max(1.0);
    let mm_h = (by2.saturating_sub(by1) as f64).max(1.0);
    let cx = ((bx1 as f64 + impact_norm.0 * mm_w) * cur_sc).round() as isize;
    let cy = ((by1 as f64 + impact_norm.1 * mm_h) * cur_sc).round() as isize;
    let rx = (2.1 * ppu_x).round().max(5.0) as isize;
    let ry = (2.2 * ppu_y).round().max(5.0) as isize;

    let x0 = (cx - rx).max(0) as usize;
    let x1 = (cx + rx + 1).min(cur_mask.width as isize) as usize;
    let y0 = (cy - ry).max(0) as usize;
    let y1 = (cy + ry + 1).min(cur_mask.height as isize) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return None;
    }

    let rw = x1 - x0;
    let rh = y1 - y0;
    let mut diff_roi = Mask2D::zeros(rh, rw);
    let mut total_eroded = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            if prev_mask.get(y, x) && !cur_mask.get(y, x) {
                diff_roi.set(y - y0, x - x0, true);
                total_eroded += 1;
            }
        }
    }
    if total_eroded < 3 {
        return Some((0.0, 0.0, 0.0));
    }

    // Isolate the dominant connected crater component nearest the impact point (rejects distant noise)
    let comps = connected_components(&diff_roi);
    let local_cx = (cx as f64 - x0 as f64).clamp(0.0, rw as f64);
    let local_cy = (cy as f64 - y0 as f64).clamp(0.0, rh as f64);
    let best = comps
        .into_iter()
        .filter(|c| c.xs.len() >= 3)
        .max_by(|a, b| {
            let da = ((0.5 * (a.x1 + a.x2) as f64 - local_cx)
                .hypot(0.5 * (a.y1 + a.y2) as f64 - local_cy))
                / ppu_x.max(1.0);
            let db = ((0.5 * (b.x1 + b.x2) as f64 - local_cx)
                .hypot(0.5 * (b.y1 + b.y2) as f64 - local_cy))
                / ppu_x.max(1.0);
            let sa = a.xs.len() as f64 / (1.0 + 0.65 * da);
            let sb = b.xs.len() as f64 / (1.0 + 0.65 * db);
            sa.total_cmp(&sb)
        })?;

    let depth_u = (best.y2 - best.y1 + 1) as f64 / ppu_y;
    let width_u = (best.x2 - best.x1 + 1) as f64 / ppu_x;
    let area_u2 = best.xs.len() as f64 / (ppu_x * ppu_y);
    Some((round_n(depth_u, 3), round_n(width_u, 3), round_n(area_u2, 3)))
}

/// Classification of enemy pit-drop kill feasibility on the current map & weapon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PitDropTier {
    /// Cannot drop enemy into void (grounded floor, indestructible floor, or crater too weak).
    NotFeasible,
    /// Punching through over 2 consecutive turns is faster than HP trading against high-HP enemy.
    TwoTurnSetup,
    /// Can drop enemy straight into the void in THIS single turn!
    InstantKill1Turn,
}

/// Complete tactical decision governing prop selection (`双增伤` vs `+2` / `+2+2` / `+2+×3`)
/// and high-angle vertical drill bias.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacticalAttackDecision {
    pub pit_tier: PitDropTier,
    pub prop_queue: Vec<String>,
    /// True when aiming for a pit-drop kill -> prefers steep vertical impact angles (`>= 62°`)!
    pub prefer_high_lob_drill: bool,
    /// True when this shot specifically targets pit-dropping the enemy (triggers indestructible-floor monitoring!).
    pub is_pit_drop_attempt: bool,
    /// True when enemy shows strong shield/mitigation/reflection and pit-drop is unavailable -> hold Ultimate/all-in burst.
    #[serde(default)]
    pub hold_heavy_burst_for_mitigation: bool,
    pub reason: String,
}

/// Decide optimal prop combo (`双增伤` vs `+2+增伤` vs `+2+2` vs `+2+×3`) from enemy foundation,
/// indestructible-floor memory, current weapon crater capability, enemy HP, and obstacle state.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_tactical_attack_decision(
    enemy_foundation: Option<&TerrainFoundationAnalysis>,
    enemy_floor_indestructible: bool,
    crater: &WeaponCraterProfile,
    enemy_hp_ratio: Option<f64>,
    dx: f64,
    planned_angle_deg: i32,
    path_blocked: bool,
    obstacle_thickness_units: f64,
    thick_obstacle_units: f64,
    holding_ult_for_obstacle: bool,
) -> TacticalAttackDecision {
    evaluate_tactical_attack_decision_with_buffs(
        enemy_foundation,
        enemy_floor_indestructible,
        crater,
        enemy_hp_ratio,
        dx,
        planned_angle_deg,
        path_blocked,
        obstacle_thickness_units,
        thick_obstacle_units,
        holding_ult_for_obstacle,
        false,
    )
}

/// Full tactical attack evaluator factoring enemy active shield/mitigation/sustain/revive states
/// (in TNT, void pit-drop bypasses Sacred Shield, -70% DR, Bird Feather, Luna Revive, and Thorns reflection!).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_tactical_attack_decision_with_buffs(
    enemy_foundation: Option<&TerrainFoundationAnalysis>,
    enemy_floor_indestructible: bool,
    crater: &WeaponCraterProfile,
    enemy_hp_ratio: Option<f64>,
    dx: f64,
    planned_angle_deg: i32,
    path_blocked: bool,
    obstacle_thickness_units: f64,
    thick_obstacle_units: f64,
    holding_ult_for_obstacle: bool,
    enemy_high_mitigation: bool,
) -> TacticalAttackDecision {
    // 1. Path blocked by destructible obstacle -> breach wall first!
    if path_blocked {
        let is_thick = holding_ult_for_obstacle || obstacle_thickness_units >= thick_obstacle_units;
        if is_thick {
            return TacticalAttackDecision {
                pit_tier: PitDropTier::NotFeasible,
                prop_queue: vec![
                    "extra_shots".into(),
                    "extra_shots".into(),
                    "damage_boost".into(),
                    "damage_boost".into(),
                ],
                prefer_high_lob_drill: false,
                is_pit_drop_attempt: false,
                hold_heavy_burst_for_mitigation: false,
                reason: format!("弹道受厚障阻挡（厚 {obstacle_thickness_units:.2} 距）→ 双+2 强穿破障"),
            };
        }
        return TacticalAttackDecision {
            pit_tier: PitDropTier::NotFeasible,
            prop_queue: vec![
                "extra_shots".into(),
                "damage_boost".into(),
                "extra_shots".into(),
                "damage_boost".into(),
            ],
            prefer_high_lob_drill: false,
            is_pit_drop_attempt: false,
            hold_heavy_burst_for_mitigation: false,
            reason: format!("弹道受薄障阻挡（厚 {obstacle_thickness_units:.2} 距）→ +2+增伤 穿障"),
        };
    }

    // 2. Clean unobstructed shot: evaluate enemy pit-drop feasibility vs HP DPS!
    let Some(ef) = enemy_foundation else {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::NotFeasible,
            prop_queue: if enemy_high_mitigation {
                vec!["damage_boost".into()]
            } else {
                vec!["damage_boost".into(), "damage_boost".into()]
            },
            prefer_high_lob_drill: false,
            is_pit_drop_attempt: false,
            hold_heavy_burst_for_mitigation: enemy_high_mitigation,
            reason: if enemy_high_mitigation {
                "🛡 敌方疑似高减伤/圣盾且无地基数据 → 暂留满怒必杀，轻试探破盾".to_string()
            } else {
                "无敌方地基数据 → 默认双增伤打血".to_string()
            },
        };
    };

    if enemy_floor_indestructible {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::NotFeasible,
            prop_queue: if enemy_high_mitigation {
                vec!["damage_boost".into()]
            } else {
                vec!["damage_boost".into(), "damage_boost".into()]
            },
            prefer_high_lob_drill: false,
            is_pit_drop_attempt: false,
            hold_heavy_burst_for_mitigation: enemy_high_mitigation,
            reason: if enemy_high_mitigation {
                "🛡 敌方不可破坏地基且疑似高减伤/圣盾 → 保留满怒大招避免撞盾，单增伤稳打消耗".to_string()
            } else {
                "🛡 敌方脚下地形已标记不可破坏 → 禁止盲目+2挖坑，改用双增伤强杀".to_string()
            },
        };
    }

    // Guard against unsegmented thin platforms (`floor_thickness_u < 0.18`) or shallow grounded
    // minimap bottom borders (`void_drop_u < 1.55`) masquerading as open void chasms!
    let valid_void_floor = ef.floor_thickness_u >= 0.18 && ef.void_drop_u >= 1.55;
    let on_void_cliff = ef.floor_thickness_u >= 0.18
        && ef.cliff_edge_dist_u <= (crater.width_per_shell_u * 0.95).clamp(0.40, 1.20);
    if !(ef.true_void_to_bottom && valid_void_floor) && !on_void_cliff {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::NotFeasible,
            prop_queue: if enemy_high_mitigation {
                vec!["damage_boost".into()]
            } else {
                vec!["damage_boost".into(), "damage_boost".into()]
            },
            prefer_high_lob_drill: false,
            is_pit_drop_attempt: false,
            hold_heavy_burst_for_mitigation: enemy_high_mitigation,
            reason: if enemy_high_mitigation {
                "🛡 敌方有厚地基且疑似高减伤/圣盾/冰冻 → 暂留必杀与双增伤防打盾亏伤害，单增伤消耗".to_string()
            } else if ef.has_lower_shelf {
                "敌方下方存在下层接盘平台（挖穿不会掉出图）→ 双增伤打血".to_string()
            } else {
                format!(
                    "敌方站在厚实落地地基（厚 {:.2} 距无底空）→ 双增伤打血",
                    ef.floor_thickness_u
                )
            },
        };
    }

    // Low-HP enemy (<= 30%): 1-turn clean double damage_boost kills reliably UNLESS enemy has strong
    // shield/mitigation/revive (void pit-drop bypasses Bird Feather, Luna Revive, Sacred Shield & -70% DR!).
    if !enemy_high_mitigation && enemy_hp_ratio.is_some_and(|hp| hp <= 0.30) {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::NotFeasible,
            prop_queue: vec!["damage_boost".into(), "damage_boost".into()],
            prefer_high_lob_drill: false,
            is_pit_drop_attempt: false,
            hold_heavy_burst_for_mitigation: false,
            reason: format!(
                "敌方残血 ({:.0}%)，直接双增伤收割比挖坑更稳",
                enemy_hp_ratio.unwrap_or(0.0) * 100.0
            ),
        };
    }

    // Compute weapon-specific vertical breach depth at the planned impact angle
    let ang_eval = (planned_angle_deg.abs().max(52)) as f64;
    let d3 = crater.breach_depth_u(3, ang_eval); // single +2 (3 shells)
    let d5 = crater.breach_depth_u(5, ang_eval); // double +2+2 (5 shells)
    let d9 = crater.breach_depth_u(9, ang_eval); // +2 + trident (9 wide shells)

    // Cliff-edge shave bonus: enemy perched near a void cliff drops with ~32% less vertical digging
    let cliff_factor = if ef.cliff_edge_dist_u <= crater.width_per_shell_u * 1.15 {
        0.68
    } else if ef.in_narrow_shaft {
        0.85
    } else {
        1.0
    };
    let eff_floor_u = ef.floor_thickness_u * cliff_factor;
    let shape_lbl = crater.shape_tag();

    // Case A: 1-Turn Instant Void Drop-Kill!
    if eff_floor_u <= d3 * 0.88 {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::InstantKill1Turn,
            prop_queue: vec![
                "extra_shots".into(),
                "damage_boost".into(),
                "extra_shots".into(),
                "damage_boost".into(),
            ],
            prefer_high_lob_drill: true,
            is_pit_drop_attempt: true,
            hold_heavy_burst_for_mitigation: false,
            reason: format!(
                "🕳 1回合秒坑机会！敌方薄地悬空（厚 {:.2} 距/底空 {:.1} 距），当前武器[{shape_lbl}] 单+2可掘 {:.2} 距 → +2+增伤 稳坑秒杀（无视护盾/复活）",
                ef.floor_thickness_u, ef.void_drop_u, d3
            ),
        };
    }

    let trident_accurate = dx <= 8.5 || planned_angle_deg >= 64;
    let is_wide_shallow_weapon =
        (crater.width_per_shell_u / crater.depth_per_shell_u.max(0.15)) >= 1.55;
    let wide_shave_preferred =
        ef.cliff_edge_dist_u <= 0.90 || (is_wide_shallow_weapon && eff_floor_u <= d9 * 0.72);
    if trident_accurate && wide_shave_preferred && eff_floor_u <= d9 * 0.92 {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::InstantKill1Turn,
            prop_queue: vec![
                "extra_shots".into(),
                "trident".into(),
                "extra_shots".into(),
                "damage_boost".into(),
            ],
            prefer_high_lob_drill: true,
            is_pit_drop_attempt: true,
            hold_heavy_burst_for_mitigation: false,
            reason: format!(
                "🕳 1回合广域削崖秒坑！敌方濒临空底崖边（厚 {:.2} 距/距崖 {:.2} 距），[{shape_lbl}] → +2+×3 撕碎落脚点（无视护盾/复活）",
                ef.floor_thickness_u, ef.cliff_edge_dist_u
            ),
        };
    }

    if eff_floor_u <= d5 * 0.95 {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::InstantKill1Turn,
            prop_queue: vec![
                "extra_shots".into(),
                "extra_shots".into(),
                "damage_boost".into(),
                "damage_boost".into(),
            ],
            prefer_high_lob_drill: true,
            is_pit_drop_attempt: true,
            hold_heavy_burst_for_mitigation: false,
            reason: format!(
                "🕳 1回合秒坑机会！敌方悬空地基（厚 {:.2} 距/底空 {:.1} 距），[{shape_lbl}] 双+2可掘 {:.2} 距 → 双+2 垂直贯通直接坑杀（无视护盾/复活）",
                ef.floor_thickness_u, ef.void_drop_u, d5
            ),
        };
    }

    // Case B: 2-Turn Pit-Drop Setup against high-HP or shielded/mitigated/sustain enemy
    let two_turn_mult = if enemy_high_mitigation { 1.75 } else { 1.55 };
    let two_turn_hp_min = if enemy_high_mitigation { 0.32 } else { 0.50 };
    if ef.true_void_to_bottom
        && crater.depth_per_shell_u >= 0.45
        && eff_floor_u <= d5 * two_turn_mult
        && enemy_hp_ratio.is_none_or(|hp| hp >= two_turn_hp_min)
    {
        return TacticalAttackDecision {
            pit_tier: PitDropTier::TwoTurnSetup,
            prop_queue: vec![
                "extra_shots".into(),
                "extra_shots".into(),
                "damage_boost".into(),
                "damage_boost".into(),
            ],
            prefer_high_lob_drill: true,
            is_pit_drop_attempt: true,
            hold_heavy_burst_for_mitigation: false,
            reason: if enemy_high_mitigation {
                format!(
                    "⛏ 破盾连坑局！敌方疑似高减伤/圣盾/续航且脚下底空（厚 {:.2} 距，[{shape_lbl}] 双+2每回合掘 {:.2} 距）→ 双+2 强掘绕过减伤与复活",
                    ef.floor_thickness_u, d5
                )
            } else {
                format!(
                    "⛏ 2回合连坑局！敌方高血量且脚下底空（厚 {:.2} 距，[{shape_lbl}] 双+2每回合掘 {:.2} 距）→ 双+2 先手挖深坑压制角度并铺垫下回合秒坑",
                    ef.floor_thickness_u, d5
                )
            },
        };
    }

    // Case C: Floor too thick or current weapon's crater too small -> pure Damage Boost DPS!
    TacticalAttackDecision {
        pit_tier: PitDropTier::NotFeasible,
        prop_queue: if enemy_high_mitigation {
            vec!["damage_boost".into()]
        } else {
            vec!["damage_boost".into(), "damage_boost".into()]
        },
        prefer_high_lob_drill: false,
        is_pit_drop_attempt: false,
        hold_heavy_burst_for_mitigation: enemy_high_mitigation,
        reason: if enemy_high_mitigation {
            format!(
                "🛡 敌方疑似高减伤/圣盾且无法坑杀（[{shape_lbl}]最大掘深 {:.2} < {:.2} 距）→ 暂留大招避免亏爆发，单增伤消耗破盾",
                d5, eff_floor_u
            )
        } else {
            format!(
                "当前武器[{shape_lbl}]双+2最大掘深 {:.2} 距 < 敌方有效厚度 {:.2} 距（坑不动）→ 改用双增伤纯输出",
                d5, eff_floor_u
            )
        },
    }
}

/// Severity of our own risk of being pit-dropped out of the map on the enemy's next turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SelfVoidDanger {
    /// Grounded or thick/indestructible floor far from cliffs.
    None,
    /// Medium-thin floor over open void (1-2 enemy `+2` turns could drop us) -> walk to safer ground if easy.
    Caution,
    /// Razor-thin crust over void, cliff rim, or trapped in a vertical pit over void -> urgent walk or Flight escape!
    Critical,
}

/// Assess our own void-fall danger fusing minimap foundation + indestructible memory + 1080p main-screen thickness.
pub fn assess_self_void_danger(
    det: &FrameDetection,
    self_foundation: Option<&TerrainFoundationAnalysis>,
    indestructible_zones: &[IndestructibleZone],
    world_ground_thickness_px: Option<f64>,
    world_cliff_margin_norm: Option<f64>,
) -> (SelfVoidDanger, String) {
    let self_norm = det
        .self_dot
        .as_ref()
        .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds));
    let indestr_floor = is_floor_indestructible_at_norm(self_norm, indestructible_zones);

    let Some(sf) = self_foundation else {
        // Fallback solely on main-screen profile if minimap foundation is unavailable
        if let Some(cm) = world_cliff_margin_norm {
            if cm <= 0.014 {
                return (
                    SelfVoidDanger::Caution,
                    format!("主画面检测濒临崖边（余量 {:.1}% 屏宽）", cm * 100.0),
                );
            }
        }
        return (SelfVoidDanger::None, String::new());
    };

    // Indestructible steel/stone floor cannot be dug through — only dangerous if literally dangling on cliff lip
    if indestr_floor {
        if sf.cliff_edge_dist_u <= 0.35 {
            return (
                SelfVoidDanger::Caution,
                "脚下虽为不可破地形但已紧贴悬崖边缘，建议内收站位".to_string(),
            );
        }
        return (SelfVoidDanger::None, String::new());
    }

    let world_very_thin = world_ground_thickness_px.is_some_and(|t| t <= 5.5);
    let world_cliff_tight = world_cliff_margin_norm.is_some_and(|c| c <= 0.016);

    // Never trigger false Critical void panic on unsegmented floor (`< 0.18u`) or tiny bottom margins (`< 1.55u`)
    let verified_void_drop = sf.true_void_to_bottom && sf.floor_thickness_u >= 0.18 && sf.void_drop_u >= 1.55;
    if verified_void_drop {
        if sf.floor_thickness_u <= 1.05
            || world_very_thin
            || sf.cliff_edge_dist_u <= 0.45
            || world_cliff_tight
            || (sf.in_narrow_shaft && sf.floor_thickness_u <= 1.65)
        {
            return (
                SelfVoidDanger::Critical,
                format!(
                    "⚠ 己方脚下濒临被坑出图！（底空 {:.1} 距、剩余地基仅 {:.2} 距、距崖 {:.2} 距{}）",
                    sf.void_drop_u,
                    sf.floor_thickness_u,
                    sf.cliff_edge_dist_u,
                    if sf.in_narrow_shaft { "、已陷窄坑" } else { "" }
                ),
            );
        }
        if sf.floor_thickness_u <= 1.80 || sf.cliff_edge_dist_u <= 0.80 {
            return (
                SelfVoidDanger::Caution,
                format!(
                    "己方处于底空薄地（厚 {:.2} 距、底空 {:.1} 距），优先向厚地转移防被坑",
                    sf.floor_thickness_u, sf.void_drop_u
                ),
            );
        }
    } else if sf.cliff_edge_dist_u <= 0.35 && !sf.grounded_to_bottom {
        return (
            SelfVoidDanger::Critical,
            format!(
                "⚠ 己方紧贴虚空崖沿（距崖仅 {:.2} 距），极易被削边坑落！",
                sf.cliff_edge_dist_u
            ),
        );
    }

    (SelfVoidDanger::None, String::new())
}
