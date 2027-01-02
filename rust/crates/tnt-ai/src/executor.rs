//! Complete real-ballistic AI turn executor (`BallisticTurnExecutor`) with pure-touch
//! visual servoing, reverse-facing (`反身倒挂`), slope repositioning, TNT flight escape,
//! obstacle-aware burst props + Ultimate, and zero-latency post-shot evaluation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tnt_core::physics::{solve_force_for_angle, PhysicsParams, ShotBranch, ShotSolution};
use tnt_platform::adb_driver::AdbDriver;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    analyze_terrain_foundation, apply_inworld_hp_fusion, build_world_hud_occlusion_mask,
    check_trajectory_obstruction, detect_battle_chat_open, detect_battle_info_rows,
    detect_inworld_hp_bars_both, estimate_world_camera_scroll_norm_x,
    extract_world_surface_profile, is_camera_clamped_at_edge, is_world_terrain_onnx_available,
    predict_world_terrain_probs, resolve_unclamped_self_foot_norm, should_tap_own_name_to_center,
    FrameDetection, InWorldHpBar, ObstructionResult, WorldFlightTakeoffContext,
};

use crate::dial_ocr::{read_angle_dial_state, AngleDialState};
use crate::hud_battle::{
    classify_skill_bar_slots, detect_flight_skill_ready, detect_self_debuffs,
    detect_ultimate_ready, find_tracking_prop_slot, read_inworld_stamina_ratio, SelfDebuffState,
    SkillSlotState,
};
use crate::memory::{
    compute_minimap_fingerprint, evaluate_previous_shot, measure_solid_ratio_at_norm,
    minimap_point_to_norm, plan_flight_escape_with_world_capped, read_battle_info_enemy_hp,
    read_enemy_hp_ratio_with_source, BattleMemoryStore, BlockedAngleBand, FlightEscapePlan,
    FlightTakeoffMode, IndestructibleZone, MatchMemory, ShotOutcomeSnapshot,
};
use crate::pit_strategy::{
    assess_self_void_danger, estimate_shells_fired, evaluate_tactical_attack_decision_with_buffs,
    is_floor_indestructible_at_norm, PitDropTier, SelfVoidDanger, TacticalAttackDecision,
    WeaponCraterProfile,
};
use crate::planner::{
    best_range_angle_in_sector, estimate_slope_reposition_direction, has_thick_ground_under_self,
    is_direction_walk_safe, is_forward_sector_past_vertical, plan_ballistic_turn,
    plan_over_vertical_wind_shot, plan_reverse_ballistic_turn, resolve_allowed_angle_bounds,
    resolve_forward_angle_bounds, resolve_raw_sector_bounds, resolve_reverse_world_angle_bounds,
    BallisticShotPlan, BallisticTurnConfig, PlanOptions,
};
use crate::power_bar::{
    estimate_power_bar_state, estimate_power_bar_state_ex, PowerChargeCalibrator,
};
use crate::world_walk::{plan_world_slope_walk, WorldWalkInput};
use crate::{
    BTN_ANGLE_DOWN, BTN_ANGLE_UP, BTN_BATTLE_INFO_TOGGLE, BTN_CHAT_TOGGLE, BTN_FACE_LEFT,
    BTN_FACE_RIGHT, BTN_FIRE, BTN_FLIGHT_SKILL, BTN_PASS_TURN, BTN_ULTIMATE_RAGE,
};

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Abstract touch + frame-capture device (implemented by `AdbDriver` and test mocks).
pub trait BattleDevice {
    fn capture_frame(&mut self) -> Option<RgbFrame>;
    fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32));
    fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32));
}

impl BattleDevice for AdbDriver {
    fn capture_frame(&mut self) -> Option<RgbFrame> {
        AdbDriver::capture_frame(self)
    }

    fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32)) {
        AdbDriver::tap_norm(self, rx, ry)
    }

    fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32)) {
        AdbDriver::touch_hold_norm(self, rx, ry, duration_ms)
    }
}

/// Telemetry summary returned after executing one ballistic turn.
#[derive(Debug, Clone, Default)]
pub struct BallisticShotReport {
    pub fired: bool,
    pub dx: Option<f64>,
    pub dy: Option<f64>,
    pub wind_eff: f64,
    pub planned_angle_deg: Option<i32>,
    pub achieved_angle_deg: Option<f64>,
    pub planned_force: Option<f64>,
    pub held_fire_ms: i32,
    pub actual_power_mark: Option<f64>,
    pub props_used: Vec<String>,
    pub ultimate_used: bool,
    pub flight_used: bool,
    pub pass_used: bool,
    pub reverse_facing: bool,
    pub debuff_tags: Vec<String>,
    pub prev_shot_outcome: String,
    pub repositioned_dir: Option<String>,
    pub stamina_ratio: Option<f64>,
    pub reason: String,
    pub telemetry: Value,
    pub start_frame: Option<RgbFrame>,
    pub pre_fire_frame: Option<RgbFrame>,
    pub post_shot_frame: Option<RgbFrame>,
}

type LogCallback<'a> = Box<dyn FnMut(&str) + 'a>;
type StateCallback<'a> = Box<dyn FnMut(&str, &str, &str) + 'a>;
type FrameCallback<'a> = Box<dyn FnMut(&RgbFrame, Option<(f64, f64)>) + 'a>;
type AnalyzeCallback<'a> = Box<dyn FnMut(&RgbFrame) -> FrameDetection + 'a>;

/// Executes one complete real-ballistic AI attack turn via pure-touch ADB visual servoing.
pub struct BallisticTurnExecutor<'a, D: BattleDevice> {
    pub driver: &'a mut D,
    pub params: PhysicsParams,
    pub calibrator: &'a mut PowerChargeCalibrator,
    pub cfg: BallisticTurnConfig,
    pub observed_weapon_span_deg: Option<f64>,
    stop_flag: Option<Arc<AtomicBool>>,
    on_log: Option<LogCallback<'a>>,
    on_state: Option<StateCallback<'a>>,
    on_frame: Option<FrameCallback<'a>>,
    analyze_fn: Option<AnalyzeCallback<'a>>,
    memory_store: Option<&'a BattleMemoryStore>,
    ms_per_deg: f64,
    /// Online-calibrated walking speed in full-screen normalized width per millisecond (`~0.0375 / 300ms`).
    walk_norm_x_per_ms: f64,
    /// Online-calibrated stamina fraction consumed per 1.0 full-screen width walked (`~6.0`).
    stamina_per_norm_x: f64,
    last_self_hp_bar: Option<InWorldHpBar>,
    active_debuffs: SelfDebuffState,
}

impl<'a, D: BattleDevice> BallisticTurnExecutor<'a, D> {
    pub fn new(
        driver: &'a mut D,
        params: PhysicsParams,
        calibrator: &'a mut PowerChargeCalibrator,
        cfg: BallisticTurnConfig,
    ) -> Self {
        let ms_per_deg = cfg.angle_hold_ms_per_deg;
        let obs_span = cfg.known_weapon_span_deg;
        Self {
            driver,
            params,
            calibrator,
            cfg,
            observed_weapon_span_deg: obs_span,
            stop_flag: None,
            on_log: None,
            on_state: None,
            on_frame: None,
            analyze_fn: None,
            memory_store: None,
            ms_per_deg,
            walk_norm_x_per_ms: 0.000125,
            stamina_per_norm_x: 6.0,
            last_self_hp_bar: None,
            active_debuffs: SelfDebuffState::default(),
        }
    }

    #[inline]
    fn active_max_force(&self) -> Option<f64> {
        self.active_debuffs.power_cap.map(|c| (c - 0.5).max(15.0))
    }

    #[inline]
    fn power_calibrator_safe(&self) -> bool {
        self.active_debuffs.power_cap.is_none() && !self.active_debuffs.power_uncontrolled
    }

    /// Guard against blank/whiteout/VFX-flash frames where main-screen ONNX segments no real terrain.
    fn world_terrain_has_playable_solid(
        sp: &tnt_vision::GridF32,
        valid_hud: &tnt_vision::Mask2D,
    ) -> bool {
        let mut valid_px = 0usize;
        let mut solid_px = 0usize;
        for y in 0..sp.height {
            for x in 0..sp.width {
                if valid_hud.get(y, x) {
                    valid_px += 1;
                    if sp.get(y, x) >= 0.50 {
                        solid_px += 1;
                    }
                }
            }
        }
        valid_px > 0 && (solid_px as f64 / valid_px as f64) >= 0.04
    }

    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_memory_store(mut self, store: &'a BattleMemoryStore) -> Self {
        self.memory_store = Some(store);
        self
    }

    pub fn with_on_log<F: FnMut(&str) + 'a>(mut self, f: F) -> Self {
        self.on_log = Some(Box::new(f));
        self
    }

    pub fn with_on_state<F: FnMut(&str, &str, &str) + 'a>(mut self, f: F) -> Self {
        self.on_state = Some(Box::new(f));
        self
    }

    pub fn with_on_frame<F: FnMut(&RgbFrame, Option<(f64, f64)>) + 'a>(mut self, f: F) -> Self {
        self.on_frame = Some(Box::new(f));
        self
    }

    pub fn with_analyze_fn<F: FnMut(&RgbFrame) -> FrameDetection + 'a>(mut self, f: F) -> Self {
        self.analyze_fn = Some(Box::new(f));
        self
    }

    fn is_stopped(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn log(&mut self, msg: &str) {
        if let Some(ref mut cb) = self.on_log {
            cb(msg);
        }
    }

    fn set_state(&mut self, code: &str, label: &str, detail: &str) {
        if let Some(ref mut cb) = self.on_state {
            cb(code, label, detail);
        }
    }

    fn sleep_check(&self, sec: f64) -> bool {
        if sec <= 0.0 {
            return !self.is_stopped();
        }
        let deadline = Instant::now() + Duration::from_secs_f64(sec);
        while Instant::now() < deadline {
            if self.is_stopped() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(20)));
        }
        !self.is_stopped()
    }

    fn grab(&mut self, target: Option<(f64, f64)>) -> Option<RgbFrame> {
        let f = self.driver.capture_frame();
        if let (Some(ref frame), Some(ref mut cb)) = (&f, &mut self.on_frame) {
            cb(frame, target);
        }
        f
    }

    fn enrich_detection(
        &mut self,
        frame: &RgbFrame,
        mut det: FrameDetection,
        match_team: &str,
    ) -> FrameDetection {
        let (iw_blue, iw_red) = detect_inworld_hp_bars_both(frame, None, None, false, false);
        self.last_self_hp_bar = if match_team == "blue" {
            iw_blue.clone()
        } else {
            iw_red.clone()
        };
        apply_inworld_hp_fusion(
            &mut det,
            iw_blue.as_ref(),
            iw_red.as_ref(),
            match_team,
            0,
            self.params.units_per_screen,
            None,
        );
        det
    }

    fn rescue_missing_enemy_geometry(
        &mut self,
        mut frame: RgbFrame,
        det: FrameDetection,
        match_team: &str,
    ) -> (RgbFrame, FrameDetection) {
        if det.dx.is_some()
            && det.dy.is_some()
            && det.facing.is_some_and(|f| f == -1 || f == 1)
        {
            return (frame, det);
        }

        let enemy_team = if match_team == "red" { "blue" } else { "red" };
        let mut rows = detect_battle_info_rows(&frame);
        if rows.is_empty() {
            self.driver
                .tap_norm(BTN_BATTLE_INFO_TOGGLE.0, BTN_BATTLE_INFO_TOGGLE.1);
            if !self.sleep_check(0.55) {
                return (frame, det);
            }
            if let Some(f2) = self.grab(None) {
                frame = f2;
                rows = detect_battle_info_rows(&frame);
            }
        }

        let mut enemy_rows: Vec<_> = rows
            .iter()
            .enumerate()
            .filter(|&(i, r)| i > 0 && r.team == enemy_team && r.hp_green_frac > 0.008)
            .map(|(_, r)| r.clone())
            .collect();
        if enemy_rows.is_empty() {
            enemy_rows = rows
                .iter()
                .enumerate()
                .filter(|&(i, r)| i > 0 && r.team == enemy_team)
                .map(|(_, r)| r.clone())
                .collect();
        }
        if let Some(er) = enemy_rows.first() {
            if self.analyze_fn.is_some() {
                self.log("小地图敌方点暂缺，点击右上战斗信息敌方行辅助定位...");
                self.driver.tap_norm(er.tap_rx, er.ry);
                if self.sleep_check(0.65) {
                    if let Some(f_pan) = self.grab(None) {
                        let raw_det = (self.analyze_fn.as_mut().unwrap())(&f_pan);
                        let det_pan = self.enrich_detection(&f_pan, raw_det, match_team);
                        if det_pan.dx.is_some() && det_pan.dy.is_some() {
                            if let Some(first_row) = rows.first() {
                                self.driver.tap_norm(first_row.tap_rx, first_row.ry);
                                let _ = self.sleep_check(0.45);
                            }
                            let f_back = self.grab(None).unwrap_or(f_pan);
                            return (f_back, det_pan);
                        }
                    }
                }
            }
        }
        (frame, det)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_needed_slope_angle_delta(
        &self,
        dx: f64,
        dy: f64,
        wind_eff: f64,
        dial: &AngleDialState,
        det: &FrameDetection,
        cur_plan: Option<&BallisticShotPlan>,
        indestructible_zones: &[IndestructibleZone],
        blocked_angle_bands: &[BlockedAngleBand],
        facing_sign: Option<i32>,
    ) -> f64 {
        if cur_plan.is_some_and(|p| !p.is_dig_shot) {
            return 0.0;
        }
        let sector_past_90 = is_forward_sector_past_vertical(dial, self.observed_weapon_span_deg);
        let (a_lo, a_hi) = if sector_past_90 {
            resolve_raw_sector_bounds(dial, self.observed_weapon_span_deg).unwrap_or((95, 125))
        } else {
            resolve_allowed_angle_bounds(dial, self.observed_weapon_span_deg)
        };
        let hypo_dial = if sector_past_90 {
            AngleDialState {
                facing: dial.facing.clone(),
                angle_deg: Some(55.0),
                sector_min_deg: Some(20.0),
                sector_max_deg: Some(85.0),
                confidence: 1.0,
            }
        } else {
            AngleDialState {
                facing: dial.facing.clone(),
                angle_deg: dial.angle_deg,
                sector_min_deg: Some((a_lo - 30).max(-36) as f64),
                sector_max_deg: Some((a_hi + 30).min(86) as f64),
                confidence: 1.0,
            }
        };
        let opts = PlanOptions {
            det: Some(det),
            trident_max_dx: self.cfg.trident_max_dx,
            tactic_style: &self.cfg.tactic_style,
            known_weapon_span_deg: self.observed_weapon_span_deg,
            thick_obstacle_units: self.cfg.thick_obstacle_units,
            indestructible_zones,
            blocked_angle_bands,
            facing_sign,
            angle_bounds_override: None,
            prefer_high_lob_drill: false,
            max_force_override: self.active_max_force(),
        };
        if let Some(hypo_plan) = plan_ballistic_turn(dx, dy, wind_eff, &hypo_dial, &self.params, &opts) {
            let unlocks_from_unreachable = cur_plan.is_none();
            let unlocks_clean = !hypo_plan.is_dig_shot;
            let escapes_indestructible = cur_plan.is_some_and(|p| p.indestructible_blocked)
                && !hypo_plan.indestructible_blocked;
            let cur_roof_stuck = cur_plan.is_some_and(|p| {
                (p.obstruction.ceiling_blocked || p.obstruction.out_of_bounds)
                    && !hypo_plan.obstruction.ceiling_blocked
                    && !hypo_plan.obstruction.out_of_bounds
            });
            let major_thinning = cur_plan.is_some_and(|p| {
                p.obstacle_thickness_units >= 1.25
                    && hypo_plan.obstacle_thickness_units
                        <= (p.obstacle_thickness_units * 0.55).max(0.55)
                    && (p.obstacle_thickness_units - hypo_plan.obstacle_thickness_units) >= 0.85
            });
            if unlocks_from_unreachable
                || unlocks_clean
                || escapes_indestructible
                || cur_roof_stuck
                || major_thinning
            {
                if hypo_plan.target_angle_deg > a_hi {
                    return (hypo_plan.target_angle_deg - a_hi).min(30) as f64;
                }
                if hypo_plan.target_angle_deg < a_lo {
                    return (hypo_plan.target_angle_deg - a_lo).max(-30) as f64;
                }
            }
        }
        if sector_past_90 {
            return (70 - a_lo).clamp(-30, -14) as f64;
        }
        if cur_plan.is_none() {
            let max_f = self.active_max_force().unwrap_or(98.5);
            if let Some((phys_ang, _)) = best_range_angle_in_sector(
                dx,
                dy,
                wind_eff,
                (a_lo - 35).max(-36),
                (a_hi + 35).min(86),
                &self.params,
                max_f,
            ) {
                if phys_ang < a_lo {
                    return (phys_ang - a_lo).max(-24) as f64;
                }
                if phys_ang > a_hi {
                    return (phys_ang - a_hi).min(24) as f64;
                }
                return 0.0;
            }
            return if dy >= -1.2 { 16.0 } else { -16.0 };
        }
        0.0
    }

    /// Ensure our own character is visible in the main viewport before running wide-band terrain analysis.
    /// Respects map-edge camera clamping: skips tapping our own Battle Info row if the camera is already
    /// pinned against the map's left/right border, and taps AT MOST ONCE per turn.
    fn ensure_self_visible_in_main_viewport(
        &mut self,
        mut frame: RgbFrame,
        mut det: FrameDetection,
        match_team: &str,
    ) -> (RgbFrame, FrameDetection) {
        if !should_tap_own_name_to_center(&det, self.last_self_hp_bar.as_ref()) {
            return (frame, det);
        }
        let (lc, rc) = is_camera_clamped_at_edge(&det);
        if let Some(ref sb) = self.last_self_hp_bar {
            if (sb.body_rx < 0.25 && lc) || (sb.body_rx > 0.75 && rc) {
                return (frame, det);
            }
        }

        let mut rows = detect_battle_info_rows(&frame);
        if rows.is_empty() {
            self.driver
                .tap_norm(BTN_BATTLE_INFO_TOGGLE.0, BTN_BATTLE_INFO_TOGGLE.1);
            if !self.sleep_check(0.40) {
                return (frame, det);
            }
            if let Some(f_open) = self.grab(None) {
                frame = f_open;
                rows = detect_battle_info_rows(&frame);
            }
        }
        // Row 0 in TNT's top-right Battle Info panel is always the local player's own name row
        if let Some(self_row) = rows
            .iter()
            .find(|r| r.team == match_team)
            .or_else(|| rows.first())
            .cloned()
        {
            self.log("🎯 点击右上战斗信息己方名字行，将主画面镜头居中锁定自己以扫描广域地形...");
            self.driver.tap_norm(self_row.tap_rx, self_row.ry);
            if self.sleep_check(0.45) {
                if let Some(f_pan) = self.grab(None) {
                    frame = f_pan;
                    if self.analyze_fn.is_some() {
                        let raw_d = (self.analyze_fn.as_mut().unwrap())(&frame);
                        det = self.enrich_detection(&frame, raw_d, match_team);
                    } else {
                        let (iw_b, iw_r) =
                            detect_inworld_hp_bars_both(&frame, None, None, false, false);
                        self.last_self_hp_bar = if match_team == "blue" { iw_b } else { iw_r };
                    }
                }
            }
        }
        (frame, det)
    }

    /// Main-screen wide-band multi-step walk planner + segmented closed-loop executor.
    /// Returns `(handled_by_world_planner, frame, det, dial, plan, dx, dy, wind_eff, moved_dir)`.
    /// When `handled_by_world_planner == true`, the caller trusts its decision (including deliberate
    /// stay-put) instead of falling back to the coarse minimap walker.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn maybe_reposition_world_wide(
        &mut self,
        mut frame: RgbFrame,
        mut det: FrameDetection,
        mut dial: AngleDialState,
        mut plan: Option<BallisticShotPlan>,
        mut dx: f64,
        mut dy: f64,
        mut wind_eff: f64,
        mut req_facing_sign: i32,
        req_facing: &str,
        match_team: &str,
        indestructible_zones: &[IndestructibleZone],
        blocked_angle_bands: &[BlockedAngleBand],
        turn_t0: Instant,
    ) -> (
        bool,
        RgbFrame,
        FrameDetection,
        AngleDialState,
        Option<BallisticShotPlan>,
        f64,
        f64,
        f64,
        Option<String>,
    ) {
        if !is_world_terrain_onnx_available() {
            return (false, frame, det, dial, plan, dx, dy, wind_eff, None);
        }
        // Only spend latency on world-terrain inference when current position is suboptimal
        // OR our own footing is in void-drop danger (`Caution` / `Critical` over open void)!
        let cur_self_found = det
            .self_dot
            .as_ref()
            .and_then(|sd| analyze_terrain_foundation(&det, (sd.x, sd.y), self.params.units_per_screen));
        let (cur_void_danger, _) = assess_self_void_danger(
            &det,
            cur_self_found.as_ref(),
            indestructible_zones,
            None,
            None,
        );
        let cur_past_90 = is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg);
        let (raw_lo_chk, raw_hi_chk) =
            resolve_raw_sector_bounds(&dial, self.observed_weapon_span_deg)
                .unwrap_or_else(|| resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg));
        let already_clean_and_comfy = cur_void_danger == SelfVoidDanger::None
            && plan.as_ref().is_some_and(|p| {
                let margin = (p.target_angle_deg - raw_lo_chk).min(raw_hi_chk - p.target_angle_deg);
                !p.is_dig_shot
                    && !p.indestructible_blocked
                    && !p.obstruction.ceiling_blocked
                    && !p.obstruction.out_of_bounds
                    && !cur_past_90
                    && margin >= 4
                    && raw_hi_chk <= 84
                    && p.target_force <= 88.0
            });
        if already_clean_and_comfy {
            return (true, frame, det, dial, plan, dx, dy, wind_eff, None);
        }

        // Smart at-most-once camera centering (skips click if already centered or edge-clamped!)
        let (f_c, d_c) = self.ensure_self_visible_in_main_viewport(frame, det, match_team);
        frame = f_c;
        det = d_c;

        let Some((foot_rx, foot_ry)) =
            resolve_unclamped_self_foot_norm(&frame, &det, self.last_self_hp_bar.as_ref())
        else {
            return (false, frame, det, dial, plan, dx, dy, wind_eff, None);
        };
        let valid_hud = build_world_hud_occlusion_mask();
        let Some((solid_p, surf_p)) =
            predict_world_terrain_probs(&frame, Some(&det), Some((foot_rx, foot_ry)))
                .filter(|(sp, _)| Self::world_terrain_has_playable_solid(sp, &valid_hud))
        else {
            return (false, frame, det, dial, plan, dx, dy, wind_eff, None);
        };
        let Some(profile) =
            extract_world_surface_profile(&solid_p, &surf_p, &valid_hud, foot_rx, foot_ry, &det)
        else {
            return (false, frame, det, dial, plan, dx, dy, wind_eff, None);
        };

        let cur_stamina =
            read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref()).unwrap_or(1.0);
        if cur_stamina < 0.14 {
            return (true, frame, det, dial, plan, dx, dy, wind_eff, None);
        }
        let ult_ready =
            self.cfg.use_ultimate && !self.active_debuffs.ult_sealed && detect_ultimate_ready(&frame).0;

        let opts_plan = PlanOptions {
            det: Some(&det),
            trident_max_dx: self.cfg.trident_max_dx,
            tactic_style: &self.cfg.tactic_style,
            known_weapon_span_deg: self.observed_weapon_span_deg,
            thick_obstacle_units: self.cfg.thick_obstacle_units,
            indestructible_zones,
            blocked_angle_bands,
            facing_sign: Some(req_facing_sign),
            angle_bounds_override: None,
            prefer_high_lob_drill: false,
            max_force_override: self.active_max_force(),
        };
        let wplan_opt = plan_world_slope_walk(&WorldWalkInput {
            profile: &profile,
            det: &det,
            dial: &dial,
            cur_plan: plan.as_ref(),
            dx,
            dy,
            wind_eff,
            req_facing_sign,
            cur_stamina,
            ult_ready,
            ult_pierces_terrain: self.cfg.ult_pierces_terrain,
            stamina_per_norm_x: self.stamina_per_norm_x,
            observed_weapon_span_deg: self.observed_weapon_span_deg,
            params: &self.params,
            opts: &opts_plan,
        });

        let Some(wplan) = wplan_opt else {
            // Main-screen wide-band planner explicitly concluded staying put beats walking!
            return (true, frame, det, dial, plan, dx, dy, wind_eff, None);
        };

        self.log(&format!(
            "🗺️ {} (阵位分 {:.1} → {:.1})",
            wplan.reason, wplan.stay_score, wplan.best_score
        ));

        let walk_dir = wplan.walk_dir.as_str();
        let btn_walk = if walk_dir == "right" {
            BTN_FACE_RIGHT
        } else {
            BTN_FACE_LEFT
        };
        let dir_cn = if walk_dir == "right" { "右▶" } else { "左◀" };

        let mut remaining_dx = wplan.target_dx_screen_norm.abs();
        let mut walked_total = 0.0f64;
        let mut moved_dir: Option<String> = None;
        let mut stall_cnt = 0usize;
        let walk_t0 = Instant::now();
        let max_walk_s = if wplan.uses_full_stamina_investment {
            4.8
        } else {
            3.6
        };
        let max_segments: usize = if wplan.uses_full_stamina_investment { 6 } else { 4 };

        for seg_idx in 0..max_segments {
            if self.is_stopped() || remaining_dx <= 0.012 {
                break;
            }
            // Hard 15-second turn clock guard: never burn past ~7.8s elapsed so dial servo + fire never time out!
            if walk_t0.elapsed().as_secs_f64() >= max_walk_s
                || turn_t0.elapsed().as_secs_f64() >= 7.8
            {
                self.log("⏱ 走位时间达到护栏上限，提前收步锁角开火防 15s 超时");
                break;
            }

            let raw_ms = (remaining_dx / self.walk_norm_x_per_ms).round();
            let seg_ms = raw_ms.clamp(160.0, 520.0) as i32;
            self.set_state(
                "BALLISTIC_SLOPE",
                &format!(
                    "主画面多步走位 ({dir_cn} 第{}段 {seg_ms}ms)",
                    seg_idx + 1
                ),
                &format!(
                    "目标改角 {:+.0}° → [{}°..{}°]",
                    wplan.predicted_delta_deg,
                    wplan.predicted_sector_lo,
                    wplan.predicted_sector_hi
                ),
            );

            let frame_before = frame.clone();
            let box_before = det.box_rect;
            let bar_before = self.last_self_hp_bar.clone();
            let stam_before = read_inworld_stamina_ratio(&frame, bar_before.as_ref());

            self.driver.touch_hold_norm(btn_walk.0, btn_walk.1, seg_ms);
            moved_dir = Some(walk_dir.to_string());
            if !self.sleep_check((self.cfg.step_delay_s * 0.75).max(0.14)) {
                break;
            }

            let Some(f_seg) = self.grab(None) else {
                break;
            };
            frame = f_seg;
            if self.analyze_fn.is_some() {
                let raw_d = (self.analyze_fn.as_mut().unwrap())(&frame);
                det = self.enrich_detection(&frame, raw_d, match_team);
                if let Some(d_dx) = det.dx.filter(|&v| v > 0.05) {
                    dx = d_dx;
                }
                if let Some(d_dy) = det.dy {
                    dy = d_dy;
                }
                if let Some(f) = det.facing.filter(|&v| v == -1 || v == 1) {
                    req_facing_sign = f;
                }
                let w_dir = det.wind_dir.filter(|&v| (-1..=1).contains(&v)).unwrap_or(0);
                let w_mag = det.wind_mag.unwrap_or(0.0);
                wind_eff = round_n(w_dir as f64 * w_mag * req_facing_sign as f64, 2);
            } else {
                let (iw_b, iw_r) = detect_inworld_hp_bars_both(&frame, None, None, false, false);
                self.last_self_hp_bar = if match_team == "blue" { iw_b } else { iw_r };
            }

            // Measure true horizontal world walk distance via bar displacement + parallax-free camera scroll!
            // Minimap `box_rect` moves at exact 100% foreground world speed (zero sky/castle parallax lag!);
            // falls back to main-screen NCC visual odometry when `box_rect` is temporarily absent.
            let bar_after = self.last_self_hp_bar.clone();
            let stam_after = read_inworld_stamina_ratio(&frame, bar_after.as_ref());
            let mut seg_dx = (seg_ms as f64) * self.walk_norm_x_per_ms;
            if let (Some(ref b1), Some(ref b2)) = (&bar_before, &bar_after) {
                let bar_dx = b2.body_rx - b1.body_rx;
                let cam_dx_mm = match (box_before, det.box_rect) {
                    (Some([x1a, _, x2a, _]), Some([x1b, _, x2b, _])) => {
                        let bw = (0.5 * ((x2a - x1a) + (x2b - x1b))).max(20.0);
                        let delta_mm = 0.5 * ((x1b - x1a) + (x2b - x2a));
                        let cam_n = (delta_mm / bw) * 0.94;
                        if cam_n.abs() <= 0.35 {
                            Some(cam_n)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let cam_dx = cam_dx_mm.unwrap_or_else(|| {
                    estimate_world_camera_scroll_norm_x(&frame_before, &frame, b1.body_rx)
                        .filter(|&(_, ncc)| ncc >= 0.65)
                        .map(|(c, _)| c)
                        .unwrap_or(0.0)
                });
                let signed_dx = bar_dx + cam_dx;
                let expected_sign = if walk_dir == "right" { 1.0 } else { -1.0 };
                let progress = (signed_dx * expected_sign).max(0.0);
                seg_dx = progress;

                // Online speed & stamina-rate self-calibration
                if progress >= 0.012 && seg_ms >= 180 {
                    let obs_speed = progress / seg_ms as f64;
                    self.walk_norm_x_per_ms =
                        (0.65 * self.walk_norm_x_per_ms + 0.35 * obs_speed).clamp(0.00005, 0.00035);
                }
                if let (Some(sb), Some(sa)) = (stam_before, stam_after) {
                    let drop = sb - sa;
                    if drop >= 0.04 && progress >= 0.014 {
                        let obs_rate = drop / progress;
                        self.stamina_per_norm_x =
                            (0.65 * self.stamina_per_norm_x + 0.35 * obs_rate).clamp(2.2, 12.0);
                    }
                }
            }

            walked_total += seg_dx;
            remaining_dx = (remaining_dx - seg_dx).max(0.0);

            if stam_after.is_some_and(|s| s < 0.06) {
                self.log("⚡ 本回合体力已全部投入战略换位，立即停步锁角发射（平A/必杀）");
                break;
            }
            if seg_dx < 0.005 {
                stall_cnt += 1;
                if stall_cnt >= 2 || (seg_ms >= 350 && seg_dx < 0.003) {
                    self.log("🧱 检测到分段走位遇微地形阻挡或体力耗尽，提前停步");
                    break;
                }
            } else {
                stall_cnt = 0;
            }

            // Early-stop check when walking toward the enemy (never early-stop while still in void danger!)
            let seg_self_found = det
                .self_dot
                .as_ref()
                .and_then(|sd| analyze_terrain_foundation(&det, (sd.x, sd.y), self.params.units_per_screen));
            let (seg_void_danger, _) = assess_self_void_danger(
                &det,
                seg_self_found.as_ref(),
                indestructible_zones,
                None,
                None,
            );
            if walk_dir == req_facing && seg_void_danger == SelfVoidDanger::None {
                let d_chk = read_angle_dial_state(&frame);
                if d_chk.facing.as_deref() == Some(req_facing)
                    && (d_chk.sector_min_deg.is_some() || d_chk.angle_deg.is_some())
                {
                    dial = d_chk;
                    let opts_now = PlanOptions {
                        det: Some(&det),
                        trident_max_dx: self.cfg.trident_max_dx,
                        tactic_style: &self.cfg.tactic_style,
                        known_weapon_span_deg: self.observed_weapon_span_deg,
                        thick_obstacle_units: self.cfg.thick_obstacle_units,
                        indestructible_zones,
                        blocked_angle_bands,
                        facing_sign: Some(req_facing_sign),
                        angle_bounds_override: None,
                        prefer_high_lob_drill: false,
                        max_force_override: self.active_max_force(),
                    };
                    let p_now = plan_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts_now);
                    if let Some(pn) = p_now {
                        if !pn.is_dig_shot
                            && !pn.indestructible_blocked
                            && !pn.obstruction.ceiling_blocked
                            && !pn.obstruction.out_of_bounds
                            && pn.target_force <= 90.0
                        {
                            self.log(&format!(
                                "✅ 第 {} 段走位后已提前解锁无障直击（实测 {}° / {:.1}力），提前收步省体力！",
                                seg_idx + 1,
                                pn.target_angle_deg,
                                pn.target_force
                            ));
                            plan = Some(pn);
                            return (true, frame, det, dial, plan, dx, dy, wind_eff, moved_dir);
                        }
                    }
                }
            }
        }

        // If we walked backwards away from the enemy, tap once to turn back toward the enemy
        if moved_dir.is_some() && walk_dir != req_facing && !self.is_stopped() {
            let btn_face = if req_facing == "right" {
                BTN_FACE_RIGHT
            } else {
                BTN_FACE_LEFT
            };
            self.driver
                .touch_hold_norm(btn_face.0, btn_face.1, self.cfg.turn_nudge_ms.max(60));
            if self.sleep_check((self.cfg.step_delay_s * 0.75).max(0.14)) {
                if let Some(f_back) = self.grab(None) {
                    frame = f_back;
                    if self.analyze_fn.is_some() {
                        let raw_d = (self.analyze_fn.as_mut().unwrap())(&frame);
                        det = self.enrich_detection(&frame, raw_d, match_team);
                        if let Some(d_dx) = det.dx.filter(|&v| v > 0.05) {
                            dx = d_dx;
                        }
                        if let Some(d_dy) = det.dy {
                            dy = d_dy;
                        }
                        if let Some(f) = det.facing.filter(|&v| v == -1 || v == 1) {
                            req_facing_sign = f;
                        }
                        let w_dir = det.wind_dir.filter(|&v| (-1..=1).contains(&v)).unwrap_or(0);
                        let w_mag = det.wind_mag.unwrap_or(0.0);
                        wind_eff = round_n(w_dir as f64 * w_mag * req_facing_sign as f64, 2);
                    }
                }
            }
        }

        // Final real-angle-dial read & ballistic replan after multi-step relocation
        let d_final = read_angle_dial_state(&frame);
        if d_final.facing.is_some() || d_final.angle_deg.is_some() {
            dial = d_final;
            if let (Some(lo), Some(hi)) = (dial.sector_min_deg, dial.sector_max_deg) {
                let span = hi - lo;
                if (6.0..=70.0).contains(&span) {
                    self.observed_weapon_span_deg = Some(round_n(span, 1));
                }
            }
        }
        let opts_final = PlanOptions {
            det: Some(&det),
            trident_max_dx: self.cfg.trident_max_dx,
            tactic_style: &self.cfg.tactic_style,
            known_weapon_span_deg: self.observed_weapon_span_deg,
            thick_obstacle_units: self.cfg.thick_obstacle_units,
            indestructible_zones,
            blocked_angle_bands,
            facing_sign: Some(req_facing_sign),
            angle_bounds_override: None,
            prefer_high_lob_drill: false,
            max_force_override: self.active_max_force(),
        };
        plan = plan_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts_final);
        let (new_lo, new_hi) = resolve_raw_sector_bounds(&dial, self.observed_weapon_span_deg)
            .unwrap_or_else(|| resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg));
        self.log(&format!(
            "📐 主画面多步走位完成（实走 {:.1}% 屏宽），实测扇区 [{new_lo}°..{new_hi}°] (距={dx:.1}, 高={dy:+.1})",
            walked_total * 100.0
        ));

        (true, frame, det, dial, plan, dx, dy, wind_eff, moved_dir)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn maybe_reposition_on_slope(
        &mut self,
        mut frame: RgbFrame,
        mut det: FrameDetection,
        mut dial: AngleDialState,
        mut plan: Option<BallisticShotPlan>,
        mut dx: f64,
        mut dy: f64,
        mut wind_eff: f64,
        mut req_facing_sign: i32,
        req_facing: &str,
        match_team: &str,
        indestructible_zones: &[IndestructibleZone],
        blocked_angle_bands: &[BlockedAngleBand],
        turn_t0: Instant,
    ) -> (
        RgbFrame,
        FrameDetection,
        AngleDialState,
        Option<BallisticShotPlan>,
        f64,
        f64,
        f64,
        Option<String>,
    ) {
        if !self.cfg.allow_slope_walk {
            return (frame, det, dial, plan, dx, dy, wind_eff, None);
        }
        if self.active_debuffs.rooted {
            self.log("🌿 己方处于【根须缠绕】禁移状态，跳过走位规划直接计算当前立足点弹道");
            return (frame, det, dial, plan, dx, dy, wind_eff, None);
        }

        // Primary path (v3.2.0): wide-band main-screen ONNX terrain + multi-turn positional planner!
        let (handled, f_w, d_w, dl_w, p_w, dx_w, dy_w, we_w, md_w) = self
            .maybe_reposition_world_wide(
                frame,
                det,
                dial,
                plan,
                dx,
                dy,
                wind_eff,
                req_facing_sign,
                req_facing,
                match_team,
                indestructible_zones,
                blocked_angle_bands,
                turn_t0,
            );
        frame = f_w;
        det = d_w;
        dial = dl_w;
        plan = p_w;
        dx = dx_w;
        dy = dy_w;
        wind_eff = we_w;
        if handled {
            return (frame, det, dial, plan, dx, dy, wind_eff, md_w);
        }

        let need_delta = self.compute_needed_slope_angle_delta(
            dx,
            dy,
            wind_eff,
            &dial,
            &det,
            plan.as_ref(),
            indestructible_zones,
            blocked_angle_bands,
            Some(req_facing_sign),
        );
        if need_delta.abs() < 1.5 {
            return (frame, det, dial, plan, dx, dy, wind_eff, None);
        }

        let slots_pre = classify_skill_bar_slots(&frame);
        if !slots_pre
            .iter()
            .any(|s| (s.kind == "extra_shots" || s.kind == "damage_boost") && s.available)
        {
            return (frame, det, dial, plan, dx, dy, wind_eff, None);
        }
        if let Some(stam) = read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref()) {
            if stam < 0.55 {
                return (frame, det, dial, plan, dx, dy, wind_eff, None);
            }
        }

        let sector_past_90_init =
            is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg);
        let cur_slope_hint = if let Some(s_min) = dial.sector_min_deg.filter(|&v| v >= 50.0) {
            Some(s_min - 42.0)
        } else {
            dial.sector_max_deg
                .filter(|&v| v <= 42.0)
                .map(|s_max| s_max - 52.0)
        };

        let mut walk_dir_opt =
            estimate_slope_reposition_direction(&det, req_facing_sign, need_delta, cur_slope_hint);
        if walk_dir_opt.is_none() && sector_past_90_init {
            // When stuck past 90° on a steep slope, try any cliff-safe direction (prefer downhill/away first).
            let cand_dirs = if req_facing_sign < 0 {
                ["right", "left"]
            } else {
                ["left", "right"]
            };
            walk_dir_opt = cand_dirs
                .into_iter()
                .find(|&d| is_direction_walk_safe(&det, d));
        }
        let Some(mut walk_dir) = walk_dir_opt else {
            return (frame, det, dial, plan, dx, dy, wind_eff, None);
        };

        let mut moved_dir: Option<String> = None;
        let mut reversed_once = false;
        let mut reversing_this_step = false;
        let mut reverse_boost_scale = 1.35f64;
        let mut max_steps = if plan
            .as_ref()
            .is_some_and(|p| p.obstruction.ceiling_blocked || p.obstruction.out_of_bounds)
        {
            3
        } else {
            2
        };
        let mut step_idx = 0usize;

        while step_idx < max_steps {
            if self.is_stopped() {
                break;
            }
            let mut base_ms = if step_idx == 0 {
                self.cfg.slope_walk_ms
            } else {
                (self.cfg.slope_walk_ms as f64 * 0.85) as i32
            };
            if reversing_this_step {
                base_ms = (self.cfg.slope_walk_ms as f64 * reverse_boost_scale).round() as i32;
                reversing_this_step = false;
            }
            let hold_ms = base_ms.clamp(180, 520);
            let btn_walk = if walk_dir == "right" {
                BTN_FACE_RIGHT
            } else {
                BTN_FACE_LEFT
            };
            let dir_cn = if walk_dir == "right" { "右▶" } else { "左◀" };
            let (old_lo, old_hi) = resolve_raw_sector_bounds(&dial, self.observed_weapon_span_deg)
                .unwrap_or_else(|| {
                    resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg)
                });
            let old_self_xy = det.self_dot.as_ref().map(|s| (s.x, s.y));
            self.set_state(
                "BALLISTIC_SLOPE",
                &format!("斜坡走位破角 ({dir_cn} {hold_ms}ms)"),
                &format!("当前武器扇区 [{old_lo}°..{old_hi}°] 受限，借地形斜坡拓展仰俯角"),
            );
            self.log(&format!(
                "📐 当前武器角度范围 [{old_lo}°..{old_hi}°] 受限（需{need_delta:+.0}°），向{dir_cn}走位 {hold_ms}ms 借斜坡调角..."
            ));
            self.driver.touch_hold_norm(btn_walk.0, btn_walk.1, hold_ms);
            moved_dir = Some(walk_dir.to_string());
            if !self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                break;
            }

            if walk_dir != req_facing {
                let btn_face = if req_facing == "right" {
                    BTN_FACE_RIGHT
                } else {
                    BTN_FACE_LEFT
                };
                self.driver.touch_hold_norm(
                    btn_face.0,
                    btn_face.1,
                    self.cfg.turn_nudge_ms.max(55),
                );
                if !self.sleep_check((self.cfg.step_delay_s * 0.7).max(0.14)) {
                    break;
                }
            }

            let Some(f_new) = self.grab(None) else {
                break;
            };
            frame = f_new;
            if self.analyze_fn.is_some() {
                let raw_d = (self.analyze_fn.as_mut().unwrap())(&frame);
                det = self.enrich_detection(&frame, raw_d, match_team);
                if let Some(d_dx) = det.dx.filter(|&v| v > 0.05) {
                    dx = d_dx;
                }
                if let Some(d_dy) = det.dy {
                    dy = d_dy;
                }
                if let Some(f) = det.facing.filter(|&v| v == -1 || v == 1) {
                    req_facing_sign = f;
                }
                let w_dir = det.wind_dir.filter(|&v| (-1..=1).contains(&v)).unwrap_or(0);
                let w_mag = det.wind_mag.unwrap_or(0.0);
                wind_eff = round_n(w_dir as f64 * w_mag * req_facing_sign as f64, 2);
            }

            let d_new = read_angle_dial_state(&frame);
            if d_new.facing.is_some() || d_new.angle_deg.is_some() {
                dial = d_new;
                if let (Some(lo), Some(hi)) = (dial.sector_min_deg, dial.sector_max_deg) {
                    let span = hi - lo;
                    if (6.0..=70.0).contains(&span) {
                        self.observed_weapon_span_deg = Some(round_n(span, 1));
                    }
                }
            }

            let opts = PlanOptions {
                det: Some(&det),
                trident_max_dx: self.cfg.trident_max_dx,
                tactic_style: &self.cfg.tactic_style,
                known_weapon_span_deg: self.observed_weapon_span_deg,
                thick_obstacle_units: self.cfg.thick_obstacle_units,
                indestructible_zones,
                blocked_angle_bands,
                facing_sign: Some(req_facing_sign),
                angle_bounds_override: None,
                prefer_high_lob_drill: false,
                max_force_override: self.active_max_force(),
            };
            plan = plan_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts);
            let (new_lo, new_hi) = resolve_raw_sector_bounds(&dial, self.observed_weapon_span_deg)
                .unwrap_or_else(|| {
                    resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg)
                });
            self.log(&format!(
                "📐 斜坡走位后武器允许角度更新为 [{new_lo}°..{new_hi}°] (距={dx:.1}, 高={dy:+.1})"
            ));

            if plan.as_ref().is_some_and(|p| !p.is_dig_shot) {
                break;
            }

            let slots_now = classify_skill_bar_slots(&frame);
            if !slots_now
                .iter()
                .any(|s| s.kind == "extra_shots" && s.available)
            {
                break;
            }
            let gained = if need_delta > 0.0 {
                (new_hi - old_hi) as f64
            } else {
                (old_lo - new_lo) as f64
            };
            let moved_px = match (old_self_xy, det.self_dot.as_ref()) {
                (Some((ox, oy)), Some(ns)) => (ns.x - ox).hypot(ns.y - oy),
                _ => 99.0,
            };
            if gained < 2.0 {
                let alt_dir = if walk_dir == "left" { "right" } else { "left" };
                let stalled_or_worsened = gained <= -1.5 || (gained < 1.5 && (moved_px < 2.5 || plan.is_none()));
                if step_idx == 0
                    && !reversed_once
                    && stalled_or_worsened
                    && is_direction_walk_safe(&det, alt_dir)
                {
                    let stam_ok = read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref())
                        .is_none_or(|s| s >= 0.45);
                    if stam_ok {
                        reversed_once = true;
                        reversing_this_step = true;
                        reverse_boost_scale = if gained <= -1.5 { 1.35 } else { 1.05 };
                        walk_dir = alt_dir;
                        max_steps = (max_steps + 1).min(3);
                        let alt_cn = if alt_dir == "right" { "右▶" } else { "左◀" };
                        let reason_s = if gained <= -1.5 {
                            "角度向反方向恶化"
                        } else {
                            "撞墙/原地无改善"
                        };
                        self.log(&format!(
                            "🔄 实测走位后{reason_s} [{old_lo}°..{old_hi}°] → [{new_lo}°..{new_hi}°]，自动调头向{alt_cn}试探脱困..."
                        ));
                        step_idx += 1;
                        continue;
                    }
                }
                break;
            }
            step_idx += 1;
        }

        (frame, det, dial, plan, dx, dy, wind_eff, moved_dir)
    }

    #[allow(clippy::too_many_arguments)]
    fn activate_burst_props_and_ultimate(
        &mut self,
        mut frame: RgbFrame,
        plan: &BallisticShotPlan,
        tactical_decision: &TacticalAttackDecision,
        walked_this_turn: bool,
        max_prop_budget_s: Option<f64>,
        allow_ultimate: bool,
        allow_props: bool,
        enemy_is_invisible: bool,
    ) -> (RgbFrame, Vec<String>, bool) {
        let mut props_used: Vec<String> = Vec::new();
        let mut ult_used = false;
        let tap_gap = (self.cfg.step_delay_s * 0.7).clamp(0.01, 0.14);
        let path_blocked = plan.is_dig_shot || plan.obstruction.blocked;

        // 0. Enemy Stealth counterplay: Tracking Prop (`跟踪弹`) locks directly onto invisible enemies!
        if enemy_is_invisible && !self.active_debuffs.props_sealed {
            let cur_slots = classify_skill_bar_slots(&frame);
            if let Some(trk_slot) = find_tracking_prop_slot(&frame, &cur_slots) {
                self.set_state("BALLISTIC_PROP", "反隐身 · 激活跟踪弹", "直接锁敌穿透隐身");
                self.log(&format!(
                    "🎯 检测到敌方隐身且背包第 {} 格存在【跟踪弹】，优先激活跟踪弹锁定隐身目标！",
                    trk_slot.index + 1
                ));
                self.driver.tap_norm(trk_slot.xy.0, trk_slot.xy.1);
                props_used.push("跟踪弹".to_string());
                let _ = self.sleep_check(tap_gap);
                if let Some(f_trk) = self.grab(None) {
                    frame = f_trk;
                }
            }
        }

        // 1. Ultimate check
        let mut holding_ult_for_obstacle = false;
        if self.cfg.use_ultimate && allow_ultimate {
            let (ult_ready, glow) = detect_ultimate_ready(&frame);
            if ult_ready {
                if !path_blocked || self.cfg.ult_pierces_terrain {
                    let ult_desc = if path_blocked && self.cfg.ult_pierces_terrain {
                        "怒气已满 · 穿墙必杀直放"
                    } else {
                        "怒气已满 · 无障直放必杀大招"
                    };
                    self.set_state("BALLISTIC_ULT", ult_desc, &format!("glow={glow:.2}（跳过道具省体力）"));
                    if path_blocked && self.cfg.ult_pierces_terrain {
                        self.log("⚡ 怒气已满且已启用【穿墙/无视地形大招】，直接穿透障碍释放必杀！");
                    }
                    self.driver.tap_norm(BTN_ULTIMATE_RAGE.0, BTN_ULTIMATE_RAGE.1);
                    ult_used = true;
                    let _ = self.sleep_check(tap_gap);
                    if let Some(f_ult) = self.grab(None) {
                        frame = f_ult;
                    }
                    return (frame, props_used, ult_used);
                }
                if plan.indestructible_blocked {
                    self.log("🛡 弹道受不可破坏障碍阻挡且飞行在冷却/不可用，保留大招怒气并避免浪费双+2连发");
                } else {
                    holding_ult_for_obstacle = true;
                    self.log(&format!(
                        "🚧 怒气已满但弹道有障碍物（厚 {:.2} 距），暂留大招，先用 22（双 +2 连发）打通掩体，确保无障后再放大招",
                        plan.obstacle_thickness_units
                    ));
                }
            }
        }

        let prop_label = |kind: &str| -> (&'static str, &'static str) {
            match kind {
                "extra_shots" => ("+2连发", "激活 +2 连发"),
                "damage_boost" => ("增伤", "叠加增伤"),
                "trident" => ("×3三叉", "激活 ×3 三叉戟"),
                _ => ("道具", "激活道具"),
            }
        };

        if allow_props
            && (self.cfg.use_all_in_props || holding_ult_for_obstacle)
            && !plan.indestructible_blocked
        {
            let mut remaining: Vec<String> = if holding_ult_for_obstacle {
                vec![
                    "extra_shots".into(),
                    "extra_shots".into(),
                    "damage_boost".into(),
                    "damage_boost".into(),
                ]
            } else {
                tactical_decision.prop_queue.clone()
            };
            if !holding_ult_for_obstacle && !tactical_decision.reason.is_empty() {
                self.log(&format!("🧠 战术决策：{}", tactical_decision.reason));
            }

            let mut slots = classify_skill_bar_slots(&frame);
            let stam_now = read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref());
            if walked_this_turn && stam_now.is_some_and(|s| s < 0.18) {
                // Full-stamina strategic relocation spent stamina; fire plain attack immediately without wasted prop taps
                return (frame, props_used, ult_used);
            }
            let full_stamina_fast_pair =
                !walked_this_turn && stam_now.is_none_or(|s| s >= 0.75);
            let mut trident_used = false;

            let find_affordable =
                |cur_slots: &[SkillSlotState], kind: &str, tri_used: bool| -> Option<SkillSlotState> {
                    if kind == "trident" && tri_used {
                        return None;
                    }
                    cur_slots
                        .iter()
                        .find(|s| s.index < 3 && s.kind == kind && s.available)
                        .cloned()
                };

            if full_stamina_fast_pair && remaining.len() >= 2 {
                let s1 = find_affordable(&slots, &remaining[0], trident_used);
                let s2 = find_affordable(&slots, &remaining[1], trident_used);
                if let (Some(sl1), Some(sl2)) = (s1, s2) {
                    let pair = [(remaining[0].clone(), sl1), (remaining[1].clone(), sl2)];
                    for (k_item, sl_obj) in pair {
                        let (tag_name, desc) = prop_label(&k_item);
                        self.set_state("BALLISTIC_PROP", "挂载体力连招", desc);
                        self.driver.tap_norm(sl_obj.xy.0, sl_obj.xy.1);
                        props_used.push(tag_name.to_string());
                        if k_item == "trident" {
                            trident_used = true;
                        }
                        if !self.sleep_check(tap_gap) {
                            break;
                        }
                    }
                    remaining.drain(0..2);
                    if let Some(f_chk) = self.grab(None) {
                        frame = f_chk;
                        slots = classify_skill_bar_slots(&frame);
                    }
                }
            }

            let prop_t0 = Instant::now();
            while !remaining.is_empty() && props_used.len() < 4 {
                if let Some(budget) = max_prop_budget_s {
                    if prop_t0.elapsed().as_secs_f64() >= budget {
                        self.log("⏱ 剩余回合时间紧张，跳过后续可选道具立即蓄力开火以防 15s 超时");
                        break;
                    }
                }
                // After stacking 2 heavy props (especially double +2), verify remaining stamina
                // before clicking a 3rd prop to avoid wasting turn time on "体力值不够" toasts.
                let extra_cnt = props_used.iter().filter(|p| p.as_str() == "+2连发").count();
                if props_used.len() >= 2 {
                    if extra_cnt >= 2 {
                        let stam_chk =
                            read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref());
                        if stam_chk.is_none_or(|s| s < 0.28) {
                            break;
                        }
                    } else if let Some(s) =
                        read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref())
                    {
                        if s < 0.22 {
                            break;
                        }
                    }
                }
                let mut picked_idx: Option<usize> = None;
                let mut picked_slot: Option<SkillSlotState> = None;
                for (q_i, k_cand) in remaining.iter().enumerate() {
                    if let Some(sl_cand) = find_affordable(&slots, k_cand, trident_used) {
                        picked_idx = Some(q_i);
                        picked_slot = Some(sl_cand);
                        break;
                    }
                }
                let (k_exec, sl_exec) = if let (Some(idx), Some(sl)) = (picked_idx, picked_slot) {
                    (remaining.remove(idx), sl)
                } else if plan.is_dig_shot || tactical_decision.is_pit_drop_attempt {
                    if let Some(fb_dmg) = find_affordable(&slots, "damage_boost", trident_used) {
                        ("damage_boost".to_string(), fb_dmg)
                    } else {
                        break;
                    }
                } else {
                    break;
                };

                let (tag_name, desc) = prop_label(&k_exec);
                self.set_state("BALLISTIC_PROP", "挂载体力连招", desc);
                self.driver.tap_norm(sl_exec.xy.0, sl_exec.xy.1);
                props_used.push(tag_name.to_string());
                if k_exec == "trident" {
                    trident_used = true;
                }
                if !self.sleep_check(tap_gap) {
                    break;
                }
                let Some(f_chk) = self.grab(None) else {
                    break;
                };
                frame = f_chk;
                slots = classify_skill_bar_slots(&frame);
            }
        }

        (frame, props_used, ult_used)
    }

    fn servo_angle_closed_loop(
        &mut self,
        mut frame: RgbFrame,
        target_deg: i32,
        deadline: Option<Instant>,
    ) -> (RgbFrame, Option<f64>) {
        let mut dial = read_angle_dial_state(&frame);
        if dial.angle_deg.is_none()
            && self.sleep_check((self.cfg.step_delay_s * 0.75).clamp(0.01, 0.16))
        {
            if let Some(f_re) = self.grab(None) {
                frame = f_re;
                dial = read_angle_dial_state(&frame);
            }
        }
        let Some(mut cur_deg) = dial.angle_deg else {
            return (frame, None);
        };

        let mut moved_unverified = false;
        let mut prev_err_sign = 0i32;
        let mut stall_streak = 0usize;

        for step in 0..7 {
            let err = target_deg as f64 - cur_deg;
            if err.abs() <= 0.9 {
                break;
            }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if (now >= dl && err.abs() <= 4.5)
                    || now >= dl + Duration::from_millis(900)
                {
                    break;
                }
            }
            let err_sign = if err > 0.0 { 1 } else { -1 };
            let btn = if err > 0.0 {
                BTN_ANGLE_UP
            } else {
                BTN_ANGLE_DOWN
            };
            let dir_s = if err > 0.0 { "上调▲" } else { "下调▼" };

            if err.abs() >= 3.5 && step < 6 {
                let gain = if prev_err_sign != 0 && err_sign != prev_err_sign {
                    0.78
                } else if err.abs() >= 12.0 && step == 0 {
                    0.88
                } else {
                    0.96
                };
                prev_err_sign = err_sign;
                let max_hold_ms = if err.abs() >= 18.0 { 1850.0 } else { 1350.0 };
                let hold_ms = (err.abs() * self.ms_per_deg * gain)
                    .clamp(70.0, max_hold_ms)
                    .round() as i32;
                self.set_state(
                    "BALLISTIC_ANGLE",
                    &format!("闭环调角 {cur_deg:.0}° → {target_deg}°"),
                    &format!("{dir_s} 按住 {hold_ms}ms"),
                );
                let prev_deg = cur_deg;
                self.driver.touch_hold_norm(btn.0, btn.1, hold_ms);
                if !self.sleep_check((self.cfg.step_delay_s * 0.8).max(0.14)) {
                    break;
                }
                let Some(f_new) = self.grab(None) else {
                    break;
                };
                frame = f_new;
                let mut d_new = read_angle_dial_state(&frame);
                if d_new.angle_deg.is_none()
                    && self.sleep_check((self.cfg.step_delay_s * 0.65).clamp(0.01, 0.14))
                {
                    if let Some(f_new2) = self.grab(None) {
                        frame = f_new2;
                        d_new = read_angle_dial_state(&frame);
                    }
                }
                if let Some(na) = d_new.angle_deg {
                    let moved = (na - prev_deg).abs();
                    let moved_toward = (na - prev_deg) * err_sign as f64;
                    let unrestricted = match (d_new.sector_min_deg, d_new.sector_max_deg) {
                        (Some(s_min), Some(s_max)) => na > s_min + 1.0 && na < s_max - 1.0,
                        _ => true,
                    };
                    if moved >= 2.0 && unrestricted {
                        let obs_rate = hold_ms as f64 / moved;
                        self.ms_per_deg =
                            (0.65 * self.ms_per_deg + 0.35 * obs_rate).clamp(32.0, 95.0);
                    }
                    cur_deg = na;
                    moved_unverified = false;
                    // Early exit on hard weapon sector stop so we don't burn turn time hammering the limit.
                    if hold_ms >= 240 && moved_toward < 0.9 {
                        stall_streak += 1;
                        if (hold_ms >= 350 && moved_toward < 0.6) || stall_streak >= 2 {
                            break;
                        }
                    } else {
                        stall_streak = 0;
                    }
                } else {
                    moved_unverified = true;
                    break;
                }
            } else {
                let taps = (err.abs().round() as usize).clamp(1, 3);
                self.set_state(
                    "BALLISTIC_ANGLE",
                    &format!("微调锁角 {cur_deg:.1}° → {target_deg}°"),
                    &format!("{dir_s} 点按 {taps} 次"),
                );
                for _ in 0..taps {
                    self.driver.tap_norm(btn.0, btn.1);
                    if !self.sleep_check((self.cfg.step_delay_s * 0.55).max(0.08)) {
                        return (frame, Some(cur_deg));
                    }
                }
                let Some(f_new) = self.grab(None) else {
                    break;
                };
                frame = f_new;
                let mut d_new = read_angle_dial_state(&frame);
                if d_new.angle_deg.is_none()
                    && self.sleep_check((self.cfg.step_delay_s * 0.65).clamp(0.01, 0.14))
                {
                    if let Some(f_new2) = self.grab(None) {
                        frame = f_new2;
                        d_new = read_angle_dial_state(&frame);
                    }
                }
                if let Some(na) = d_new.angle_deg {
                    cur_deg = na;
                    moved_unverified = false;
                } else {
                    moved_unverified = true;
                    break;
                }
            }
        }

        (frame, if moved_unverified { None } else { Some(cur_deg) })
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn maybe_execute_flight_escape(
        &mut self,
        mut frame: RgbFrame,
        det_in: &FrameDetection,
        mut dial: AngleDialState,
        alt_facing_dial: Option<&AngleDialState>,
        plan: Option<&BallisticShotPlan>,
        dx: f64,
        dy: f64,
        wind_eff: f64,
        req_facing_sign: i32,
        match_team: &str,
        turn_idx: usize,
        match_memory: Option<&MatchMemory>,
        indestructible_zones: &[IndestructibleZone],
        blocked_angle_bands: &[BlockedAngleBand],
        self_void_danger: SelfVoidDanger,
        can_win_this_turn: bool,
        turn_t0: Instant,
    ) -> Option<(
        RgbFrame,
        FlightEscapePlan,
        Option<f64>,
        i32,
        Option<f64>,
        Option<f64>,
    )> {
        if !self.cfg.allow_flight_escape {
            return None;
        }
        if self.active_debuffs.rooted || self.active_debuffs.flight_blocked {
            return None;
        }
        let trapped_void_danger =
            self_void_danger == SelfVoidDanger::Critical && !can_win_this_turn;
        if !trapped_void_danger
            && self.cfg.use_ultimate
            && self.cfg.ult_pierces_terrain
            && detect_ultimate_ready(&frame).0
            && !is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg)
        {
            return None;
        }
        if let Some(mm) = match_memory {
            if let Some(last_ft) = mm.last_flight_turn {
                if turn_idx.saturating_sub(last_ft) < 2 {
                    return None;
                }
            }
        }

        let sector_trapped_backward =
            is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg);
        let trapped_indestr = plan.is_some_and(|p| p.indestructible_blocked);
        let trapped_roof = plan
            .is_some_and(|p| p.obstruction.ceiling_blocked || p.obstruction.out_of_bounds);
        let trapped_unreachable = plan.is_none() || sector_trapped_backward;
        let trapped_deep_pit = plan
            .is_some_and(|p| p.is_dig_shot && dy >= 4.2 && p.obstacle_thickness_units >= 2.2);
        let trapped_thick_mountain =
            plan.is_some_and(|p| p.is_dig_shot && p.obstacle_thickness_units >= 3.2);
        if !(trapped_void_danger
            || trapped_indestr
            || trapped_roof
            || trapped_unreachable
            || trapped_deep_pit
            || trapped_thick_mountain)
        {
            return None;
        }

        if !detect_flight_skill_ready(&frame).0 {
            return None;
        }
        if trapped_void_danger {
            self.log("⚠ 己方脚下濒临被坑出图且无法步行撤离至厚地，紧急规划【飞行】撤离至厚实落地地基！");
        }

        // Same unified main-screen workflow as walking:
        // 1. Smart at-most-once edge-clamped camera centering so the 1080p foreground near our
        //    character is clearly visible (skips wasted clicks if already centered or at map edge!).
        let mut det = det_in.clone();
        if is_world_terrain_onnx_available() {
            let (f_c, d_c) = self.ensure_self_visible_in_main_viewport(frame, det, match_team);
            frame = f_c;
            det = d_c;
        }

        // Build physically achievable takeoff modes directly from observed dial sectors.
        // Crucially, a `> 90°` steep-slope sector (e.g. facing left `[104°..135°]`) launches
        // BEHIND the character (`flight_dir = +1 right`, `dial = 180 - world_angle ∈ [105°..135°]`),
        // instead of trying to servo the dial to an unreachable forward `[45°..75°]` angle.
        let obs_span = self.observed_weapon_span_deg;
        let build_takeoff_modes =
            |cur_d: &AngleDialState, alt_d: Option<&AngleDialState>| -> Vec<FlightTakeoffMode> {
                let mut modes: Vec<FlightTakeoffMode> = Vec::new();
                let push_dial_modes = |d: &AngleDialState,
                                       fallback_sign: i32,
                                       out: &mut Vec<FlightTakeoffMode>| {
                    let char_sign = match d.facing.as_deref() {
                        Some("right") => 1,
                        Some("left") => -1,
                        _ => fallback_sign,
                    };
                    if let Some((f_lo, f_hi)) = resolve_forward_angle_bounds(d, obs_span) {
                        if f_hi >= 15 {
                            out.push(FlightTakeoffMode {
                                char_facing_sign: char_sign,
                                flight_dir_sign: char_sign,
                                world_angle_lo: f_lo.max(15),
                                world_angle_hi: f_hi.min(86),
                                use_reverse_takeoff: false,
                            });
                        }
                    }
                    if let Some((r_lo, r_hi)) = resolve_reverse_world_angle_bounds(d, obs_span) {
                        if r_hi >= 15 {
                            out.push(FlightTakeoffMode {
                                char_facing_sign: char_sign,
                                flight_dir_sign: -char_sign,
                                world_angle_lo: r_lo.max(15),
                                world_angle_hi: r_hi.min(86),
                                use_reverse_takeoff: true,
                            });
                        }
                    }
                };

                let cur_char_sign = match cur_d.facing.as_deref() {
                    Some("right") => 1,
                    Some("left") => -1,
                    _ => req_facing_sign,
                };
                push_dial_modes(cur_d, cur_char_sign, &mut modes);

                if let Some(ad) = alt_d {
                    let alt_sign = match ad.facing.as_deref() {
                        Some("right") => 1,
                        Some("left") => -1,
                        _ => -cur_char_sign,
                    };
                    if alt_sign != cur_char_sign {
                        push_dial_modes(ad, alt_sign, &mut modes);
                    }
                } else if !is_forward_sector_past_vertical(cur_d, obs_span) {
                    // Flat/moderate slope without cached opposite-facing dial: allow symmetric opposite takeoff.
                    if let Some((f_lo, f_hi)) = resolve_forward_angle_bounds(cur_d, obs_span) {
                        if f_hi >= 15 {
                            modes.push(FlightTakeoffMode {
                                char_facing_sign: -cur_char_sign,
                                flight_dir_sign: -cur_char_sign,
                                world_angle_lo: f_lo.max(15),
                                world_angle_hi: f_hi.min(86),
                                use_reverse_takeoff: false,
                            });
                        }
                    }
                }
                modes
            };

        let mut takeoff_modes = build_takeoff_modes(&dial, alt_facing_dial);
        if takeoff_modes.is_empty() {
            return None;
        }

        let span_est = obs_span
            .or_else(|| {
                resolve_raw_sector_bounds(&dial, None).map(|(lo, hi)| (hi - lo).max(20) as f64)
            })
            .unwrap_or(30.0)
            .clamp(16.0, 48.0);

        let cur_thick = plan.map_or(4.5, |p| p.obstacle_thickness_units);
        let params = self.params;
        let trident_max_dx = self.cfg.trident_max_dx;
        let tactic_style = self.cfg.tactic_style.clone();
        let thick_u = self.cfg.thick_obstacle_units;

        let max_flight_force = self.active_max_force();
        let eval_land = |det_land: &FrameDetection,
                         new_dx: f64,
                         new_dy: f64,
                         new_weff: f64,
                         new_facing: i32|
         -> (bool, f64, Option<i32>) {
            let sim_dial = AngleDialState {
                facing: Some(if new_facing > 0 { "right" } else { "left" }.to_string()),
                angle_deg: Some(48.0),
                sector_min_deg: Some((48.0 - 0.5 * span_est).max(10.0)),
                sector_max_deg: Some((48.0 + 0.5 * span_est).min(84.0)),
                confidence: 1.0,
            };
            let opts = PlanOptions {
                det: Some(det_land),
                trident_max_dx,
                tactic_style: &tactic_style,
                known_weapon_span_deg: obs_span,
                thick_obstacle_units: thick_u,
                indestructible_zones,
                blocked_angle_bands,
                facing_sign: Some(new_facing),
                angle_bounds_override: None,
                prefer_high_lob_drill: false,
                max_force_override: None,
            };
            let Some(p_next) =
                plan_ballistic_turn(new_dx, new_dy, new_weff, &sim_dial, &params, &opts)
            else {
                return (false, -10.0, None);
            };
            if p_next.indestructible_blocked
                || p_next.obstruction.ceiling_blocked
                || p_next.obstruction.out_of_bounds
            {
                return (false, -5.0, Some(p_next.target_angle_deg));
            }
            if !p_next.is_dig_shot {
                let q = 25.0 + ((dx - new_dx) * 1.2).max(0.0)
                    - 0.15 * (p_next.target_force - 80.0).max(0.0);
                return (true, q, Some(p_next.target_angle_deg));
            }
            let thick_drop = cur_thick - p_next.obstacle_thickness_units;
            if p_next.obstacle_thickness_units <= 1.6 && thick_drop >= 1.5 {
                return (false, 18.0 + thick_drop * 4.0, Some(p_next.target_angle_deg));
            }
            if (trapped_indestr || trapped_roof || trapped_unreachable)
                && p_next.obstacle_thickness_units <= 1.8
            {
                return (false, 18.0, Some(p_next.target_angle_deg));
            }
            if sector_trapped_backward && p_next.obstacle_thickness_units <= 3.2 {
                let q = 16.0 + (3.2 - p_next.obstacle_thickness_units) * 2.5;
                return (false, q, Some(p_next.target_angle_deg));
            }
            (false, 4.0, Some(p_next.target_angle_deg))
        };

        let failed_flights = match_memory.map(|m| m.failed_flights.as_slice()).unwrap_or(&[]);
        if !failed_flights.is_empty() {
            if let Some(cur_sn) = det
                .self_dot
                .as_ref()
                .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds))
            {
                let same_spot_fails = failed_flights
                    .iter()
                    .filter(|ff| (ff.self_nx - cur_sn.0).hypot(ff.self_ny - cur_sn.1) <= 0.08)
                    .count();
                if same_spot_fails >= 2 {
                    return None;
                }
            }
        }

        // 2. Run on-demand 7-ch cross-view main-screen terrain segmentation to strictly guard
        //    near-field takeoff obstacles (walls, ship-wheel spokes, pit lips, overhead eaves)!
        //    Only trust main-screen takeoff verification when ONNX actually segmented playable
        //    terrain (>= 4% solid pixels inside valid HUD ROI), preventing blank/VFX-flash
        //    frames from relaxing the minimap near-field wall guard.
        let valid_hud = build_world_hud_occlusion_mask();
        let mut world_probs_and_foot =
            resolve_unclamped_self_foot_norm(&frame, &det, self.last_self_hp_bar.as_ref()).and_then(
                |(frx, fry)| {
                    predict_world_terrain_probs(&frame, Some(&det), Some((frx, fry)))
                        .filter(|(sp, _)| Self::world_terrain_has_playable_solid(sp, &valid_hud))
                        .map(|(sp, ep)| (sp, ep, frx, fry))
                },
            );

        let min_flight_score = if sector_trapped_backward || trapped_void_danger {
            16.0
        } else {
            22.0
        };
        let pit_or_void = trapped_deep_pit || trapped_void_danger;
        let allow_elev = trapped_void_danger
            || trapped_deep_pit
            || trapped_indestr
            || trapped_roof
            || trapped_unreachable;
        let aspect = det
            .viewport_aspect
            .filter(|&a| (1.2..=2.4).contains(&a))
            .unwrap_or(16.0 / 9.0);

        let mut fplan_opt = if let Some((ref sp, _, frx, fry)) = world_probs_and_foot {
            let wctx = WorldFlightTakeoffContext {
                solid_prob: sp,
                valid_hud: &valid_hud,
                foot_rx: frx,
                foot_ry: fry,
                viewport_aspect: aspect,
            };
            plan_flight_escape_with_world_capped(
                &det,
                wind_eff,
                &takeoff_modes,
                req_facing_sign,
                &self.params,
                indestructible_zones,
                Some(&eval_land),
                min_flight_score,
                pit_or_void,
                allow_elev,
                sector_trapped_backward,
                failed_flights,
                Some(&wctx),
                max_flight_force,
            )
        } else {
            plan_flight_escape_with_world_capped(
                &det,
                wind_eff,
                &takeoff_modes,
                req_facing_sign,
                &self.params,
                indestructible_zones,
                Some(&eval_land),
                min_flight_score,
                pit_or_void,
                allow_elev,
                sector_trapped_backward,
                failed_flights,
                None,
                max_flight_force,
            )
        };

        // 3. Pre-flight near-obstacle step-back rescue (unified with walking!):
        //    If EVERY takeoff arc from our exact current spot is blocked by a close wall/spoke/lip
        //    on the 1080p main screen, check whether taking 1-2 short steps (`<= 0.055` screen width,
        //    preserving >= 0.55 stamina for Flight!) opens a clear unobstructed takeoff corridor!
        if fplan_opt.is_none()
            && self.cfg.allow_slope_walk
            && turn_t0.elapsed().as_secs_f64() < 7.2
        {
            let cur_stam =
                read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref()).unwrap_or(1.0);
            if cur_stam >= 0.78 {
                if let Some((ref sp, ref ep, frx, fry)) = world_probs_and_foot {
                    if let Some(prof) =
                        extract_world_surface_profile(sp, ep, &valid_hud, frx, fry, &det)
                    {
                        let mut best_step: Option<(f64, f64)> = None; // (dx_norm, flight_score)
                        let mut last_gx: Option<usize> = None;
                        for pt in &prof.points {
                            let adx = pt.dx_screen_norm.abs();
                            if !(0.018..=0.055).contains(&adx)
                                || pt.is_hud_occluded
                                || pt.cliff_margin_norm < 0.020
                            {
                                continue;
                            }
                            if let Some(lgx) = last_gx {
                                if pt.grid_x.abs_diff(lgx) < 4 {
                                    continue;
                                }
                            }
                            last_gx = Some(pt.grid_x);

                            let mut det_shift = det.clone();
                            if let (Some(ref mut sd), Some(bw)) =
                                (det_shift.self_dot.as_mut(), det.box_width)
                            {
                                if bw > 20.0 {
                                    let bh = det.box_height.unwrap_or(bw / aspect);
                                    sd.x += (pt.dx_screen_norm / 0.94) * bw;
                                    sd.y -= pt.dy_screen_norm * bh;
                                }
                            }
                            let shifted_modes: Vec<FlightTakeoffMode> = takeoff_modes
                                .iter()
                                .map(|m| {
                                    let f_sgn = if m.char_facing_sign >= 0 { 1.0 } else { -1.0 };
                                    let d_slope = ((pt.slope_deg_right - prof.foot_slope_deg_right)
                                        * f_sgn)
                                        .round() as i32;
                                    let delta = if m.use_reverse_takeoff { -d_slope } else { d_slope };
                                    FlightTakeoffMode {
                                        world_angle_lo: (m.world_angle_lo + delta).clamp(15, 85),
                                        world_angle_hi: (m.world_angle_hi + delta).clamp(15, 86),
                                        ..*m
                                    }
                                })
                                .filter(|m| m.world_angle_lo <= m.world_angle_hi)
                                .collect();
                            let wctx_s = WorldFlightTakeoffContext {
                                solid_prob: sp,
                                valid_hud: &valid_hud,
                                foot_rx: pt.screen_rx,
                                foot_ry: pt.screen_ry,
                                viewport_aspect: aspect,
                            };
                            if let Some(cand_fp) = plan_flight_escape_with_world_capped(
                                &det_shift,
                                wind_eff,
                                &shifted_modes,
                                req_facing_sign,
                                &self.params,
                                indestructible_zones,
                                Some(&eval_land),
                                min_flight_score,
                                trapped_deep_pit,
                                allow_elev,
                                sector_trapped_backward,
                                failed_flights,
                                Some(&wctx_s),
                                max_flight_force,
                            ) {
                                let step_score = cand_fp.score - adx * 120.0;
                                if best_step.is_none_or(|b| step_score > b.1) {
                                    best_step = Some((pt.dx_screen_norm, step_score));
                                }
                            }
                        }

                        if let Some((step_dx, _)) = best_step {
                            let step_dir = if step_dx > 0.0 { "right" } else { "left" };
                            let btn_step = if step_dir == "right" {
                                BTN_FACE_RIGHT
                            } else {
                                BTN_FACE_LEFT
                            };
                            let hold_ms = (step_dx.abs() / self.walk_norm_x_per_ms)
                                .round()
                                .clamp(160.0, 380.0) as i32;
                            self.log(&format!(
                                "🧭 主画面检测到起飞前方近距障碍，先向{}微调 {:.1}% 屏宽（{hold_ms}ms）拉开起飞净空后再飞！",
                                if step_dir == "right" { "右" } else { "左" },
                                step_dx.abs() * 100.0
                            ));
                            self.driver.touch_hold_norm(btn_step.0, btn_step.1, hold_ms);
                            if self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                                if let Some(f_step) = self.grab(None) {
                                    frame = f_step;
                                    if self.analyze_fn.is_some() {
                                        let raw_d = (self.analyze_fn.as_mut().unwrap())(&frame);
                                        det = self.enrich_detection(&frame, raw_d, match_team);
                                    } else {
                                        let (iw_b, iw_r) = detect_inworld_hp_bars_both(
                                            &frame, None, None, false, false,
                                        );
                                        self.last_self_hp_bar =
                                            if match_team == "blue" { iw_b } else { iw_r };
                                    }
                                    let d_new = read_angle_dial_state(&frame);
                                    if d_new.facing.is_some() || d_new.angle_deg.is_some() {
                                        dial = d_new;
                                    }
                                    if detect_flight_skill_ready(&frame).0 {
                                        takeoff_modes = build_takeoff_modes(&dial, None);
                                        world_probs_and_foot = resolve_unclamped_self_foot_norm(
                                            &frame,
                                            &det,
                                            self.last_self_hp_bar.as_ref(),
                                        )
                                        .and_then(|(frx, fry)| {
                                            predict_world_terrain_probs(
                                                &frame,
                                                Some(&det),
                                                Some((frx, fry)),
                                            )
                                            .filter(|(sp2, _)| {
                                                Self::world_terrain_has_playable_solid(
                                                    sp2, &valid_hud,
                                                )
                                            })
                                            .map(|(sp2, ep2)| (sp2, ep2, frx, fry))
                                        });
                                        if let Some((ref sp2, _, frx2, fry2)) =
                                            world_probs_and_foot
                                        {
                                            let wctx2 = WorldFlightTakeoffContext {
                                                solid_prob: sp2,
                                                valid_hud: &valid_hud,
                                                foot_rx: frx2,
                                                foot_ry: fry2,
                                                viewport_aspect: aspect,
                                            };
                                            fplan_opt = plan_flight_escape_with_world_capped(
                                                &det,
                                                wind_eff,
                                                &takeoff_modes,
                                                req_facing_sign,
                                                &self.params,
                                                indestructible_zones,
                                                Some(&eval_land),
                                                min_flight_score,
                                                pit_or_void,
                                                allow_elev,
                                                sector_trapped_backward,
                                                failed_flights,
                                                Some(&wctx2),
                                                max_flight_force,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let fplan = fplan_opt?;

        let want_char_facing = if fplan.char_facing.is_empty() {
            fplan.target_facing.as_str()
        } else {
            fplan.char_facing.as_str()
        };
        let want_dial_deg = if fplan.target_dial_deg != 0 {
            fplan.target_dial_deg
        } else {
            fplan.target_angle_deg
        };

        if dial.facing.as_deref().is_some_and(|f| f != want_char_facing) {
            let btn_turn = if want_char_facing == "right" {
                BTN_FACE_RIGHT
            } else {
                BTN_FACE_LEFT
            };
            for turn_try in 0..2 {
                if self.is_stopped() {
                    return None;
                }
                let nudge = (self.cfg.turn_nudge_ms + turn_try * 30).max(55);
                self.driver.touch_hold_norm(btn_turn.0, btn_turn.1, nudge);
                if !self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                    return None;
                }
                if let Some(f_t) = self.grab(None) {
                    frame = f_t;
                    dial = read_angle_dial_state(&frame);
                    if dial.facing.is_none()
                        || dial.facing.as_deref() == Some(want_char_facing)
                    {
                        break;
                    }
                }
            }
            if dial.facing.as_deref().is_some_and(|f| f != want_char_facing) {
                return None;
            }
        }

        if self.is_stopped() {
            return None;
        }
        let (f_servo, final_dial) =
            self.servo_angle_closed_loop(frame, want_dial_deg, None);
        frame = f_servo;
        if self.is_stopped() {
            return None;
        }
        if let Some(fd) = final_dial {
            if (fd - want_dial_deg as f64).abs() > 6.0 {
                self.log(&format!(
                    "⚠ 飞行起飞盘角实测受限在 {fd:.1}°（偏离安全落点盘角 {want_dial_deg}°），取消起飞防坠崖"
                ));
                return None;
            }
        }
        let final_world_ang = final_dial.map(|fd| {
            if fplan.use_reverse_takeoff {
                round_n(180.0 - fd, 2)
            } else {
                fd
            }
        });

        let tap_gap = (self.cfg.step_delay_s * 0.8).clamp(0.02, 0.18);
        let fly_ang_disp = if fplan.use_reverse_takeoff {
            format!("反身盘{want_dial_deg}°→{}°", fplan.target_angle_deg)
        } else {
            format!("{}°", fplan.target_angle_deg)
        };
        self.set_state(
            "BALLISTIC_FLIGHT",
            &format!("✈ 飞行安全换位 ({fly_ang_disp} / {:.1}力)", fplan.target_force),
            &format!("{}（飞行不受风力影响，飞后自动结束回合）", fplan.reason),
        );
        self.log(&format!(
            "✈ 检测到卡位/不可破坏障碍，激活【飞行】技能安全换位：面朝{want_char_facing} 飞向{} {fly_ang_disp} / {:.1}力（{}）",
            fplan.target_facing, fplan.target_force, fplan.reason
        ));
        self.driver
            .tap_norm(BTN_FLIGHT_SKILL.0, BTN_FLIGHT_SKILL.1);
        if !self.sleep_check(tap_gap) {
            return None;
        }
        if let Some(f_pre) = self.grab(None) {
            frame = f_pre;
        }
        if self.is_stopped() {
            return None;
        }

        let (_, pre_mark) = estimate_power_bar_state(&frame);
        let hold_ms = self.calibrator.hold_ms_for_force(fplan.target_force);
        let (ok_fire, _) = self
            .driver
            .touch_hold_norm(BTN_FIRE.0, BTN_FIRE.1, hold_ms);
        if !ok_fire {
            return None;
        }

        let mut actual_mark: Option<f64> = None;
        if self.sleep_check((self.cfg.step_delay_s * 1.4).max(0.32)) {
            if let Some(f_after) = self.grab(None) {
                let (_, pm_raw, anchored) = estimate_power_bar_state_ex(&f_after);
                actual_mark = if anchored { pm_raw } else { None };
                if self.power_calibrator_safe() {
                    self.calibrator
                        .observe_actual_force(fplan.target_force, hold_ms, actual_mark, pre_mark);
                }
            }
        }
        Some((frame, fplan, final_world_ang, hold_ms, pre_mark, actual_mark))
    }

    fn is_self_dot_in_viewport(det: &FrameDetection) -> bool {
        let (Some(sd), Some([bx1, by1, bx2, by2])) = (det.self_dot.as_ref(), det.box_rect) else {
            return true;
        };
        let bw = (bx2 - bx1).max(1.0);
        let bh = (by2 - by1).max(1.0);
        (bx1 - 0.12 * bw) <= sd.x
            && sd.x <= (bx2 + 0.12 * bw)
            && (by1 - 0.15 * bh) <= sd.y
            && sd.y <= (by2 + 0.15 * bh)
    }

    fn refine_detection_with_match_memory(
        &self,
        mut det: FrameDetection,
        match_team: &str,
        match_memory: Option<&MatchMemory>,
    ) -> FrameDetection {
        let Some(mm) = match_memory else {
            return det;
        };
        let Some(bw) = det.box_width.filter(|&w| w > 20.0) else {
            return det;
        };
        let ppu_x = bw / self.params.units_per_screen.max(1.0);
        let mut ppu_y = ppu_x;
        if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
            if bh > 12.0 && (1.1..=2.6).contains(&va) {
                let cand_y = bh / (self.params.units_per_screen / va).max(1.0);
                if 0.55 * ppu_x <= cand_y && cand_y <= 1.50 * ppu_x {
                    ppu_y = cand_y;
                }
            }
        }

        // 1. Temporal self_dot teleport guard
        let prev_was_flight = mm.last_flight_turn.is_some_and(|ft| ft >= mm.turn_counter);
        if let (Some((spx, spy)), false, None, Some(cur_sd)) = (
            mm.last_self_xy,
            prev_was_flight,
            det.inworld_self_norm,
            det.self_dot.clone(),
        ) {
            let mut cur_s_jump_u = (cur_sd.x - spx).hypot(cur_sd.y - spy) / ppu_x.max(1e-3);
            let self_list = if match_team == "blue" {
                &det.blue_dots
            } else {
                &det.red_dots
            };
            if self_list.len() >= 2 && cur_s_jump_u >= 4.0 {
                if let Some(best_s) = self_list
                    .iter()
                    .min_by(|a, b| {
                        (a.x - spx)
                            .hypot(a.y - spy)
                            .total_cmp(&(b.x - spx).hypot(b.y - spy))
                    })
                    .cloned()
                {
                    let best_s_jump_u = (best_s.x - spx).hypot(best_s.y - spy) / ppu_x.max(1e-3);
                    if best_s != cur_sd
                        && best_s_jump_u <= 3.5
                        && cur_s_jump_u >= best_s_jump_u + 2.5
                        && best_s.ring_ratio >= 0.55
                    {
                        det.self_dot = Some(best_s.clone());
                        if let Some(ref ed) = det.enemy_dot {
                            let dx_px = ed.x - best_s.x;
                            let dy_px = best_s.y - ed.y;
                            det.facing = Some(if dx_px >= 0.0 { 1 } else { -1 });
                            det.dx = Some(dx_px.abs() / ppu_x);
                            det.dy = Some(dy_px / ppu_y);
                        }
                        cur_s_jump_u = best_s_jump_u;
                    }
                }
            }
            if cur_s_jump_u >= 5.0 {
                det.self_dot = None;
                det.dx = None;
                det.dy = None;
                det.facing = None;
                return det;
            }
        }

        let Some(ref sd) = det.self_dot else {
            return det;
        };
        let Some((px, py)) = mm.last_enemy_xy else {
            return det;
        };
        if det.inworld_enemy_norm.is_some() {
            return det;
        }
        let enemy_list = if match_team == "blue" {
            &det.red_dots
        } else {
            &det.blue_dots
        };
        if enemy_list.is_empty() {
            return det;
        }
        let best_e = enemy_list
            .iter()
            .min_by(|a, b| {
                (a.x - px)
                    .hypot(a.y - py)
                    .total_cmp(&(b.x - px).hypot(b.y - py))
            })
            .cloned()
            .unwrap();
        let best_jump_u = (best_e.x - px).hypot(best_e.y - py) / ppu_x.max(1e-3);
        let cur_e = det.enemy_dot.clone();
        let cur_jump_u = cur_e
            .as_ref()
            .map_or(999.0, |ce| (ce.x - px).hypot(ce.y - py) / ppu_x.max(1e-3));

        if enemy_list.len() >= 2
            && cur_e.as_ref() != Some(&best_e)
            && best_jump_u <= 3.5
            && cur_jump_u >= best_jump_u + 2.5
            && best_e.ring_ratio >= 0.65
            && cur_e.as_ref().is_none_or(|ce| best_e.score >= ce.score - 1.2)
        {
            let dx_px = best_e.x - sd.x;
            let dy_px = sd.y - best_e.y;
            det.enemy_dot = Some(best_e);
            det.facing = Some(if dx_px >= 0.0 { 1 } else { -1 });
            det.dx = Some(dx_px.abs() / ppu_x);
            det.dy = Some(dy_px / ppu_y);
            return det;
        }

        let flipped_far = mm.last_facing.is_some_and(|pf| {
            (pf == -1 || pf == 1)
                && det.facing.is_some_and(|cf| (cf == -1 || cf == 1) && cf != pf)
                && mm.last_dx.is_some_and(|pdx| pdx >= 4.0)
        });
        if let Some(ref ce) = cur_e {
            if cur_jump_u >= 5.5 {
                let weak_phantom = ce.ring_ratio < 0.72
                    || ce.score < 8.2
                    || (flipped_far && ce.ring_ratio < 0.90);
                if weak_phantom {
                    det.enemy_dot = None;
                    det.dx = None;
                    det.dy = None;
                    det.facing = None;
                }
            }
        }
        det
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn probe_reverse_facing_if_beneficial(
        &mut self,
        mut frame: RgbFrame,
        det: &FrameDetection,
        mut dial: AngleDialState,
        front_plan: Option<BallisticShotPlan>,
        dx: f64,
        dy: f64,
        wind_eff: f64,
        req_facing_sign: i32,
        req_facing: &str,
        indestructible_zones: &[IndestructibleZone],
        blocked_angle_bands: &[BlockedAngleBand],
    ) -> (
        RgbFrame,
        AngleDialState,
        Option<BallisticShotPlan>,
        Option<AngleDialState>,
    ) {
        if front_plan
            .as_ref()
            .is_some_and(|p| !p.is_dig_shot && !p.indestructible_blocked)
        {
            return (frame, dial, front_plan, None);
        }
        if self.cfg.use_ultimate
            && self.cfg.ult_pierces_terrain
            && detect_ultimate_ready(&frame).0
            && !is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg)
        {
            return (frame, dial, front_plan, None);
        }

        let should_probe = front_plan.is_none()
            || front_plan.as_ref().is_some_and(|p| {
                p.indestructible_blocked || (p.is_dig_shot && p.obstacle_thickness_units >= 1.45)
            })
            || dial.sector_max_deg.is_some_and(|v| v <= 54.0)
            || dial.sector_min_deg.is_some_and(|v| v <= 18.0);
        if !should_probe {
            return (frame, dial, front_plan, None);
        }

        let back_facing = if req_facing == "right" { "left" } else { "right" };
        let btn_back = if back_facing == "right" {
            BTN_FACE_RIGHT
        } else {
            BTN_FACE_LEFT
        };
        let btn_front = if req_facing == "right" {
            BTN_FACE_RIGHT
        } else {
            BTN_FACE_LEFT
        };
        let back_cn = if back_facing == "right" { "右▶" } else { "左◀" };

        let mut dial_back = dial.clone();
        for turn_try in 0..2 {
            if self.is_stopped() {
                return (frame, dial, front_plan, None);
            }
            let nudge_ms = (self.cfg.turn_nudge_ms + turn_try * 30).max(55);
            self.set_state(
                "BALLISTIC_REVERSE_PROBE",
                &format!("试探反身倒挂 ({back_cn})"),
                "检测背身 >90° 高抛扇区",
            );
            self.driver.touch_hold_norm(btn_back.0, btn_back.1, nudge_ms);
            if !self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                return (frame, dial, front_plan, None);
            }
            if let Some(f_b) = self.grab(None) {
                frame = f_b;
                dial_back = read_angle_dial_state(&frame);
                if dial_back.facing.as_deref() == Some(back_facing) {
                    break;
                }
            }
        }
        let observed_back_dial = (dial_back.facing.as_deref() == Some(back_facing))
            .then(|| dial_back.clone());

        let mut rev_plan: Option<BallisticShotPlan> = None;
        if dial_back.facing.as_deref() == Some(back_facing) {
            let opts = PlanOptions {
                det: Some(det),
                trident_max_dx: 0.0,
                tactic_style: &self.cfg.tactic_style,
                known_weapon_span_deg: self.observed_weapon_span_deg,
                thick_obstacle_units: self.cfg.thick_obstacle_units,
                indestructible_zones,
                blocked_angle_bands,
                facing_sign: Some(req_facing_sign),
                angle_bounds_override: None,
                prefer_high_lob_drill: false,
                max_force_override: self.active_max_force(),
            };
            rev_plan = plan_reverse_ballistic_turn(dx, dy, wind_eff, &dial_back, &self.params, &opts);
        }

        let rev_self_norm = det
            .self_dot
            .as_ref()
            .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds));
        let rev_is_banned = rev_plan.as_ref().is_some_and(|rp| {
            blocked_angle_bands.iter().any(|b| {
                b.matches(
                    rp.target_angle_deg as f64,
                    req_facing_sign,
                    rev_self_norm.map(|s| s.0),
                    rev_self_norm.map(|s| s.1),
                )
            })
        });

        let mut adopt_reverse = false;
        if let Some(ref rp) = rev_plan {
            if !rev_is_banned || front_plan.is_none() {
                if !rp.is_dig_shot && rp.target_force <= 96.0 {
                    adopt_reverse = true;
                } else if let Some(ref fp) = front_plan {
                    if (fp.indestructible_blocked && !rp.indestructible_blocked)
                        || (fp.is_dig_shot
                            && rp.is_dig_shot
                            && (fp.obstacle_thickness_units - rp.obstacle_thickness_units) >= 0.80
                            && rp.obstacle_thickness_units <= fp.obstacle_thickness_units * 0.68)
                    {
                        adopt_reverse = true;
                    }
                } else {
                    adopt_reverse = true;
                }
            }
        }

        if adopt_reverse {
            if let Some(rp) = rev_plan {
                let back_dir_txt = if back_facing == "right" { "右" } else { "左" };
                self.log(&format!(
                    "🔄 反身倒挂解锁更优弹道！背身朝{back_dir_txt} 盘角={}°（等效正向 {}°） / {:.1}力（{}）",
                    rp.target_dial_deg(),
                    rp.target_angle_deg,
                    rp.target_force,
                    rp.tier_tag
                ));
                return (frame, dial_back, Some(rp), None);
            }
        }

        if dial_back.facing.as_deref() == Some(back_facing) {
            let mut flipped_back = false;
            let mut last_df = dial_back;
            for turn_try in 0..3 {
                if self.is_stopped() {
                    break;
                }
                let nudge_ms = (self.cfg.turn_nudge_ms + turn_try * 40).max(55);
                self.driver
                    .touch_hold_norm(btn_front.0, btn_front.1, nudge_ms);
                if !self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                    break;
                }
                if let Some(f_f) = self.grab(None) {
                    frame = f_f;
                    let d_f = read_angle_dial_state(&frame);
                    if d_f.facing.is_some() || d_f.angle_deg.is_some() {
                        last_df = d_f.clone();
                    }
                    if d_f.facing.as_deref() == Some(req_facing) {
                        dial = d_f;
                        flipped_back = true;
                        break;
                    }
                }
            }
            if !flipped_back && last_df.facing.as_deref() == Some(back_facing) {
                if let Some(rp) = rev_plan {
                    self.log("⚠ 反身试探后回转正向受阻，改为沿用有效反身倒挂弹道避免打反");
                    return (frame, last_df, Some(rp), None);
                }
                self.log("⚠ 反身试探后回转正向未生效，同步真实角度盘朝向防止调角失控");
                dial = last_df;
            }
        }

        (frame, dial, front_plan, observed_back_dial)
    }

    /// Execute one complete ballistic turn from turn-start frame to calibrated fire + post-shot feedback.
    pub fn execute_turn(
        &mut self,
        first_frame: RgbFrame,
        first_det: FrameDetection,
        match_team: &str,
        mut match_memory: Option<&mut MatchMemory>,
    ) -> BallisticShotReport {
        let mut rep = BallisticShotReport::default();
        let turn_t0 = Instant::now();
        let mut frame = first_frame;

        // 0. Close open chat overlay if present
        if detect_battle_chat_open(&frame) {
            self.driver.tap_norm(BTN_CHAT_TOGGLE.0, BTN_CHAT_TOGGLE.1);
            if !self.sleep_check(0.28) {
                rep.reason = "stopped".to_string();
                return rep;
            }
            if let Some(f_c) = self.grab(None) {
                frame = f_c;
            }
        }

        let mut det = self.enrich_detection(&frame, first_det, match_team);
        det = self.refine_detection_with_match_memory(det, match_team, match_memory.as_deref());

        // 0b. Multi-frame blink & viewport-box sanity verification
        let needs_geom_recheck = |d: &FrameDetection, mm: Option<&MatchMemory>| -> bool {
            if d.dx.is_none()
                || d.dy.is_none()
                || !d.facing.is_some_and(|f| f == -1 || f == 1)
            {
                return true;
            }
            if !Self::is_self_dot_in_viewport(d) {
                return true;
            }
            if d.self_dot.as_ref().is_some_and(|s| s.ring_ratio < 0.55) {
                return true;
            }
            if d.enemy_dot.as_ref().is_some_and(|e| e.ring_ratio < 0.55) {
                return true;
            }
            if let Some(m) = mm {
                if d.inworld_enemy_norm.is_none() {
                    if let (Some(pf), Some(pdx)) = (m.last_facing, m.last_dx) {
                        if (pf == -1 || pf == 1) && d.facing != Some(pf) && pdx >= 3.5 {
                            return true;
                        }
                    }
                }
            }
            false
        };

        let geom_quality = |d: &FrameDetection| -> f64 {
            let (Some(sd), Some(ed)) = (d.self_dot.as_ref(), d.enemy_dot.as_ref()) else {
                return -10.0;
            };
            if d.dx.is_none() {
                return -10.0;
            }
            let vp_ok = if Self::is_self_dot_in_viewport(d) {
                10.0
            } else {
                0.0
            };
            let min_rr = sd.ring_ratio.min(ed.ring_ratio);
            vp_ok + min_rr * 6.0 + 0.35 * (sd.score + ed.score)
        };

        if self.analyze_fn.is_some() && needs_geom_recheck(&det, match_memory.as_deref()) {
            let mut best_frame = frame.clone();
            let mut best_det = det.clone();
            let mut best_q = geom_quality(&det);
            for _ in 0..2 {
                if !self.sleep_check((self.cfg.step_delay_s * 1.15).clamp(0.01, 0.26)) {
                    rep.reason = "stopped".to_string();
                    return rep;
                }
                let Some(f_rc) = self.grab(None) else {
                    break;
                };
                let raw_rc = (self.analyze_fn.as_mut().unwrap())(&f_rc);
                let d_rc = self.enrich_detection(&f_rc, raw_rc, match_team);
                let d_rc =
                    self.refine_detection_with_match_memory(d_rc, match_team, match_memory.as_deref());
                if !needs_geom_recheck(&d_rc, match_memory.as_deref()) {
                    best_frame = f_rc;
                    best_det = d_rc;
                    break;
                }
                let q_rc = geom_quality(&d_rc);
                if q_rc > best_q {
                    best_frame = f_rc;
                    best_det = d_rc;
                    best_q = q_rc;
                }
            }
            frame = best_frame;
            det = best_det;
        }

        if det.self_dot.is_some() && !Self::is_self_dot_in_viewport(&det) {
            self.log("⚠ 检测到小地图己方红/蓝点偏离当前视口框（疑似背景杂点），拒绝错误朝向并触发定位恢复");
            det.self_dot = None;
            det.dx = None;
            det.dy = None;
            det.facing = None;
        }

        let (f_rescued, det_rescued) = self.rescue_missing_enemy_geometry(frame, det, match_team);
        frame = f_rescued;
        det = det_rescued;
        // Retry once if wind OCR returned low confidence (e.g. transient bright map glow / VFX).
        if det.wind_conf < 0.30
            && self.analyze_fn.is_some()
            && self.sleep_check((self.cfg.step_delay_s * 0.9).clamp(0.01, 0.16))
        {
            if let Some(f_w) = self.grab(None) {
                let raw_w = (self.analyze_fn.as_mut().unwrap())(&f_w);
                if raw_w.wind_conf > det.wind_conf + 0.15 {
                    det.wind_dir = raw_w.wind_dir;
                    det.wind_mag = raw_w.wind_mag;
                    det.wind_conf = raw_w.wind_conf;
                    frame = f_w;
                }
            }
        }
        rep.start_frame = Some(frame.clone());

        // 0c. Zero-latency previous-shot outcome evaluation
        let turn_idx = match_memory.as_deref().map_or(0, |m| m.turn_counter) + 1;
        let map_fp = if let Some(ref mut mm) = match_memory {
            mm.turn_counter = turn_idx;
            if mm.map_fingerprint.is_empty() {
                let fp = compute_minimap_fingerprint(&det);
                if !fp.is_empty() {
                    mm.map_fingerprint = fp;
                }
            }
            if let Some(prev_snap) = mm.last_shot.take() {
                let ev = evaluate_previous_shot(
                    &prev_snap,
                    &frame,
                    &det,
                    match_team,
                    mm,
                    self.memory_store,
                );
                rep.prev_shot_outcome = ev.outcome;
                if !ev.summary.is_empty() {
                    self.log(&ev.summary);
                }
            }
            mm.map_fingerprint.clone()
        } else {
            compute_minimap_fingerprint(&det)
        };

        let mut active_indestr: Vec<IndestructibleZone> = match_memory
            .as_deref()
            .map(|m| m.indestructible_zones.clone())
            .unwrap_or_default();
        if let Some(store) = self.memory_store {
            if !map_fp.is_empty() {
                for kz in store.get_confirmed_zones(&map_fp, 2) {
                    if let Some(existing) = active_indestr
                        .iter_mut()
                        .find(|z| z.overlaps(&kz, 0.02))
                    {
                        existing.merge_from(&kz, kz.last_seen_ts);
                    } else {
                        active_indestr.push(kz);
                    }
                }
            }
        }
        let active_bands: Vec<BlockedAngleBand> = match_memory
            .as_deref()
            .map(|m| m.blocked_angle_bands.clone())
            .unwrap_or_default();
        let (enemy_hp_before, enemy_hp_src) = read_enemy_hp_ratio_with_source(&frame, match_team);
        let enemy_bi_hp_before = read_battle_info_enemy_hp(&frame, match_team);
        let learned_crater = self
            .memory_store
            .map(|s| s.get_weapon_crater_profile())
            .or_else(|| match_memory.as_deref().map(|m| m.weapon_crater.clone()))
            .unwrap_or_default();
        if let Some(ref mut mm) = match_memory {
            if mm.weapon_crater.observations == 0 && learned_crater.observations > 0 {
                mm.weapon_crater = learned_crater.clone();
            }
        }
        let active_crater =
            WeaponCraterProfile::resolve_for_mode(&self.cfg.weapon_crater_mode, &learned_crater);

        // 0d. Self DEBUFF detection (power-bar 50 cap, crimson status strip, HUD dim cross-check)
        self.active_debuffs = detect_self_debuffs(&frame);
        rep.debuff_tags = self.active_debuffs.tags.clone();
        if self.active_debuffs.has_tactical_debuff() && !self.active_debuffs.tags.is_empty() {
            self.log(&format!(
                "⚠ 检测到己方异常状态（DEBUFF）：[{}] — 自动启用针对性战术适配",
                self.active_debuffs.summary()
            ));
        }

        // 0e. Enemy Stealth/Invisibility persistence: if enemy vanished from minimap while still alive,
        // synthesize target from last confirmed enemy dot (up to 3 turns) and activate Tracking Prop / ×3!
        let mut enemy_is_invisible = false;
        if let Some(ref mut mm) = match_memory {
            if det.enemy_dot.is_none()
                && enemy_hp_before.is_none_or(|hp| hp > 0.005)
                && mm.enemy_invisible_turns < 3
            {
                if let (Some(prev_ed), Some(sd), Some(bw)) = (
                    mm.last_enemy_dot.clone(),
                    det.self_dot.as_ref(),
                    det.box_width.filter(|&w| w > 16.0),
                ) {
                    let ppu_x = bw / self.params.units_per_screen.max(1.0);
                    let mut ppu_y = ppu_x;
                    if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
                        if bh > 12.0 && (1.1..=2.6).contains(&va) {
                            let cy = bh / (self.params.units_per_screen / va).max(1.0);
                            if 0.55 * ppu_x <= cy && cy <= 1.50 * ppu_x {
                                ppu_y = cy;
                            }
                        }
                    }
                    let dx_px = prev_ed.x - sd.x;
                    let dy_px = sd.y - prev_ed.y;
                    det.enemy_dot = Some(prev_ed);
                    det.facing = Some(if dx_px >= 0.0 { 1 } else { -1 });
                    det.dx = Some(dx_px.abs() / ppu_x.max(1e-3));
                    det.dy = Some(dy_px / ppu_y.max(1e-3));
                    mm.enemy_invisible_turns += 1;
                    enemy_is_invisible = true;
                    self.log(&format!(
                        "👁 敌方存活但小地图坐标消失（疑似开启【隐身】第 {} 回合），锁回上次坐标并优先使用跟踪弹/三叉反隐！",
                        mm.enemy_invisible_turns
                    ));
                }
            } else if det.enemy_dot.is_some() {
                mm.enemy_invisible_turns = 0;
            }
        }
        let enemy_high_mitigation = match_memory.as_deref().is_some_and(|m| {
            m.enemy_mitigation_turns > 0
                || m.enemy_mitigation_streak >= 1
                || m.enemy_healed_streak >= 2
        }) || self.active_debuffs.atk_down;

        let slots_init = classify_skill_bar_slots(&frame);
        let (ult_ready_init, ult_glow_init) = detect_ultimate_ready(&frame);
        let cal_before = json!({
            "ms_per_force": round_n(self.calibrator.ms_per_force, 3),
            "offset_ms": round_n(self.calibrator.offset_ms, 2),
            "samples": self.calibrator.samples,
        });

        let (mut dx, mut dy, req_facing_sign) =
            if let (Some(d_dx), Some(d_f)) = (det.dx.filter(|&v| v > 0.05), det.facing.filter(|&f| f == -1 || f == 1)) {
                (d_dx, det.dy.unwrap_or(0.0), d_f)
            } else if let Some(mm) = match_memory.as_deref().filter(|m| m.last_facing.is_some_and(|f| f == -1 || f == 1)) {
                let d_x = mm.last_dx.unwrap_or(8.0);
                let d_y = mm.last_dy.unwrap_or(0.0);
                let f = mm.last_facing.unwrap();
                self.log(&format!(
                    "ℹ 本帧小地图目标暂缺，沿用本局上次确认坐标（距={d_x:.1} 高={d_y:+.1} 朝{}）",
                    if f > 0 { "右" } else { "左" }
                ));
                (d_x, d_y, f)
            } else {
                (8.0, 0.0, 1)
            };
        let req_facing = if req_facing_sign > 0 { "right" } else { "left" };

        let w_dir = det.wind_dir.filter(|&v| (-1..=1).contains(&v)).unwrap_or(0);
        let w_mag = det.wind_mag.unwrap_or(0.0);
        let mut wind_eff = round_n(w_dir as f64 * w_mag * req_facing_sign as f64, 2);

        // 1. Read Angle Dial
        let mut dial = read_angle_dial_state(&frame);
        if dial.sector_min_deg.is_none() && self.sleep_check(self.cfg.step_delay_s.clamp(0.01, 0.18))
        {
            if let Some(f_retry) = self.grab(None) {
                let d_retry = read_angle_dial_state(&f_retry);
                if d_retry.sector_min_deg.is_some() || d_retry.angle_deg.is_some() {
                    frame = f_retry;
                    dial = d_retry;
                }
            }
        }

        let dial_before_json = json!({
            "facing": dial.facing,
            "angle_deg": dial.angle_deg.map(|v| round_n(v, 2)),
            "sector_min_deg": dial.sector_min_deg.map(|v| round_n(v, 2)),
            "sector_max_deg": dial.sector_max_deg.map(|v| round_n(v, 2)),
            "confidence": round_n(dial.confidence, 3),
        });

        if let (Some(lo), Some(hi)) = (dial.sector_min_deg, dial.sector_max_deg) {
            let span = hi - lo;
            if (6.0..=58.0).contains(&span) {
                self.observed_weapon_span_deg = Some(round_n(span, 1));
            }
        }

        let mut plan: Option<BallisticShotPlan> = None;
        let mut alt_facing_dial: Option<AngleDialState> = None;
        if dial.facing.as_deref().is_some_and(|f| f != req_facing) {
            alt_facing_dial = Some(dial.clone());
            // Scenario A: back-facing >90° already yields clean reverse shot
            if dial.sector_max_deg.is_some_and(|v| v >= 92.5) {
                let opts = PlanOptions {
                    det: Some(&det),
                    trident_max_dx: 0.0,
                    tactic_style: &self.cfg.tactic_style,
                    known_weapon_span_deg: self.observed_weapon_span_deg,
                    thick_obstacle_units: self.cfg.thick_obstacle_units,
                    indestructible_zones: &active_indestr,
                    blocked_angle_bands: &active_bands,
                    facing_sign: Some(req_facing_sign),
                    angle_bounds_override: None,
                    prefer_high_lob_drill: false,
                    max_force_override: self.active_max_force(),
                };
                let rev_pre =
                    plan_reverse_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts);
                let rev_sn = det
                    .self_dot
                    .as_ref()
                    .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds));
                let rev_pre_banned = rev_pre.as_ref().is_some_and(|rp| {
                    active_bands.iter().any(|b| {
                        b.matches(
                            rp.target_angle_deg as f64,
                            req_facing_sign,
                            rev_sn.map(|s| s.0),
                            rev_sn.map(|s| s.1),
                        )
                    })
                });
                if let Some(rp) = rev_pre {
                    if !rp.is_dig_shot && !rev_pre_banned && rp.target_force <= 94.0 {
                        self.log(&format!(
                            "🔄 当前背身扇区可达 >90°（[{:.0}°..{:.0}°]），直接启用【反身倒挂】免转身直击：盘角 {}°（等效正向 {}°） / {:.1}力",
                            dial.sector_min_deg.unwrap_or(0.0),
                            dial.sector_max_deg.unwrap_or(0.0),
                            rp.target_dial_deg(),
                            rp.target_angle_deg,
                            rp.target_force
                        ));
                        plan = Some(rp);
                    }
                }
            }

            if plan.is_none() {
                let btn_turn = if req_facing == "right" {
                    BTN_FACE_RIGHT
                } else {
                    BTN_FACE_LEFT
                };
                let dir_cn = if req_facing == "right" { "右▶" } else { "左◀" };
                for turn_try in 0..3 {
                    let nudge_ms = (self.cfg.turn_nudge_ms + turn_try * 35).max(55);
                    self.set_state(
                        "BALLISTIC_TURN",
                        &format!("转向朝敌 ({dir_cn})"),
                        &format!("距离 {dx:.1} 距"),
                    );
                    let cur_cn = if dial.facing.as_deref() == Some("right") {
                        "右"
                    } else {
                        "左"
                    };
                    let extra = if turn_try == 0 {
                        String::new()
                    } else {
                        format!("（第 {} 次校验补按 {nudge_ms}ms）", turn_try + 1)
                    };
                    self.log(&format!("角色当前朝{cur_cn}，轻触向{dir_cn}转向锁敌{extra}"));
                    self.driver.touch_hold_norm(btn_turn.0, btn_turn.1, nudge_ms);
                    if !self.sleep_check(self.cfg.step_delay_s.max(0.18)) {
                        rep.reason = "stopped".to_string();
                        return rep;
                    }
                    if let Some(f_turned) = self.grab(None) {
                        frame = f_turned;
                        dial = read_angle_dial_state(&frame);
                        if dial.facing.is_none() || dial.facing.as_deref() == Some(req_facing) {
                            break;
                        }
                    }
                }
                if dial.facing.as_deref().is_some_and(|f| f != req_facing) {
                    rep.reason = "facing_flip_failed".to_string();
                    let cur_cn = if dial.facing.as_deref() == Some("right") {
                        "右"
                    } else {
                        "左"
                    };
                    self.log(&format!(
                        "⚠ 连续 3 次转向后角色仍朝{cur_cn}（目标朝{dir_cn}），放弃本次发射防止反向打空"
                    ));
                    return rep;
                }
                if dial.sector_min_deg.is_none()
                    && self.sleep_check(self.cfg.step_delay_s.clamp(0.01, 0.18))
                {
                    if let Some(f_r2) = self.grab(None) {
                        let d_r2 = read_angle_dial_state(&f_r2);
                        if d_r2.sector_min_deg.is_some() || d_r2.angle_deg.is_some() {
                            frame = f_r2;
                            dial = d_r2;
                        }
                    }
                }
                if let (Some(lo), Some(hi)) = (dial.sector_min_deg, dial.sector_max_deg) {
                    let span = hi - lo;
                    if (6.0..=58.0).contains(&span) {
                        self.observed_weapon_span_deg = Some(round_n(span, 1));
                    }
                }
            }
        }

        // 2. Plan inside weapon's allowed angle sector (with vertical high-lob bias if enemy pit-drop is viable!)
        let enemy_found_pre = det.enemy_dot.as_ref().and_then(|ed| {
            analyze_terrain_foundation(&det, (ed.x, ed.y), self.params.units_per_screen)
        });
        let enemy_norm_pre = det
            .enemy_dot
            .as_ref()
            .and_then(|ed| minimap_point_to_norm(Some((ed.x, ed.y)), det.minimap_bounds));
        let enemy_indestr_pre = is_floor_indestructible_at_norm(enemy_norm_pre, &active_indestr);
        let pre_pit_decision = evaluate_tactical_attack_decision_with_buffs(
            enemy_found_pre.as_ref(),
            enemy_indestr_pre,
            &active_crater,
            enemy_hp_before,
            dx,
            70,
            false,
            0.0,
            self.cfg.thick_obstacle_units,
            false,
            enemy_high_mitigation,
        );
        let prefer_pit_drill = pre_pit_decision.prefer_high_lob_drill;

        if plan.is_none() {
            let opts = PlanOptions {
                det: Some(&det),
                trident_max_dx: self.cfg.trident_max_dx,
                tactic_style: &self.cfg.tactic_style,
                known_weapon_span_deg: self.observed_weapon_span_deg,
                thick_obstacle_units: self.cfg.thick_obstacle_units,
                indestructible_zones: &active_indestr,
                blocked_angle_bands: &active_bands,
                facing_sign: Some(req_facing_sign),
                angle_bounds_override: None,
                prefer_high_lob_drill: prefer_pit_drill,
                max_force_override: self.active_max_force(),
            };
            plan = plan_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts);

            // Scenario B: probe reverse facing once
            let (f_p, d_p, p_p, obs_back_dial) = self.probe_reverse_facing_if_beneficial(
                frame,
                &det,
                dial,
                plan,
                dx,
                dy,
                wind_eff,
                req_facing_sign,
                req_facing,
                &active_indestr,
                &active_bands,
            );
            frame = f_p;
            dial = d_p;
            plan = p_p;
            if let Some(bd) = obs_back_dial {
                alt_facing_dial = Some(bd);
            }
        }

        // 2b. Slope walk repositioning
        let mut moved_dir: Option<String> = None;
        if plan.as_ref().is_none_or(|p| !p.use_reverse_facing) {
            let (f_s, d_s, dl_s, p_s, dx_s, dy_s, we_s, md) = self.maybe_reposition_on_slope(
                frame,
                det,
                dial,
                plan,
                dx,
                dy,
                wind_eff,
                req_facing_sign,
                req_facing,
                match_team,
                &active_indestr,
                &active_bands,
                turn_t0,
            );
            frame = f_s;
            det = d_s;
            dial = dl_s;
            plan = p_s;
            dx = dx_s;
            dy = dy_s;
            wind_eff = we_s;
            moved_dir = md;
            if moved_dir.is_some() {
                alt_facing_dial = None;
            }
            if moved_dir.is_some() && plan.is_none() {
                let (f_p, d_p, p_p, obs_back_dial) = self.probe_reverse_facing_if_beneficial(
                    frame,
                    &det,
                    dial,
                    plan,
                    dx,
                    dy,
                    wind_eff,
                    req_facing_sign,
                    req_facing,
                    &active_indestr,
                    &active_bands,
                );
                frame = f_p;
                dial = d_p;
                plan = p_p;
                if let Some(bd) = obs_back_dial {
                    alt_facing_dial = Some(bd);
                }
            }
        }
        rep.repositioned_dir = moved_dir.clone();
        rep.stamina_ratio = read_inworld_stamina_ratio(&frame, self.last_self_hp_bar.as_ref());

        if self.is_stopped() {
            rep.reason = "stopped".to_string();
            return rep;
        }

        // 2c. TNT Flight escape (includes urgent escape when self footing is critically close to void drop!)
        let post_walk_self_found = det
            .self_dot
            .as_ref()
            .and_then(|sd| analyze_terrain_foundation(&det, (sd.x, sd.y), self.params.units_per_screen));
        let (post_walk_void_danger, post_walk_void_msg) = assess_self_void_danger(
            &det,
            post_walk_self_found.as_ref(),
            &active_indestr,
            None,
            None,
        );
        if post_walk_void_danger == SelfVoidDanger::Critical && !post_walk_void_msg.is_empty() {
            self.log(&post_walk_void_msg);
        }
        let post_walk_clean_shot = plan.as_ref().is_some_and(|p| {
            !p.is_dig_shot
                && !p.indestructible_blocked
                && !p.obstruction.ceiling_blocked
                && !p.obstruction.out_of_bounds
        });
        let can_win_this_turn = post_walk_clean_shot
            && (enemy_hp_before.is_some_and(|hp| hp <= 0.26)
                || pre_pit_decision.pit_tier == PitDropTier::InstantKill1Turn);

        if post_walk_void_danger == SelfVoidDanger::Critical
            || plan
                .as_ref()
                .is_none_or(|p| !p.use_reverse_facing || p.is_dig_shot)
        {
            if let Some((f_pre_fly, fplan, fly_ang, fly_hold_ms, fly_pre_mark, fly_actual_mark)) =
                self.maybe_execute_flight_escape(
                    frame.clone(),
                    &det,
                    dial.clone(),
                    alt_facing_dial.as_ref(),
                    plan.as_ref(),
                    dx,
                    dy,
                    wind_eff,
                    req_facing_sign,
                    match_team,
                    turn_idx,
                    match_memory.as_deref(),
                    &active_indestr,
                    &active_bands,
                    post_walk_void_danger,
                    can_win_this_turn,
                    turn_t0,
                )
            {
                rep.fired = true;
                rep.flight_used = true;
                rep.dx = Some(round_n(dx, 2));
                rep.dy = Some(round_n(dy, 2));
                rep.wind_eff = wind_eff;
                rep.planned_angle_deg = Some(fplan.target_angle_deg);
                rep.achieved_angle_deg = fly_ang;
                rep.planned_force = Some(fplan.target_force);
                rep.held_fire_ms = fly_hold_ms;
                rep.actual_power_mark = fly_actual_mark;
                rep.pre_fire_frame = Some(f_pre_fly);
                if let Some(ref mut mm) = match_memory {
                    mm.last_flight_turn = Some(turn_idx);
                    mm.last_shot = Some(ShotOutcomeSnapshot {
                        turn_idx,
                        angle_deg: fly_ang.unwrap_or(fplan.target_angle_deg as f64),
                        force: fplan.target_force,
                        dx,
                        dy,
                        wind_eff,
                        facing_sign: if fplan.target_facing == "right" { 1 } else { -1 },
                        was_dig_shot: false,
                        was_flight: true,
                        was_ultimate: false,
                        enemy_hp_before,
                        self_xy_norm: det.self_dot.as_ref().and_then(|sd| {
                            minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds)
                        }),
                        hit_point_norm: None,
                        hit_patch_solid_ratio: None,
                        map_fingerprint: map_fp,
                        flight_expected_norm: Some(fplan.land_xy_norm),
                        enemy_hp_source: String::new(),
                        ..Default::default()
                    });
                }
                rep.telemetry = json!({
                    "match_team": match_team,
                    "dx": rep.dx,
                    "dy": rep.dy,
                    "wind_eff": wind_eff,
                    "prev_shot_outcome": rep.prev_shot_outcome,
                    "flight_used": true,
                    "flight_plan": {
                        "target_facing": fplan.target_facing,
                        "char_facing": fplan.char_facing,
                        "target_angle_deg": fplan.target_angle_deg,
                        "target_dial_deg": fplan.target_dial_deg,
                        "use_reverse_takeoff": fplan.use_reverse_takeoff,
                        "target_force": fplan.target_force,
                        "land_xy_norm": [fplan.land_xy_norm.0, fplan.land_xy_norm.1],
                        "unlocks_clean_attack": fplan.unlocks_clean_attack,
                        "world_verified": fplan.world_verified,
                        "world_clearance_grid_px": fplan.world_clearance_grid_px,
                        "reason": fplan.reason,
                    },
                    "achieved_angle_deg": fly_ang.map(|v| round_n(v, 2)),
                    "held_fire_ms": fly_hold_ms,
                    "pre_shot_power_mark": fly_pre_mark.map(|v| round_n(v, 2)),
                    "actual_power_mark": fly_actual_mark.map(|v| round_n(v, 2)),
                    "fired": true,
                });
                return rep;
            }
        }

        // 2c-a. Tactical PASS card (`PASS` 卡体力 + 涨 0.9 格怒气):
        // When walk & flight escape both failed and we are completely deadlocked against an
        // indestructible wall or strictly unreachable under `力度制约50`, PASS conserves stamina
        // and builds +0.9 rage cleanly instead of slamming shells into steel or bouncing >50 force!
        let trapped_no_way = (plan.as_ref().is_some_and(|p| p.indestructible_blocked)
            && !(self.cfg.use_ultimate
                && self.cfg.ult_pierces_terrain
                && !self.active_debuffs.ult_sealed
                && detect_ultimate_ready(&frame).0))
            || (self.active_debuffs.power_cap.is_some() && plan.is_none() && dx > 7.5);
        if trapped_no_way
            && det.pass_visible == Some(true)
            && !self.active_debuffs.ult_sealed
            && post_walk_void_danger != SelfVoidDanger::Critical
        {
            self.set_state(
                "BALLISTIC_PASS",
                "战略 PASS 卡体力蓄怒",
                "完全不可破障/限幅不可达 · 攒 +0.9 格怒气",
            );
            self.log(
                "⏸ 当前弹道被不可破坏障碍死锁或受【力度制约50】完全不可达且无法走位/飞行脱困，点击【PASS】保留体力并白嫖 +0.9 格怒气！",
            );
            let (ok_pass, _) = self.driver.tap_norm(BTN_PASS_TURN.0, BTN_PASS_TURN.1);
            if ok_pass {
                rep.fired = true;
                rep.pass_used = true;
                rep.dx = Some(round_n(dx, 2));
                rep.dy = Some(round_n(dy, 2));
                rep.wind_eff = wind_eff;
                rep.reason = "tactical_pass_rage_build".to_string();
                rep.pre_fire_frame = Some(frame);
                rep.telemetry = json!({
                    "match_team": match_team,
                    "dx": rep.dx,
                    "dy": rep.dy,
                    "wind_eff": wind_eff,
                    "debuffs": rep.debuff_tags,
                    "pass_used": true,
                    "fired": true,
                    "reason": rep.reason,
                });
                return rep;
            }
        }

        // 2c-b. Steep-slope past-90° rescue: if forward angles are physically unreachable
        // (entire dial sector > 88.5°, e.g. [104°..135°]), first check strong-tailwind blowback;
        // otherwise never fabricate a fake 86°/98.5-force shot or waste Ultimate/props!
        let mut suppress_ultimate = self.active_debuffs.ult_sealed
            || self.active_debuffs.power_uncontrolled
            || self.active_debuffs.accuracy_debuff
            || enemy_is_invisible
            || (self.active_debuffs.atk_down && enemy_hp_before.is_none_or(|hp| hp > 0.35));
        let mut suppress_props = self.active_debuffs.skills_sealed;
        if self.active_debuffs.power_cap.is_some() && plan.is_none() {
            suppress_ultimate = true;
            suppress_props = true;
        }
        let sector_past_90 = is_forward_sector_past_vertical(&dial, self.observed_weapon_span_deg);
        if plan.is_none() && sector_past_90 {
            let wind_opts = PlanOptions {
                det: Some(&det),
                trident_max_dx: 0.0,
                tactic_style: &self.cfg.tactic_style,
                known_weapon_span_deg: self.observed_weapon_span_deg,
                thick_obstacle_units: self.cfg.thick_obstacle_units,
                indestructible_zones: &active_indestr,
                blocked_angle_bands: &active_bands,
                facing_sign: Some(req_facing_sign),
                angle_bounds_override: None,
                prefer_high_lob_drill: false,
                max_force_override: self.active_max_force(),
            };
            if let Some(w_plan) =
                plan_over_vertical_wind_shot(dx, dy, wind_eff, &dial, &self.params, &wind_opts)
            {
                self.log(&format!(
                    "🌬 陡坡全扇区超 90° 但顺风 +{wind_eff:.1} 可回旋命中！采用真实盘角 {}° / {:.1}力（{}）",
                    w_plan.target_angle_deg, w_plan.target_force, w_plan.tier_tag
                ));
                plan = Some(w_plan);
            } else {
                let (raw_lo, _) = resolve_raw_sector_bounds(&dial, self.observed_weapon_span_deg)
                    .unwrap_or((104, 135));
                let thick_floor = has_thick_ground_under_self(&det);
                let (safe_force, safe_tag) = if thick_floor {
                    (12.0, "陡坡低力修坡")
                } else {
                    (28.0, "陡坡受限保底")
                };
                suppress_ultimate = true;
                suppress_props = true;
                self.log(&format!(
                    "⛏ 陡坡全扇区超 90°（下限 {raw_lo}°）且走位/飞行未解困，禁止编造假 86° 盲轰与空放大招，改用 {raw_lo}° / {safe_force:.1}力 平A（{safe_tag}）"
                ));
                let fb_sol = ShotSolution {
                    label: safe_tag.to_string(),
                    angle_deg: raw_lo as f64,
                    force: safe_force,
                    flight_time: 1.4,
                    apex_y: 1.2,
                    impact_angle_deg: 70.0,
                    wind_drift_per_05: 0.05,
                    force_sensitivity: 0.1,
                    branch: ShotBranch::Descending,
                    tag: safe_tag.to_string(),
                };
                plan = Some(BallisticShotPlan {
                    target_angle_deg: raw_lo,
                    target_force: safe_force,
                    solution: fb_sol,
                    obstruction: ObstructionResult::default(),
                    use_trident: false,
                    is_dig_shot: false,
                    tier_tag: safe_tag.to_string(),
                    obstacle_thickness_units: 0.0,
                    indestructible_blocked: false,
                    use_reverse_facing: false,
                });
            }
        }

        // Extreme out-of-range fallback strictly inside weapon's sector (respecting active PowerCap50!)
        let mut plan = plan.unwrap_or_else(|| {
            let max_f = self.active_max_force().unwrap_or(98.5);
            let (w_lo, w_hi) = resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg);
            let (fb_ang, fb_force) =
                best_range_angle_in_sector(dx, dy, wind_eff, w_lo, w_hi, &self.params, max_f)
                    .unwrap_or((if dy >= -1.2 { w_hi } else { w_lo }, max_f.min(92.0)));
            let fb_sol = ShotSolution {
                label: "极限强轰".to_string(),
                angle_deg: fb_ang as f64,
                force: fb_force,
                flight_time: 3.5,
                apex_y: 5.0,
                impact_angle_deg: 45.0,
                wind_drift_per_05: 0.2,
                force_sensitivity: 0.2,
                branch: ShotBranch::Descending,
                tag: "极限强轰".to_string(),
            };
            let fb_obs = if det.terrain_mask.is_some() {
                check_trajectory_obstruction(&det, &fb_sol, dx, dy, wind_eff, &self.params, 140, 2, None)
            } else {
                ObstructionResult::default()
            };
            let thick = if fb_obs.blocked {
                round_n(fb_obs.solid_distance_units, 2)
            } else {
                0.0
            };
            BallisticShotPlan {
                target_angle_deg: fb_ang,
                target_force: fb_force,
                solution: fb_sol,
                obstruction: fb_obs.clone(),
                use_trident: false,
                is_dig_shot: fb_obs.blocked,
                tier_tag: if fb_obs.blocked {
                    "极限破障强轰"
                } else {
                    "极限强轰"
                }
                .to_string(),
                obstacle_thickness_units: thick,
                indestructible_blocked: false,
                use_reverse_facing: false,
            }
        });

        rep.dx = Some(round_n(dx, 2));
        rep.dy = Some(round_n(dy, 2));
        rep.wind_eff = wind_eff;
        rep.planned_angle_deg = Some(plan.target_angle_deg);
        rep.planned_force = Some(plan.target_force);
        rep.reverse_facing = plan.use_reverse_facing;

        // 2d. Facing safety sync
        let want_facing = if plan.use_reverse_facing {
            if req_facing == "right" { "left" } else { "right" }
        } else {
            req_facing
        };
        if dial.facing.as_deref().is_some_and(|f| f != want_facing) {
            let btn_sync = if want_facing == "right" {
                BTN_FACE_RIGHT
            } else {
                BTN_FACE_LEFT
            };
            for sync_try in 0..2 {
                if self.is_stopped() {
                    rep.reason = "stopped".to_string();
                    return rep;
                }
                self.driver
                    .touch_hold_norm(btn_sync.0, btn_sync.1, 155 + sync_try * 65);
                if !self.sleep_check((self.cfg.step_delay_s * 0.9).max(0.18)) {
                    rep.reason = "stopped".to_string();
                    return rep;
                }
                if let Some(f_sy) = self.grab(None) {
                    frame = f_sy;
                    let d_sy = read_angle_dial_state(&frame);
                    if d_sy.facing.is_some() || d_sy.angle_deg.is_some() {
                        dial = d_sy;
                    }
                    if dial.facing.as_deref() == Some(want_facing) {
                        break;
                    }
                }
            }
            if dial.facing.as_deref().is_some_and(|f| f != want_facing) && !plan.use_reverse_facing {
                let opts = PlanOptions {
                    det: Some(&det),
                    trident_max_dx: 0.0,
                    tactic_style: &self.cfg.tactic_style,
                    known_weapon_span_deg: self.observed_weapon_span_deg,
                    thick_obstacle_units: self.cfg.thick_obstacle_units,
                    indestructible_zones: &active_indestr,
                    blocked_angle_bands: &active_bands,
                    facing_sign: Some(req_facing_sign),
                    angle_bounds_override: None,
                    prefer_high_lob_drill: false,
                    max_force_override: self.active_max_force(),
                };
                if let Some(rev_rescue) =
                    plan_reverse_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts)
                {
                    self.log(&format!(
                        "🔄 回转正向受阻，自动切换有效反身倒挂弹道 {}°/{:.1}力 避免反向开炮",
                        rev_rescue.target_dial_deg(),
                        rev_rescue.target_force
                    ));
                    plan = rev_rescue;
                    rep.planned_angle_deg = Some(plan.target_angle_deg);
                    rep.planned_force = Some(plan.target_force);
                    rep.reverse_facing = true;
                }
            }
        }

        // 3. Closed-loop Angle Dial servoing FIRST
        if self.is_stopped() {
            rep.reason = "stopped".to_string();
            return rep;
        }
        let servo_deadline = turn_t0 + Duration::from_secs_f64(8.5);
        let (f_sv, mut final_dial) =
            self.servo_angle_closed_loop(frame, plan.target_dial_deg(), Some(servo_deadline));
        frame = f_sv;
        if self.is_stopped() {
            rep.reason = "stopped".to_string();
            return rep;
        }

        if plan.use_reverse_facing && final_dial.is_some_and(|fd| fd <= 90.5) {
            self.log(&format!(
                "⚠ 反身倒挂调角受限在 {:.1}°（≤90°），自动转回正向 {req_facing} 常规攻击避免空过回合...",
                final_dial.unwrap_or(90.0)
            ));
            let btn_back_fwd = if req_facing == "right" {
                BTN_FACE_RIGHT
            } else {
                BTN_FACE_LEFT
            };
            for turn_try in 0..3 {
                if self.is_stopped() {
                    rep.reason = "stopped".to_string();
                    return rep;
                }
                let nudge_ms = (self.cfg.turn_nudge_ms + turn_try * 35).max(55);
                self.driver
                    .touch_hold_norm(btn_back_fwd.0, btn_back_fwd.1, nudge_ms);
                if !self.sleep_check((self.cfg.step_delay_s * 0.85).max(0.16)) {
                    rep.reason = "stopped".to_string();
                    return rep;
                }
                if let Some(f_fb) = self.grab(None) {
                    frame = f_fb;
                    dial = read_angle_dial_state(&frame);
                    if dial.facing.is_none() || dial.facing.as_deref() == Some(req_facing) {
                        break;
                    }
                }
            }
            if dial.facing.as_deref().is_some_and(|f| f != req_facing) {
                rep.reason = "reverse_angle_clamped_below_90".to_string();
                return rep;
            }

            let opts = PlanOptions {
                det: Some(&det),
                trident_max_dx: self.cfg.trident_max_dx,
                tactic_style: &self.cfg.tactic_style,
                known_weapon_span_deg: self.observed_weapon_span_deg,
                thick_obstacle_units: self.cfg.thick_obstacle_units,
                indestructible_zones: &active_indestr,
                blocked_angle_bands: &active_bands,
                facing_sign: Some(req_facing_sign),
                angle_bounds_override: None,
                prefer_high_lob_drill: false,
                max_force_override: self.active_max_force(),
            };
            let fb_plan = plan_ballistic_turn(dx, dy, wind_eff, &dial, &self.params, &opts)
                .unwrap_or_else(|| {
                    let max_f = self.active_max_force().unwrap_or(98.5);
                    let (w_lo, w_hi) =
                        resolve_allowed_angle_bounds(&dial, self.observed_weapon_span_deg);
                    let (fb_ang, fb_force) = best_range_angle_in_sector(
                        dx,
                        dy,
                        wind_eff,
                        w_lo,
                        w_hi,
                        &self.params,
                        max_f,
                    )
                    .unwrap_or((if dy >= -1.2 { w_hi } else { w_lo }, max_f.min(92.0)));
                    let fb_sol = ShotSolution {
                        label: "极限强轰".to_string(),
                        angle_deg: fb_ang as f64,
                        force: fb_force,
                        flight_time: 3.5,
                        apex_y: 5.0,
                        impact_angle_deg: 45.0,
                        wind_drift_per_05: 0.2,
                        force_sensitivity: 0.2,
                        branch: ShotBranch::Descending,
                        tag: "极限强轰".to_string(),
                    };
                    let fb_obs = if det.terrain_mask.is_some() {
                        check_trajectory_obstruction(
                            &det,
                            &fb_sol,
                            dx,
                            dy,
                            wind_eff,
                            &self.params,
                            140,
                            2,
                            None,
                        )
                    } else {
                        ObstructionResult::default()
                    };
                    BallisticShotPlan {
                        target_angle_deg: fb_ang,
                        target_force: fb_force,
                        solution: fb_sol,
                        obstruction: fb_obs.clone(),
                        use_trident: false,
                        is_dig_shot: fb_obs.blocked,
                        tier_tag: if fb_obs.blocked {
                            "极限破障强轰"
                        } else {
                            "极限强轰"
                        }
                        .to_string(),
                        obstacle_thickness_units: if fb_obs.blocked {
                            round_n(fb_obs.solid_distance_units, 2)
                        } else {
                            0.0
                        },
                        indestructible_blocked: false,
                        use_reverse_facing: false,
                    }
                });
            plan = fb_plan;
            rep.planned_angle_deg = Some(plan.target_angle_deg);
            rep.planned_force = Some(plan.target_force);
            rep.reverse_facing = false;
            let (f_sv2, fd2) = self.servo_angle_closed_loop(frame, plan.target_dial_deg(), None);
            frame = f_sv2;
            final_dial = fd2;
            if self.is_stopped() {
                rep.reason = "stopped".to_string();
                return rep;
            }
        }

        let final_ang = final_dial.map(|fd| {
            if plan.use_reverse_facing {
                round_n(180.0 - fd, 2)
            } else {
                fd
            }
        });
        rep.achieved_angle_deg = final_ang;

        let mut fire_force = plan.target_force;
        let is_planned_slope_dig =
            plan.tier_tag == "陡坡低力修坡" || plan.tier_tag == "陡坡受限保底";
        let is_planned_wind_curve =
            plan.tier_tag == "顺风回旋高抛" || plan.tier_tag == "顺风回旋破障";
        let max_fire_f = self.active_max_force().unwrap_or(99.0);
        if let Some(fa) = final_ang {
            if !is_planned_slope_dig
                && (fa - plan.target_angle_deg as f64).abs() >= 0.8
                && (fa > 2.0 || dy < -0.08)
            {
                if let Some(re_sol) = solve_force_for_angle(
                    dx,
                    dy,
                    wind_eff,
                    fa.round(),
                    &self.params,
                    max_fire_f,
                    false,
                    None,
                ) {
                    if (4.0..=max_fire_f).contains(&re_sol.force) {
                        fire_force = round_n(re_sol.force, 1);
                        rep.planned_force = Some(fire_force);
                        if det.terrain_mask.is_some()
                            && det.self_dot.is_some()
                            && det.enemy_dot.is_some()
                        {
                            let obs_final = check_trajectory_obstruction(
                                &det,
                                &re_sol,
                                dx,
                                dy,
                                wind_eff,
                                &self.params,
                                160,
                                2,
                                None,
                            );
                            if obs_final.blocked && !plan.is_dig_shot {
                                let raw_obs_f = check_trajectory_obstruction(
                                    &det,
                                    &re_sol,
                                    dx,
                                    dy,
                                    wind_eff,
                                    &self.params,
                                    160,
                                    0,
                                    None,
                                );
                                let thick_f = round_n(
                                    if raw_obs_f.blocked {
                                        raw_obs_f.solid_distance_units
                                    } else {
                                        obs_final.solid_distance_units * 0.4
                                    },
                                    2,
                                );
                                self.log(&format!(
                                    "🚧 实测调角锁定在 {fa:.1}°（受限未达 {}°）且该弹道受掩体阻挡（厚 {thick_f:.2} 距），自动切换破障连招",
                                    plan.target_angle_deg
                                ));
                                let tag_f = if plan.use_reverse_facing {
                                    "反身倒挂破障"
                                } else if thick_f >= self.cfg.thick_obstacle_units {
                                    "双连发破厚障"
                                } else {
                                    "穿山破掩体"
                                };
                                plan = BallisticShotPlan {
                                    target_angle_deg: fa.round() as i32,
                                    target_force: fire_force,
                                    solution: re_sol,
                                    obstruction: obs_final,
                                    use_trident: false,
                                    is_dig_shot: true,
                                    tier_tag: tag_f.to_string(),
                                    obstacle_thickness_units: thick_f,
                                    indestructible_blocked: false,
                                    use_reverse_facing: plan.use_reverse_facing,
                                };
                            }
                        }
                    }
                } else {
                    if (fa - plan.target_angle_deg as f64).abs() >= 8.0 {
                        suppress_ultimate = true;
                        self.log(&format!(
                            "🛡 实测调角受限在 {fa:.1}°（偏离计划 {}° 且无有效命中解），强制保留满怒必杀避免空大",
                            plan.target_angle_deg
                        ));
                    }
                    if fa <= 88.5 {
                        // Clamped barrel angle exceeds 99 force for exact landing; solve closest-landing
                        // force strictly for the actual achieved angle rather than firing stale angle's force.
                        let fa_i = fa.round() as i32;
                        if let Some((_, best_f)) = best_range_angle_in_sector(
                            dx,
                            dy,
                            wind_eff,
                            fa_i,
                            fa_i,
                            &self.params,
                            max_fire_f.min(98.5),
                        ) {
                            fire_force = round_n(best_f, 1);
                            rep.planned_force = Some(fire_force);
                            self.log(&format!(
                                "📐 实测角 {fa:.1}° 超出满力直达，按实际角度重算最接近落点力度 {fire_force:.1}"
                            ));
                        }
                    }
                }
            }

            // Hard safety guardrail: never fire full-power blind shots or burn Ultimate/props
            // backward past 90° unless an exact tailwind blowback solution was verified.
            if !plan.use_reverse_facing
                && fa > 90.5
                && !is_planned_slope_dig
                && !is_planned_wind_curve
            {
                let wind_hit_ok = wind_eff >= 3.5
                    && solve_force_for_angle(
                        dx,
                        dy,
                        wind_eff,
                        fa.round(),
                        &self.params,
                        99.0,
                        false,
                        None,
                    )
                    .is_some();
                if !wind_hit_ok {
                    suppress_ultimate = true;
                    suppress_props = true;
                    let safe_f = if has_thick_ground_under_self(&det) {
                        12.0
                    } else {
                        28.0
                    };
                    fire_force = safe_f;
                    rep.planned_force = Some(fire_force);
                    plan.tier_tag = if safe_f <= 15.0 {
                        "陡坡低力修坡".to_string()
                    } else {
                        "陡坡受限保底".to_string()
                    };
                    self.log(&format!(
                        "⚠ 实测角度锁死在 {fa:.1}°（>90° 朝向背后且无风吹回旋解），拦截满力盲轰与大招，改为 {safe_f:.1}力 平A修坡"
                    ));
                }
            }
        }

        // 4. Evaluate final pit-drop vs damage-boost prop strategy & stack burst props / Ultimate
        let enemy_found_final = det.enemy_dot.as_ref().and_then(|ed| {
            analyze_terrain_foundation(&det, (ed.x, ed.y), self.params.units_per_screen)
        });
        let enemy_norm_final = det
            .enemy_dot
            .as_ref()
            .and_then(|ed| minimap_point_to_norm(Some((ed.x, ed.y)), det.minimap_bounds));
        let enemy_indestr_final =
            is_floor_indestructible_at_norm(enemy_norm_final, &active_indestr);
        let final_path_blocked = plan.is_dig_shot || plan.obstruction.blocked;
        let mut final_tactical_decision = evaluate_tactical_attack_decision_with_buffs(
            enemy_found_final.as_ref(),
            enemy_indestr_final,
            &active_crater,
            enemy_hp_before,
            dx,
            final_ang
                .map(|v| v.round() as i32)
                .unwrap_or(plan.target_angle_deg),
            final_path_blocked,
            plan.obstacle_thickness_units,
            self.cfg.thick_obstacle_units,
            false,
            enemy_high_mitigation,
        );
        if final_tactical_decision.hold_heavy_burst_for_mitigation {
            suppress_ultimate = true;
        }
        // Under accuracy scatter, power-uncontrolled, or invisible enemy (without pit-drop),
        // favor ×3 spread or lighter prop combo instead of burning double damage_boost blindly.
        if (self.active_debuffs.accuracy_debuff
            || self.active_debuffs.power_uncontrolled
            || enemy_is_invisible)
            && !final_path_blocked
            && !final_tactical_decision.is_pit_drop_attempt
        {
            if dx <= 10.5 {
                final_tactical_decision.prop_queue =
                    vec!["trident".into(), "damage_boost".into()];
            } else {
                final_tactical_decision.prop_queue = vec!["damage_boost".into()];
            }
        }

        // 4b. Angle-Break Aiming (`打前趴/后仰`): on clean, non-pit-drop, non-lethal mid/long-range shots
        // over destructible terrain without accuracy/power DEBUFFs, apply a subtle +0.22u rear bias
        // so the blast tilts the enemy's footing and disrupts their return firing sector!
        let ach_ang_f = final_ang.unwrap_or(plan.target_angle_deg as f64);
        if !final_path_blocked
            && !final_tactical_decision.is_pit_drop_attempt
            && !enemy_indestr_final
            && !enemy_is_invisible
            && !self.active_debuffs.accuracy_debuff
            && !self.active_debuffs.power_uncontrolled
            && !is_planned_slope_dig
            && dx >= 5.5
            && (48.0..=85.0).contains(&ach_ang_f)
            && enemy_hp_before.is_none_or(|hp| hp > 0.35)
        {
            if let Some(ab_sol) = solve_force_for_angle(
                dx + 0.22,
                dy,
                wind_eff,
                ach_ang_f.round(),
                &self.params,
                max_fire_f - 1.5,
                false,
                None,
            ) {
                let ab_clear = det.terrain_mask.is_none()
                    || !check_trajectory_obstruction(
                        &det,
                        &ab_sol,
                        dx + 0.22,
                        dy,
                        wind_eff,
                        &self.params,
                        140,
                        1,
                        None,
                    )
                    .blocked;
                if ab_clear && (ab_sol.force - fire_force).abs() <= 2.2 {
                    fire_force = round_n(ab_sol.force, 1);
                    rep.planned_force = Some(fire_force);
                }
            }
        }
        // Final hard power-cap clamp so we NEVER exceed 50 under `力度制约50` and bounce back!
        if let Some(cap_f) = self.active_max_force() {
            if fire_force > cap_f {
                fire_force = round_n(cap_f, 1);
                rep.planned_force = Some(fire_force);
            }
        }

        let est_hold_s = self.calibrator.hold_ms_for_force(fire_force) as f64 / 1000.0;
        let rem_prop_budget_s =
            (13.8 - turn_t0.elapsed().as_secs_f64() - est_hold_s).max(0.35);
        let (f_pr, props_used, ult_used) = self.activate_burst_props_and_ultimate(
            frame,
            &plan,
            &final_tactical_decision,
            moved_dir.is_some(),
            Some(rem_prop_budget_s),
            !suppress_ultimate,
            !suppress_props,
            enemy_is_invisible,
        );
        frame = f_pr;
        rep.props_used = props_used.clone();
        rep.ultimate_used = ult_used;

        // Persist ONLY high-confidence confirmed geometry (including last_enemy_dot for stealth recall!)
        if let Some(ref mut mm) = match_memory {
            if !enemy_is_invisible
                && det.dx.is_some()
                && det.facing.is_some_and(|f| f == -1 || f == 1)
            {
                let self_ok = det
                    .self_dot
                    .as_ref()
                    .is_none_or(|s| s.score >= 6.0 && s.ring_ratio >= 0.60);
                let enemy_ok = det
                    .enemy_dot
                    .as_ref()
                    .is_none_or(|e| e.score >= 6.5 && e.ring_ratio >= 0.65);
                if self_ok && enemy_ok {
                    mm.last_dx = Some(dx);
                    mm.last_dy = Some(dy);
                    mm.last_facing = Some(req_facing_sign);
                    if let Some(ref sd) = det.self_dot {
                        mm.last_self_xy = Some((sd.x, sd.y));
                    }
                    if let Some(ref ed) = det.enemy_dot {
                        mm.last_enemy_xy = Some((ed.x, ed.y));
                        mm.last_enemy_dot = Some(ed.clone());
                    }
                }
            }
        }

        // 5. Calibrated Power Bar charge & release
        if self.is_stopped() {
            rep.reason = "stopped".to_string();
            return rep;
        }
        let (_, pre_shot_mark) = estimate_power_bar_state(&frame);
        rep.pre_fire_frame = Some(frame);
        let hold_ms = self.calibrator.hold_ms_for_force(fire_force);
        rep.held_fire_ms = hold_ms;

        let mut combo_parts = props_used.clone();
        if ult_used {
            combo_parts.push("必杀".to_string());
        }
        let combo_txt = if combo_parts.is_empty() {
            "平A".to_string()
        } else {
            combo_parts.join("+")
        };
        let disp_ang_hdr = if plan.use_reverse_facing {
            format!(
                "盘{}°→{}°",
                final_dial.unwrap_or(plan.target_dial_deg() as f64).round() as i32,
                final_ang.unwrap_or(plan.target_angle_deg as f64).round() as i32
            )
        } else {
            format!(
                "{}°",
                final_ang.unwrap_or(plan.target_angle_deg as f64).round() as i32
            )
        };
        self.set_state(
            "BALLISTIC_FIRE",
            &format!("真弹道蓄力轰炸 ({} {disp_ang_hdr} / {fire_force:.1}力)", plan.tier_tag),
            &format!("连招[{combo_txt}] · 按住 {hold_ms}ms"),
        );

        let (ok_fire, _) = self
            .driver
            .touch_hold_norm(BTN_FIRE.0, BTN_FIRE.1, hold_ms);
        if !ok_fire {
            rep.reason = "fire_touch_failed".to_string();
            rep.telemetry = json!({
                "match_team": match_team,
                "dx": rep.dx,
                "dy": rep.dy,
                "wind_dir": det.wind_dir,
                "wind_mag": det.wind_mag,
                "wind_eff": wind_eff,
                "facing_required": req_facing,
                "dial_before": dial_before_json,
                "planned_angle_deg": rep.planned_angle_deg,
                "achieved_angle_deg": rep.achieved_angle_deg,
                "reverse_facing": plan.use_reverse_facing,
                "planned_force": rep.planned_force,
                "held_fire_ms": hold_ms,
                "props_used": props_used,
                "ultimate_used": ult_used,
                "fired": false,
                "reason": rep.reason,
            });
            return rep;
        }

        rep.fired = true;

        // Save shot outcome snapshot for zero-latency evaluation + online crater profiling on next turn
        if let Some(ref mut mm) = match_memory {
            let hp_norm = if plan.is_dig_shot {
                minimap_point_to_norm(plan.obstruction.hit_point, det.minimap_bounds)
            } else {
                None
            };
            let hp_solid = hp_norm.and_then(|hn| measure_solid_ratio_at_norm(&det, hn, 6));
            let shells_fired = estimate_shells_fired(&props_used, ult_used);
            mm.last_shot = Some(ShotOutcomeSnapshot {
                turn_idx,
                angle_deg: final_ang.unwrap_or(plan.target_angle_deg as f64),
                force: fire_force,
                dx,
                dy,
                wind_eff,
                facing_sign: req_facing_sign,
                was_dig_shot: plan.is_dig_shot,
                was_flight: false,
                was_ultimate: ult_used,
                enemy_hp_before,
                self_xy_norm: det
                    .self_dot
                    .as_ref()
                    .and_then(|sd| minimap_point_to_norm(Some((sd.x, sd.y)), det.minimap_bounds)),
                hit_point_norm: hp_norm,
                hit_patch_solid_ratio: hp_solid,
                map_fingerprint: map_fp,
                flight_expected_norm: None,
                enemy_hp_source: enemy_hp_src,
                enemy_bi_hp_before,
                was_pit_drop_shot: final_tactical_decision.is_pit_drop_attempt,
                shells_fired,
                enemy_xy_norm: enemy_norm_final,
                enemy_floor_solid_before: enemy_found_final.as_ref().map(|ef| ef.under_solid_ratio),
                units_per_screen: self.params.units_per_screen,
                pre_terrain_mask: det.terrain_mask.clone(),
                pre_minimap_bounds: det.minimap_bounds,
                pre_terrain_scale: det.terrain_scale,
            });
        }

        // 6. Post-shot crimson marker readout & online calibrator update (skipped under PowerCap50 / PowerUncontrolled!)
        if self.sleep_check((self.cfg.step_delay_s * 1.4).max(0.32)) {
            if let Some(f_after) = self.grab(det.inworld_enemy_norm) {
                let (_, pm_raw, anchored) = estimate_power_bar_state_ex(&f_after);
                // Ignore unanchored reads (e.g. instant-kill Victory screen replacing HUD power bar).
                let pm = if anchored { pm_raw } else { None };
                rep.post_shot_frame = Some(f_after);
                rep.actual_power_mark = pm;
                if self.power_calibrator_safe() {
                    self.calibrator
                        .observe_actual_force(fire_force, hold_ms, pm, pre_shot_mark);
                }
            }
        }

        let slot_json: Vec<Value> = slots_init
            .iter()
            .map(|s| {
                json!({
                    "index": s.index,
                    "kind": s.kind,
                    "available": s.available,
                    "brightness": round_n(s.brightness, 1),
                })
            })
            .collect();

        rep.telemetry = json!({
            "match_team": match_team,
            "dx": rep.dx,
            "dy": rep.dy,
            "minimap_debug": {
                "box_rect": det.box_rect.map(|b| [round_n(b[0], 1), round_n(b[1], 1), round_n(b[2], 1), round_n(b[3], 1)]),
                "box_color": det.box_color,
                "inworld_src": det.inworld_fusion_source,
                "self_dot": det.self_dot.as_ref().map(|d| [round_n(d.x, 1), round_n(d.y, 1), round_n(d.score, 2), round_n(d.ring_ratio, 2)]),
                "enemy_dot": det.enemy_dot.as_ref().map(|d| [round_n(d.x, 1), round_n(d.y, 1), round_n(d.score, 2), round_n(d.ring_ratio, 2)]),
                "n_red": det.red_dots.len(),
                "n_blue": det.blue_dots.len(),
            },
            "wind_dir": det.wind_dir,
            "wind_mag": det.wind_mag.map(|v| round_n(v, 2)),
            "wind_conf": round_n(det.wind_conf, 3),
            "wind_eff": wind_eff,
            "facing_required": req_facing,
            "dial_before": dial_before_json,
            "dial_after_slope": {
                "facing": dial.facing,
                "angle_deg": dial.angle_deg.map(|v| round_n(v, 2)),
                "sector_min_deg": dial.sector_min_deg.map(|v| round_n(v, 2)),
                "sector_max_deg": dial.sector_max_deg.map(|v| round_n(v, 2)),
            },
            "repositioned_dir": moved_dir,
            "stamina_ratio": rep.stamina_ratio.map(|v| round_n(v, 3)),
            "plan": {
                "tier_tag": plan.tier_tag,
                "target_angle_deg": plan.target_angle_deg,
                "target_dial_deg": plan.target_dial_deg(),
                "use_reverse_facing": plan.use_reverse_facing,
                "target_force": round_n(fire_force, 2),
                "is_dig_shot": plan.is_dig_shot,
                "obstacle_thickness_units": round_n(plan.obstacle_thickness_units, 2),
                "obstructed": plan.obstruction.blocked,
                "hit_progress": round_n(plan.obstruction.hit_progress, 3),
                "solid_distance_units": round_n(plan.obstruction.solid_distance_units, 2),
                "pit_tier": format!("{:?}", final_tactical_decision.pit_tier),
                "pit_reason": final_tactical_decision.reason,
                "weapon_crater": {
                    "depth_u": active_crater.depth_per_shell_u,
                    "width_u": active_crater.width_per_shell_u,
                    "shape": active_crater.shape_tag(),
                    "obs": active_crater.observations,
                },
                "self_void_danger": format!("{:?}", post_walk_void_danger),
            },
            "skill_slots_before": slot_json,
            "ultimate_ready_before": ult_ready_init,
            "ultimate_glow_before": round_n(ult_glow_init, 3),
            "ultimate_used": ult_used,
            "flight_used": false,
            "pass_used": false,
            "debuffs": rep.debuff_tags,
            "enemy_is_invisible": enemy_is_invisible,
            "enemy_high_mitigation": enemy_high_mitigation,
            "reverse_facing": plan.use_reverse_facing,
            "prev_shot_outcome": rep.prev_shot_outcome,
            "indestructible_zones_count": active_indestr.len(),
            "blocked_angle_bands_count": active_bands.len(),
            "props_used": props_used,
            "achieved_angle_deg": final_ang.map(|v| round_n(v, 2)),
            "achieved_dial_deg": final_dial.map(|v| round_n(v, 2)),
            "held_fire_ms": hold_ms,
            "pre_shot_power_mark": pre_shot_mark.map(|v| round_n(v, 2)),
            "actual_power_mark": rep.actual_power_mark.map(|v| round_n(v, 2)),
            "calibrator_before": cal_before,
            "calibrator_after": {
                "ms_per_force": round_n(self.calibrator.ms_per_force, 3),
                "offset_ms": round_n(self.calibrator.offset_ms, 2),
                "samples": self.calibrator.samples,
            },
            "fired": true,
        });

        let w_txt = if wind_eff > 0.05 {
            format!("顺风+{wind_eff:.1}")
        } else if wind_eff < -0.05 {
            format!("逆风{wind_eff:.1}")
        } else {
            "无风".to_string()
        };
        let ang_txt = if plan.use_reverse_facing {
            let d_txt = final_dial
                .map(|v| format!("{v:.1}°"))
                .unwrap_or_else(|| format!("{}°", plan.target_dial_deg()));
            let w_ang_txt = final_ang
                .map(|v| format!("{v:.1}°"))
                .unwrap_or_else(|| format!("{}°", plan.target_angle_deg));
            format!("盘角{d_txt}(反身等效{w_ang_txt})")
        } else {
            final_ang
                .map(|v| format!("{v:.1}°"))
                .unwrap_or_else(|| format!("{}°", plan.target_angle_deg))
        };
        let pm_txt = rep
            .actual_power_mark
            .map(|v| format!(" → 实测红标 {v:.1}力"))
            .unwrap_or_default();
        self.log(&format!(
            "🔥 真弹道发射 [{}]：距={dx:.1} 高={dy:+.1} {w_txt} | 角度={ang_txt} 目标={fire_force:.1}力 (按住{hold_ms}ms{pm_txt}) | 连招=[{combo_txt}]",
            plan.tier_tag
        ));
        rep
    }
}
