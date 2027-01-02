//! Sniper pure-touch ADB auto-farm visual detectors and background state machine
//! supporting both `sniper_farm` (`神枪手+血杯自伤/挖坑/PASS`) and `ballistic_ai` (`全程真弹道AI强杀`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map};
use tnt_ai::{
    classify_skill_bar_slots, detect_self_debuffs, detect_ultimate_ready,
    estimate_power_bar_state_ex, BallisticTurnConfig, BallisticTurnExecutor, BattleMemoryStore,
    MatchMemory, PowerChargeCalibrator,
};
use tnt_core::physics::PhysicsParams;
use tnt_core::profiles::{get_exe_dir, get_rust_user_data_dir};
use tnt_core::version::APP_VERSION;
use tnt_platform::adb_driver::AdbDriver;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    analyze_rois, clamp_safe_target_xy, classify_game_scene, detect_active_stage_x_norm,
    detect_active_turn_team_from_top_bar, detect_angle_dial_facing, detect_battle_chat_open,
    detect_battle_info_rows, detect_inworld_character_hp_bar, detect_inworld_character_hp_bar_raw,
    detect_login_or_splash_screen, detect_pass_button, detect_room_matching_countdown,
    detect_server_disconnected_banner, detect_settlement_or_popup, detect_start_game_button,
    detect_startup_crash_report_screen, detect_turn_countdown, populate_detection_terrain,
    reassign_team_on_detection, AnalyzeRoisOptions, FrameDetection, InWorldHpBar,
    MinimapTerrainCache, RgbF32, SceneClassification, SceneTracker, MINIMAP_ROI, PASS_ROI,
    SCENE_BATTLE, SCENE_LOADING, SCENE_ROOM, TALL_MINIMAP_ROI, WIND_ROI,
};

use crate::recorder::{
    save_full_screen_jpg, AutoBattleMatchRecorder, ARCHIVE_SCREEN_JPG_QUALITY,
    ARCHIVE_SCREEN_MAX_HEIGHT, ARCHIVE_SCREEN_MAX_WIDTH, DEFAULT_MAX_FRAMES_PER_AUTO_MATCH,
    DEFAULT_MAX_TOTAL_LOG_MB, DEFAULT_UNIFIED_MAX_MATCHES,
};

fn is_dev_unlimited_recording() -> bool {
    get_exe_dir().join("dev_unlimited.flag").is_file()
        || get_rust_user_data_dir().join("dev_unlimited.flag").is_file()
}

pub const BTN_START_GAME: (f64, f64) = (0.892, 0.665);
pub const BTN_MINIMAP_TOGGLE: (f64, f64) = (0.801, 0.050);
pub const BTN_BATTLE_INFO_TOGGLE: (f64, f64) = (0.849, 0.050);
pub const BTN_SNIPER_SKILL: (f64, f64) = (0.268, 0.678);
#[allow(clippy::approx_constant)]
pub const BTN_BUFF_SLOT_1: (f64, f64) = (0.318, 0.773);
pub const BTN_SKILL_SLOT_2: (f64, f64) = (0.388, 0.785);
pub const BTN_SKILL_SLOT_3: (f64, f64) = (0.458, 0.785);
pub const BTN_PASS_TURN: (f64, f64) = (0.502, 0.240);
pub const BTN_MOVE_LEFT: (f64, f64) = (0.068, 0.794);
pub const BTN_MOVE_RIGHT: (f64, f64) = (0.222, 0.796);
pub const BTN_FIRE: (f64, f64) = (0.891, 0.862);
pub const BTN_CHAT_TOGGLE: (f64, f64) = (0.047, 0.560);

const FIELD_Y1: f64 = 0.13;
const FIELD_Y2: f64 = 0.735;
const FIELD_X1: f64 = 0.032;
const FIELD_X2: f64 = 0.968;
const MAX_DEBUG_IMAGES: usize = 100;

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// User-configurable parameters for pure-touch ADB auto-farm / Battle AI.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoFarmConfig {
    pub adb_path: String,
    pub device_serial: String,
    /// `"sniper_farm" | "ballistic_ai"`
    pub combat_mode: String,
    /// `"smart_siege" | "high_lob"`
    pub ballistic_tactic: String,
    pub ballistic_allow_slope_walk: bool,
    pub ballistic_allow_flight_escape: bool,
    pub ballistic_all_in_props: bool,
    pub ballistic_use_ultimate: bool,
    pub ballistic_ult_pierces_terrain: bool,
    pub ballistic_weapon_crater_mode: String,
    pub power_ms_per_force: f64,
    pub power_offset_ms: f64,
    pub auto_start_in_room: bool,
    pub physics_params: Option<PhysicsParams>,
    pub use_sniper_skill: bool,
    /// `"self_damage" | "dig_bury" | "pass_turn"`
    pub afk_turn_action: String,
    pub self_buff_taps: u32,
    pub self_move_hold_ms: i32,
    pub self_fire_hold_ms: i32,
    pub sniper_fire_hold_ms: i32,
    pub max_matches: u32,
    pub auto_dismiss_popups: bool,
    pub quick_flip_card: bool,
    pub save_debug_screens: bool,
    pub fallback_team: String,
    pub units_per_screen: f64,
}

impl Default for AutoFarmConfig {
    fn default() -> Self {
        Self {
            adb_path: String::new(),
            device_serial: String::new(),
            combat_mode: "sniper_farm".to_string(),
            ballistic_tactic: "smart_siege".to_string(),
            ballistic_allow_slope_walk: true,
            ballistic_allow_flight_escape: true,
            ballistic_all_in_props: true,
            ballistic_use_ultimate: true,
            ballistic_ult_pierces_terrain: false,
            ballistic_weapon_crater_mode: "auto".to_string(),
            power_ms_per_force: 50.95,
            power_offset_ms: 152.0,
            auto_start_in_room: true,
            physics_params: None,
            use_sniper_skill: true,
            afk_turn_action: "self_damage".to_string(),
            self_buff_taps: 2,
            self_move_hold_ms: 240,
            self_fire_hold_ms: 65,
            sniper_fire_hold_ms: 75,
            max_matches: 0,
            auto_dismiss_popups: true,
            quick_flip_card: true,
            save_debug_screens: true,
            fallback_team: "red".to_string(),
            units_per_screen: 12.0,
        }
    }
}

/// Live runtime telemetry exposed to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoFarmStats {
    pub state: String,
    pub state_label: String,
    pub detail: String,
    pub device_label: String,
    pub matches_started: u32,
    pub matches_completed: u32,
    pub sniper_shots: u32,
    pub self_shots: u32,
    pub pass_turns: u32,
    pub ballistic_shots: u32,
    pub ballistic_hits: u32,
    pub ballistic_evaluated: u32,
    pub flight_escapes: u32,
    pub popups_dismissed: u32,
    pub last_power_mark: Option<f64>,
    pub last_target_norm: Option<(f64, f64)>,
    pub elapsed_secs: f64,
    pub paused_reason: String,
    #[serde(default)]
    pub utility_task: String,
    #[serde(default)]
    pub utility_done: u32,
    #[serde(default)]
    pub utility_remaining: Option<u32>,
    #[serde(default)]
    pub utility_special_hits: u32,
    #[serde(default)]
    pub utility_accounts_done: u32,
}

impl Default for AutoFarmStats {
    fn default() -> Self {
        Self {
            state: "IDLE".to_string(),
            state_label: "已停止".to_string(),
            detail: String::new(),
            device_label: String::new(),
            matches_started: 0,
            matches_completed: 0,
            sniper_shots: 0,
            self_shots: 0,
            pass_turns: 0,
            ballistic_shots: 0,
            ballistic_hits: 0,
            ballistic_evaluated: 0,
            flight_escapes: 0,
            popups_dismissed: 0,
            last_power_mark: None,
            last_target_norm: None,
            elapsed_secs: 0.0,
            paused_reason: String::new(),
            utility_task: String::new(),
            utility_done: 0,
            utility_remaining: None,
            utility_special_hits: 0,
            utility_accounts_done: 0,
        }
    }
}

fn is_playable_field(y: usize, x: usize, h: usize, w: usize) -> bool {
    let fy1 = (h as f64 * FIELD_Y1) as usize;
    let fy2 = (h as f64 * FIELD_Y2) as usize;
    let fx1 = (w as f64 * FIELD_X1) as usize;
    let fx2 = (w as f64 * FIELD_X2) as usize;
    if !(fy1 <= y && y < fy2 && fx1 <= x && x < fx2) {
        return false;
    }
    if y < (h as f64 * 0.44) as usize && x < (w as f64 * 0.24) as usize {
        return false;
    }
    if y < (h as f64 * 0.27) as usize
        && x >= (w as f64 * 0.44) as usize
        && x < (w as f64 * 0.56) as usize
    {
        return false;
    }
    if y < (h as f64 * 0.34) as usize && x >= (w as f64 * 0.79) as usize {
        return false;
    }
    if y >= (h as f64 * 0.63) as usize && x < (w as f64 * 0.20) as usize {
        return false;
    }
    if y >= (h as f64 * 0.635) as usize
        && y < (h as f64 * 0.725) as usize
        && x >= (w as f64 * 0.242) as usize
        && x < (w as f64 * 0.296) as usize
    {
        return false;
    }
    if y >= (h as f64 * 0.625) as usize && x >= (w as f64 * 0.855) as usize {
        return false;
    }
    true
}

/// Pick `"left"` or `"right"` for a slight pure-touch nudge on cooldown self-damage turns.
pub fn choose_self_move_direction(
    frame: &RgbFrame,
    det: Option<&FrameDetection>,
    self_shot_idx: u32,
    last_dir: Option<&str>,
) -> &'static str {
    if self_shot_idx > 0 {
        if last_dir == Some("left") {
            return "right";
        }
        if last_dir == Some("right") {
            return "left";
        }
    }
    let facing = detect_angle_dial_facing(frame);
    if let Some(sd) = det.and_then(|d| d.self_dot.as_ref()) {
        let mm_w = (frame.width as f64 * (MINIMAP_ROI[2] - MINIMAP_ROI[0])).max(1.0);
        let x_frac = sd.x / mm_w;
        if x_frac >= 0.56 {
            return "left";
        }
        if x_frac <= 0.44 {
            return "right";
        }
    }
    match facing {
        Some("right") => "left",
        Some("left") => "right",
        _ => {
            if self_shot_idx.is_multiple_of(2) {
                "left"
            } else {
                "right"
            }
        }
    }
}

/// Detect whether the Sniper direct-hit skill button `(0.268, 0.678)` is READY vs COOLDOWN.
pub fn detect_sniper_skill_ready(frame: &RgbFrame) -> (bool, f64, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return (false, 0.0, 0.0);
    }
    let y1 = (h as f64 * 0.640) as usize;
    let y2 = ((h as f64 * 0.720) as usize).min(h);
    let x1 = (w as f64 * 0.246) as usize;
    let x2 = ((w as f64 * 0.292) as usize).min(w);
    let rh = y2.saturating_sub(y1);
    let rw = x2.saturating_sub(x1);
    if rh < 8 || rw < 8 {
        return (false, 0.0, 0.0);
    }
    let half_w = rw as f64 * 0.5;
    let half_h = rh as f64 * 0.5;
    let mut in_n = 0usize;
    let mut ctr_n = 0usize;
    let mut bright_cnt = 0usize;
    let mut purple_cnt = 0usize;
    let mut star_cnt = 0usize;

    for row in 0..rh {
        let dy = (row as f64 - half_h) / half_h;
        let fy = y1 + row;
        for col in 0..rw {
            let dx = (col as f64 - half_w) / half_w;
            let dist = dx.hypot(dy);
            if dist >= 0.72 {
                continue;
            }
            let fx = x1 + col;
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            in_n += 1;
            if r > 165 && g > 175 && b > 215 {
                bright_cnt += 1;
            }
            if r > 130 && b > 210 && b > g + 35 {
                purple_cnt += 1;
            }
            if dist < 0.38 {
                ctr_n += 1;
                if r > 210 && g > 205 && b > 230 {
                    star_cnt += 1;
                }
            }
        }
    }
    let br = if in_n > 0 {
        bright_cnt as f64 / in_n as f64
    } else {
        0.0
    };
    let pc = if in_n > 0 {
        purple_cnt as f64 / in_n as f64
    } else {
        0.0
    };
    let cs = if ctr_n > 0 {
        star_cnt as f64 / ctr_n as f64
    } else {
        0.0
    };
    let ready = br >= 0.045 && pc >= 0.035 && cs >= 0.020;
    (ready, round_n(br, 4), round_n(pc, 4))
}

/// Sky-independent sliding-window structural detector for the active Sniper buff icon.
pub fn detect_sniper_active_badge(frame: &RgbFrame) -> (bool, f64, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return (false, 0.0, 0.0);
    }
    let y1 = (h as f64 * 0.625) as usize;
    let y2 = ((h as f64 * 0.705) as usize).min(h);
    let rh = y2.saturating_sub(y1);
    let win_w = ((w as f64 * 0.045).round() as usize).max(8);
    if rh < 8 || win_w < 8 {
        return (false, 0.0, 0.0);
    }
    let x_start = (w as f64 * 0.735) as usize;
    let x_end = ((w as f64 * 0.912) as usize).min(w).saturating_sub(win_w);
    if x_end < x_start {
        return (false, 0.0, 0.0);
    }

    let strip_w = (x_end - x_start) + win_w;
    let cy = rh / 2;
    let cx = win_w / 2;
    let cr_r = ((rh.min(win_w) as f64 * 0.22) as usize).max(3);

    let mut ring_m = vec![false; rh * win_w];
    let mut inner_m = vec![false; rh * win_w];
    let mut ring_tot = 0usize;
    let mut inner_tot = 0usize;
    for r_i in 0..rh {
        let dy = (r_i as f64 - cy as f64) / (rh as f64 * 0.5).max(1.0);
        for c_i in 0..win_w {
            let dx = (c_i as f64 - cx as f64) / (win_w as f64 * 0.5).max(1.0);
            let d = dx.hypot(dy);
            if (0.72..=0.94).contains(&d) {
                ring_m[r_i * win_w + c_i] = true;
                ring_tot += 1;
            }
            if d < 0.72 {
                inner_m[r_i * win_w + c_i] = true;
                inner_tot += 1;
            }
        }
    }

    let mut p_all = vec![false; rh * strip_w];
    let mut c_all = vec![false; rh * strip_w];
    let mut w_all = vec![false; rh * strip_w];
    let mut d_all = vec![false; rh * strip_w];
    for r_i in 0..rh {
        let fy = y1 + r_i;
        for c_i in 0..strip_w {
            let fx = x_start + c_i;
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            let pos = r_i * strip_w + c_i;
            p_all[pos] = r > 110 && b > 200 && b > g + 35;
            c_all[pos] = r > 165 && g > 175 && b > 215;
            w_all[pos] = r > 215 && g > 210 && b > 230;
            d_all[pos] = r < 75 && g < 85 && b < 130;
        }
    }

    let step_x = ((w as f64 * 0.004).round() as usize).max(2);
    let win_area = (rh * win_w) as f64;
    let mut best_score = -1.0f64;
    let mut best_res = (false, 0.0, 0.0);

    let mut ox = 0usize;
    while ox <= x_end - x_start {
        let mut p_cnt = 0usize;
        let mut c_cnt = 0usize;
        let mut d_ring_cnt = 0usize;
        let mut p_in_cnt = 0usize;
        for r_i in 0..rh {
            let row_s = r_i * strip_w + ox;
            let row_m = r_i * win_w;
            for c_i in 0..win_w {
                let ps = row_s + c_i;
                let pm_idx = row_m + c_i;
                if p_all[ps] {
                    p_cnt += 1;
                    if inner_m[pm_idx] {
                        p_in_cnt += 1;
                    }
                }
                if c_all[ps] {
                    c_cnt += 1;
                }
                if ring_m[pm_idx] && d_all[ps] {
                    d_ring_cnt += 1;
                }
            }
        }
        let purple = p_cnt as f64 / win_area;
        let cyan_ring = c_cnt as f64 / win_area;
        if (0.045..=0.145).contains(&purple) && (0.035..=0.115).contains(&cyan_ring) {
            let cy0 = cy.saturating_sub(cr_r);
            let cy1 = (cy + cr_r + 1).min(rh);
            let cx0 = (ox + cx).saturating_sub(cr_r);
            let cx1 = (ox + cx + cr_r + 1).min(strip_w);
            let mut w_cnt = 0usize;
            let mut w_tot = 0usize;
            for r_i in cy0..cy1 {
                for c_i in cx0..cx1 {
                    w_tot += 1;
                    if w_all[r_i * strip_w + c_i] {
                        w_cnt += 1;
                    }
                }
            }
            let ctr_w = if w_tot > 0 {
                w_cnt as f64 / w_tot as f64
            } else {
                0.0
            };
            let dark_ring = if ring_tot > 0 {
                d_ring_cnt as f64 / ring_tot as f64
            } else {
                0.0
            };
            let in_p = if inner_tot > 0 {
                p_in_cnt as f64 / inner_tot as f64
            } else {
                0.0
            };
            if ctr_w >= 0.025 && dark_ring >= 0.26 && in_p >= 0.09 {
                let sc = ctr_w * 2.0 + dark_ring + in_p;
                if sc > best_score {
                    best_score = sc;
                    best_res = (true, round_n(purple, 4), round_n(cyan_ring, 4));
                }
            }
        }
        ox += step_x;
    }

    best_res
}

/// Detect the centered white circular network-sync spinner (`🔄`) over a dimmed battle screen.
pub fn detect_center_loading_spinner(frame: &RgbFrame) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return false;
    }
    let mut sum_f = 0.0f64;
    let mut cnt_f = 0usize;
    let mut y = (h as f64 * 0.20) as usize;
    while y < (h as f64 * 0.75) as usize {
        let mut x = (w as f64 * 0.20) as usize;
        while x < (w as f64 * 0.80) as usize {
            let p = (y * w + x) * 3;
            sum_f += frame.data[p] as f64 + frame.data[p + 1] as f64 + frame.data[p + 2] as f64;
            cnt_f += 3;
            x += 4;
        }
        y += 4;
    }
    if cnt_f == 0 || (sum_f / cnt_f as f64) >= 88.0 {
        return false;
    }

    let cy1 = (h as f64 * 0.455) as usize;
    let cy2 = ((h as f64 * 0.545) as usize).min(h);
    let cx1 = (w as f64 * 0.470) as usize;
    let cx2 = ((w as f64 * 0.530) as usize).min(w);
    if cy2 <= cy1 || cx2 <= cx1 {
        return false;
    }
    let mut w_cnt = 0usize;
    let tot = (cy2 - cy1) * (cx2 - cx1);
    for fy in cy1..cy2 {
        for fx in cx1..cx2 {
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            if mn > 220 && (mx - mn) < 20 {
                w_cnt += 1;
            }
        }
    }
    let w_frac = w_cnt as f64 / tot as f64;
    if !(0.0020..=0.14).contains(&w_frac) {
        return false;
    }

    for (ry1f, ry2f) in [(0.41, 0.445), (0.555, 0.59)] {
        let hy1 = (h as f64 * ry1f) as usize;
        let hy2 = ((h as f64 * ry2f) as usize).min(h);
        let hx1 = (w as f64 * 0.46) as usize;
        let hx2 = ((w as f64 * 0.54) as usize).min(w);
        if hy2 <= hy1 || hx2 <= hx1 {
            return false;
        }
        let mut h_on = 0usize;
        let h_tot = (hy2 - hy1) * (hx2 - hx1);
        for fy in hy1..hy2 {
            for fx in hx1..hx2 {
                let p = (fy * w + fx) * 3;
                let mn = frame.data[p].min(frame.data[p + 1]).min(frame.data[p + 2]);
                if mn > 215 {
                    h_on += 1;
                }
            }
        }
        if (h_on as f64 / h_tot as f64) > 0.015 {
            return false;
        }
    }
    true
}

/// Detect the blue-ring + warm-crosshair Sniper targeting scope on any map sky.
pub fn detect_sniper_scope(frame: &RgbFrame) -> Option<(f64, f64, i32)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return None;
    }
    if !detect_sniper_active_badge(frame).0 {
        return None;
    }

    let step = if h >= 480 { 2usize } else { 1usize };
    let sh = h.div_ceil(step);
    let sw = w.div_ceil(step);
    let mut cyan = vec![false; sh * sw];
    let mut reticle = vec![false; sh * sw];
    let mut cyan_total = 0usize;

    for sy in 0..sh {
        let fy = sy * step;
        for sx in 0..sw {
            let fx = sx * step;
            let in_play = sy >= (sh as f64 * 0.08) as usize
                && sy < (sh as f64 * 0.74) as usize
                && sx >= (sw as f64 * 0.03) as usize
                && sx < (sw as f64 * 0.97) as usize
                && !(sy < (sh as f64 * 0.26) as usize
                    && sx >= (sw as f64 * 0.44) as usize
                    && sx < (sw as f64 * 0.56) as usize)
                && !(sy >= (sh as f64 * 0.63) as usize && sx < (sw as f64 * 0.20) as usize)
                && !(sy >= (sh as f64 * 0.635) as usize
                    && sy < (sh as f64 * 0.725) as usize
                    && sx >= (sw as f64 * 0.242) as usize
                    && sx < (sw as f64 * 0.296) as usize)
                && !(sy >= (sh as f64 * 0.635) as usize && sx >= (sw as f64 * 0.855) as usize);
            if !in_play {
                continue;
            }
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            if b > 165 && g > 110 && r < 100 && (b - r) > 85 {
                cyan[sy * sw + sx] = true;
                cyan_total += 1;
            }
            if r > 180 && g > 65 && g < 165 && (r - g) > 55 && b < 170 {
                reticle[sy * sw + sx] = true;
            }
        }
    }
    if cyan_total < 60 {
        return None;
    }

    let build_ii = |mask: &[bool]| -> Vec<i32> {
        let mut ii = vec![0i32; (sh + 1) * (sw + 1)];
        for y in 0..sh {
            let mut row_acc = 0i32;
            for x in 0..sw {
                row_acc += i32::from(mask[y * sw + x]);
                ii[(y + 1) * (sw + 1) + (x + 1)] = ii[y * (sw + 1) + (x + 1)] + row_acc;
            }
        }
        ii
    };
    let c_int = build_ii(&cyan);
    let o_int = build_ii(&reticle);
    let box_sum = |ii: &[i32], x1: usize, y1: usize, x2: usize, y2: usize| -> i32 {
        ii[y2 * (sw + 1) + x2] - ii[y1 * (sw + 1) + x2] - ii[y2 * (sw + 1) + x1]
            + ii[y1 * (sw + 1) + x1]
    };

    let win_r = ((sw as f64 * 0.045).round() as usize).max(14);
    let inner_r = (win_r / 3).max(5);
    let stride = (win_r / 3).max(6);
    let mut best_score = 0i32;
    let mut best_xy: Option<(usize, usize)> = None;

    let mut gy = (sh as f64 * 0.12) as usize;
    while gy < (sh as f64 * 0.72) as usize {
        let y1 = gy.saturating_sub(win_r);
        let y2 = (gy + win_r).min(sh);
        let mut gx = (sw as f64 * 0.06) as usize;
        while gx < (sw as f64 * 0.95) as usize {
            let x1 = gx.saturating_sub(win_r);
            let x2 = (gx + win_r).min(sw);
            let c_cnt = box_sum(&c_int, x1, y1, x2, y2);
            if c_cnt >= 130 {
                let o_cnt = box_sum(&o_int, x1, y1, x2, y2);
                if o_cnt >= 24 {
                    let c_top = box_sum(&c_int, x1, y1, x2, gy);
                    let c_bot = box_sum(&c_int, x1, gy, x2, y2);
                    let c_lft = box_sum(&c_int, x1, y1, gx, y2);
                    let c_rgt = box_sum(&c_int, gx, y1, x2, y2);
                    let near_hud_edge = (gy >= (sh as f64 * 0.52) as usize
                        && (gx <= (sw as f64 * 0.22) as usize
                            || gx >= (sw as f64 * 0.83) as usize))
                        || gy <= (sh as f64 * 0.22) as usize;
                    let sides_ok = if near_hud_edge && o_cnt >= 35 {
                        c_top.min(c_lft).min(c_rgt) >= 16
                    } else {
                        c_top.min(c_bot).min(c_lft).min(c_rgt) >= 18
                    };
                    if sides_ok {
                        let mut sum_x = 0usize;
                        let mut sum_y = 0usize;
                        let mut n_l = 0usize;
                        for ly in y1..y2 {
                            for lx in x1..x2 {
                                if cyan[ly * sw + lx] {
                                    sum_x += lx;
                                    sum_y += ly;
                                    n_l += 1;
                                }
                            }
                        }
                        if n_l > 0 {
                            let cx = (sum_x as f64 / n_l as f64).round() as usize;
                            let cy = (sum_y as f64 / n_l as f64).round() as usize;
                            let ox1 = cx.saturating_sub(win_r);
                            let ox2 = (cx + win_r).min(sw);
                            let oy1 = cy.saturating_sub(win_r);
                            let oy2 = (cy + win_r).min(sh);
                            let outer_area = ((ox2 - ox1) * (oy2 - oy1)).max(1) as f64;
                            let outer_cyan = box_sum(&c_int, ox1, oy1, ox2, oy2) as f64 / outer_area;
                            let ix1 = cx.saturating_sub(inner_r);
                            let ix2 = (cx + inner_r).min(sw);
                            let iy1 = cy.saturating_sub(inner_r);
                            let iy2 = (cy + inner_r).min(sh);
                            let inner_area = ((ix2 - ix1) * (iy2 - iy1)).max(1) as f64;
                            let inner_cyan = box_sum(&c_int, ix1, iy1, ix2, iy2) as f64 / inner_area;
                            let ret_r = ((win_r as f64 * 0.75).round() as usize).max(8);
                            let rx1 = cx.saturating_sub(ret_r);
                            let rx2 = (cx + ret_r).min(sw);
                            let ry1 = cy.saturating_sub(ret_r);
                            let ry2 = (cy + ret_r).min(sh);
                            if box_sum(&o_int, rx1, ry1, rx2, ry2) >= 16 {
                                let mut sub_cnt = 0usize;
                                let mut outer_cnt = 0usize;
                                let mut ring_cnt = 0usize;
                                let mut oct_counts = [0usize; 8];
                                let win_rf = win_r as f64;
                                for py in oy1..oy2 {
                                    let dy = py as f64 - cy as f64;
                                    for px in ox1..ox2 {
                                        if cyan[py * sw + px] {
                                            sub_cnt += 1;
                                            let dx = px as f64 - cx as f64;
                                            let dist = dx.hypot(dy);
                                            if dist > win_rf {
                                                outer_cnt += 1;
                                            }
                                            if dist >= win_rf * 0.50 && dist <= win_rf * 1.05 {
                                                ring_cnt += 1;
                                                let bin = (((dy.atan2(dx) + std::f64::consts::PI)
                                                    * (4.0 / std::f64::consts::PI))
                                                    as isize)
                                                    .clamp(0, 7)
                                                    as usize;
                                                oct_counts[bin] += 1;
                                            }
                                        }
                                    }
                                }
                                let corner_area = (outer_area * 0.215).max(1.0);
                                let corner_frac = outer_cnt as f64 / corner_area;
                                let density_ok = if corner_frac <= 0.06 && o_cnt >= 28 {
                                    outer_cyan <= 0.55 && inner_cyan <= 0.78
                                } else {
                                    outer_cyan <= 0.21 && inner_cyan <= 0.22
                                };
                                let min_ring_px = if near_hud_edge && o_cnt >= 35 { 42 } else { 60 };
                                let min_octs = if near_hud_edge && o_cnt >= 35 { 4 } else { 6 };
                                let octs_ok = oct_counts.iter().filter(|&&c| c >= 6).count() >= min_octs;
                                if sub_cnt >= 60
                                    && corner_frac <= 0.16
                                    && density_ok
                                    && ring_cnt >= min_ring_px
                                    && octs_ok
                                {
                                    let score = c_cnt + c_cnt.min(o_cnt * 2);
                                    if score > best_score {
                                        best_score = score;
                                        best_xy = Some((gx, gy));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            gx += stride;
        }
        gy += stride;
    }

    let (gx, gy) = best_xy?;
    if best_score < 280 {
        return None;
    }
    let x1 = gx.saturating_sub(win_r);
    let x2 = (gx + win_r).min(sw);
    let y1 = gy.saturating_sub(win_r);
    let y2 = (gy + win_r).min(sh);
    let mut sx_sum = 0usize;
    let mut sy_sum = 0usize;
    let mut n_c = 0usize;
    for py in y1..y2 {
        for px in x1..x2 {
            if cyan[py * sw + px] {
                sx_sum += px;
                sy_sum += py;
                n_c += 1;
            }
        }
    }
    if n_c == 0 {
        return None;
    }
    let rx = (sx_sum as f64 / n_c as f64) / sw as f64;
    let ry = (sy_sum as f64 / n_c as f64) / sh as f64;
    Some((round_n(rx, 4), round_n(ry, 4), best_score))
}

/// Fallback minimap dot locator when an extreme-edge enemy dot merges with the viewport box border.
///
/// Strips the 2px viewport-box border lines and scores candidate team-color cores inside a narrow
/// edge band of `box_rect` by requiring a crisp partial black outline ring.
fn find_border_merged_enemy_dot(
    frame: &RgbFrame,
    box_rect: [f64; 4],
    enemy_team: &str,
) -> Option<(f64, f64)> {
    if enemy_team != "red" && enemy_team != "blue" {
        return None;
    }
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return None;
    }
    let mm_y0 = (h as f64 * TALL_MINIMAP_ROI[1]) as usize;
    let mm_y1 = ((h as f64 * TALL_MINIMAP_ROI[3]) as usize).min(h);
    let mm_x0 = (w as f64 * TALL_MINIMAP_ROI[0]) as usize;
    let mm_x1 = ((w as f64 * TALL_MINIMAP_ROI[2]) as usize).min(w);
    let mh = mm_y1.saturating_sub(mm_y0);
    let mw = mm_x1.saturating_sub(mm_x0);
    let [bx1, by1, bx2, by2] = box_rect;
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    if bw < 20.0 || bh < 12.0 || mh < 12 || mw < 12 {
        return None;
    }

    let scale = (h as f64 / 900.0).max(0.55);
    let pad = (4.0 * scale).round().max(4.0) as isize;
    let x1 = ((bx1 as isize) - pad).max(0) as usize;
    let x2 = (((bx2 as isize) + pad + 1).min(mw as isize)).max(x1 as isize) as usize;
    let y1 = ((by1 as isize) - pad).max(0) as usize;
    let y2 = (((by2 as isize) + pad + 1).min(mh as isize)).max(y1 as isize) as usize;
    let ch = y2.saturating_sub(y1);
    let cw = x2.saturating_sub(x1);
    if ch < 12 || cw < 12 {
        return None;
    }

    let b_tol = 1.6 * scale;
    let edge_band_x = (9.5 * scale).max(8.5);
    let edge_band_y = (6.8 * scale).max(6.0);

    let mut team_m = vec![false; ch * cw];
    let mut dark_m = vec![false; ch * cw];
    let mut on_border = vec![false; ch * cw];
    let mut core_m = vec![false; ch * cw];
    let mut cand_pts: Vec<(usize, usize)> = Vec::new();

    for ry in 0..ch {
        let gy = (y1 + ry) as f64;
        let fy = mm_y0 + y1 + ry;
        let on_y_border = (gy - by1).abs() <= b_tol || (gy - by2).abs() <= b_tol;
        let near_y_border = (gy - by1).abs() <= edge_band_y;
        for rx in 0..cw {
            let gx = (x1 + rx) as f64;
            let fx = mm_x0 + x1 + rx;
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            let is_team = if enemy_team == "red" {
                r > 145 && (r - g) > 55 && (r - b) > 55
            } else {
                b > 130 && (b - r) > 45 && g > 70
            };
            let is_dark = r < 62 && g < 62 && b < 62;
            let ob = on_y_border || (gx - bx1).abs() <= b_tol || (gx - bx2).abs() <= b_tol;
            let nb = near_y_border
                || (gx - bx1).abs() <= edge_band_x
                || (gx - bx2).abs() <= edge_band_x;
            let idx = ry * cw + rx;
            team_m[idx] = is_team;
            dark_m[idx] = is_dark;
            on_border[idx] = ob;
            if is_team && !ob {
                core_m[idx] = true;
                if nb {
                    cand_pts.push((ry, rx));
                }
            }
        }
    }
    if cand_pts.len() < 6 {
        return None;
    }

    let r1 = 4.8 * scale;
    let r2 = 5.6 * scale;
    let r_out = 8.4 * scale;
    let mut rdx1 = [0isize; 16];
    let mut rdy1 = [0isize; 16];
    let mut rdx2 = [0isize; 16];
    let mut rdy2 = [0isize; 16];
    let mut odx = [0isize; 16];
    let mut ody = [0isize; 16];
    for k in 0..16 {
        let ang = (k as f64) * (std::f64::consts::TAU / 16.0);
        let (sa, ca) = ang.sin_cos();
        rdx1[k] = (r1 * ca).round() as isize;
        rdy1[k] = (r1 * sa).round() as isize;
        rdx2[k] = (r2 * ca).round() as isize;
        rdy2[k] = (r2 * sa).round() as isize;
        odx[k] = (r_out * ca).round() as isize;
        ody[k] = (r_out * sa).round() as isize;
    }
    let cr = (2.0 * scale).round().max(1.0) as usize;
    let margin = (4.0 * scale).round().max(3.0) as usize;

    let mut best_score = 0.0f64;
    let mut best_pt: Option<(f64, f64)> = None;
    for (cy, cx) in cand_pts {
        if cy < margin || cy + margin >= ch || cx < margin || cx + margin >= cw {
            continue;
        }
        let mut c_on = 0usize;
        let mut c_tot = 0usize;
        for py in (cy - cr)..=(cy + cr) {
            for px in (cx - cr)..=(cx + cr) {
                c_tot += 1;
                if core_m[py * cw + px] {
                    c_on += 1;
                }
            }
        }
        let core_fill = if c_tot > 0 {
            c_on as f64 / c_tot as f64
        } else {
            0.0
        };
        if core_fill < 0.48 {
            continue;
        }
        let mut dark_hits = 0usize;
        let mut outer_team_hits = 0usize;
        for k in 0..16 {
            let nx1 = cx as isize + rdx1[k];
            let ny1 = cy as isize + rdy1[k];
            let nx2 = cx as isize + rdx2[k];
            let ny2 = cy as isize + rdy2[k];
            let h1 = nx1 >= 0
                && ny1 >= 0
                && (nx1 as usize) < cw
                && (ny1 as usize) < ch
                && dark_m[(ny1 as usize) * cw + (nx1 as usize)];
            let h2 = nx2 >= 0
                && ny2 >= 0
                && (nx2 as usize) < cw
                && (ny2 as usize) < ch
                && dark_m[(ny2 as usize) * cw + (nx2 as usize)];
            if h1 || h2 {
                dark_hits += 1;
            }
            let ox = cx as isize + odx[k];
            let oy = cy as isize + ody[k];
            if ox >= 0 && oy >= 0 && (ox as usize) < cw && (oy as usize) < ch {
                let oi = (oy as usize) * cw + (ox as usize);
                if team_m[oi] && !on_border[oi] {
                    outer_team_hits += 1;
                }
            }
        }
        if dark_hits < 6 || (outer_team_hits > 9 && dark_hits < 12) {
            continue;
        }
        let score = core_fill * 1.2 + (dark_hits as f64 / 16.0) * 2.0;
        if score > best_score {
            best_score = score;
            best_pt = Some(((x1 + cx) as f64, (y1 + cy) as f64));
        }
    }

    let (px, py) = best_pt?;
    if best_score < 1.35 {
        return None;
    }
    let u = (px - bx1) / bw;
    let v = (py - by1) / bh;
    if !((-0.05..=1.05).contains(&u) && (-0.05..=1.05).contains(&v)) {
        return None;
    }
    let (sx1, sx2) = detect_active_stage_x_norm(frame);
    let rx = sx1 + (sx2 - sx1) * u;
    Some(clamp_safe_target_xy(rx, v - 0.044))
}

/// Project enemy minimap dot inside the active 1-screen viewport box into normalized screen coords.
pub fn project_enemy_from_minimap(
    det: &FrameDetection,
    frame: Option<&RgbFrame>,
    enemy_team: Option<&str>,
) -> Option<(f64, f64)> {
    let [bx1, by1, bx2, by2] = det.box_rect?;
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    if bw < 20.0 || bh < 12.0 {
        return None;
    }
    if let Some(ref ed) = det.enemy_dot {
        let u = (ed.x - bx1) / bw;
        let v = (ed.y - by1) / bh;
        if (-0.05..=1.05).contains(&u) && (-0.05..=1.05).contains(&v) {
            let (sx1, sx2) = frame.map(detect_active_stage_x_norm).unwrap_or((0.0, 1.0));
            let rx = sx1 + (sx2 - sx1) * u;
            return Some(clamp_safe_target_xy(rx, v - 0.044));
        }
        // High-confidence sole enemy dot cleanly outside viewport box (camera still mid-pan):
        // never hallucinate a border-merged dot inside the unsettled box.
        if det.enemy_count <= 1
            && ed.score >= 7.2
            && ed.ring_ratio >= 0.90
            && (!(-0.08..=1.08).contains(&u) || !(-0.08..=1.08).contains(&v))
        {
            return None;
        }
    }
    if let (Some(fr), Some(team)) = (frame, enemy_team) {
        if team == "red" || team == "blue" {
            return find_border_merged_enemy_dot(fr, [bx1, by1, bx2, by2], team);
        }
    }
    None
}

/// Locate the bright golden-white highlight aura flashed around an enemy after clicking their name.
pub fn detect_enemy_highlight(
    frame: &RgbFrame,
    minimap_hint: Option<(f64, f64)>,
    ref_frame: Option<&RgbFrame>,
) -> Option<(f64, f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return None;
    }
    let step = if h >= 480 { 2usize } else { 1usize };
    let sh = h.div_ceil(step);
    let sw = w.div_ceil(step);

    let use_ref = ref_frame.is_some_and(|rf| rf.width == frame.width && rf.height == frame.height);
    if let (true, Some(rf)) = (use_ref, ref_frame) {
        let mut diff_sum = 0.0f64;
        let mut cnt = 0usize;
        for sy in 0..sh {
            let fy = sy * step;
            for sx in 0..sw {
                let fx = sx * step;
                let p = (fy * w + fx) * 3;
                for c in 0..3 {
                    diff_sum += (frame.data[p + c] as i16 - rf.data[p + c] as i16).abs() as f64;
                    cnt += 1;
                }
            }
        }
        if cnt == 0 || (diff_sum / cnt as f64) >= 22.0 {
            return None;
        }
    }

    let mut gold = vec![false; sh * sw];
    let mut white_core = vec![false; sh * sw];
    let mut gold_cnt = 0usize;
    for sy in 0..sh {
        let fy = sy * step;
        for sx in 0..sw {
            if !is_playable_field(sy, sx, sh, sw) {
                continue;
            }
            let fx = sx * step;
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            let is_g = r > 220 && g > 200 && b > 105 && (r - b) > 20;
            let is_w = r > 238 && g > 228 && b > 175;
            if !is_g && !is_w {
                continue;
            }
            if let (true, Some(rf)) = (use_ref, ref_frame) {
                let ld = ((r - rf.data[p] as i16).abs()
                    + (g - rf.data[p + 1] as i16).abs()
                    + (b - rf.data[p + 2] as i16).abs()) as f64
                    / 3.0;
                if ld <= 18.0 {
                    continue;
                }
            }
            if is_g {
                gold[sy * sw + sx] = true;
                gold_cnt += 1;
            }
            if is_w {
                white_core[sy * sw + sx] = true;
            }
        }
    }
    if use_ref && gold_cnt < 100 {
        return None;
    }

    let build_ii = |mask: &[bool]| -> Vec<i32> {
        let mut ii = vec![0i32; (sh + 1) * (sw + 1)];
        for y in 0..sh {
            let mut acc = 0i32;
            for x in 0..sw {
                acc += i32::from(mask[y * sw + x]);
                ii[(y + 1) * (sw + 1) + (x + 1)] = ii[y * (sw + 1) + (x + 1)] + acc;
            }
        }
        ii
    };
    let g_int = build_ii(&gold);
    let w_int = build_ii(&white_core);
    let box_sum = |ii: &[i32], x1: usize, y1: usize, x2: usize, y2: usize| -> i32 {
        ii[y2 * (sw + 1) + x2] - ii[y1 * (sw + 1) + x2] - ii[y2 * (sw + 1) + x1]
            + ii[y1 * (sw + 1) + x1]
    };

    let win_r = ((sw as f64 * 0.042).round() as usize).max(18);
    let stride = (win_r / 3).max(6);
    let win_area = ((2 * win_r) * (2 * win_r)) as f64;
    let min_g = (win_area * 0.055) as i32;

    let mut best_weighted = 0.0f64;
    let mut best_raw = 0.0f64;
    let mut best_xy: Option<(usize, usize)> = None;

    let mut gy = (sh as f64 * 0.20) as usize;
    while gy < (sh as f64 * 0.69) as usize {
        let y1 = gy.saturating_sub(win_r);
        let y2 = (gy + win_r).min(sh);
        let mut gx = (sw as f64 * 0.07) as usize;
        while gx < (sw as f64 * 0.93) as usize {
            let x1 = gx.saturating_sub(win_r);
            let x2 = (gx + win_r).min(sw);
            let g_cnt = box_sum(&g_int, x1, y1, x2, y2);
            if g_cnt >= min_g {
                let w_cnt = box_sum(&w_int, x1, y1, x2, y2);
                let raw_score = (g_cnt as f64 + w_cnt as f64 * 1.5) / win_area;
                let weight = if let Some((hx, hy)) = minimap_hint {
                    let dist = ((gx as f64 / sw as f64) - hx).hypot((gy as f64 / sh as f64) - hy);
                    if dist <= 0.16 {
                        3.2 - dist * 8.0
                    } else if dist <= 0.26 {
                        1.05
                    } else {
                        0.25
                    }
                } else {
                    1.0
                };
                let weighted = raw_score * weight;
                if weighted > best_weighted {
                    best_weighted = weighted;
                    best_raw = raw_score;
                    best_xy = Some((gx, gy));
                }
            }
            gx += stride;
        }
        gy += stride;
    }

    let (gx, gy) = best_xy?;
    if best_raw < 0.095 {
        return None;
    }
    let x1 = gx.saturating_sub(win_r);
    let x2 = (gx + win_r).min(sw);
    let y1 = gy.saturating_sub(win_r);
    let y2 = (gy + win_r).min(sh);
    let mut sx_sum = 0usize;
    let mut sy_sum = 0usize;
    let mut n = 0usize;
    for py in y1..y2 {
        for px in x1..x2 {
            if gold[py * sw + px] {
                sx_sum += px;
                sy_sum += py;
                n += 1;
            }
        }
    }
    if n == 0 {
        return None;
    }
    let cx = (sx_sum as f64 / n as f64) / sw as f64;
    let cy = (sy_sum as f64 / n as f64) / sh as f64;
    let (tx, ty) = clamp_safe_target_xy(cx, cy + 0.022);
    Some((tx, ty, round_n(best_raw, 4)))
}

type LogCb = Arc<dyn Fn(&str) + Send + Sync>;
type StatsCb = Arc<dyn Fn(&AutoFarmStats) + Send + Sync>;
type FrameCb = Arc<dyn Fn(&RgbFrame, Option<(f64, f64)>) + Send + Sync>;
type MatchDoneCb = Arc<dyn Fn(u32) + Send + Sync>;
type StoppedCb = Arc<dyn Fn(&str) + Send + Sync>;

/// Dedicated background-thread pure-touch ADB auto-farm / Battle AI controller.
pub struct SniperAutoFarmer {
    pub config: AutoFarmConfig,
    debug_dir: Option<PathBuf>,
    expected_package: String,
    fast_watchdog_abort: bool,
    shared_stats: Arc<Mutex<AutoFarmStats>>,
    stop_flag: Arc<AtomicBool>,
    running_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    on_match_completed: Option<MatchDoneCb>,
    on_log: Option<LogCb>,
    on_stats: Option<StatsCb>,
    on_frame: Option<FrameCb>,
    on_stopped: Option<StoppedCb>,
    initial_driver: Option<AdbDriver>,
}

impl SniperAutoFarmer {
    pub fn new(config: AutoFarmConfig, debug_dir: Option<PathBuf>) -> Self {
        Self {
            config,
            debug_dir,
            expected_package: String::new(),
            fast_watchdog_abort: false,
            shared_stats: Arc::new(Mutex::new(AutoFarmStats::default())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            running_flag: Arc::new(AtomicBool::new(false)),
            handle: None,
            on_match_completed: None,
            on_log: None,
            on_stats: None,
            on_frame: None,
            on_stopped: None,
            initial_driver: None,
        }
    }

    pub fn with_driver(mut self, driver: AdbDriver) -> Self {
        self.initial_driver = Some(driver);
        self
    }

    pub fn with_watchdog(mut self, expected_package: String, fast_abort: bool) -> Self {
        self.expected_package = expected_package.trim().to_string();
        self.fast_watchdog_abort = fast_abort;
        self
    }

    pub fn with_on_match_completed(mut self, cb: MatchDoneCb) -> Self {
        self.on_match_completed = Some(cb);
        self
    }

    pub fn with_on_log(mut self, cb: LogCb) -> Self {
        self.on_log = Some(cb);
        self
    }

    pub fn with_on_stats(mut self, cb: StatsCb) -> Self {
        self.on_stats = Some(cb);
        self
    }

    pub fn with_on_frame(mut self, cb: FrameCb) -> Self {
        self.on_frame = Some(cb);
        self
    }

    pub fn with_on_stopped(mut self, cb: StoppedCb) -> Self {
        self.on_stopped = Some(cb);
        self
    }

    pub fn is_running(&self) -> bool {
        self.running_flag.load(Ordering::Acquire)
    }

    pub fn stats_snapshot(&self) -> AutoFarmStats {
        self.shared_stats.lock().unwrap().clone()
    }

    pub fn stop(&self, reason: &str) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(ref cb) = self.on_log {
            cb(&format!(
                "[{}] 收到停止指令：{reason}",
                Local::now().format("%H:%M:%S")
            ));
        }
    }

    pub fn join(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    pub fn start(&mut self) -> bool {
        if self.is_running() {
            return false;
        }
        self.stop_flag.store(false, Ordering::Release);
        self.running_flag.store(true, Ordering::Release);

        let cfg = self.config.clone();
        let debug_dir = self.debug_dir.clone();
        let expected_package = self.expected_package.clone();
        let fast_watchdog_abort = self.fast_watchdog_abort;
        let shared_stats = Arc::clone(&self.shared_stats);
        let stop_flag = Arc::clone(&self.stop_flag);
        let running_flag = Arc::clone(&self.running_flag);
        let on_match_completed = self.on_match_completed.clone();
        let on_log = self.on_log.clone();
        let on_stats = self.on_stats.clone();
        let on_frame = self.on_frame.clone();
        let on_stopped = self.on_stopped.clone();
        let driver = self
            .initial_driver
            .take()
            .unwrap_or_else(|| AdbDriver::new(&cfg.adb_path, &cfg.device_serial));

        let builder = thread::Builder::new().name("tnt-sniper-autofarm".to_string());
        match builder.spawn(move || {
            let mut worker = FarmerWorker::new(
                cfg,
                driver,
                debug_dir,
                expected_package,
                fast_watchdog_abort,
                shared_stats,
                stop_flag,
                on_match_completed,
                on_log,
                on_stats,
                on_frame,
                on_stopped,
            );
            worker.run_loop();
            running_flag.store(false, Ordering::Release);
        }) {
            Ok(h) => {
                self.handle = Some(h);
                true
            }
            Err(_) => {
                self.running_flag.store(false, Ordering::Release);
                false
            }
        }
    }
}

struct FarmerWorker {
    config: AutoFarmConfig,
    driver: AdbDriver,
    debug_dir: Option<PathBuf>,
    expected_package: String,
    fast_watchdog_abort: bool,
    shared_stats: Arc<Mutex<AutoFarmStats>>,
    stop_flag: Arc<AtomicBool>,
    on_match_completed: Option<MatchDoneCb>,
    on_log: Option<LogCb>,
    on_stats: Option<StatsCb>,
    on_frame: Option<FrameCb>,
    on_stopped: Option<StoppedCb>,

    started_at: Instant,
    scene_tracker: SceneTracker,
    terrain_cache: Arc<MinimapTerrainCache>,
    tall_terrain_cache: Arc<MinimapTerrainCache>,
    power_calibrator: PowerChargeCalibrator,
    match_recorder: AutoBattleMatchRecorder,
    battle_memory_store: BattleMemoryStore,

    in_match: bool,
    match_team: String,
    match_team_locked: bool,
    match_team_confidence: u8,
    match_self_shots: u32,
    last_self_move_dir: Option<String>,
    ballistic_match_memory: MatchMemory,
    known_weapon_span_deg: Option<f64>,
    last_start_tap_ts: f64,
    post_shot_until_ts: f64,
    post_shot_min_ts: f64,
    frozen_countdown_sig: Option<Vec<f32>>,
    saw_pass_off_after_shot: bool,
    pass_visible_at_shot: bool,
    turn_banner_seen_ts: f64,
    last_card_tap_ts: f64,
    card_flipped_for_match: bool,
    post_match_settle_latch: bool,
    settle_streak: u32,
    last_popup_tap_ts: f64,
    last_exit_report_tap_ts: f64,
    unknown_since_ts: f64,
    consecutive_popup_taps: u32,
    last_popup_save_ts: f64,
    capture_fail_streak: u32,
}

impl FarmerWorker {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: AutoFarmConfig,
        driver: AdbDriver,
        debug_dir: Option<PathBuf>,
        expected_package: String,
        fast_watchdog_abort: bool,
        shared_stats: Arc<Mutex<AutoFarmStats>>,
        stop_flag: Arc<AtomicBool>,
        on_match_completed: Option<MatchDoneCb>,
        on_log: Option<LogCb>,
        on_stats: Option<StatsCb>,
        on_frame: Option<FrameCb>,
        on_stopped: Option<StoppedCb>,
    ) -> Self {
        let dev_unlim = is_dev_unlimited_recording();
        let rec_base = debug_dir
            .as_ref()
            .and_then(|d| d.parent().map(|p| p.join("auto_matches")));
        let match_recorder = AutoBattleMatchRecorder::new(
            rec_base,
            config.save_debug_screens && debug_dir.is_some(),
            if dev_unlim {
                None
            } else {
                Some(DEFAULT_UNIFIED_MAX_MATCHES)
            },
            if dev_unlim {
                0
            } else {
                DEFAULT_MAX_FRAMES_PER_AUTO_MATCH
            },
            if dev_unlim {
                None
            } else {
                Some(DEFAULT_MAX_TOTAL_LOG_MB)
            },
        );
        // Always persist tactical memory (indestructible zones + weapon crater profile) to
        // `<rust_user_data_dir>/battle_memory.json` regardless of whether match recording is on!
        // (BattleMemoryStore::load seamlessly migrates any legacy `battle_logs/battle_memory.json`.)
        let mem_path = Some(get_rust_user_data_dir().join("battle_memory.json"));
        let power_calibrator =
            PowerChargeCalibrator::new(config.power_ms_per_force, config.power_offset_ms, None);
        let fallback_team = config.fallback_team.clone();

        Self {
            config,
            driver,
            debug_dir,
            expected_package,
            fast_watchdog_abort,
            shared_stats,
            stop_flag,
            on_match_completed,
            on_log,
            on_stats,
            on_frame,
            on_stopped,
            started_at: Instant::now(),
            scene_tracker: SceneTracker::default(),
            terrain_cache: Arc::new(MinimapTerrainCache::new(5, 2)),
            tall_terrain_cache: Arc::new(MinimapTerrainCache::new(5, 2)),
            power_calibrator,
            match_recorder,
            battle_memory_store: BattleMemoryStore::new(mem_path),
            in_match: false,
            match_team: fallback_team,
            match_team_locked: false,
            match_team_confidence: 0,
            match_self_shots: 0,
            last_self_move_dir: None,
            ballistic_match_memory: MatchMemory::default(),
            known_weapon_span_deg: None,
            last_start_tap_ts: -999.0,
            post_shot_until_ts: 0.0,
            post_shot_min_ts: 0.0,
            frozen_countdown_sig: None,
            saw_pass_off_after_shot: false,
            pass_visible_at_shot: true,
            turn_banner_seen_ts: 0.0,
            last_card_tap_ts: -999.0,
            card_flipped_for_match: false,
            post_match_settle_latch: false,
            settle_streak: 0,
            last_popup_tap_ts: -999.0,
            last_exit_report_tap_ts: -999.0,
            unknown_since_ts: 0.0,
            consecutive_popup_taps: 0,
            last_popup_save_ts: -999.0,
            capture_fail_streak: 0,
        }
    }

    fn now_s(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    fn is_stopped(&self) -> bool {
        self.stop_flag.load(Ordering::Relaxed)
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self.is_stopped() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(25)));
        }
        !self.is_stopped()
    }

    fn log(&self, msg: &str) {
        if let Some(ref cb) = self.on_log {
            cb(&format!("[{}] {msg}", Local::now().format("%H:%M:%S")));
        }
    }

    fn update_stats<F: FnOnce(&mut AutoFarmStats)>(&self, f: F) {
        let snap = {
            let mut g = self.shared_stats.lock().unwrap();
            f(&mut g);
            g.elapsed_secs = self.now_s();
            g.clone()
        };
        if let Some(ref cb) = self.on_stats {
            cb(&snap);
        }
    }

    fn set_state(&self, state: &str, label: &str, detail: &str) {
        self.update_stats(|s| {
            s.state = state.to_string();
            s.state_label = label.to_string();
            s.detail = detail.to_string();
        });
    }

    fn emit_frame(&self, frame: &RgbFrame, target: Option<(f64, f64)>) {
        if let Some(ref cb) = self.on_frame {
            cb(frame, target);
        }
    }

    fn reset_match_state(&mut self) {
        self.in_match = false;
        self.match_team = self.config.fallback_team.clone();
        self.match_team_locked = false;
        self.match_team_confidence = 0;
        self.match_self_shots = 0;
        self.last_self_move_dir = None;
        self.ballistic_match_memory = MatchMemory::default();
        self.terrain_cache.reset();
        self.tall_terrain_cache.reset();
        self.post_shot_until_ts = 0.0;
        self.post_shot_min_ts = 0.0;
        self.frozen_countdown_sig = None;
        self.saw_pass_off_after_shot = false;
        self.pass_visible_at_shot = true;
        self.turn_banner_seen_ts = 0.0;
        self.settle_streak = 0;
    }

    fn save_debug_frame(&mut self, frame: &RgbFrame, tag: &str) -> Option<PathBuf> {
        if !self.config.save_debug_screens {
            return None;
        }
        if self.match_recorder.is_active() {
            self.match_recorder.record_anomaly(
                tag,
                "",
                Some(frame),
                tag.starts_with("popup_"),
                None,
            );
            return self.match_recorder.current_match_dir().map(Path::to_path_buf);
        }
        let dir = self.debug_dir.as_ref()?;
        let _ = fs::create_dir_all(dir);
        let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
        let safe: String = tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(32)
            .collect();
        let out = dir.join(format!("{ts}_{safe}.jpg"));
        let ok = save_full_screen_jpg(
            &out,
            frame,
            ARCHIVE_SCREEN_JPG_QUALITY,
            Some(ARCHIVE_SCREEN_MAX_WIDTH),
            Some(ARCHIVE_SCREEN_MAX_HEIGHT),
        );
        let mut jpgs: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("jpg"))
            })
            .collect();
        jpgs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        while jpgs.len() > MAX_DEBUG_IMAGES {
            let old = jpgs.remove(0);
            let _ = fs::remove_file(old);
        }
        ok.then_some(out)
    }

    fn crop_rgb_f32(frame: &RgbFrame, roi: [f64; 4]) -> RgbF32 {
        let h = frame.height as usize;
        let w = frame.width as usize;
        let x1 = (w as f64 * roi[0]) as usize;
        let y1 = (h as f64 * roi[1]) as usize;
        let x2 = ((w as f64 * roi[2]) as usize).min(w).max(x1 + 1);
        let y2 = ((h as f64 * roi[3]) as usize).min(h).max(y1 + 1);
        let cw = x2 - x1;
        let ch = y2 - y1;
        let mut data = vec![0.0f32; ch * cw * 3];
        for r in 0..ch {
            let fy = y1 + r;
            for c in 0..cw {
                let fx = x1 + c;
                let sp = (fy * w + fx) * 3;
                let dp = (r * cw + c) * 3;
                data[dp] = frame.data[sp] as f32 / 255.0;
                data[dp + 1] = frame.data[sp + 1] as f32 / 255.0;
                data[dp + 2] = frame.data[sp + 2] as f32 / 255.0;
            }
        }
        RgbF32 {
            height: ch,
            width: cw,
            data,
        }
    }

    fn subsample_rgb_f32(frame: &RgbFrame) -> RgbF32 {
        let h = frame.height as usize;
        let w = frame.width as usize;
        let step = ((h as f64 / 225.0).round() as usize).max(1);
        let sh = h.div_ceil(step);
        let sw = w.div_ceil(step);
        let mut data = vec![0.0f32; sh * sw * 3];
        for r in 0..sh {
            let fy = r * step;
            for c in 0..sw {
                let fx = c * step;
                let sp = (fy * w + fx) * 3;
                let dp = (r * sw + c) * 3;
                data[dp] = frame.data[sp] as f32 / 255.0;
                data[dp + 1] = frame.data[sp + 1] as f32 / 255.0;
                data[dp + 2] = frame.data[sp + 2] as f32 / 255.0;
            }
        }
        RgbF32 {
            height: sh,
            width: sw,
            data,
        }
    }

    fn analyze_battle_frame(
        &self,
        frame: &RgbFrame,
        need_terrain: bool,
        require_enemy_in_box: bool,
    ) -> (SceneClassification, FrameDetection) {
        let small = Self::subsample_rgb_f32(frame);
        let mm_rgb = Self::crop_rgb_f32(frame, MINIMAP_ROI);
        let wind_rgb = Self::crop_rgb_f32(frame, WIND_ROI);
        let pass_rgb = Self::crop_rgb_f32(frame, PASS_ROI);
        let va = frame.width as f64 / (frame.height.max(1) as f64);

        let scene_cls = classify_game_scene(
            &small,
            Some(&mm_rgb),
            Some(&wind_rgb),
            None,
            None,
            None,
            None,
            0.0,
        );
        if scene_cls.scene != SCENE_BATTLE && !self.in_match {
            let det = FrameDetection {
                viewport_aspect: Some(va),
                scene: scene_cls.scene.clone(),
                scene_confidence: scene_cls.confidence,
                scene_cues: scene_cls.cues.clone(),
                ..Default::default()
            };
            return (scene_cls, det);
        }

        let skip_terrain = !need_terrain || self.config.combat_mode != "ballistic_ai";
        let mut det = analyze_rois(
            &mm_rgb,
            &wind_rgb,
            &AnalyzeRoisOptions {
                units_per_screen: self.config.units_per_screen,
                self_team: &self.match_team,
                enemy_index: 0,
                fallback_box_w: None,
                viewport_aspect: Some(va),
                pass_rgb: Some(&pass_rgb),
                scene_cls: Some(scene_cls.clone()),
                roi_h_frac: MINIMAP_ROI[3] - MINIMAP_ROI[1],
                terrain_cache: if skip_terrain {
                    None
                } else {
                    Some(&self.terrain_cache)
                },
                skip_terrain,
                ..Default::default()
            },
        );

        let frames_enemy = |d: &FrameDetection| -> bool {
            let (Some([bx1, by1, bx2, by2]), Some(ed)) = (d.box_rect, d.enemy_dot.as_ref()) else {
                return false;
            };
            let bw = bx2 - bx1;
            let bh = by2 - by1;
            if bw < 20.0 || bh < 12.0 {
                return false;
            }
            let u = (ed.x - bx1) / bw;
            let v = (ed.y - by1) / bh;
            (-0.05..=1.05).contains(&u) && (-0.05..=1.05).contains(&v)
        };

        // Only fall back to TALL_MINIMAP_ROI when standard minimap actually misses geometry
        // (or in sniper enemy-camera mode when enemy dot isn't framed inside box_rect).
        // Avoids running 2x full minimap + ONNX analysis on ~95% of ballistic_ai frames!
        let need_tall_fallback = det.box_rect.is_none()
            || det.enemy_dot.is_none()
            || (!require_enemy_in_box && det.self_dot.is_none())
            || (require_enemy_in_box && !frames_enemy(&det));

        if need_tall_fallback {
            let mm_tall = Self::crop_rgb_f32(frame, TALL_MINIMAP_ROI);
            let mut det_tall = analyze_rois(
                &mm_tall,
                &wind_rgb,
                &AnalyzeRoisOptions {
                    units_per_screen: self.config.units_per_screen,
                    self_team: &self.match_team,
                    enemy_index: 0,
                    fallback_box_w: None,
                    viewport_aspect: Some(va),
                    pass_rgb: Some(&pass_rgb),
                    scene_cls: Some(scene_cls.clone()),
                    roi_h_frac: TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
                    terrain_cache: if skip_terrain {
                        None
                    } else {
                        Some(&self.tall_terrain_cache)
                    },
                    skip_terrain,
                    ..Default::default()
                },
            );
            let dot_q = |d_opt: Option<&tnt_vision::DotCandidate>| -> f64 {
                d_opt.map_or(0.0, |d| 1.0 + 0.6 * d.ring_ratio + 0.05 * d.score.min(12.0))
            };
            let std_q = if det.box_rect.is_some() { 2.0 } else { 0.0 }
                + dot_q(det.self_dot.as_ref())
                + dot_q(det.enemy_dot.as_ref());
            let tall_bezel = if det_tall
                .minimap_bounds
                .is_some_and(|b| b.3 < mm_tall.height.saturating_sub(6))
            {
                0.35
            } else {
                0.0
            };
            let tall_q = if det_tall.box_rect.is_some() { 2.0 } else { 0.0 }
                + dot_q(det_tall.self_dot.as_ref())
                + dot_q(det_tall.enemy_dot.as_ref())
                + tall_bezel;
            let prefer_tall = if require_enemy_in_box {
                frames_enemy(&det_tall)
                    || (!frames_enemy(&det)
                        && det_tall.box_rect.is_some()
                        && det_tall.enemy_dot.is_some()
                        && det.enemy_dot.is_none())
                    || (det.box_rect.is_none() && det_tall.box_rect.is_some())
                    || (!frames_enemy(&det) && det_tall.box_rect.is_some() && tall_q > std_q + 0.25)
            } else {
                (det.box_rect.is_none() && det_tall.box_rect.is_some())
                    || (det.self_dot.is_none() && det_tall.self_dot.is_some())
                    || (det.enemy_dot.is_none() && det_tall.enemy_dot.is_some())
                    || (det_tall.box_rect.is_some() && tall_q > std_q + 0.25)
            };
            if prefer_tall {
                det_tall.used_tall_minimap = true;
                det = det_tall;
            }
        }

        (scene_cls, det)
    }

    fn lock_self_team_on_turn(&mut self, frame: &RgbFrame, det: &FrameDetection) {
        let rows = detect_battle_info_rows(frame);
        let has_auth_queue = rows.len() >= 2 || (rows.len() == 1 && rows[0].ry <= 0.21);
        let top_team = detect_active_turn_team_from_top_bar(frame);

        if self.match_team_confidence >= 3 {
            if has_auth_queue
                && (rows[0].team == "blue" || rows[0].team == "red")
                && rows[0].team != self.match_team
            {
                let cand_team = rows[0].team.clone();
                let mut vp_confirms = false;
                if let Some([bx1, by1, bx2, by2]) = det.box_rect {
                    let bw = (bx2 - bx1).max(1.0);
                    let bh = (by2 - by1).max(1.0);
                    let in_b = |d: &tnt_vision::DotCandidate| {
                        (bx1 - 0.12 * bw) <= d.x
                            && d.x <= (bx2 + 0.12 * bw)
                            && (by1 - 0.15 * bh) <= d.y
                            && d.y <= (by2 + 0.15 * bh)
                    };
                    let cand_dots = if cand_team == "blue" {
                        &det.blue_dots
                    } else {
                        &det.red_dots
                    };
                    let cur_dots = if self.match_team == "blue" {
                        &det.blue_dots
                    } else {
                        &det.red_dots
                    };
                    vp_confirms = cand_dots.iter().any(in_b) && !cur_dots.iter().any(in_b);
                }
                if top_team == Some(cand_team.as_str()) || vp_confirms {
                    self.match_team = cand_team.clone();
                    self.match_team_locked = true;
                    let src_cn = if top_team == Some(cand_team.as_str()) {
                        "顶部回合头像"
                    } else {
                        "视口点位"
                    };
                    self.log(&format!(
                        "🔄 阵营自愈纠偏：战斗信息首行与{src_cn}一致指向{}，已纠正",
                        if cand_team == "red" { "红队" } else { "蓝队" }
                    ));
                    self.match_recorder
                        .record_team_locked(&cand_team, 3, "battle_info_self_heal");
                }
            }
            return;
        }

        if has_auth_queue {
            let queue_team = rows[0].team.clone();
            if top_team.is_some_and(|tt| (tt == "blue" || tt == "red") && tt != queue_team) {
                return;
            }
            let changed = queue_team != self.match_team || self.match_team_confidence < 3;
            self.match_team = queue_team.clone();
            self.match_team_locked = true;
            self.match_team_confidence = 3;
            if changed {
                self.log(&format!(
                    "本局按战斗信息首行锁定阵营：{}",
                    if queue_team == "red" { "红队" } else { "蓝队" }
                ));
                self.match_recorder
                    .record_team_locked(&queue_team, 3, "battle_info_row0");
            }
            return;
        }

        if self.match_team_confidence < 2 {
            if let Some(tt) = top_team.filter(|t| *t == "blue" || *t == "red") {
                self.match_team = tt.to_string();
                self.match_team_locked = true;
                self.match_team_confidence = 2;
                self.log(&format!(
                    "本局按顶部回合头像锁定阵营：{}",
                    if tt == "red" { "红队" } else { "蓝队" }
                ));
                self.match_recorder
                    .record_team_locked(tt, 2, "top_bar_gold");
                return;
            }
        }

        if self.match_team_confidence >= 1 {
            return;
        }

        let red_hp = detect_inworld_character_hp_bar(frame, "red", None, false, false);
        let blue_hp = detect_inworld_character_hp_bar(frame, "blue", None, false, false);
        if red_hp.is_some() != blue_hp.is_some() {
            self.match_team = if red_hp.is_some() { "red" } else { "blue" }.to_string();
            self.match_team_locked = true;
            self.match_team_confidence = 1;
            self.log(&format!(
                "本局按自身血条锁定阵营：{}",
                if self.match_team == "red" { "红队" } else { "蓝队" }
            ));
            return;
        }
        if let Some(ref it) = det.inferred_team {
            if (it == "blue" || it == "red") && det.inferred_team_tier >= 1 {
                self.match_team = it.clone();
                self.match_team_locked = true;
                self.match_team_confidence = 1;
                self.log(&format!(
                    "本局按小地图锁定阵营：{} (tier={})",
                    if it == "red" { "红队" } else { "蓝队" },
                    det.inferred_team_tier
                ));
                return;
            }
        }
        if let Some([bx1, by1, bx2, by2]) = det.box_rect {
            if !det.blue_dots.is_empty() || !det.red_dots.is_empty() {
                let cx = 0.5 * (bx1 + bx2);
                let cy = 0.5 * (by1 + by2);
                let b_dist = det
                    .blue_dots
                    .iter()
                    .map(|d| (d.x - cx).hypot(d.y - cy))
                    .fold(9999.0f64, f64::min);
                let r_dist = det
                    .red_dots
                    .iter()
                    .map(|d| (d.x - cx).hypot(d.y - cy))
                    .fold(9999.0f64, f64::min);
                if (b_dist - r_dist).abs() >= 12.0 {
                    self.match_team = if b_dist < r_dist { "blue" } else { "red" }.to_string();
                    self.match_team_locked = true;
                    self.match_team_confidence = 1;
                    self.log(&format!(
                        "本局按回合镜头锁定阵营：{}",
                        if self.match_team == "red" { "红队" } else { "蓝队" }
                    ));
                }
            }
        }
    }

    fn is_own_turn_active(
        &self,
        frame: &RgbFrame,
        det: &FrameDetection,
        cd_active: bool,
        cd_span: f64,
    ) -> bool {
        let rows = detect_battle_info_rows(frame);
        let has_auth_queue = rows.len() >= 2 || (rows.len() == 1 && rows[0].ry <= 0.21);
        let top_team = detect_active_turn_team_from_top_bar(frame);

        if det.pass_visible == Some(true) {
            if cd_active {
                return true;
            }
            // On warm orange/gold maps (e.g. Golden Clock / Fireplace), the background can trigger
            // `is_bg_plume` on the countdown ROI even while our own-turn PASS pill is clearly visible.
            // Cross-check with BattleInfo queue, top active-turn badge, or lit skill bar so we never
            // stall for whole turns waiting for orange fraction to drop.
            if self.match_team_locked {
                if has_auth_queue && rows[0].team == self.match_team {
                    return true;
                }
                if top_team == Some(self.match_team.as_str()) {
                    return true;
                }
            } else if (has_auth_queue
                && top_team.is_some_and(|tt| (tt == "blue" || tt == "red") && tt == rows[0].team))
                || Self::is_ballistic_turn_actionable(frame)
            {
                return true;
            }
            return false;
        }
        if !cd_active {
            return false;
        }
        if !(0.08..=0.78).contains(&cd_span) {
            return false;
        }
        if self.match_team_locked {
            if has_auth_queue {
                return rows[0].team == self.match_team;
            }
            if rows.is_empty() {
                if let Some(tt) = top_team {
                    return tt == self.match_team;
                }
            }
            return false;
        }
        if detect_sniper_skill_ready(frame).0 || detect_sniper_active_badge(frame).0 {
            return true;
        }
        has_auth_queue
            && top_team.is_some_and(|tt| (tt == "blue" || tt == "red") && tt == rows[0].team)
    }

    fn tap_norm_logged(&mut self, xy: (f64, f64), label: &str) -> bool {
        let (ok, _) = self.driver.tap_norm(xy.0, xy.1);
        if !ok {
            self.log(&format!("⚠ 触控失败({label}): {}", self.driver.last_error));
        }
        ok
    }

    fn hold_norm_logged(&mut self, xy: (f64, f64), duration_ms: i32, label: &str) -> bool {
        let (ok, _) = self.driver.touch_hold_norm(xy.0, xy.1, duration_ms);
        if !ok {
            self.log(&format!(
                "⚠ 触控长按失败({label}): {}",
                self.driver.last_error
            ));
        }
        ok
    }

    fn fuse_hp_bar_with_hint(
        bar: &InWorldHpBar,
        hint_xy: Option<(f64, f64)>,
    ) -> ((f64, f64), bool) {
        let hp_xy = clamp_safe_target_xy(bar.body_rx, bar.body_ry);
        let Some(hint) = hint_xy else {
            return (hp_xy, false);
        };
        if (hp_xy.1 - hint.1).abs() > 0.092 {
            return (hp_xy, false);
        }
        let is_clipped = bar.span_ratio < 0.82 || bar.span_ratio > 1.16;
        let x_tol = if is_clipped { 0.015 } else { 0.032 };
        if (hp_xy.0 - hint.0).abs() > x_tol {
            return (clamp_safe_target_xy(hint.0, hp_xy.1), true);
        }
        (hp_xy, false)
    }

    fn frame_mean_diff(a: &RgbFrame, b: &RgbFrame) -> f64 {
        if a.width != b.width || a.height != b.height {
            return 99.0;
        }
        let step = if a.height >= 480 { 4usize } else { 2usize };
        let h = a.height as usize;
        let w = a.width as usize;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                let p = (y * w + x) * 3;
                for c in 0..3 {
                    sum += (a.data[p + c] as i16 - b.data[p + c] as i16).abs() as f64;
                    cnt += 1;
                }
                x += step;
            }
            y += step;
        }
        if cnt == 0 {
            0.0
        } else {
            sum / cnt as f64
        }
    }

    #[allow(clippy::type_complexity)]
    fn locate_enemy_on_frames(
        &self,
        frames: &[RgbFrame],
        enemy_team: &str,
    ) -> (Option<(f64, f64)>, Option<(f64, f64)>, String) {
        let mut minimap_hint: Option<(f64, f64)> = None;
        let mut best_bar: Option<InWorldHpBar> = None;
        let mut best_halo: Option<(f64, f64, f64)> = None;

        let eval_slice: &[RgbFrame] =
            if frames.len() >= 2 && Self::frame_mean_diff(&frames[frames.len() - 1], &frames[frames.len() - 2]) >= 3.5 {
                &frames[frames.len() - 1..]
            } else {
                frames
            };

        for (i, f) in eval_slice.iter().enumerate() {
            let (_, det) = self.analyze_battle_frame(f, false, true);
            if let Some(hint) = project_enemy_from_minimap(&det, Some(f), Some(enemy_team)) {
                minimap_hint = Some(hint);
            }
            if let Some(bar) =
                detect_inworld_character_hp_bar_raw(f, enemy_team, minimap_hint, false, false)
            {
                if best_bar.as_ref().is_none_or(|b| bar.score > b.score) {
                    best_bar = Some(bar);
                }
            }
            let ref_f = if eval_slice.len() >= 2 {
                Some(if i == 0 { &eval_slice[1] } else { &eval_slice[i - 1] })
            } else if frames.len() >= 2 {
                Some(&frames[0])
            } else {
                None
            };
            if let Some(halo) = detect_enemy_highlight(f, minimap_hint, ref_f) {
                if best_halo.is_none_or(|h| halo.2 > h.2) {
                    best_halo = Some(halo);
                }
            }
        }

        if let Some(ref bar) = best_bar {
            let (fused_xy, was_fused) = Self::fuse_hp_bar_with_hint(bar, minimap_hint);
            let src = if was_fused {
                format!("敌方血条+小地图横向修正({:.2})", bar.score)
            } else {
                format!("敌方血条({:.2})", bar.score)
            };
            return (Some(fused_xy), minimap_hint, src);
        }
        if let Some((hx, hy, sc)) = best_halo {
            if let Some(mh) = minimap_hint {
                if (hx - mh.0).hypot(hy - mh.1) <= 0.075 {
                    return (Some((hx, hy)), minimap_hint, format!("高亮+小地图({sc:.2})"));
                }
            } else {
                return (Some((hx, hy)), minimap_hint, format!("高亮光圈({sc:.2})"));
            }
        }
        if let Some(mh) = minimap_hint {
            return (Some(mh), minimap_hint, "小地图视口投影".to_string());
        }
        (None, None, "未定位".to_string())
    }

    fn arm_post_shot_wait(&mut self, ref_frame: &RgbFrame, min_wait_s: f64, max_wait_s: Option<f64>) {
        let now = self.now_s();
        let (_, _, _, cd_sig) = detect_turn_countdown(ref_frame);
        let pass_roi = Self::crop_rgb_f32(ref_frame, PASS_ROI);
        self.pass_visible_at_shot = detect_pass_button(&pass_roi);
        self.frozen_countdown_sig = cd_sig.map(|g| g.data);
        self.saw_pass_off_after_shot = false;
        self.post_shot_min_ts = now + min_wait_s.max(1.0);
        let eff_max = max_wait_s.unwrap_or_else(|| (min_wait_s + 5.6).max(8.8));
        self.post_shot_until_ts = now + eff_max.max(min_wait_s + 1.5);
        self.turn_banner_seen_ts = 0.0;
    }

    fn check_post_shot_released(
        &mut self,
        now: f64,
        pass_visible: Option<bool>,
        cd_active: bool,
        cd_sig: Option<&[f32]>,
    ) -> bool {
        if now >= self.post_shot_until_ts {
            return true;
        }
        if !cd_active || (self.pass_visible_at_shot && pass_visible == Some(false)) {
            self.saw_pass_off_after_shot = true;
        }
        if now < self.post_shot_min_ts {
            return false;
        }
        if self.saw_pass_off_after_shot {
            return true;
        }
        if cd_active {
            if let (Some(cur), Some(frozen)) = (cd_sig, self.frozen_countdown_sig.as_deref()) {
                if cur.len() == frozen.len() && !cur.is_empty() {
                    let diff: f32 = cur
                        .iter()
                        .zip(frozen.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum::<f32>()
                        / cur.len() as f32;
                    if diff >= 0.065 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn execute_sniper_turn(&mut self, first_frame: RgbFrame, already_active: bool) -> bool {
        let mut enemy_team = if self.match_team == "red" { "blue" } else { "red" };
        let mut frame = first_frame;

        if detect_battle_chat_open(&frame) {
            self.log("检测到战斗聊天框已展开，点击左侧聊天气泡收起");
            if self.tap_norm_logged(BTN_CHAT_TOGGLE, "收起聊天框") {
                if !self.sleep_check(0.32) {
                    return false;
                }
                if let Some(f_c) = self.driver.capture_frame() {
                    frame = f_c;
                    self.emit_frame(&frame, None);
                }
            }
        }

        let mut rows = detect_battle_info_rows(&frame);
        if rows.is_empty() {
            for attempt in 0..2 {
                self.set_state(
                    "SNIPER_OPEN_PANEL",
                    "展开战斗信息面板",
                    &format!("点击右上列表图标 ({}/2)", attempt + 1),
                );
                self.tap_norm_logged(BTN_BATTLE_INFO_TOGGLE, "展开战斗信息");
                if !self.sleep_check(0.75) {
                    return false;
                }
                if let Some(f2) = self.driver.capture_frame() {
                    frame = f2;
                    self.emit_frame(&frame, None);
                    rows = detect_battle_info_rows(&frame);
                    if !rows.is_empty() {
                        break;
                    }
                }
            }
        }

        let enemy_rows: Vec<_> =
            if rows.len() >= 2 || (rows.len() == 1 && rows[0].ry <= 0.21) {
                let queue_self = rows[0].team.clone();
                if queue_self != self.match_team || self.match_team_confidence < 3 {
                    self.match_team = queue_self;
                    self.match_team_locked = true;
                    self.match_team_confidence = 3;
                }
                enemy_team = if self.match_team == "red" { "blue" } else { "red" };
                rows.iter()
                    .skip(1)
                    .filter(|r| r.team != self.match_team)
                    .cloned()
                    .collect()
            } else {
                rows.iter()
                    .filter(|r| r.team == enemy_team)
                    .cloned()
                    .collect()
            };

        let mut target_xy: Option<(f64, f64)> = None;
        let mut minimap_hint: Option<(f64, f64)> = None;
        let mut src_desc = "未定位".to_string();
        let mut latest_frame = frame.clone();

        if !enemy_rows.is_empty() {
            let target_row = enemy_rows
                .iter()
                .find(|r| r.is_alive())
                .unwrap_or(&enemy_rows[0])
                .clone();
            for cam_try in 0..2 {
                self.set_state(
                    "SNIPER_SWITCH_CAM",
                    "切换敌方视角",
                    &format!(
                        "点击右侧{}队名称{}",
                        if target_row.team == "blue" { "蓝" } else { "红" },
                        if cam_try == 0 { "" } else { " (重试)" }
                    ),
                );
                if !self.tap_norm_logged((target_row.tap_rx, target_row.ry), "右侧敌方名称") {
                    return false;
                }
                let mut cam_frames = Vec::new();
                for wait_s in [0.52, 0.38] {
                    if !self.sleep_check(wait_s) {
                        return false;
                    }
                    if let Some(fc) = self.driver.capture_frame() {
                        latest_frame = fc.clone();
                        cam_frames.push(fc);
                    }
                }
                for _ in 0..2 {
                    if cam_frames.len() < 2
                        || Self::frame_mean_diff(
                            &cam_frames[cam_frames.len() - 1],
                            &cam_frames[cam_frames.len() - 2],
                        ) < 3.5
                    {
                        break;
                    }
                    if !self.sleep_check(0.26) {
                        return false;
                    }
                    if let Some(fx) = self.driver.capture_frame() {
                        latest_frame = fx.clone();
                        cam_frames.push(fx);
                    } else {
                        break;
                    }
                }
                if !cam_frames.is_empty() {
                    let (tx, mh, sd) = self.locate_enemy_on_frames(&cam_frames, enemy_team);
                    target_xy = tx;
                    minimap_hint = mh;
                    src_desc = sd;
                    self.emit_frame(&latest_frame, target_xy);
                }
                if target_xy.is_some() {
                    break;
                }
            }
        } else if !already_active {
            self.log("⚠ 未检测到右侧敌方行，回退冷却自伤");
            self.save_debug_frame(&frame, "no_enemy_row");
            return false;
        }

        let badge_now = detect_sniper_active_badge(&latest_frame).0
            && !detect_sniper_skill_ready(&latest_frame).0;
        if already_active && !badge_now && !detect_sniper_skill_ready(&latest_frame).0 {
            self.log("⚠ 切视角后未确认神枪手激活徽章，取消误重入并转为自伤回合");
            return false;
        }
        let mut sniper_is_active = badge_now;
        if !sniper_is_active {
            for cast_try in 0..2 {
                self.set_state(
                    "SNIPER_CAST",
                    "释放神枪手技能",
                    if cast_try == 0 {
                        "触控神枪手技能键"
                    } else {
                        "触控神枪手技能键 (重试)"
                    },
                );
                if !self.tap_norm_logged(BTN_SNIPER_SKILL, "神枪手技能按钮") {
                    return false;
                }
                if !self.sleep_check(0.50) {
                    return false;
                }
                let Some(f_sc) = self.driver.capture_frame() else {
                    break;
                };
                latest_frame = f_sc;
                if detect_sniper_active_badge(&latest_frame).0 {
                    sniper_is_active = true;
                    break;
                }
                if !self.sleep_check(0.35) {
                    return false;
                }
                if let Some(f_sc2) = self.driver.capture_frame() {
                    latest_frame = f_sc2;
                    if detect_sniper_active_badge(&latest_frame).0 {
                        sniper_is_active = true;
                        break;
                    }
                }
                if detect_center_loading_spinner(&latest_frame) {
                    for _ in 0..2 {
                        if !self.sleep_check(0.55) {
                            return false;
                        }
                        if let Some(f_sy) = self.driver.capture_frame() {
                            latest_frame = f_sy;
                            if detect_sniper_active_badge(&latest_frame).0 {
                                sniper_is_active = true;
                                break;
                            }
                            if !detect_center_loading_spinner(&latest_frame) {
                                break;
                            }
                        }
                    }
                    if sniper_is_active {
                        break;
                    }
                }
                if !detect_sniper_skill_ready(&latest_frame).0 {
                    break;
                }
            }
            if !sniper_is_active {
                self.log("⚠ 神枪手技能未激活（可能刚进冷却），转为自伤回合");
                self.save_debug_frame(&latest_frame, "sniper_not_activated");
                return false;
            }
        }

        let (_, mut det_post) = self.analyze_battle_frame(&latest_frame, false, true);
        let post_hint = project_enemy_from_minimap(&det_post, Some(&latest_frame), Some(enemy_team));
        let eff_hint = post_hint.or(minimap_hint);
        let bar_post =
            detect_inworld_character_hp_bar_raw(&latest_frame, enemy_team, eff_hint, false, false);
        let hp_post_xy = bar_post
            .as_ref()
            .map(|b| Self::fuse_hp_bar_with_hint(b, eff_hint).0);

        if target_xy.is_none() || src_desc.starts_with("高亮光圈") {
            if let (Some(hxy), Some(ref bp)) = (hp_post_xy, &bar_post) {
                target_xy = Some(hxy);
                src_desc = format!("施放后血条({:.2})", bp.score);
            } else if let Some(eh) = eff_hint {
                target_xy = Some(eh);
                src_desc = "施放后小地图投影".to_string();
            } else if target_xy.is_none() {
                target_xy = Some((0.50, 0.50));
                src_desc = "默认屏幕中心".to_string();
                self.save_debug_frame(&latest_frame, "enemy_fallback_center");
            }
        } else if let (Some(cur_t), Some(ph)) = (target_xy, post_hint) {
            let gap_post = (cur_t.0 - ph.0).hypot(cur_t.1 - ph.1);
            if src_desc.starts_with("敌方血条") {
                if minimap_hint.is_none()
                    && (cur_t.1 - ph.1).abs() <= 0.090
                    && (cur_t.0 - ph.0).abs() > 0.018
                {
                    target_xy = Some(clamp_safe_target_xy(ph.0, cur_t.1));
                    src_desc = format!("{src_desc}+施放后横向修正");
                } else if gap_post > 0.024 {
                    if let (Some(hxy), Some(ref bp)) = (hp_post_xy, &bar_post) {
                        target_xy = Some(hxy);
                        src_desc = format!("施放后纠偏血条({:.2})", bp.score);
                    } else {
                        target_xy = Some(ph);
                        src_desc = "施放后小地图纠偏".to_string();
                    }
                }
            } else if gap_post > 0.022 {
                if let (Some(hxy), Some(ref bp)) = (hp_post_xy, &bar_post) {
                    target_xy = Some(hxy);
                    src_desc = format!("施放后稳态血条({:.2})", bp.score);
                } else {
                    target_xy = Some(ph);
                    src_desc = "施放后稳态小地图".to_string();
                }
            }
        } else if let (Some(cur_t), Some(hxy), Some(ref bp)) = (target_xy, hp_post_xy, &bar_post) {
            let in_center_label =
                (0.39..=0.61).contains(&bp.bar_rx) && (0.54..=0.65).contains(&bp.bar_ry);
            if (0.82..=1.16).contains(&bp.span_ratio)
                && !in_center_label
                && (cur_t.0 - hxy.0).hypot(cur_t.1 - hxy.1) > 0.020
            {
                target_xy = Some(hxy);
                src_desc = format!("施放后稳态血条({:.2})", bp.score);
            }
        }

        let mut final_xy = clamp_safe_target_xy(
            target_xy.unwrap_or((0.50, 0.50)).0,
            target_xy.unwrap_or((0.50, 0.50)).1,
        );
        let pass_roi_l = Self::crop_rgb_f32(&latest_frame, PASS_ROI);
        let pass_post_ok = detect_pass_button(&pass_roi_l);
        det_post.pass_visible = Some(pass_post_ok);
        let (cd_post, _, span_post, _) = detect_turn_countdown(&latest_frame);
        let sniper_still_live = pass_post_ok
            || self.is_own_turn_active(&latest_frame, &det_post, cd_post, span_post)
            || (cd_post
                && (0.08..=0.78).contains(&span_post)
                && detect_sniper_active_badge(&latest_frame).0);
        if !sniper_still_live {
            self.log("回合已结束或进入结算动画，取消本次神枪手后续点击");
            return true;
        }

        self.update_stats(|s| s.last_target_norm = Some(final_xy));
        self.emit_frame(&latest_frame, Some(final_xy));
        self.log(&format!(
            "锁定敌人坐标 ({:.3}, {:.3}) [来源: {src_desc}]",
            final_xy.0, final_xy.1
        ));

        let mut minimap_hidden = false;
        let mut battle_info_hidden = false;
        let restore_hud = |this: &mut Self, mm_h: bool, bi_h: bool| {
            if mm_h {
                let _ = this.tap_norm_logged(BTN_MINIMAP_TOGGLE, "恢复显示小地图");
                let _ = this.sleep_check(0.25);
            }
            if bi_h {
                let _ = this.tap_norm_logged(BTN_BATTLE_INFO_TOGGLE, "恢复展开战斗信息");
                let _ = this.sleep_check(0.25);
            }
        };

        if final_xy.0 <= 0.258 && final_xy.1 <= 0.335 {
            self.log("目标位于左上小地图下方，临时收起小地图后再锁敌");
            if self.tap_norm_logged(BTN_MINIMAP_TOGGLE, "临时隐藏小地图") {
                minimap_hidden = true;
                if !self.sleep_check(0.32) {
                    restore_hud(self, minimap_hidden, battle_info_hidden);
                    return true;
                }
            }
        }
        let panel_rows = detect_battle_info_rows(&latest_frame);
        let panel_bot = panel_rows
            .iter()
            .map(|r| r.ry)
            .fold(0.0f64, f64::max)
            + 0.042;
        if !panel_rows.is_empty()
            && final_xy.0 >= 0.800
            && final_xy.1 <= panel_bot.max(0.285)
        {
            self.log("目标位于右上战斗信息面板下方，临时收起战斗信息面板后再锁敌");
            if self.tap_norm_logged(BTN_BATTLE_INFO_TOGGLE, "临时收起战斗信息") {
                battle_info_hidden = true;
                if !self.sleep_check(0.32) {
                    restore_hud(self, minimap_hidden, battle_info_hidden);
                    return true;
                }
            }
        }
        if minimap_hidden || battle_info_hidden {
            if let Some(f_un) = self.driver.capture_frame() {
                latest_frame = f_un;
                if let Some(bar_un) = detect_inworld_character_hp_bar_raw(
                    &latest_frame,
                    enemy_team,
                    Some(final_xy),
                    minimap_hidden,
                    battle_info_hidden,
                ) {
                    let mut cand_xy = clamp_safe_target_xy(bar_un.body_rx, bar_un.body_ry);
                    if bar_un.span_ratio < 0.72
                        && (cand_xy.1 - final_xy.1).abs() <= 0.085
                        && (cand_xy.0 - final_xy.0).abs() > 0.038
                    {
                        cand_xy = clamp_safe_target_xy(final_xy.0, cand_xy.1);
                    }
                    if (cand_xy.0 - final_xy.0).hypot(cand_xy.1 - final_xy.1) <= 0.25 {
                        final_xy = cand_xy;
                        src_desc = format!("收起HUD后血条精修({:.2})", bar_un.score);
                        self.update_stats(|s| s.last_target_norm = Some(final_xy));
                        self.emit_frame(&latest_frame, Some(final_xy));
                        self.log(&format!(
                            "收起遮挡面板后精修敌人坐标 ({:.3}, {:.3}) [{src_desc}]",
                            final_xy.0, final_xy.1
                        ));
                    }
                }
                if battle_info_hidden {
                    let still_rows = detect_battle_info_rows(&latest_frame);
                    if !still_rows.is_empty() && final_xy.0 >= 0.800 {
                        let still_bot = still_rows
                            .iter()
                            .map(|r| r.ry)
                            .fold(0.0f64, f64::max)
                            + 0.042;
                        if final_xy.1 <= still_bot {
                            final_xy = (0.792, final_xy.1);
                            self.update_stats(|s| s.last_target_norm = Some(final_xy));
                        }
                    }
                }
            }
        }

        self.set_state(
            "SNIPER_LOCK",
            "瞄准镜锁定敌人",
            &format!("点击 ({:.3}, {:.3})", final_xy.0, final_xy.1),
        );
        if !self.tap_norm_logged(final_xy, "点击敌人身体") || !self.sleep_check(0.45) {
            restore_hud(self, minimap_hidden, battle_info_hidden);
            return true;
        }
        if let Some(f_locked) = self.driver.capture_frame() {
            latest_frame = f_locked;
            self.emit_frame(&latest_frame, Some(final_xy));
            if let Some(sc_after) = detect_sniper_scope(&latest_frame) {
                let d_ctr = (sc_after.0 - 0.50).hypot(sc_after.1 - 0.50);
                let t_ctr = (final_xy.0 - 0.50).hypot(final_xy.1 - 0.50);
                if d_ctr < 0.06 && t_ctr > 0.08 {
                    let retry_candidates: [(f64, f64); 2] =
                        if final_xy.0 >= 0.845 && final_xy.1 >= 0.715 {
                            [(final_xy.0, 0.598), (0.835, 0.685)]
                        } else if final_xy.0 <= 0.258 && final_xy.1 <= 0.468 {
                            [(final_xy.0, 0.482), ((final_xy.0 + 0.045).max(0.225), 0.465)]
                        } else {
                            [
                                clamp_safe_target_xy(final_xy.0, (final_xy.1 - 0.048).max(0.20)),
                                clamp_safe_target_xy(
                                    final_xy.0 + if final_xy.0 < 0.50 { 0.045 } else { -0.045 },
                                    (final_xy.1 - 0.055).max(0.20),
                                ),
                            ]
                        };
                    for (r_idx, retry_xy) in retry_candidates.into_iter().enumerate() {
                        self.log(&format!(
                            "瞄准镜仍在中心，避让 HUD 补点#{} ({:.3}, {:.3})",
                            r_idx + 1,
                            retry_xy.0,
                            retry_xy.1
                        ));
                        let _ = self.tap_norm_logged(
                            retry_xy,
                            &format!("补点敌人身体#{}", r_idx + 1),
                        );
                        if !self.sleep_check(0.40) {
                            restore_hud(self, minimap_hidden, battle_info_hidden);
                            return true;
                        }
                        if let Some(f_re) = self.driver.capture_frame() {
                            latest_frame = f_re;
                            final_xy = retry_xy;
                            self.update_stats(|s| s.last_target_norm = Some(final_xy));
                            self.emit_frame(&latest_frame, Some(final_xy));
                            if let Some(sc_re) = detect_sniper_scope(&latest_frame) {
                                if (sc_re.0 - 0.50).hypot(sc_re.1 - 0.50) >= 0.06 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        self.set_state("SNIPER_FIRE", "发射神枪手技能", "触控开火键");
        if !self.hold_norm_logged(BTN_FIRE, self.config.sniper_fire_hold_ms, "神枪手发射") {
            restore_hud(self, minimap_hidden, battle_info_hidden);
            return true;
        }
        self.update_stats(|s| s.sniper_shots += 1);
        let shots_tot = self.shared_stats.lock().unwrap().sniper_shots;
        self.log(&format!(
            "✓ 神枪手技能已发射（累计第 {shots_tot} 次 · {src_desc}）"
        ));

        let f_post = if self.sleep_check(0.40) {
            self.driver.capture_frame()
        } else {
            None
        };
        if let Some(ref fp) = f_post {
            self.arm_post_shot_wait(fp, 3.2, None);
        } else {
            self.arm_post_shot_wait(&latest_frame, 3.2, None);
        }

        self.match_recorder.record_afk_turn(
            "sniper",
            &json!({
                "match_team": self.match_team,
                "target_xy": [round_n(final_xy.0, 4), round_n(final_xy.1, 4)],
                "minimap_hint": minimap_hint.map(|(hx, hy)| [round_n(hx, 4), round_n(hy, 4)]),
                "source": src_desc,
                "sniper_shots_total": shots_tot,
            }),
            Some(&latest_frame),
            f_post.as_ref(),
        );

        restore_hud(self, minimap_hidden, battle_info_hidden);
        true
    }

    fn execute_self_damage_turn(&mut self, frame: &RgbFrame, det: Option<&FrameDetection>) -> bool {
        if detect_sniper_active_badge(frame).0 {
            self.log("检测到神枪手技能已激活，跳过增伤避免道具互斥");
            return false;
        }
        let taps = self.config.self_buff_taps.clamp(1, 3);
        self.set_state(
            "SELF_BUFF",
            "冷却回合 · 叠加增伤",
            &format!("点击第1技能 {taps} 次"),
        );
        for i in 0..taps {
            if !self.tap_norm_logged(BTN_BUFF_SLOT_1, &format!("第1增伤技能#{}", i + 1)) {
                return false;
            }
            if !self.sleep_check(0.28) {
                return false;
            }
        }

        let move_ms = self.config.self_move_hold_ms.clamp(0, 800);
        if move_ms > 0 {
            let move_dir = choose_self_move_direction(
                frame,
                det,
                self.match_self_shots,
                self.last_self_move_dir.as_deref(),
            );
            let btn = if move_dir == "left" {
                BTN_MOVE_LEFT
            } else {
                BTN_MOVE_RIGHT
            };
            let dir_cn = if move_dir == "left" { "左" } else { "右" };
            self.set_state(
                "SELF_MOVE",
                "冷却回合 · 微移调位",
                &format!("向{dir_cn}微移 {move_ms}ms 确保命中自身"),
            );
            if !self.hold_norm_logged(btn, move_ms, "自伤微移") {
                return false;
            }
            self.last_self_move_dir = Some(move_dir.to_string());
            if !self.sleep_check(0.20) {
                return false;
            }
        }

        let hold_ms = self.config.self_fire_hold_ms.clamp(25, 250);
        self.set_state(
            "SELF_FIRE",
            "冷却回合 · 低力度自伤",
            &format!("短按开火键 {hold_ms}ms"),
        );
        if !self.hold_norm_logged(BTN_FIRE, hold_ms, "低力度自伤发射") {
            return false;
        }
        self.update_stats(|s| s.self_shots += 1);
        self.match_self_shots += 1;
        if !self.sleep_check(0.35) {
            return false;
        }
        let f_after = self.driver.capture_frame();
        if let Some(ref fa) = f_after {
            let (_, pm, anchored) = estimate_power_bar_state_ex(fa);
            if anchored && pm.is_some() {
                self.update_stats(|s| s.last_power_mark = pm);
            }
            self.emit_frame(fa, None);
            self.arm_post_shot_wait(fa, 2.4, None);
        } else {
            self.arm_post_shot_wait(frame, 2.4, None);
        }
        self.match_recorder.record_afk_turn(
            "self_damage",
            &json!({
                "match_team": self.match_team,
                "buff_taps": taps,
                "move_ms": move_ms,
                "move_dir": if move_ms > 0 { self.last_self_move_dir.clone() } else { None },
                "hold_ms": hold_ms,
                "actual_power_mark": self.shared_stats.lock().unwrap().last_power_mark,
            }),
            Some(frame),
            f_after.as_ref(),
        );
        let (self_tot, last_pm) = {
            let g = self.shared_stats.lock().unwrap();
            (g.self_shots, g.last_power_mark)
        };
        let pm_txt = last_pm
            .map(|p| format!("（实测力度标度≈{p:.1}）"))
            .unwrap_or_default();
        let mv_txt = if move_ms > 0 {
            format!(
                "，微移{} {move_ms}ms",
                if self.last_self_move_dir.as_deref() == Some("left") {
                    "左"
                } else {
                    "右"
                }
            )
        } else {
            String::new()
        };
        self.log(&format!(
            "✓ 冷却回合增伤自伤已发射（累计第 {self_tot} 次{mv_txt}，按住 {hold_ms}ms）{pm_txt}"
        ));
        true
    }

    fn execute_dig_bury_turn(&mut self, frame: &RgbFrame) -> bool {
        if detect_sniper_active_badge(frame).0 {
            self.log("检测到神枪手技能已激活，跳过 2+3 技能避免道具互斥");
            return false;
        }
        self.set_state("SELF_DIG", "挂机回合 · 2+3 技能挖坑自埋", "点击第2格+第3格");
        if !self.tap_norm_logged(BTN_SKILL_SLOT_2, "第2技能(+2)") || !self.sleep_check(0.28) {
            return false;
        }
        if !self.tap_norm_logged(BTN_SKILL_SLOT_3, "第3技能(×3)") || !self.sleep_check(0.28) {
            return false;
        }
        let hold_ms = self.config.self_fire_hold_ms.clamp(25, 250);
        if !self.hold_norm_logged(BTN_FIRE, hold_ms, "2+3挖坑自埋发射") {
            return false;
        }
        self.update_stats(|s| s.self_shots += 1);
        self.match_self_shots += 1;
        if !self.sleep_check(0.35) {
            return false;
        }
        let f_after = self.driver.capture_frame();
        if let Some(ref fa) = f_after {
            let (_, pm, anchored) = estimate_power_bar_state_ex(fa);
            if anchored && pm.is_some() {
                self.update_stats(|s| s.last_power_mark = pm);
            }
            self.emit_frame(fa, None);
            self.arm_post_shot_wait(fa, 3.2, None);
        } else {
            self.arm_post_shot_wait(frame, 3.2, None);
        }
        let (self_tot, last_pm) = {
            let g = self.shared_stats.lock().unwrap();
            (g.self_shots, g.last_power_mark)
        };
        self.match_recorder.record_afk_turn(
            "dig_bury",
            &json!({
                "match_team": self.match_team,
                "skills": ["+2连发", "×3三叉"],
                "hold_ms": hold_ms,
                "actual_power_mark": last_pm,
            }),
            Some(frame),
            f_after.as_ref(),
        );
        let pm_txt = last_pm
            .map(|p| format!("（实测力度标度≈{p:.1}）"))
            .unwrap_or_default();
        self.log(&format!(
            "✓ 2+3 技能挖坑自埋已发射（累计第 {self_tot} 次，按住 {hold_ms}ms）{pm_txt}"
        ));
        true
    }

    fn execute_pass_turn(&mut self, frame: &RgbFrame) -> bool {
        self.set_state("AFK_PASS", "挂机回合 · 点击 PASS 跳过", "直接结束本回合");
        if !self.tap_norm_logged(BTN_PASS_TURN, "PASS跳过回合") {
            return false;
        }
        self.update_stats(|s| s.pass_turns += 1);
        if !self.sleep_check(0.35) {
            return false;
        }
        let f_after = self.driver.capture_frame();
        if let Some(ref fa) = f_after {
            self.emit_frame(fa, None);
            self.arm_post_shot_wait(fa, 2.0, None);
        } else {
            self.arm_post_shot_wait(frame, 2.0, None);
        }
        let pass_tot = self.shared_stats.lock().unwrap().pass_turns;
        self.match_recorder.record_afk_turn(
            "pass_turn",
            &json!({"match_team": self.match_team, "pass_turns_total": pass_tot}),
            Some(frame),
            f_after.as_ref(),
        );
        self.log(&format!("✓ 已点击 PASS 跳过本回合（累计第 {pass_tot} 次）"));
        true
    }

    fn afk_action_label(&self) -> &'static str {
        match self.config.afk_turn_action.as_str() {
            "dig_bury" => "2+3挖坑自埋",
            "pass_turn" => "直接PASS跳过",
            _ => "增伤自杀",
        }
    }

    fn execute_afk_turn_action(&mut self, frame: &RgbFrame, det: Option<&FrameDetection>) -> bool {
        match self.config.afk_turn_action.as_str() {
            "dig_bury" => self.execute_dig_bury_turn(frame),
            "pass_turn" => self.execute_pass_turn(frame),
            _ => self.execute_self_damage_turn(frame, det),
        }
    }

    fn is_ballistic_turn_actionable(frame: &RgbFrame) -> bool {
        let slots = classify_skill_bar_slots(frame);
        let combat_slots: Vec<_> = slots
            .iter()
            .filter(|s| {
                s.kind == "damage_boost" || s.kind == "extra_shots" || s.kind == "trident"
            })
            .collect();
        if combat_slots.is_empty() {
            return true;
        }
        if combat_slots.iter().any(|s| s.available) {
            return true;
        }
        if detect_ultimate_ready(frame).0 {
            return true;
        }
        // Under 虚弱 / 封印技能 DEBUFFs, all 3 combat skill slots are dimmed on our active turn!
        // Never stall the whole 15s turn thinking projectiles are still flying.
        detect_self_debuffs(frame).skills_sealed
    }

    fn execute_ballistic_ai_turn(&mut self, frame: RgbFrame, mut det: FrameDetection) -> bool {
        let prev_team = self.match_team.clone();
        self.lock_self_team_on_turn(&frame, &det);
        if self.match_team != prev_team {
            reassign_team_on_detection(&mut det, &self.match_team, 0, self.config.units_per_screen);
        }
        // Populate ONNX minimap terrain lazily only when entering our actionable turn (skipping all opponent-turn frames).
        if det.terrain_mask.is_none() {
            let (roi, cache) = if det.used_tall_minimap {
                (TALL_MINIMAP_ROI, &self.tall_terrain_cache)
            } else {
                (MINIMAP_ROI, &self.terrain_cache)
            };
            let mm_rgb = Self::crop_rgb_f32(&frame, roi);
            populate_detection_terrain(&mut det, &mm_rgb, Some(cache));
        }
        let params = self.config.physics_params.unwrap_or(PhysicsParams {
            units_per_screen: self.config.units_per_screen,
            ..Default::default()
        });
        let turn_cfg = BallisticTurnConfig {
            use_all_in_props: self.config.ballistic_all_in_props,
            use_ultimate: self.config.ballistic_use_ultimate,
            ult_pierces_terrain: self.config.ballistic_ult_pierces_terrain,
            tactic_style: self.config.ballistic_tactic.clone(),
            weapon_crater_mode: self.config.ballistic_weapon_crater_mode.clone(),
            allow_slope_walk: self.config.ballistic_allow_slope_walk,
            allow_flight_escape: self.config.ballistic_allow_flight_escape,
            known_weapon_span_deg: self.known_weapon_span_deg,
            ..Default::default()
        };

        let on_log_cb = self.on_log.clone();
        let shared_stats = Arc::clone(&self.shared_stats);
        let on_stats_cb = self.on_stats.clone();
        let on_frame_cb = self.on_frame.clone();
        let started_at = self.started_at;
        let units_per_screen = self.config.units_per_screen;
        let match_team = self.match_team.clone();
        let stop_flag = Arc::clone(&self.stop_flag);
        let turn_terrain_cache = Arc::clone(&self.terrain_cache);
        let turn_tall_cache = Arc::clone(&self.tall_terrain_cache);

        let (rep, obs_span) = {
            let mut exec = BallisticTurnExecutor::new(
                &mut self.driver,
                params,
                &mut self.power_calibrator,
                turn_cfg,
            )
            .with_stop_flag(stop_flag)
            .with_memory_store(&self.battle_memory_store)
            .with_on_log(move |m| {
                if let Some(ref cb) = on_log_cb {
                    cb(&format!("[{}] {m}", Local::now().format("%H:%M:%S")));
                }
            })
            .with_on_state(move |code, label, detail| {
                let snap = {
                    let mut g = shared_stats.lock().unwrap();
                    g.state = code.to_string();
                    g.state_label = label.to_string();
                    g.detail = detail.to_string();
                    g.elapsed_secs = started_at.elapsed().as_secs_f64();
                    g.clone()
                };
                if let Some(ref cb) = on_stats_cb {
                    cb(&snap);
                }
            })
            .with_on_frame(move |fr, tgt| {
                if let Some(ref cb) = on_frame_cb {
                    cb(fr, tgt);
                }
            })
            .with_analyze_fn(move |fr| {
                let mm = Self::crop_rgb_f32(fr, MINIMAP_ROI);
                let wi = Self::crop_rgb_f32(fr, WIND_ROI);
                let pa = Self::crop_rgb_f32(fr, PASS_ROI);
                let va = fr.width as f64 / (fr.height.max(1) as f64);
                let mut d = analyze_rois(
                    &mm,
                    &wi,
                    &AnalyzeRoisOptions {
                        units_per_screen,
                        self_team: &match_team,
                        viewport_aspect: Some(va),
                        pass_rgb: Some(&pa),
                        roi_h_frac: MINIMAP_ROI[3] - MINIMAP_ROI[1],
                        terrain_cache: Some(&turn_terrain_cache),
                        ..Default::default()
                    },
                );
                if d.box_rect.is_none() || d.self_dot.is_none() || d.enemy_dot.is_none() {
                    let mm_tall = Self::crop_rgb_f32(fr, TALL_MINIMAP_ROI);
                    let mut d_tall = analyze_rois(
                        &mm_tall,
                        &wi,
                        &AnalyzeRoisOptions {
                            units_per_screen,
                            self_team: &match_team,
                            viewport_aspect: Some(va),
                            pass_rgb: Some(&pa),
                            roi_h_frac: TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
                            terrain_cache: Some(&turn_tall_cache),
                            ..Default::default()
                        },
                    );
                    if (d.box_rect.is_none() && d_tall.box_rect.is_some())
                        || (d.self_dot.is_none() && d_tall.self_dot.is_some())
                        || (d.enemy_dot.is_none() && d_tall.enemy_dot.is_some())
                    {
                        d_tall.used_tall_minimap = true;
                        d = d_tall;
                    }
                }
                d
            });
            let r = exec.execute_turn(
                frame.clone(),
                det,
                &self.match_team,
                Some(&mut self.ballistic_match_memory),
            );
            (r, exec.observed_weapon_span_deg)
        };

        if let Some(sp) = obs_span {
            self.known_weapon_span_deg = Some(sp);
        }
        if rep.prev_shot_outcome == "hit" {
            self.update_stats(|s| {
                s.ballistic_evaluated += 1;
                s.ballistic_hits += 1;
            });
        } else if matches!(
            rep.prev_shot_outcome.as_str(),
            "indestructible_detected" | "invisible_obstacle" | "dig_ineffective"
        ) {
            self.update_stats(|s| s.ballistic_evaluated += 1);
        }

        let tel = if rep.telemetry.is_null() {
            json!({"fired": rep.fired, "reason": rep.reason})
        } else {
            rep.telemetry.clone()
        };
        self.match_recorder.record_ballistic_turn(
            &tel,
            rep.start_frame.as_ref(),
            rep.pre_fire_frame.as_ref(),
            rep.post_shot_frame.as_ref(),
        );

        if rep.fired {
            self.update_stats(|s| {
                if rep.pass_used {
                    s.pass_turns += 1;
                } else if rep.flight_used {
                    s.flight_escapes += 1;
                } else {
                    s.ballistic_shots += 1;
                }
                if rep.actual_power_mark.is_some() {
                    s.last_power_mark = rep.actual_power_mark;
                }
            });
            let n_extra = rep.props_used.iter().filter(|p| p.as_str() == "+2连发").count();
            let (wait_s, max_wait_s) = if rep.pass_used {
                (2.2, 6.5)
            } else if rep.flight_used {
                (4.2, 10.5)
            } else if rep.ultimate_used {
                (6.5, 14.5)
            } else if n_extra >= 2 {
                (5.5, 13.0)
            } else if n_extra == 1 {
                (4.2, 11.0)
            } else {
                (3.2, 9.5)
            };
            let post_ref = rep
                .post_shot_frame
                .as_ref()
                .or(rep.pre_fire_frame.as_ref())
                .unwrap_or(&frame);
            self.arm_post_shot_wait(post_ref, wait_s, Some(max_wait_s));
            return true;
        }
        false
    }

    fn run_loop(&mut self) {
        let mut stop_reason = "已停止".to_string();
        let mut last_pkg_probe_ts = 0.0f64;

        self.set_state("CONNECTING", "连接模拟器中...", "");
        let pref = if !self.driver.serial.is_empty() {
            self.driver.serial.clone()
        } else {
            self.config.device_serial.clone()
        };
        let Some(dev) = self.driver.connect_first_available(&pref) else {
            stop_reason = if self.driver.last_error.is_empty() {
                "未找到在线 ADB 模拟器".to_string()
            } else {
                self.driver.last_error.clone()
            };
            self.log(&format!("✗ {stop_reason}"));
            self.set_state("ERROR", "ADB 连接失败", &stop_reason);
            if let Some(ref cb) = self.on_stopped {
                cb(&stop_reason);
            }
            return;
        };

        let dev_lbl = dev.display_label();
        self.update_stats(|s| s.device_label = dev_lbl.clone());
        self.log(&format!(
            "✓ [v{APP_VERSION}] 已连接 ADB 设备：{dev_lbl}（纯触控后台模式）"
        ));
        self.set_state("RUNNING", "运行中 · 识别当前界面", &dev_lbl);

        while !self.is_stopped() {
            let now = self.now_s();
            let Some(frame) = self.driver.capture_frame() else {
                self.capture_fail_streak += 1;
                self.log(&format!(
                    "⚠ ADB 截屏失败 ({}/5): {}",
                    self.capture_fail_streak, self.driver.last_error
                ));
                if self.capture_fail_streak >= 5 {
                    stop_reason = format!("连续截屏失败：{}", self.driver.last_error);
                    self.set_state("ERROR", "ADB 断开", &stop_reason);
                    break;
                }
                if !self.sleep_check(1.0) {
                    break;
                }
                continue;
            };
            self.capture_fail_streak = 0;
            self.emit_frame(&frame, None);

            let (mut scene_cls, det) = self.analyze_battle_frame(&frame, false, false);
            let (pre_settle_kind, _) = detect_settlement_or_popup(&frame, SCENE_LOADING);
            if matches!(pre_settle_kind, "score_table" | "card_flip" | "vs_loading") {
                scene_cls = SceneClassification {
                    scene: SCENE_LOADING.to_string(),
                    confidence: 0.96,
                    full_screen: true,
                    ..Default::default()
                };
                if matches!(pre_settle_kind, "score_table" | "card_flip") {
                    self.post_match_settle_latch = true;
                    self.settle_streak += 1;
                } else {
                    self.settle_streak = 0;
                }
            } else {
                self.settle_streak = 0;
            }

            // In-battle keep-alive: if we are already inside a match and neither room nor
            // settlement is present, authoritative BattleInfo player rows (>=2) or the mid-battle
            // network-sync spinner confirm the match is still live (prevents bright map VFX or
            // enemy Ultimate cutscenes from falsely splitting a match into a phantom next match).
            if self.in_match
                && scene_cls.scene != SCENE_BATTLE
                && scene_cls.scene != SCENE_ROOM
                && pre_settle_kind == "none"
                && (detect_battle_info_rows(&frame).len() >= 2
                    || detect_center_loading_spinner(&frame))
            {
                self.scene_tracker.touch_battle(now);
            }

            let (mut stable_scene, mut in_battle, mut just_exited) =
                self.scene_tracker.update(&scene_cls, now);
            if self.in_match && in_battle && self.settle_streak >= 3 {
                let (ss, ib, je) = self.scene_tracker.force_exit_battle(SCENE_LOADING);
                stable_scene = ss;
                in_battle = ib;
                just_exited = je;
            }

            if just_exited && self.in_match {
                self.update_stats(|s| s.matches_completed += 1);
                let st_snap = self.shared_stats.lock().unwrap().clone();
                let mut ex = Map::new();
                ex.insert(
                    "matches_completed_session".to_string(),
                    json!(st_snap.matches_completed),
                );
                ex.insert("sniper_shots_total".to_string(), json!(st_snap.sniper_shots));
                ex.insert("self_shots_total".to_string(), json!(st_snap.self_shots));
                ex.insert("pass_turns_total".to_string(), json!(st_snap.pass_turns));
                ex.insert(
                    "ballistic_shots_total".to_string(),
                    json!(st_snap.ballistic_shots),
                );
                self.match_recorder.end_match("battle_exited", Some(&ex));
                self.log(&format!(
                    "🏁 第 {} 局战斗结束，等待结算返房",
                    st_snap.matches_completed
                ));
                if let Some(ref cb) = self.on_match_completed {
                    cb(st_snap.matches_completed);
                }
                self.reset_match_state();
                self.post_match_settle_latch = true;
                self.unknown_since_ts = now;
                self.consecutive_popup_taps = 0;
            }

            if self.post_match_settle_latch {
                let resumed = stable_scene == SCENE_ROOM
                    || pre_settle_kind == "vs_loading"
                    || detect_start_game_button(&frame).0
                    || detect_room_matching_countdown(&frame).0
                    || (in_battle
                        && (det.pass_visible == Some(true)
                            || detect_turn_countdown(&frame).0
                            || detect_battle_info_rows(&frame).len() >= 2));
                if resumed {
                    self.post_match_settle_latch = false;
                } else if in_battle && !self.in_match {
                    let (ss, ib, _) = self.scene_tracker.force_exit_battle(SCENE_LOADING);
                    stable_scene = ss;
                    in_battle = ib;
                }
            }

            // Branch 1: In Battle
            if in_battle {
                self.unknown_since_ts = 0.0;
                self.consecutive_popup_taps = 0;
                if !self.in_match {
                    self.in_match = true;
                    self.card_flipped_for_match = false;
                    self.update_stats(|s| s.matches_started += 1);
                    let m_started = self.shared_stats.lock().unwrap().matches_started;
                    let dev_l = self.shared_stats.lock().unwrap().device_label.clone();
                    self.match_recorder.begin_match(
                        &self.config.combat_mode,
                        &dev_l,
                        json!({
                            "use_sniper_skill": self.config.use_sniper_skill,
                            "afk_turn_action": self.config.afk_turn_action,
                            "ballistic_tactic": self.config.ballistic_tactic,
                            "units_per_screen": self.config.units_per_screen,
                        }),
                        Some(&frame),
                    );
                    self.log(&format!("⚔ 进入第 {m_started} 局战斗"));
                }

                let (cd_active, _, cd_span, cd_sig) = detect_turn_countdown(&frame);
                if self.post_shot_until_ts > 0.0 {
                    if !self.check_post_shot_released(
                        now,
                        det.pass_visible,
                        cd_active,
                        cd_sig.as_ref().map(|g| g.data.as_slice()),
                    ) {
                        self.set_state("POST_SHOT_WAIT", "等待回合动画结算", "炮弹飞行/切换回合中");
                        if !self.sleep_check(0.24) {
                            break;
                        }
                        continue;
                    }
                    self.post_shot_until_ts = 0.0;
                    self.frozen_countdown_sig = None;
                }

                if self.is_own_turn_active(&frame, &det, cd_active, cd_span) {
                    self.lock_self_team_on_turn(&frame, &det);
                    if self.turn_banner_seen_ts <= 0.0 {
                        self.turn_banner_seen_ts = now;
                        self.set_state("MY_TURN_SETTLE", "我方回合开始", "等待镜头与技能栏就绪...");
                        if !self.sleep_check(0.38) {
                            break;
                        }
                        continue;
                    }
                    if self.config.combat_mode == "ballistic_ai" {
                        if !Self::is_ballistic_turn_actionable(&frame) {
                            self.set_state(
                                "POST_SHOT_WAIT",
                                "等待炮弹飞行 / 结算动画",
                                "技能栏暂灰",
                            );
                            if !self.sleep_check(0.28) {
                                break;
                            }
                            continue;
                        }
                        self.execute_ballistic_ai_turn(frame, det);
                        self.scene_tracker.touch_battle(self.now_s());
                        continue;
                    }
                    if !self.config.use_sniper_skill {
                        self.log(&format!(
                            "轮到我方 · 阵营={} · 跳过神枪手，执行【{}】",
                            if self.match_team == "red" { "红" } else { "蓝" },
                            self.afk_action_label()
                        ));
                        self.execute_afk_turn_action(&frame, Some(&det));
                        self.scene_tracker.touch_battle(self.now_s());
                        continue;
                    }
                    let (ready, bright_ring, purple_core) = detect_sniper_skill_ready(&frame);
                    let sniper_active = detect_sniper_active_badge(&frame).0 && !ready;
                    if sniper_active {
                        if detect_sniper_scope(&frame).is_some() {
                            self.log("检测到神枪手技能已处于瞄准态，直接锁敌发射");
                            self.execute_sniper_turn(frame, true);
                            self.scene_tracker.touch_battle(self.now_s());
                        } else {
                            self.set_state("POST_SHOT_WAIT", "等待神枪手炮弹结算", "炮弹飞行中");
                            if !self.sleep_check(0.45) {
                                break;
                            }
                        }
                    } else if ready {
                        self.log(&format!(
                            "轮到我方 · 阵营={} · 神枪手就绪 (ring={bright_ring:.3}, core={purple_core:.3})",
                            if self.match_team == "red" { "红" } else { "蓝" }
                        ));
                        let ok = self.execute_sniper_turn(frame.clone(), false);
                        if !ok && !self.is_stopped() {
                            self.execute_afk_turn_action(&frame, Some(&det));
                        }
                        self.scene_tracker.touch_battle(self.now_s());
                    } else {
                        self.log(&format!(
                            "轮到我方 · 阵营={} · 神枪手冷却中 (ring={bright_ring:.3}, core={purple_core:.3}) -> 【{}】",
                            if self.match_team == "red" { "红" } else { "蓝" },
                            self.afk_action_label()
                        ));
                        self.execute_afk_turn_action(&frame, Some(&det));
                        self.scene_tracker.touch_battle(self.now_s());
                    }
                    continue;
                } else {
                    self.turn_banner_seen_ts = 0.0;
                    let m_done = self.shared_stats.lock().unwrap().matches_completed;
                    self.set_state(
                        "BATTLE_WAIT_TURN",
                        "战斗中 · 等待我方回合",
                        &format!(
                            "阵营={} · 已完成 {m_done} 局",
                            if self.match_team == "red" { "红队" } else { "蓝队" }
                        ),
                    );
                    if !self.sleep_check(0.28) {
                        break;
                    }
                    continue;
                }
            }

            // Branch 2: Waiting Room
            if stable_scene == SCENE_ROOM {
                if detect_room_matching_countdown(&frame).0 {
                    self.unknown_since_ts = 0.0;
                    self.consecutive_popup_taps = 0;
                    self.last_start_tap_ts = now;
                    self.set_state("MATCHING", "匹配排队中...", "正在匹配对手，等待进场");
                    if !self.sleep_check(0.50) {
                        break;
                    }
                    continue;
                }
                let (has_start, start_sc) = detect_start_game_button(&frame);
                if has_start {
                    self.unknown_since_ts = 0.0;
                    self.consecutive_popup_taps = 0;
                    let m_done = self.shared_stats.lock().unwrap().matches_completed;
                    if self.config.max_matches > 0 && m_done >= self.config.max_matches {
                        stop_reason = format!(
                            "已完成目标局数 ({m_done}/{})，自动停止",
                            self.config.max_matches
                        );
                        self.log(&format!("🎉 {stop_reason}"));
                        self.set_state("DONE", "已完成目标局数", &stop_reason);
                        break;
                    }
                    if !self.config.auto_start_in_room {
                        self.set_state(
                            "ROOM_WAIT",
                            "已在房间待命（手动开局）",
                            &format!("已完成 {m_done} 局"),
                        );
                        if !self.sleep_check(0.55) {
                            break;
                        }
                        continue;
                    }
                    if (now - self.last_start_tap_ts) >= 6.0 {
                        self.set_state(
                            "ROOM_START",
                            "房间就绪 · 点击开始游戏",
                            &format!("已完成 {m_done} 局"),
                        );
                        self.log(&format!(
                            "检测到房间【开始游戏】按钮 (score={start_sc:.3})，触控开局"
                        ));
                        if self.tap_norm_logged(BTN_START_GAME, "开始游戏") {
                            self.last_start_tap_ts = now;
                        }
                    } else {
                        self.set_state("MATCHING", "等待进入匹配...", "已点击开始游戏");
                    }
                    if !self.sleep_check(0.50) {
                        break;
                    }
                    continue;
                }
            }

            // Branch 3: Crash report / Settlement / Card Flip / Loading / Popups
            if let Some(exit_xy) = detect_startup_crash_report_screen(&frame) {
                self.unknown_since_ts = 0.0;
                self.consecutive_popup_taps = 0;
                if (now - self.last_exit_report_tap_ts) >= 3.0 {
                    self.set_state("LOGIN_GATE", "跳过闪退【启动检查】", "点击【继续进入游戏】");
                    let _ = self.tap_norm_logged(exit_xy, "继续进入游戏");
                    self.last_exit_report_tap_ts = now;
                }
                if !self.sleep_check(1.8) {
                    break;
                }
                continue;
            }

            let (kind, tap_xy) = detect_settlement_or_popup(&frame, &stable_scene);
            if kind == "score_table" {
                self.unknown_since_ts = 0.0;
                self.consecutive_popup_taps = 0;
                self.set_state("SETTLEMENT", "赛后经验结算中", "等待自动跳转翻牌...");
                if !self.sleep_check(0.45) {
                    break;
                }
                continue;
            }
            if kind == "card_flip" {
                self.unknown_since_ts = 0.0;
                self.consecutive_popup_taps = 0;
                if self.config.quick_flip_card
                    && !self.card_flipped_for_match
                    && (now - self.last_card_tap_ts) >= 25.0
                {
                    if let Some(cxy) = tap_xy {
                        self.set_state("CARD_FLIP", "选择奖励翻牌", "点击下排中央奖励卡加速");
                        let _ = self.tap_norm_logged(cxy, "翻牌奖励");
                        self.last_card_tap_ts = now;
                        self.card_flipped_for_match = true;
                    }
                } else {
                    self.set_state("CARD_FLIP", "等待翻牌返回房间", "自动返房中...");
                }
                if !self.sleep_check(0.50) {
                    break;
                }
                continue;
            }
            if kind == "vs_loading" {
                self.unknown_since_ts = 0.0;
                self.consecutive_popup_taps = 0;
                self.set_state("LOADING", "匹配成功 · 对手加载中", "等待进入战斗...");
                if !self.sleep_check(0.45) {
                    break;
                }
                continue;
            }
            if stable_scene == SCENE_LOADING && kind == "none" {
                self.set_state("LOADING", "匹配 / 加载对局中...", "等待进入战斗");
                if !self.sleep_check(0.45) {
                    break;
                }
                continue;
            }

            if self.unknown_since_ts <= 0.0 {
                self.unknown_since_ts = now;
            }
            let stuck_s = now - self.unknown_since_ts;

            if kind == "modal_confirm"
                && self.config.auto_dismiss_popups
                && stuck_s >= 1.8
                && (now - self.last_popup_tap_ts) >= 2.8
            {
                if let Some(pxy) = tap_xy {
                    if self.consecutive_popup_taps >= 5 {
                        self.save_debug_frame(&frame, "popup_stuck_pause");
                        stop_reason = "连续处理 5 次弹窗仍未回到房间/战斗，已安全暂停".to_string();
                        self.update_stats(|s| s.paused_reason = stop_reason.clone());
                        self.set_state("PAUSED", "检测到未知弹窗 · 已安全暂停", &stop_reason);
                        break;
                    }
                    self.save_debug_frame(
                        &frame,
                        &format!("popup_dismiss_{}", self.consecutive_popup_taps + 1),
                    );
                    self.set_state(
                        "POPUP_DISMISS",
                        "处理结算/任务弹窗",
                        &format!("点击确认 ({:.2}, {:.2})", pxy.0, pxy.1),
                    );
                    let _ = self.tap_norm_logged(pxy, "弹窗确认按钮");
                    self.last_popup_tap_ts = now;
                    self.consecutive_popup_taps += 1;
                    self.update_stats(|s| s.popups_dismissed += 1);
                    if !self.sleep_check(1.0) {
                        break;
                    }
                    continue;
                }
            }

            if self.fast_watchdog_abort {
                if !self.expected_package.is_empty()
                    && stuck_s >= 4.0
                    && (now - last_pkg_probe_ts) >= 4.5
                {
                    last_pkg_probe_ts = now;
                    let top_pkg = self.driver.get_top_package();
                    if !top_pkg.is_empty() && top_pkg != self.expected_package {
                        stop_reason = format!("检测到游戏进程已退回后台/闪退 ({top_pkg})");
                        self.log(&format!("⚠ {stop_reason}"));
                        self.set_state("CRASHED", "检测到游戏闪退", &stop_reason);
                        break;
                    }
                }
                if stuck_s >= 6.0
                    && matches!(
                        detect_login_or_splash_screen(&frame),
                        "splash_gate" | "login_form"
                    )
                {
                    stop_reason = "检测到游戏已退回开屏/登录界面，移交看门狗重连".to_string();
                    self.set_state("CRASHED", "检测到退回登录页", &stop_reason);
                    break;
                }
                if stuck_s >= 10.0 && detect_server_disconnected_banner(&frame) {
                    self.save_debug_frame(&frame, "watchdog_disconnect");
                    stop_reason = "检测到【无法连接到服务器】断线横幅，移交看门狗重连".to_string();
                    self.set_state("DISCONNECTED", "检测到服务器断线", &stop_reason);
                    break;
                }
            }

            if stuck_s >= 12.0 && (now - self.last_popup_save_ts) >= 20.0 {
                self.save_debug_frame(&frame, &format!("unknown_{stable_scene}"));
                self.last_popup_save_ts = now;
            }
            if stuck_s >= 60.0 {
                self.save_debug_frame(&frame, "stuck_60s_pause");
                stop_reason = if detect_server_disconnected_banner(&frame) {
                    "检测到【无法连接到服务器】超过 60 秒，已安全停止".to_string()
                } else {
                    "停留在未知非战斗/弹窗画面超过 60 秒，已安全停止".to_string()
                };
                self.update_stats(|s| s.paused_reason = stop_reason.clone());
                self.set_state("PAUSED", "未知界面超时 · 已安全停止", &stop_reason);
                break;
            }

            self.set_state(
                "WAIT_SCENE",
                &format!("等待房间 / 对局 ({stable_scene})"),
                &format!("已停留 {stuck_s:.0}s"),
            );
            if !self.sleep_check(0.45) {
                break;
            }
        }

        if self.match_recorder.is_active() {
            self.match_recorder.end_match(&stop_reason, None);
        }
        let cur_st = self.shared_stats.lock().unwrap().state.clone();
        if !matches!(
            cur_st.as_str(),
            "ERROR" | "PAUSED" | "DONE" | "CRASHED" | "DISCONNECTED"
        ) {
            self.set_state("IDLE", "已停止", &stop_reason);
        }
        if let Some(ref cb) = self.on_stopped {
            cb(&stop_reason);
        }
    }
}
