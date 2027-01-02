//! Background live-capture & real-time vision assist worker (`🎯 实时辅助`).
//!
//! Supports all three acquisition backends:
//! - `"auto"`: Passive Win32 game/emulator window discovery + DWM/BitBlt GDI capture
//! - `"adb"`: Read-only ADB native framebuffer grabber (zero touch injection, immune to overlays)
//! - `"manual"`: User-selected virtual desktop rectangle (`F3`) via Win32 GDI capture

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter, Manager};
use tnt_ai::{estimate_power_bar_state, read_angle_dial_state};
use tnt_automation::LiveAssistRecorder;
use tnt_core::physics::{recommend_shots, sample_trajectory, solve_force_for_angle, ShotSolution};
use tnt_core::profiles::get_rust_user_data_dir;
use tnt_platform::adb_driver::AdbFrameGrabber;
use tnt_platform::frame::RgbFrame;
use tnt_platform::window_tracker::{
    auto_discover_game_window, query_tracked_physical_rect, TrackedWindow, Win32ScreenCapturer,
    WindowRect,
};
use tnt_vision::{
    analyze_rois, check_trajectory_obstruction, classify_game_scene,
    detect_active_turn_team_from_top_bar, detect_battle_info_rows, detect_inworld_hp_bars_both,
    detect_settlement_or_popup, median_f64, recommend_tiered_shots, scene_label,
    summarize_battle_info_alive_counts, AnalyzeRoisOptions, MinimapTerrainCache, RgbF32,
    SceneTracker, TemporalSmoother, MINIMAP_ROI, PASS_ROI, SCENE_BATTLE, SCENE_LOADING,
    SCENE_ROOM, TALL_MINIMAP_ROI, WIND_ROI,
};

use crate::state::{
    compute_effective_wind, encode_frame_to_jpeg_data_url, AppState, LiveAssistHandle,
    LiveAssistPayload, TierCardDto,
};

/// Smoothes bottom-left Angle Dial readings across frames so single-frame VFX flickers
/// or transient occlusion never flip the weapon's reachable sector or `现角` readout.
#[derive(Debug, Default)]
pub(crate) struct DialSectorSmoother {
    facing: Option<i32>,
    angle_hist: VecDeque<f64>,
    sector_hist: VecDeque<(f64, f64)>,
    stable_angle: Option<f64>,
    stable_sector: Option<(f64, f64)>,
    angle_miss_streak: usize,
    sector_miss_streak: usize,
}

impl DialSectorSmoother {
    const MAX_SECTOR_HIST: usize = 5;
    const MAX_ANGLE_HIST: usize = 3;
    const SECTOR_HOLD_MISSES: usize = 4;
    const ANGLE_HOLD_MISSES: usize = 3;

    pub(crate) fn reset(&mut self) {
        self.facing = None;
        self.angle_hist.clear();
        self.sector_hist.clear();
        self.stable_angle = None;
        self.stable_sector = None;
        self.angle_miss_streak = 0;
        self.sector_miss_streak = 0;
    }

    pub(crate) fn update(
        &mut self,
        dial_facing: Option<i32>,
        dial_angle: Option<f64>,
        sector_min: Option<f64>,
        sector_max: Option<f64>,
    ) -> (Option<i32>, Option<f64>, Option<f64>, Option<f64>) {
        if let Some(df) = dial_facing {
            if self.facing.is_some_and(|prev| prev != df) {
                self.angle_hist.clear();
                self.sector_hist.clear();
                self.stable_angle = None;
                self.stable_sector = None;
                self.angle_miss_streak = 0;
                self.sector_miss_streak = 0;
            }
            self.facing = Some(df);
        }

        if let Some(ang) = dial_angle {
            if self
                .stable_angle
                .is_some_and(|prev| (ang - prev).abs() >= 1.5)
            {
                // Player actively adjusted angle: follow immediately without lag.
                self.angle_hist.clear();
            }
            if self.angle_hist.len() >= Self::MAX_ANGLE_HIST {
                self.angle_hist.pop_front();
            }
            self.angle_hist.push_back(ang);
            let vals: Vec<f64> = self.angle_hist.iter().copied().collect();
            self.stable_angle = Some((median_f64(&vals) * 10.0).round() / 10.0);
            self.angle_miss_streak = 0;
        } else {
            self.angle_miss_streak += 1;
            if self.angle_miss_streak > Self::ANGLE_HOLD_MISSES {
                self.angle_hist.clear();
                self.stable_angle = None;
                if dial_facing.is_none() {
                    self.facing = None;
                }
            }
        }

        if let (Some(lo), Some(hi)) = (sector_min, sector_max) {
            if hi - lo >= 6.0 {
                if self.sector_hist.len() >= Self::MAX_SECTOR_HIST {
                    self.sector_hist.pop_front();
                }
                self.sector_hist.push_back((lo, hi));
                let los: Vec<f64> = self.sector_hist.iter().map(|s| s.0).collect();
                let his: Vec<f64> = self.sector_hist.iter().map(|s| s.1).collect();
                self.stable_sector = Some((
                    (median_f64(&los) * 10.0).round() / 10.0,
                    (median_f64(&his) * 10.0).round() / 10.0,
                ));
                self.sector_miss_streak = 0;
            }
        } else {
            self.sector_miss_streak += 1;
            if self.sector_miss_streak > Self::SECTOR_HOLD_MISSES {
                self.sector_hist.clear();
                self.stable_sector = None;
            }
        }

        (
            self.facing,
            self.stable_angle,
            self.stable_sector.map(|s| s.0),
            self.stable_sector.map(|s| s.1),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TierSigItem {
    tier_name: String,
    angle_i: i32,
    blocked: bool,
    is_dig_fallback: bool,
    out_of_sector: bool,
}

fn build_tier_sig(tiers: &[TierCardDto]) -> Vec<TierSigItem> {
    tiers
        .iter()
        .map(|t| TierSigItem {
            tier_name: t.tier_name.clone(),
            angle_i: t.angle_deg.round() as i32,
            blocked: t.blocked,
            is_dig_fallback: t.is_dig_fallback,
            out_of_sector: t.out_of_sector,
        })
        .collect()
}

fn max_tier_force_delta(a: &[TierCardDto], b: &[TierCardDto]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let mut max_d = 0.0f64;
    for (ta, tb) in a.iter().zip(b.iter()) {
        if ta.tier_name != tb.tier_name || ta.angle_deg.round() as i32 != tb.angle_deg.round() as i32
        {
            return f64::INFINITY;
        }
        max_d = max_d.max((ta.force - tb.force).abs());
    }
    max_d
}

#[derive(Debug, Clone)]
pub(crate) struct StabilizedLiveView {
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) facing: Option<i32>,
    pub(crate) wind_dir: Option<i32>,
    pub(crate) wind_mag: Option<f64>,
    pub(crate) wind_eff: f64,
    pub(crate) enemy_index: usize,
    pub(crate) enemy_count: usize,
    pub(crate) profile_key: String,
    pub(crate) tiers: Vec<TierCardDto>,
    pub(crate) strategies: Vec<ShotSolution>,
    tier_sig: Vec<TierSigItem>,
}

/// Stabilizes live assist angle/force readouts for both main window and floating Mini HUD:
/// - Freezes recommendations completely while charging (`power_fill >= 2.0`);
/// - Absorbs sub-pixel dot wobble (`< 0.22` units) & tiny force shimmer (`< 0.35`);
/// - Requires 3 consecutive agreeing frames before switching tier angle or blocked state;
/// - Enforces a readable `0.65 s` minimum dwell between non-major updates;
/// - Holds last locked target across brief `<= 2.2 s` explosion/camera occlusions in battle;
/// - Commits with ZERO lag on real moves (`>= 0.42` units), wind change, facing flip, or target switch.
#[derive(Debug, Default)]
pub(crate) struct LiveDisplayStabilizer {
    committed: Option<StabilizedLiveView>,
    last_commit_s: f64,
    last_valid_s: f64,
    cand_sig: Option<Vec<TierSigItem>>,
    cand_streak: usize,
    revision: u64,
}

pub(crate) struct StabilizerInput<'a> {
    pub(crate) now_s: f64,
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) facing: Option<i32>,
    pub(crate) wind_dir: Option<i32>,
    pub(crate) wind_mag: Option<f64>,
    pub(crate) wind_eff: f64,
    pub(crate) enemy_index: usize,
    pub(crate) enemy_count: usize,
    pub(crate) profile_key: &'a str,
    pub(crate) charging: bool,
    pub(crate) tiers: Vec<TierCardDto>,
    pub(crate) strategies: Vec<ShotSolution>,
}

impl LiveDisplayStabilizer {
    pub(crate) const MIN_DWELL_S: f64 = 0.65;
    pub(crate) const DEADBAND_UNITS: f64 = 0.22;
    pub(crate) const MAJOR_MOVE_UNITS: f64 = 0.42;
    pub(crate) const FORCE_DEADBAND: f64 = 0.35;
    pub(crate) const TIER_DEBOUNCE_FRAMES: usize = 3;
    pub(crate) const LOST_TARGET_HOLD_S: f64 = 2.2;

    pub(crate) fn reset(&mut self) {
        if self.committed.is_some() {
            self.revision = self.revision.wrapping_add(1).max(1);
        }
        self.committed = None;
        self.last_commit_s = 0.0;
        self.last_valid_s = 0.0;
        self.cand_sig = None;
        self.cand_streak = 0;
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// Keep showing the last locked view across brief battle-animation occlusions (`<= 2.2 s`).
    pub(crate) fn hold_if_recent(&mut self, now_s: f64) -> Option<&StabilizedLiveView> {
        if self.committed.is_some() && (now_s - self.last_valid_s) <= Self::LOST_TARGET_HOLD_S {
            self.committed.as_ref()
        } else {
            self.reset();
            None
        }
    }

    /// Update with a fresh live calculation and return `(display_view, charging_locked)`.
    pub(crate) fn update(&mut self, input: StabilizerInput<'_>) -> (&StabilizedLiveView, bool) {
        self.last_valid_s = input.now_s;
        let new_sig = build_tier_sig(&input.tiers);

        if let Some(ref cur) = self.committed {
            let context_changed = cur.profile_key != input.profile_key
                || cur.enemy_index != input.enemy_index
                || cur.enemy_count != input.enemy_count
                || cur.facing != input.facing
                || (cur.wind_eff - input.wind_eff).abs() >= 0.05;

            // 1. Mid-charge freeze: never jump angle or force while player is holding Fire/Space.
            if input.charging && !context_changed {
                return (self.committed.as_ref().unwrap(), true);
            }

            let d_dx = (input.dx - cur.dx).abs();
            let d_dy = (input.dy - cur.dy).abs();
            let major_change = context_changed
                || d_dx >= Self::MAJOR_MOVE_UNITS
                || d_dy >= Self::MAJOR_MOVE_UNITS
                || cur.tiers.is_empty() != input.tiers.is_empty();

            if !major_change {
                if new_sig != cur.tier_sig {
                    if self.cand_sig.as_ref() == Some(&new_sig) {
                        self.cand_streak += 1;
                    } else {
                        self.cand_sig = Some(new_sig.clone());
                        self.cand_streak = 1;
                    }
                    if self.cand_streak < Self::TIER_DEBOUNCE_FRAMES {
                        return (self.committed.as_ref().unwrap(), false);
                    }
                } else {
                    self.cand_sig = Some(new_sig.clone());
                    self.cand_streak = Self::TIER_DEBOUNCE_FRAMES;
                    // Micro-jitter deadband: ignore sub-pixel wobble & <0.35 force shimmer.
                    if d_dx < Self::DEADBAND_UNITS
                        && d_dy < Self::DEADBAND_UNITS
                        && max_tier_force_delta(&cur.tiers, &input.tiers) < Self::FORCE_DEADBAND
                    {
                        return (self.committed.as_ref().unwrap(), false);
                    }
                }

                if (input.now_s - self.last_commit_s) < Self::MIN_DWELL_S {
                    return (self.committed.as_ref().unwrap(), false);
                }
            }
        }

        self.last_commit_s = input.now_s;
        self.cand_sig = Some(new_sig.clone());
        self.cand_streak = Self::TIER_DEBOUNCE_FRAMES;
        self.revision = self.revision.wrapping_add(1).max(1);
        self.committed = Some(StabilizedLiveView {
            dx: input.dx,
            dy: input.dy,
            facing: input.facing,
            wind_dir: input.wind_dir,
            wind_mag: input.wind_mag,
            wind_eff: input.wind_eff,
            enemy_index: input.enemy_index,
            enemy_count: input.enemy_count,
            profile_key: input.profile_key.to_string(),
            tiers: input.tiers,
            strategies: input.strategies,
            tier_sig: new_sig,
        });
        (self.committed.as_ref().unwrap(), input.charging)
    }
}

fn crop_u8_to_f32(frame: &RgbFrame, roi: [f64; 4]) -> RgbF32 {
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
        for c in 0..cw {
            let sp = ((y1 + r) * w + (x1 + c)) * 3;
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

fn crop_u8_subframe(frame: &RgbFrame, roi: [f64; 4]) -> Option<RgbFrame> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let x1 = (w as f64 * roi[0]) as usize;
    let y1 = (h as f64 * roi[1]) as usize;
    let x2 = ((w as f64 * roi[2]) as usize).min(w).max(x1 + 1);
    let y2 = ((h as f64 * roi[3]) as usize).min(h).max(y1 + 1);
    let cw = x2 - x1;
    let ch = y2 - y1;
    let mut data = vec![0u8; ch * cw * 3];
    for r in 0..ch {
        let src_start = ((y1 + r) * w + x1) * 3;
        let dst_start = r * cw * 3;
        data[dst_start..dst_start + cw * 3]
            .copy_from_slice(&frame.data[src_start..src_start + cw * 3]);
    }
    RgbFrame::new(cw as u32, ch as u32, data)
}

fn downsample_frame_to_f32(frame: &RgbFrame, target_h: f64) -> RgbF32 {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let step = ((h as f64 / target_h).round() as usize).max(1);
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

/// Spawn the background real-time vision assist loop and store its handle in [`AppState`].
pub fn start_live_worker(app: AppHandle) -> bool {
    let state = app.state::<AppState>();
    let mut guard = state.live_handle.lock().unwrap();
    if guard.is_some() {
        return false;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let app_c = app.clone();

    let join = thread::Builder::new()
        .name("tnt-live-assist".to_string())
        .spawn(move || run_live_loop(app_c, stop_c))
        .ok();

    if let Some(h) = join {
        *guard = Some(LiveAssistHandle {
            stop,
            join: Some(h),
        });
        true
    } else {
        false
    }
}

/// Stop and join the live assist worker cleanly, resetting running state.
pub fn stop_live_worker(app: &AppHandle) {
    let state = app.state::<AppState>();
    let handle = state.live_handle.lock().unwrap().take();
    if let Some(mut h) = handle {
        h.stop_and_join();
    }
    let snap = {
        let mut s = state.live_snapshot.lock().unwrap();
        s.running = false;
        s.capture_status = "已停止".to_string();
        s.clone()
    };
    let _ = app.emit("live-update", &snap);
}

fn run_live_loop(app: AppHandle, stop: Arc<AtomicBool>) {
    let state = app.state::<AppState>();
    let my_pid = std::process::id();

    let mut capturer = Win32ScreenCapturer::new();
    let mut tracked_win: Option<TrackedWindow> = None;
    let mut last_win_scan = Instant::now() - Duration::from_secs(10);

    let mut adb_grabber: Option<AdbFrameGrabber> = None;
    let mut adb_last_seq = 0u64;
    let mut adb_key = (String::new(), String::new());

    let terrain_cache = MinimapTerrainCache::new(5, 2);
    let tall_terrain_cache = MinimapTerrainCache::new(5, 2);
    let mut smoother = TemporalSmoother::default();
    let mut dial_smoother = DialSectorSmoother::default();
    let mut display_stabilizer = LiveDisplayStabilizer::default();
    let mut scene_tracker = SceneTracker::default();

    let logs_root = get_rust_user_data_dir().join("battle_logs");
    let rec_enabled = state.config.lock().unwrap().record_matches;
    let mut recorder = LiveAssistRecorder::new(logs_root, rec_enabled);

    let mut auto_locked_team: Option<String> = None;
    let mut last_in_battle = false;
    let mut settle_streak = 0u32;
    let mut tick_idx = 0u64;
    let started = Instant::now();

    while !stop.load(Ordering::Acquire) {
        let t0 = Instant::now();
        tick_idx += 1;

        let cfg = state.config.lock().unwrap().clone();
        let params = cfg.get_profile(&cfg.active_profile).params;
        let team_pref = state.manual_team_override.lock().unwrap().clone();
        let enemy_idx = state.manual_enemy_index.load(Ordering::Acquire);

        let capture_source_label: String;
        let mut capture_status = String::new();
        let mut frame_opt: Option<RgbFrame> = None;

        if cfg.capture_mode == "adb" {
            capture_source_label = "ADB 原生帧缓冲".to_string();
            let want_key = (cfg.farm_adb_path.clone(), cfg.farm_device_serial.clone());
            if adb_grabber.is_none() || adb_key != want_key {
                if let Some(mut old) = adb_grabber.take() {
                    old.stop();
                }
                let mut g = AdbFrameGrabber::new(&want_key.0, &want_key.1, 0.22);
                g.start();
                adb_grabber = Some(g);
                adb_key = want_key;
                adb_last_seq = 0;
            }
            if let Some(ref g) = adb_grabber {
                let snap = g.latest_frame();
                capture_status = snap.status;
                if snap.seq != adb_last_seq {
                    adb_last_seq = snap.seq;
                }
                frame_opt = snap.frame.map(|arc_f| (*arc_f).clone());
            }
        } else {
            if let Some(mut old) = adb_grabber.take() {
                old.stop();
            }
            if cfg.capture_mode == "manual" {
                capture_source_label = "手动框选 (F3)".to_string();
                if let Some([rx, ry, rw, rh]) = cfg.game_region {
                    if rw >= 160 && rh >= 100 {
                        let rect = WindowRect {
                            x: rx,
                            y: ry,
                            width: rw,
                            height: rh,
                        };
                        frame_opt = capturer.grab_physical(rect);
                        capture_status = if frame_opt.is_some() {
                            format!("手动区 {rw}×{rh}")
                        } else {
                            "手动区截屏失败".to_string()
                        };
                    } else {
                        capture_status = "请先按 F3 框选游戏区域".to_string();
                    }
                } else {
                    capture_status = "请先按 F3 框选游戏区域".to_string();
                }
            } else {
                capture_source_label = "自动寻窗".to_string();
                let mut rect_opt: Option<WindowRect> = None;
                if let Some(ref mut tw) = tracked_win {
                    if let Some(r) = query_tracked_physical_rect(tw) {
                        if r.width >= 300 && r.height >= 200 {
                            rect_opt = Some(r);
                            capture_status = format!("已锁窗 {} ({}×{})", tw.label, r.width, r.height);
                        } else {
                            tracked_win = None;
                        }
                    } else {
                        tracked_win = None;
                    }
                }
                if tracked_win.is_none() && last_win_scan.elapsed() >= Duration::from_millis(1200) {
                    last_win_scan = Instant::now();
                    tracked_win =
                        auto_discover_game_window::<fn(WindowRect) -> bool>(None, Some(my_pid));
                    if let Some(ref tw) = tracked_win {
                        rect_opt = Some(tw.rect);
                        capture_status = format!(
                            "已锁窗 {} ({}×{})",
                            tw.label, tw.rect.width, tw.rect.height
                        );
                    }
                }
                if let Some(r) = rect_opt {
                    frame_opt = capturer.grab_physical(r);
                    if frame_opt.is_none() {
                        capture_status = "窗口采集失败（可能已最小化）".to_string();
                    }
                } else if capture_status.is_empty() {
                    capture_status = "等待游戏/模拟器窗口（或按 F3 手动框选）...".to_string();
                }
            }
        }

        let Some(frame) = frame_opt else {
            let snap = {
                let mut s = state.live_snapshot.lock().unwrap();
                s.running = true;
                s.capture_source = capture_source_label;
                s.capture_status = capture_status;
                s.units_per_screen = params.units_per_screen;
                s.clone()
            };
            let _ = app.emit("live-update", &snap);
            thread::sleep(Duration::from_millis(240));
            continue;
        };

        let va = frame.width as f64 / (frame.height.max(1) as f64);
        let mm_rgb = crop_u8_to_f32(&frame, MINIMAP_ROI);
        let wind_rgb = crop_u8_to_f32(&frame, WIND_ROI);
        let pass_rgb = crop_u8_to_f32(&frame, PASS_ROI);
        let small = downsample_frame_to_f32(&frame, 225.0);

        let mut scene_cls = classify_game_scene(
            &small,
            Some(&mm_rgb),
            Some(&wind_rgb),
            None,
            None,
            None,
            None,
            0.0,
        );
        let (settle_kind, _) = detect_settlement_or_popup(&frame, SCENE_LOADING);
        if matches!(settle_kind, "score_table" | "card_flip" | "vs_loading") {
            scene_cls.scene = SCENE_LOADING.to_string();
            scene_cls.confidence = 0.95;
            if matches!(settle_kind, "score_table" | "card_flip") {
                settle_streak += 1;
            } else {
                settle_streak = 0;
            }
        } else {
            settle_streak = 0;
        }
        let now_s = started.elapsed().as_secs_f64();
        let rows_cache = if scene_tracker.in_battle
            && scene_cls.scene != SCENE_BATTLE
            && scene_cls.scene != SCENE_ROOM
            && settle_kind == "none"
        {
            let rows = detect_battle_info_rows(&frame);
            if rows.len() >= 2 {
                scene_tracker.touch_battle(now_s);
            }
            Some(rows)
        } else {
            None
        };
        let (mut stable_scene, mut in_battle, mut just_exited) =
            scene_tracker.update(&scene_cls, now_s);
        if in_battle && settle_streak >= 3 {
            let (ss, ib, je) = scene_tracker.force_exit_battle(SCENE_LOADING);
            stable_scene = ss;
            in_battle = ib;
            just_exited = je;
        }

        if just_exited {
            auto_locked_team = None;
            smoother.reset();
            dial_smoother.reset();
            display_stabilizer.reset();
            terrain_cache.reset();
            tall_terrain_cache.reset();
            if recorder.is_active() {
                recorder.end_match("battle_exited");
            }
        }
        if in_battle && !last_in_battle && cfg.record_matches {
            let t = auto_locked_team
                .as_deref()
                .unwrap_or(if team_pref == "red" { "red" } else { "blue" });
            recorder.begin_match(&cfg.active_profile, t);
        }
        last_in_battle = in_battle;

        let mut effective_team = match team_pref.as_str() {
            "blue" => "blue".to_string(),
            "red" => "red".to_string(),
            _ => auto_locked_team
                .clone()
                .unwrap_or_else(|| if cfg.self_team == "red" { "red" } else { "blue" }.to_string()),
        };
        let mut team_locked_flag = auto_locked_team.is_some();

        let mut payload = LiveAssistPayload {
            running: true,
            capture_source: capture_source_label,
            capture_status,
            scene: stable_scene.clone(),
            scene_label: scene_label(&stable_scene).to_string(),
            scene_confidence: scene_cls.confidence,
            self_team: effective_team.clone(),
            team_auto_locked: team_locked_flag,
            units_per_screen: params.units_per_screen,
            ..Default::default()
        };

        if in_battle || stable_scene == SCENE_BATTLE {
            // Auto team lock from battle info rows + top-bar active turn portrait
            let rows = rows_cache.unwrap_or_else(|| detect_battle_info_rows(&frame));
            let alive_counts = summarize_battle_info_alive_counts(&rows);
            if team_pref == "auto" {
                let has_auth = rows.len() >= 2 || (rows.len() == 1 && rows[0].ry <= 0.21);
                let top_team = detect_active_turn_team_from_top_bar(&frame);
                if has_auth && (rows[0].team == "blue" || rows[0].team == "red") {
                    auto_locked_team = Some(rows[0].team.clone());
                    effective_team = rows[0].team.clone();
                    team_locked_flag = true;
                } else if auto_locked_team.is_none() {
                    if let Some(tt) = top_team.filter(|t| *t == "blue" || *t == "red") {
                        auto_locked_team = Some(tt.to_string());
                        effective_team = tt.to_string();
                        team_locked_flag = true;
                    }
                }
            }

            let (iw_blue, iw_red) = detect_inworld_hp_bars_both(&frame, None, None, false, false);
            let mut det = analyze_rois(
                &mm_rgb,
                &wind_rgb,
                &AnalyzeRoisOptions {
                    units_per_screen: params.units_per_screen,
                    self_team: &effective_team,
                    enemy_index: enemy_idx,
                    fallback_box_w: None,
                    viewport_aspect: Some(va),
                    pass_rgb: Some(&pass_rgb),
                    scene_cls: Some(scene_cls.clone()),
                    roi_h_frac: MINIMAP_ROI[3] - MINIMAP_ROI[1],
                    alive_counts,
                    inworld_blue: iw_blue.as_ref(),
                    inworld_red: iw_red.as_ref(),
                    terrain_cache: Some(&terrain_cache),
                    skip_terrain: false,
                },
            );

            // Tall minimap fallback when standard ROI misses dots or viewport box
            if det.box_rect.is_none() || det.self_dot.is_none() || det.enemy_dot.is_none() {
                let mm_tall = crop_u8_to_f32(&frame, TALL_MINIMAP_ROI);
                let mut det_tall = analyze_rois(
                    &mm_tall,
                    &wind_rgb,
                    &AnalyzeRoisOptions {
                        units_per_screen: params.units_per_screen,
                        self_team: &effective_team,
                        enemy_index: enemy_idx,
                        fallback_box_w: None,
                        viewport_aspect: Some(va),
                        pass_rgb: Some(&pass_rgb),
                        scene_cls: Some(scene_cls.clone()),
                        roi_h_frac: TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
                        alive_counts,
                        inworld_blue: iw_blue.as_ref(),
                        inworld_red: iw_red.as_ref(),
                        terrain_cache: Some(&tall_terrain_cache),
                        skip_terrain: false,
                    },
                );
                if (det.self_dot.is_none() && det_tall.self_dot.is_some())
                    || (det.enemy_dot.is_none() && det_tall.enemy_dot.is_some())
                    || (det.box_rect.is_none() && det_tall.box_rect.is_some())
                {
                    det_tall.used_tall_minimap = true;
                    det = det_tall;
                }
            }

            // Dial angle sector & power bar telemetry (median-smoothed across frames)
            let dial = read_angle_dial_state(&frame);
            let (raw_df, raw_da, raw_smin, raw_smax) = if dial.confidence >= 0.30 {
                let df = dial.facing.as_deref().and_then(|f| match f {
                    "right" => Some(1),
                    "left" => Some(-1),
                    _ => None,
                });
                (df, dial.angle_deg, dial.sector_min_deg, dial.sector_max_deg)
            } else {
                (None, None, None, None)
            };
            let (st_dial_facing, st_dial_angle, st_sec_min, st_sec_max) =
                dial_smoother.update(raw_df, raw_da, raw_smin, raw_smax);
            det.dial_facing = st_dial_facing;
            det.dial_angle_deg = st_dial_angle;
            det.dial_sector_min = st_sec_min;
            det.dial_sector_max = st_sec_max;
            det.dial_confidence = dial.confidence;

            let (power_fill, power_mark) = estimate_power_bar_state(&frame);
            det.power_fill = power_fill;
            det.power_mark = power_mark;
            let is_charging = power_fill >= 2.0;

            let det = smoother.update(det, params.units_per_screen);
            if recorder.is_active() && tick_idx.is_multiple_of(3) {
                recorder.log_tick(&det, &effective_team);
            }

            let wind_eff = compute_effective_wind(
                det.wind_dir,
                det.wind_mag,
                det.facing,
                &cfg.wind_mode,
            );

            payload.self_team = effective_team.clone();
            payload.team_auto_locked = team_locked_flag;
            payload.enemy_index = det.enemy_index;
            payload.enemy_count = det.enemy_count;
            payload.pass_visible = det.pass_visible;
            payload.dial_facing = det.dial_facing;
            payload.dial_angle_deg = det.dial_angle_deg;
            payload.dial_sector_min = det.dial_sector_min;
            payload.dial_sector_max = det.dial_sector_max;
            payload.power_fill = det.power_fill;
            payload.power_mark = det.power_mark;
            payload.wind_conf = det.wind_conf;
            payload.inworld_fusion_source = det.inworld_fusion_source.clone();
            payload.terrain_source = det.terrain_source.clone();

            let profile_key = format!(
                "{}|{}|{:.0}|{:.0}|{}",
                cfg.active_profile, cfg.wind_mode, cfg.angle_min, cfg.angle_max, effective_team
            );

            // Only apply live dial sector constraint when dial facing matches target direction.
            let dial_faces_target = matches!(
                (det.facing, det.dial_facing),
                (Some(f), Some(df)) if (f == -1 || f == 1) && f == df
            );
            let (active_sec_min, active_sec_max) = if dial_faces_target {
                (det.dial_sector_min, det.dial_sector_max)
            } else {
                (None, None)
            };

            let stabilized_opt: Option<(StabilizedLiveView, bool)> =
                if let (Some(dx), Some(dy)) = (det.dx, det.dy) {
                    if dx > 0.05 {
                        let tiers = recommend_tiered_shots(
                            dx,
                            dy,
                            wind_eff,
                            cfg.angle_min,
                            cfg.angle_max,
                            &params,
                            Some(&det),
                            active_sec_min,
                            active_sec_max,
                        );
                        let tier_dtos: Vec<TierCardDto> = tiers
                            .iter()
                            .map(|t| {
                                let pts =
                                    sample_trajectory(&t.solution, dx, dy, wind_eff, &params, 56);
                                TierCardDto::from_tier(t, pts)
                            })
                            .collect();
                        let strategies = recommend_shots(
                            dx,
                            dy,
                            wind_eff,
                            cfg.angle_min,
                            cfg.angle_max,
                            &params,
                            if dial_faces_target {
                                det.dial_angle_deg
                            } else {
                                None
                            },
                        );
                        let (view, ch_locked) = display_stabilizer.update(StabilizerInput {
                            now_s,
                            dx,
                            dy,
                            facing: det.facing,
                            wind_dir: det.wind_dir,
                            wind_mag: det.wind_mag,
                            wind_eff,
                            enemy_index: det.enemy_index,
                            enemy_count: det.enemy_count,
                            profile_key: &profile_key,
                            charging: is_charging,
                            tiers: tier_dtos,
                            strategies,
                        });
                        Some((view.clone(), ch_locked))
                    } else {
                        display_stabilizer
                            .hold_if_recent(now_s)
                            .map(|v| (v.clone(), is_charging))
                    }
                } else {
                    display_stabilizer
                        .hold_if_recent(now_s)
                        .map(|v| (v.clone(), is_charging))
                };

            if let Some((view, charging_locked)) = stabilized_opt {
                let turn_warn = matches!(
                    (view.facing, det.dial_facing),
                    (Some(f), Some(df)) if f != 0 && df != 0 && f != df
                );
                payload.dx = Some(view.dx);
                payload.dy = Some(view.dy);
                payload.facing = view.facing;
                payload.turn_around_warning = turn_warn;
                payload.wind_dir = view.wind_dir;
                payload.wind_mag = view.wind_mag;
                payload.wind_eff = view.wind_eff;
                payload.enemy_index = view.enemy_index;
                payload.enemy_count = view.enemy_count;
                payload.tiers = view.tiers;
                payload.strategies = view.strategies;
                payload.charging_locked = charging_locked;
                payload.view_revision = display_stabilizer.revision();

                // Compute live dial force strictly when facing enemy, using stabilized dx/dy/wind
                // so the `现XX°→YY.Y` pill stays rock-steady without 0.1-force shimmer.
                let view_dial_faces_target = matches!(
                    (view.facing, det.dial_facing),
                    (Some(f), Some(df)) if (f == -1 || f == 1) && f == df
                );
                if view_dial_faces_target {
                    if let Some(d_ang) = det.dial_angle_deg.filter(|a| (1.0..=89.0).contains(a)) {
                        let d_ang_int = d_ang.round();
                        if let Some(sol) = solve_force_for_angle(
                            view.dx,
                            view.dy,
                            view.wind_eff,
                            d_ang_int,
                            &params,
                            100.0,
                            true,
                            Some("现角"),
                        ) {
                            let obs = check_trajectory_obstruction(
                                &det,
                                &sol,
                                view.dx,
                                view.dy,
                                view.wind_eff,
                                &params,
                                120,
                                0,
                                None,
                            );
                            payload.live_dial_force = Some((sol.force * 10.0).round() / 10.0);
                            payload.live_dial_blocked = obs.blocked;
                        }
                    }
                }
            } else {
                payload.dx = det.dx;
                payload.dy = det.dy;
                payload.facing = det.facing;
                payload.wind_dir = det.wind_dir;
                payload.wind_mag = det.wind_mag;
                payload.wind_eff = wind_eff;
            }
        } else {
            dial_smoother.reset();
            display_stabilizer.reset();
        }

        // Encode crisp minimap preview every 3rd tick (~540ms in battle) to keep IPC lightweight
        if tick_idx.is_multiple_of(3) {
            if let Some(mm_u8) = crop_u8_subframe(&frame, MINIMAP_ROI) {
                payload.minimap_preview_url = encode_frame_to_jpeg_data_url(&mm_u8, 320, 196, 70);
            }
        }
        payload.frame_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;

        {
            let mut s = state.live_snapshot.lock().unwrap();
            *s = payload.clone();
        }
        let _ = app.emit("live-update", &payload);

        let target_ms = if in_battle { 180 } else { 320 };
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        if elapsed_ms < target_ms {
            thread::sleep(Duration::from_millis(target_ms - elapsed_ms));
        }
    }

    if let Some(mut old) = adb_grabber.take() {
        old.stop();
    }
    if recorder.is_active() {
        recorder.end_match("worker_stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tier(name: &str, ang: f64, force: f64, blocked: bool) -> TierCardDto {
        TierCardDto {
            tier_name: name.to_string(),
            angle_deg: ang,
            force,
            flight_time: 4.0,
            apex_y: 5.0,
            wind_drift_per_05: 0.1,
            force_sensitivity: 0.2,
            blocked,
            ceiling_blocked: false,
            out_of_bounds: false,
            out_of_sector: false,
            is_dig_fallback: false,
            solid_distance_units: if blocked { 0.8 } else { 0.0 },
            hit_progress: if blocked { 0.4 } else { 1.0 },
            badge_text: if blocked { "挡0.8" } else { "✓通" }.to_string(),
            badge_kind: if blocked { "blocked" } else { "clear" }.to_string(),
            points: Vec::new(),
        }
    }

    #[test]
    fn live_display_stabilizer_blocks_jitter_freezes_charge_and_snaps_on_real_change() {
        let mut stab = LiveDisplayStabilizer::default();

        // 1. Initial lock commits immediately
        let (v0, ch0) = stab.update(StabilizerInput {
            now_s: 1.0,
            dx: 11.53,
            dy: 2.99,
            facing: Some(-1),
            wind_dir: Some(-1),
            wind_mag: Some(3.7),
            wind_eff: 3.7,
            enemy_index: 0,
            enemy_count: 1,
            profile_key: "std|auto|10|85|blue",
            charging: false,
            tiers: vec![mk_tier("高抛", 80.0, 94.4, false)],
            strategies: Vec::new(),
        });
        assert!(!ch0);
        assert_eq!(v0.tiers[0].angle_deg, 80.0);
        assert_eq!(v0.tiers[0].force, 94.4);

        // 2. Sub-pixel wobble + 1-2 frame angle/blocked flicker must NOT disturb displayed angle/force
        for (idx, t) in [(1, 1.18), (2, 1.36)] {
            let (v, _) = stab.update(StabilizerInput {
                now_s: t,
                dx: 11.55,
                dy: 3.01,
                facing: Some(-1),
                wind_dir: Some(-1),
                wind_mag: Some(3.7),
                wind_eff: 3.7,
                enemy_index: 0,
                enemy_count: 1,
                profile_key: "std|auto|10|85|blue",
                charging: false,
                tiers: vec![mk_tier("高抛", 79.0, 91.2, idx == 1)],
                strategies: Vec::new(),
            });
            assert_eq!(v.tiers[0].angle_deg, 80.0, "flicker frame {idx} should be blocked");
            assert_eq!(v.tiers[0].force, 94.4);
        }

        // 3. Tiny force shimmer (<0.35) inside deadband stays rock steady even after dwell elapsed
        let (v_shimmer, _) = stab.update(StabilizerInput {
            now_s: 2.5,
            dx: 11.58,
            dy: 3.02,
            facing: Some(-1),
            wind_dir: Some(-1),
            wind_mag: Some(3.7),
            wind_eff: 3.7,
            enemy_index: 0,
            enemy_count: 1,
            profile_key: "std|auto|10|85|blue",
            charging: false,
            tiers: vec![mk_tier("高抛", 80.0, 94.6, false)],
            strategies: Vec::new(),
        });
        assert_eq!(v_shimmer.tiers[0].force, 94.4);

        // 4. Charging freeze holds displayed values even if dx/tiers glitch mid-charge
        let (v_chg, locked) = stab.update(StabilizerInput {
            now_s: 2.7,
            dx: 12.60,
            dy: 3.80,
            facing: Some(-1),
            wind_dir: Some(-1),
            wind_mag: Some(3.7),
            wind_eff: 3.7,
            enemy_index: 0,
            enemy_count: 1,
            profile_key: "std|auto|10|85|blue",
            charging: true,
            tiers: vec![mk_tier("高抛", 75.0, 88.0, true)],
            strategies: Vec::new(),
        });
        assert!(locked);
        assert_eq!(v_chg.tiers[0].angle_deg, 80.0);
        assert_eq!(v_chg.tiers[0].force, 94.4);

        // 5. Brief target loss (explosion occlusion <= 2.2s) keeps last locked values
        assert!(stab.hold_if_recent(3.5).is_some());
        assert_eq!(stab.hold_if_recent(3.5).unwrap().tiers[0].angle_deg, 80.0);

        // 6. Real wind change commits immediately with zero lag
        let (v_wind, _) = stab.update(StabilizerInput {
            now_s: 3.6,
            dx: 11.53,
            dy: 2.99,
            facing: Some(-1),
            wind_dir: Some(-1),
            wind_mag: Some(5.2),
            wind_eff: 5.2,
            enemy_index: 0,
            enemy_count: 1,
            profile_key: "std|auto|10|85|blue",
            charging: false,
            tiers: vec![mk_tier("高抛", 82.0, 95.1, false)],
            strategies: Vec::new(),
        });
        assert_eq!(v_wind.tiers[0].angle_deg, 82.0);
        assert_eq!(v_wind.tiers[0].force, 95.1);

        // 7. Sustained target loss (> 2.2s) clears cleanly
        assert!(stab.hold_if_recent(6.5).is_none());
    }

    #[test]
    fn dial_sector_smoother_holds_transient_drops_and_tracks_real_aim() {
        let mut ds = DialSectorSmoother::default();
        let (f1, a1, lo1, hi1) = ds.update(Some(1), Some(65.0), Some(40.0), Some(70.0));
        assert_eq!((f1, a1, lo1, hi1), (Some(1), Some(65.0), Some(40.0), Some(70.0)));

        // Single-frame occlusion must keep smoothed sector intact
        let (f2, a2, lo2, hi2) = ds.update(None, None, None, None);
        assert_eq!((f2, a2, lo2, hi2), (Some(1), Some(65.0), Some(40.0), Some(70.0)));

        // Active user angle adjustment (>= 1.5 deg) follows immediately
        let (_, a3, _, _) = ds.update(Some(1), Some(72.0), Some(40.0), Some(70.0));
        assert_eq!(a3, Some(72.0));

        // Facing flip clears stale sector history immediately
        let (f4, a4, lo4, hi4) = ds.update(Some(-1), Some(30.0), Some(15.0), Some(45.0));
        assert_eq!((f4, a4, lo4, hi4), (Some(-1), Some(30.0), Some(15.0), Some(45.0)));
    }
}
