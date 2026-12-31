//! Background live-capture & real-time vision assist worker (`🎯 实时辅助`).
//!
//! Supports all three acquisition backends:
//! - `"auto"`: Passive Win32 game/emulator window discovery + DWM/BitBlt GDI capture
//! - `"adb"`: Read-only ADB native framebuffer grabber (zero touch injection, immune to overlays)
//! - `"manual"`: User-selected virtual desktop rectangle (`F3`) via Win32 GDI capture

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter, Manager};
use tnt_ai::{estimate_power_bar_state, read_angle_dial_state};
use tnt_automation::LiveAssistRecorder;
use tnt_core::physics::{recommend_shots, sample_trajectory, solve_force_for_angle};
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
    detect_settlement_or_popup, recommend_tiered_shots, scene_label,
    summarize_battle_info_alive_counts, AnalyzeRoisOptions, MinimapTerrainCache, RgbF32,
    SceneTracker, TemporalSmoother, MINIMAP_ROI, PASS_ROI, SCENE_BATTLE, SCENE_LOADING,
    SCENE_ROOM, TALL_MINIMAP_ROI, WIND_ROI,
};

use crate::state::{
    compute_effective_wind, encode_frame_to_jpeg_data_url, AppState, LiveAssistHandle,
    LiveAssistPayload, TierCardDto,
};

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

            // Dial angle sector & power bar telemetry
            let dial = read_angle_dial_state(&frame);
            if dial.confidence >= 0.30 {
                det.dial_facing = dial.facing.as_deref().and_then(|f| match f {
                    "right" => Some(1),
                    "left" => Some(-1),
                    _ => None,
                });
                det.dial_angle_deg = dial.angle_deg;
                det.dial_sector_min = dial.sector_min_deg;
                det.dial_sector_max = dial.sector_max_deg;
                det.dial_confidence = dial.confidence;
            }
            let (power_fill, power_mark) = estimate_power_bar_state(&frame);
            det.power_fill = power_fill;
            det.power_mark = power_mark;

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
            let turn_warn = matches!((det.facing, det.dial_facing), (Some(f), Some(df)) if f != 0 && df != 0 && f != df);

            payload.self_team = effective_team;
            payload.team_auto_locked = team_locked_flag;
            payload.enemy_index = det.enemy_index;
            payload.enemy_count = det.enemy_count;
            payload.dx = det.dx;
            payload.dy = det.dy;
            payload.facing = det.facing;
            payload.dial_facing = det.dial_facing;
            payload.turn_around_warning = turn_warn;
            payload.wind_dir = det.wind_dir;
            payload.wind_mag = det.wind_mag;
            payload.wind_eff = wind_eff;
            payload.wind_conf = det.wind_conf;
            payload.pass_visible = det.pass_visible;
            payload.dial_angle_deg = det.dial_angle_deg;
            payload.dial_sector_min = det.dial_sector_min;
            payload.dial_sector_max = det.dial_sector_max;
            payload.power_fill = det.power_fill;
            payload.power_mark = det.power_mark;
            payload.inworld_fusion_source = det.inworld_fusion_source.clone();
            payload.terrain_source = det.terrain_source.clone();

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
                        det.dial_sector_min,
                        det.dial_sector_max,
                    );
                    payload.tiers = tiers
                        .iter()
                        .map(|t| {
                            let pts = sample_trajectory(&t.solution, dx, dy, wind_eff, &params, 56);
                            TierCardDto::from_tier(t, pts)
                        })
                        .collect();
                    payload.strategies = recommend_shots(
                        dx,
                        dy,
                        wind_eff,
                        cfg.angle_min,
                        cfg.angle_max,
                        &params,
                        det.dial_angle_deg,
                    );
                    if let Some(d_ang) = det.dial_angle_deg.filter(|a| (1.0..=89.0).contains(a)) {
                        if let Some(sol) = solve_force_for_angle(
                            dx,
                            dy,
                            wind_eff,
                            d_ang,
                            &params,
                            100.0,
                            true,
                            Some("现角"),
                        ) {
                            let obs = check_trajectory_obstruction(
                                &det, &sol, dx, dy, wind_eff, &params, 120, 0, None,
                            );
                            payload.live_dial_force = Some((sol.force * 10.0).round() / 10.0);
                            payload.live_dial_blocked = obs.blocked;
                        }
                    }
                }
            }
        }

        // Encode crisp minimap preview every 2nd tick (keeps IPC tiny & smooth)
        if tick_idx.is_multiple_of(2) {
            if let Some(mm_u8) = crop_u8_subframe(&frame, MINIMAP_ROI) {
                payload.minimap_preview_url = encode_frame_to_jpeg_data_url(&mm_u8, 360, 220, 74);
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
