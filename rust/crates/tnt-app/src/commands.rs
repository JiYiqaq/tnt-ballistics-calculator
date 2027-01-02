//! Complete Tauri v2 IPC command surface for all 3 modes, overlays, vault, registry,
//! calibration, and privacy-safe feedback bundle export.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, State, WebviewUrl, WebviewWindowBuilder};
use tnt_automation::{AutoFarmStats, AutomationJob, AutomationPipelineConfig, TaskOrchestrator};
use tnt_core::calibration::{
    calibrate_full_params, calibrate_wind_accel, evaluate_reference_table, CalibrationReport,
    CalibrationSample, ReferenceTableEval,
};
use tnt_core::physics::{recommend_shots, sample_trajectory, PhysicsParams, ShotSolution};
use tnt_core::profiles::{get_rust_user_data_dir, AppConfig, ServerProfile};
use tnt_core::server_registry::{EquipmentRule, ServerManifest};
use tnt_core::version::{APP_DISPLAY_NAME, APP_VERSION, PYTHON_PARITY_BASELINE};
use tnt_platform::adb_driver::{discover_adb_executable, AdbDriver};
use tnt_platform::emulator_manager::EmulatorManager;
use tnt_platform::feedback_bundle::{
    export_feedback_bundle, reveal_file_in_explorer, FeedbackExportOptions,
};
use tnt_platform::window_tracker::{list_candidate_windows, Win32ScreenCapturer, WindowRect};
use tnt_vision::{get_onnx_seg_status, recommend_tiered_shots, resolve_model_path};

use crate::live_worker::{start_live_worker, stop_live_worker};
use crate::overlay_win32::{
    apply_noactivate_hud_styles, apply_picker_window_styles, open_directory_in_explorer,
    virtual_screen_rect,
};
use crate::state::{
    bump_enemy_counter, encode_frame_to_jpeg_data_url, AppState, LiveAssistPayload, OnnxStatusDto,
    PickerCapture, TierCardDto,
};

#[derive(Debug, Serialize)]
pub struct BootstrapPayload {
    pub app_name: String,
    pub app_version: String,
    pub python_parity_baseline: String,
    pub data_dir: String,
    pub config: AppConfig,
    pub onnx_status: OnnxStatusDto,
    pub live_running: bool,
    pub pvp_running: bool,
    pub afk_running: bool,
    pub util_running: bool,
    pub util_task: String,
    pub hud_visible: bool,
    pub live_snapshot: LiveAssistPayload,
    pub installed_servers_by_instance: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct ManualBallisticsReq {
    pub dx: f64,
    pub dy: f64,
    pub wind_eff: f64,
    pub angle_min: Option<f64>,
    pub angle_max: Option<f64>,
    pub custom_angle: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct ManualBallisticsResp {
    pub params: PhysicsParams,
    pub tiers: Vec<TierCardDto>,
    pub strategies: Vec<ShotSolution>,
    pub custom_points: Vec<[f64; 2]>,
}

#[derive(Debug, Serialize)]
pub struct WindowItemDto {
    pub hwnd: isize,
    pub label: String,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub priority: i32,
}

#[derive(Debug, Serialize)]
pub struct EmulatorInstanceDto {
    pub index: u32,
    pub name: String,
    pub android_state: i32,
    pub running: bool,
    pub booting: bool,
    pub width: u32,
    pub height: u32,
    pub display_label: String,
    pub instance_key: String,
    pub preferred_serial: String,
}

#[derive(Debug, Serialize)]
pub struct AdbDeviceDto {
    pub serial: String,
    pub state: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub display_label: String,
}

#[derive(Debug, Serialize)]
pub struct AccountItemDto {
    pub account_id: String,
    pub server_id: String,
    pub username: String,
    pub has_password: bool,
    pub remark: String,
    pub enabled: bool,
    pub daily_target_override: u32,
    pub completed_today: u32,
    pub signin_stage_today: u8,
    pub display_label: String,
}

#[derive(Debug, Deserialize)]
pub struct UpsertAccountReq {
    pub server_id: String,
    pub username: String,
    pub password: Option<String>,
    pub remark: String,
    pub enabled: bool,
    pub daily_target_override: u32,
}

#[derive(Debug, Serialize)]
pub struct WorkerStatusDto {
    pub running: bool,
    pub stats: AutoFarmStats,
    pub logs: Vec<String>,
    pub preview_url: Option<String>,
    pub preview_seq: u64,
}

#[derive(Debug, Deserialize)]
pub struct StartBattleAiReq {
    pub emulator_index: u32,
    pub server_id: String,
    pub account_id: String,
    pub max_matches: u32,
    pub auto_start_room: bool,
    pub auto_boot: bool,
    pub auto_login: bool,
    pub auto_room: bool,
    pub watchdog: bool,
    pub post_action: String,
    pub tactic: String,
    pub allow_slope_walk: bool,
    pub allow_flight_escape: bool,
    pub use_props: bool,
    pub use_ult: bool,
    pub ult_pierces_terrain: bool,
    #[serde(default)]
    pub weapon_crater_mode: Option<String>,
    #[serde(default)]
    pub power_ms_per_force: Option<f64>,
    #[serde(default)]
    pub power_offset_ms: Option<f64>,
    pub quick_flip: bool,
    pub auto_popups: bool,
}

#[derive(Debug, Deserialize)]
pub struct StartAfkReq {
    pub jobs: Vec<AutomationJob>,
    pub auto_boot_emulator: bool,
    pub auto_launch_and_login: bool,
    pub auto_daily_signin: bool,
    pub verify_and_equip_loadout: bool,
    #[serde(default)]
    pub stop_if_loadout_missing: Option<bool>,
    pub auto_enter_hall_create_room: bool,
    pub watchdog_auto_heal: bool,
    pub respect_daily_quota: bool,
    pub post_finish_action: String,
    pub concurrent_multi_instance: bool,
    pub use_sniper_skill: bool,
    pub afk_turn_action: String,
    pub self_buff_taps: u32,
    pub self_move_hold_ms: i32,
    pub self_fire_hold_ms: i32,
    pub manual_max_matches: u32,
    pub auto_dismiss_popups: bool,
    pub quick_flip_card: bool,
    #[serde(default)]
    pub fallback_team: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct StartCityUtilityReq {
    /// `"lucky_star" | "treasure_pack"`
    pub task: String,
    /// `"current" | "queue"`
    pub run_scope: String,
    pub jobs: Vec<AutomationJob>,
    pub concurrent_multi_instance: bool,
    pub post_finish_action: String,
    // Lucky Star options
    pub lucky_max_draws: u32,
    pub lucky_reserve_stars: u32,
    pub lucky_close_on_finish: bool,
    // Treasure Pack options
    /// `"both" | "random_only" | "premium_only"`
    pub pack_target: String,
    pub pack_max_opens: u32,
    pub pack_reserve_packs: u32,
    pub pack_close_on_finish: bool,
}

#[derive(Debug, Serialize)]
pub struct FeedbackExportDto {
    pub zip_path: String,
    pub size_bytes: u64,
    pub file_count: usize,
    pub matches_count: usize,
    pub auto_matches_count: usize,
    pub sessions_count: usize,
}

/// Load & probe both ONNX Runtime sessions (must be called off the UI main thread).
pub fn probe_onnx_status_blocking() -> OnnxStatusDto {
    let (available, detail) = get_onnx_seg_status();
    let world_ok = tnt_vision::is_world_terrain_onnx_available();
    let provider = if available && world_ok {
        "CPUExecutionProvider (小地图 + 主画面跨视角双 ONNX 引擎)"
    } else {
        "CPUExecutionProvider (onnxruntime.dll 动态加载)"
    };
    OnnxStatusDto {
        available,
        initializing: false,
        model_path: resolve_model_path().map(|p| p.to_string_lossy().into_owned()),
        provider: provider.to_string(),
        error: if available { String::new() } else { detail },
    }
}

#[tauri::command]
pub fn get_bootstrap_state(app: AppHandle, state: State<'_, AppState>) -> BootstrapPayload {
    let cfg = state.config.lock().unwrap().clone();
    let live_snap = state.live_snapshot.lock().unwrap().clone();
    let onnx_status = state.onnx_status.lock().unwrap().clone();
    let hud_visible = app
        .get_webview_window("live-hud")
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    let installed_servers_by_instance = {
        let reg = state.registry.lock().unwrap();
        let mut map = BTreeMap::new();
        for inst_key in reg.scanned_packages.keys() {
            let ids: Vec<String> = reg
                .installed_servers_for_instance(inst_key)
                .into_iter()
                .map(|s| s.server_id.clone())
                .collect();
            map.insert(inst_key.clone(), ids);
        }
        map
    };
    BootstrapPayload {
        app_name: APP_DISPLAY_NAME.to_string(),
        app_version: APP_VERSION.to_string(),
        python_parity_baseline: PYTHON_PARITY_BASELINE.to_string(),
        data_dir: get_rust_user_data_dir().to_string_lossy().into_owned(),
        config: cfg,
        onnx_status,
        live_running: state.is_live_running(),
        pvp_running: state.is_pvp_running(),
        afk_running: state.is_afk_running(),
        util_running: state.is_util_running(),
        util_task: state.util_task.lock().unwrap().clone(),
        hud_visible,
        live_snapshot: live_snap,
        installed_servers_by_instance,
    }
}

#[tauri::command]
pub async fn save_app_config(
    app: AppHandle,
    state: State<'_, AppState>,
    mut config: AppConfig,
) -> Result<AppConfig, String> {
    config.normalize();
    let to_save = config.clone();
    tauri::async_runtime::spawn_blocking(move || to_save.save(None).map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())??;
    {
        let mut g = state.config.lock().unwrap();
        *g = config.clone();
    }
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.set_always_on_top(config.always_on_top);
    }
    Ok(config)
}

#[tauri::command]
pub fn set_active_tab(state: State<'_, AppState>, tab: String) {
    let mut g = state.active_tab.lock().unwrap();
    *g = match tab.as_str() {
        "pvp" => "pvp".to_string(),
        "afk" => "afk".to_string(),
        "util" => "util".to_string(),
        _ => "assist".to_string(),
    };
}

#[tauri::command]
pub async fn get_onnx_status(state: State<'_, AppState>) -> Result<OnnxStatusDto, String> {
    let cur = state.onnx_status.lock().unwrap().clone();
    if !cur.initializing {
        return Ok(cur);
    }
    let dto = tauri::async_runtime::spawn_blocking(probe_onnx_status_blocking)
        .await
        .map_err(|e| e.to_string())?;
    *state.onnx_status.lock().unwrap() = dto.clone();
    Ok(dto)
}

#[tauri::command]
pub fn open_data_dir() -> bool {
    open_directory_in_explorer(&get_rust_user_data_dir())
}

/// Pure ballistic solver used by the interactive `🎯 实时辅助` calculator & trajectory canvas.
pub fn compute_manual_ballistics_core(
    params: &PhysicsParams,
    angle_min: f64,
    angle_max: f64,
    req: &ManualBallisticsReq,
) -> ManualBallisticsResp {
    let dx = req.dx.clamp(0.1, 40.0);
    let dy = req.dy.clamp(-20.0, 20.0);
    let wind_eff = req.wind_eff.clamp(-15.0, 15.0);
    let a_min = req.angle_min.unwrap_or(angle_min).clamp(1.0, 88.0);
    let a_max = req.angle_max.unwrap_or(angle_max).clamp(a_min, 89.0);

    let tiers_raw = recommend_tiered_shots(dx, dy, wind_eff, a_min, a_max, params, None, None, None);
    let tiers: Vec<TierCardDto> = tiers_raw
        .iter()
        .map(|t| {
            let pts = sample_trajectory(&t.solution, dx, dy, wind_eff, params, 64);
            TierCardDto::from_tier(t, pts)
        })
        .collect();
    let strategies = recommend_shots(dx, dy, wind_eff, a_min, a_max, params, req.custom_angle);
    let custom_points = strategies
        .first()
        .filter(|s| s.tag == "自定义")
        .map(|s| {
            sample_trajectory(s, dx, dy, wind_eff, params, 64)
                .into_iter()
                .map(|(x, y)| [x, y])
                .collect()
        })
        .unwrap_or_default();

    ManualBallisticsResp {
        params: *params,
        tiers,
        strategies,
        custom_points,
    }
}

#[tauri::command]
pub async fn compute_manual_ballistics(
    state: State<'_, AppState>,
    req: ManualBallisticsReq,
) -> Result<ManualBallisticsResp, String> {
    let (params, a_min, a_max) = {
        let cfg = state.config.lock().unwrap();
        (
            cfg.get_profile(&cfg.active_profile).params,
            cfg.angle_min,
            cfg.angle_max,
        )
    };
    tauri::async_runtime::spawn_blocking(move || {
        compute_manual_ballistics_core(&params, a_min, a_max, &req)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn evaluate_active_reference_table(
    state: State<'_, AppState>,
) -> Result<ReferenceTableEval, String> {
    let params = state.active_physics_params();
    tauri::async_runtime::spawn_blocking(move || evaluate_reference_table(&params))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn run_calibration(
    state: State<'_, AppState>,
    samples: Vec<CalibrationSample>,
    mode: String,
    apply_to_profile: Option<String>,
) -> Result<CalibrationReport, String> {
    let base = state.active_physics_params();
    let report = tauri::async_runtime::spawn_blocking(move || {
        if mode == "full" {
            calibrate_full_params(&samples, &base, true).map_err(|e| e.to_string())
        } else {
            calibrate_wind_accel(&samples, &base).map_err(|e| e.to_string())
        }
    })
    .await
    .map_err(|e| e.to_string())??;

    if let Some(prof_name) = apply_to_profile.filter(|s| !s.trim().is_empty()) {
        let to_save = {
            let mut cfg = state.config.lock().unwrap();
            let existing_desc = cfg
                .profiles
                .iter()
                .find(|p| p.name == prof_name)
                .map(|p| p.description.clone())
                .unwrap_or_else(|| "用户实测标定档".to_string());
            cfg.upsert_profile(ServerProfile {
                name: prof_name.clone(),
                description: existing_desc,
                params: report.params,
                builtin: false,
            });
            cfg.active_profile = prof_name;
            cfg.clone()
        };
        let _ = tauri::async_runtime::spawn_blocking(move || to_save.save(None)).await;
    }
    Ok(report)
}

#[tauri::command]
pub fn upsert_profile(
    state: State<'_, AppState>,
    profile: ServerProfile,
    set_active: bool,
) -> Result<AppConfig, String> {
    let mut cfg = state.config.lock().unwrap();
    let name = profile.name.clone();
    cfg.upsert_profile(profile);
    if set_active {
        cfg.active_profile = name;
    }
    cfg.normalize();
    cfg.save(None).map_err(|e| e.to_string())?;
    Ok(cfg.clone())
}

#[tauri::command]
pub fn delete_profile(state: State<'_, AppState>, name: String) -> Result<AppConfig, String> {
    let mut cfg = state.config.lock().unwrap();
    if !cfg.delete_profile(&name) {
        return Err("内置档位不可删除或未找到该档位".to_string());
    }
    cfg.save(None).map_err(|e| e.to_string())?;
    Ok(cfg.clone())
}

#[tauri::command]
pub async fn toggle_live_assist(
    app: AppHandle,
    state: State<'_, AppState>,
    enable: Option<bool>,
) -> Result<bool, String> {
    let currently = state.is_live_running();
    let want = enable.unwrap_or(!currently);
    if want && !currently {
        let ok = start_live_worker(app.clone());
        let auto_hud = state.config.lock().unwrap().auto_mini_hud;
        if ok && auto_hud {
            let _ = show_or_create_mini_hud(&app, &state);
        }
        Ok(ok)
    } else if !want && currently {
        stop_live_worker(&app);
        let auto_hud = state.config.lock().unwrap().auto_mini_hud;
        if auto_hud {
            hide_mini_hud(&app);
        }
        Ok(false)
    } else {
        Ok(currently)
    }
}

#[tauri::command]
pub fn get_live_snapshot(state: State<'_, AppState>) -> LiveAssistPayload {
    state.live_snapshot.lock().unwrap().clone()
}

#[tauri::command]
pub fn set_live_team(state: State<'_, AppState>, team: String) -> String {
    let norm = match team.as_str() {
        "blue" => "blue",
        "red" => "red",
        _ => "auto",
    }
    .to_string();
    *state.manual_team_override.lock().unwrap() = norm.clone();
    if norm == "blue" || norm == "red" {
        let mut cfg = state.config.lock().unwrap();
        cfg.self_team = norm.clone();
        let _ = cfg.save(None);
    }
    norm
}

#[tauri::command]
pub fn cycle_live_enemy(state: State<'_, AppState>) -> usize {
    bump_enemy_counter(&state.manual_enemy_index)
}

#[tauri::command]
pub async fn discover_game_windows() -> Result<Vec<WindowItemDto>, String> {
    let my_pid = std::process::id();
    tauri::async_runtime::spawn_blocking(move || {
        list_candidate_windows(Some(my_pid))
            .into_iter()
            .map(|w| WindowItemDto {
                hwnd: w.hwnd,
                label: w.label,
                title: w.title,
                x: w.rect.x,
                y: w.rect.y,
                width: w.rect.width,
                height: w.rect.height,
                priority: w.priority,
            })
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

/// Hide the floating Mini HUD cleanly and notify the main window button state.
pub fn hide_mini_hud(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("live-hud") {
        let _ = win.hide();
    }
    let _ = app.emit("hud-visibility", false);
}

/// Compact floating Mini HUD dimensions (matches legacy 114px slim width, tightened to 112×288).
const MINI_HUD_WIDTH: f64 = 112.0;
const MINI_HUD_HEIGHT: f64 = 288.0;

/// Create or show the floating Mini HUD (`112×288`) without blocking the WebView2 UI thread.
///
/// NOTE: Must only be called from an `async` command or spawned background task on Windows
/// (calling `WebviewWindowBuilder::build()` from a synchronous command/event handler deadlocks WebView2).
pub fn show_or_create_mini_hud(app: &AppHandle, state: &AppState) -> Result<bool, String> {
    if let Some(win) = app.get_webview_window("live-hud") {
        let _ = win.set_size(tauri::LogicalSize::new(MINI_HUD_WIDTH, MINI_HUD_HEIGHT));
        let _ = win.show();
        #[cfg(windows)]
        if let Ok(h) = win.hwnd() {
            apply_noactivate_hud_styles(h.0 as isize);
        }
        let snap = state.live_snapshot.lock().unwrap().clone();
        let _ = app.emit("live-update", &snap);
        let _ = app.emit("hud-visibility", true);
        return Ok(true);
    }

    let saved_pos = state.config.lock().unwrap().hud_pos;
    let mut builder = WebviewWindowBuilder::new(
        app,
        "live-hud",
        WebviewUrl::App("hud.html".into()),
    )
    .title("TNT 浮窗")
    .inner_size(MINI_HUD_WIDTH, MINI_HUD_HEIGHT)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .visible(true);

    if let Some([x, y]) = saved_pos {
        builder = builder.position(f64::from(x), f64::from(y));
    } else {
        builder = builder.position(36.0, 120.0);
    }

    let win = builder.build().map_err(|e| e.to_string())?;
    #[cfg(windows)]
    if let Ok(h) = win.hwnd() {
        apply_noactivate_hud_styles(h.0 as isize);
    }

    let snap = state.live_snapshot.lock().unwrap().clone();
    let _ = app.emit("live-update", &snap);
    let _ = app.emit("hud-visibility", true);
    Ok(true)
}

#[tauri::command]
pub async fn toggle_mini_hud(
    app: AppHandle,
    state: State<'_, AppState>,
    show: Option<bool>,
) -> Result<bool, String> {
    let currently_visible = app
        .get_webview_window("live-hud")
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    let want = show.unwrap_or(!currently_visible);
    if want {
        show_or_create_mini_hud(&app, &state)
    } else {
        hide_mini_hud(&app);
        Ok(false)
    }
}

#[tauri::command]
pub fn show_main_window(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

#[tauri::command]
pub fn main_win_minimize(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.minimize();
    }
}

#[tauri::command]
pub fn main_win_toggle_maximize(app: AppHandle) -> bool {
    if let Some(win) = app.get_webview_window("main") {
        let is_max = win.is_maximized().unwrap_or(false);
        if is_max {
            let _ = win.unmaximize();
            return false;
        } else {
            let _ = win.maximize();
            return true;
        }
    }
    false
}

#[tauri::command]
pub fn main_win_close(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.close();
    }
}

#[tauri::command]
pub fn save_hud_position(state: State<'_, AppState>, x: i32, y: i32) {
    let mut cfg = state.config.lock().unwrap();
    cfg.hud_pos = Some([x, y]);
    let _ = cfg.save(None);
}

fn open_region_picker_inner(app: &AppHandle, state: &AppState) -> Result<bool, String> {
    let vrect = virtual_screen_rect();
    let mut cap = Win32ScreenCapturer::new();
    let frame = cap
        .grab_physical(WindowRect {
            x: vrect.x,
            y: vrect.y,
            width: vrect.width,
            height: vrect.height,
        })
        .ok_or_else(|| "捕获全屏桌面快照失败".to_string())?;
    let data_url = encode_frame_to_jpeg_data_url(&frame, 2560, 1440, 82)
        .ok_or_else(|| "编码桌面快照失败".to_string())?;

    *state.picker_capture.lock().unwrap() = Some(PickerCapture {
        screen_rect: vrect,
        image_data_url: data_url,
    });

    if let Some(existing) = app.get_webview_window("region-picker") {
        let _ = existing.close();
    }

    let win = WebviewWindowBuilder::new(
        app,
        "region-picker",
        WebviewUrl::App("picker.html".into()),
    )
    .title("框选游戏战斗区域")
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .resizable(false)
    .visible(false)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = win.set_position(PhysicalPosition::new(vrect.x, vrect.y));
    let _ = win.set_size(PhysicalSize::new(vrect.width as u32, vrect.height as u32));
    #[cfg(windows)]
    if let Ok(h) = win.hwnd() {
        apply_picker_window_styles(h.0 as isize);
    }
    let _ = win.show();
    let _ = win.set_focus();
    Ok(true)
}

/// Capture virtual desktop and open the fullscreen Region Picker overlay (`F3`).
#[tauri::command]
pub async fn open_region_picker(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<bool, String> {
    open_region_picker_inner(&app, &state)
}

#[tauri::command]
pub fn get_picker_capture(state: State<'_, AppState>) -> Option<PickerCapture> {
    state.picker_capture.lock().unwrap().clone()
}

#[tauri::command]
pub fn commit_game_region(
    app: AppHandle,
    state: State<'_, AppState>,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> Result<[i32; 4], String> {
    if width < 160 || height < 100 {
        return Err("框选区域过小（至少 160×100）".to_string());
    }
    let rect = [x, y, width, height];
    {
        let mut cfg = state.config.lock().unwrap();
        cfg.game_region = Some(rect);
        cfg.capture_mode = "manual".to_string();
        let _ = cfg.save(None);
    }
    if let Some(win) = app.get_webview_window("region-picker") {
        let _ = win.close();
    }
    let _ = app.emit("region-updated", rect);
    Ok(rect)
}

#[tauri::command]
pub fn cancel_region_picker(app: AppHandle) {
    if let Some(win) = app.get_webview_window("region-picker") {
        let _ = win.close();
    }
}

#[tauri::command]
pub async fn list_emulator_instances(
    state: State<'_, AppState>,
) -> Result<Vec<EmulatorInstanceDto>, String> {
    let adb_path = state.config.lock().unwrap().farm_adb_path.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut mgr = EmulatorManager::new(&adb_path, "");
        mgr.list_instances()
            .into_iter()
            .map(|i| EmulatorInstanceDto {
                running: i.is_running(),
                booting: i.is_booting(),
                display_label: i.display_label(),
                instance_key: i.instance_key(),
                preferred_serial: i.preferred_serial(),
                index: i.index,
                name: i.name,
                android_state: i.android_state,
                width: i.width,
                height: i.height,
            })
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_adb_devices(
    state: State<'_, AppState>,
    adb_path: Option<String>,
) -> Result<Vec<AdbDeviceDto>, String> {
    let path_str = adb_path.unwrap_or_else(|| state.config.lock().unwrap().farm_adb_path.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let resolved = discover_adb_executable(&path_str)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or(path_str);
        let mut drv = AdbDriver::new(&resolved, "");
        drv.list_devices(true)
            .into_iter()
            .map(|d| AdbDeviceDto {
                display_label: d.display_label(),
                serial: d.serial,
                state: d.state,
                model: d.model,
                width: d.width,
                height: d.height,
            })
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn scan_emulator_packages(
    state: State<'_, AppState>,
    emulator_index: u32,
) -> Result<Value, String> {
    let adb_path = state.config.lock().unwrap().farm_adb_path.clone();
    let registry = Arc::clone(&state.registry);
    tauri::async_runtime::spawn_blocking(move || {
        let mut mgr = EmulatorManager::new(&adb_path, "");
        let inst = mgr.get_instance(emulator_index);
        let mut drv = if let Some(ref i) = inst {
            mgr.bind_driver_for_instance(i)
                .ok_or_else(|| format!("模拟器 [{}] 未开机或 ADB 尚未就绪", i.index))?
        } else {
            let mut d = AdbDriver::new(&adb_path, "");
            if d.connect_first_available("").is_none() {
                return Err("未发现在线 ADB 模拟器".to_string());
            }
            d
        };
        let pkgs = drv.list_third_party_packages();
        let key = inst
            .map(|i| i.instance_key())
            .unwrap_or_else(|| format!("ldplayer:{emulator_index}"));
        let mut reg = registry.lock().unwrap();
        reg.record_scanned_packages(&key, &pkgs);
        for srv in &mut reg.servers {
            if pkgs.iter().any(|p| p == &srv.package_name)
                && srv.launcher_component.trim().is_empty()
            {
                let comp = drv.resolve_launcher_component(&srv.package_name);
                if !comp.is_empty() {
                    srv.launcher_component = comp;
                }
            }
        }
        let _ = reg.save();
        let matched: Vec<String> = reg
            .installed_servers_for_instance(&key)
            .into_iter()
            .map(|s| s.server_id.clone())
            .collect();
        let unreg = reg.unregistered_packages_for_instance(&key);
        Ok(json!({
            "instance_key": key,
            "packages_count": pkgs.len(),
            "matched_servers": matched,
            "unregistered_packages": unreg,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn start_battle_ai(
    app: AppHandle,
    state: State<'_, AppState>,
    req: StartBattleAiReq,
) -> Result<bool, String> {
    if state.is_pvp_running() {
        return Err("对战 AI 已在运行中".to_string());
    }
    if state.is_afk_running() {
        return Err("请先停止【挂机一条龙】再启动对战 AI，避免争抢模拟器控制权".to_string());
    }
    if state.is_util_running() {
        return Err("请先停止【实用工具】任务再启动对战 AI，避免争抢模拟器控制权".to_string());
    }

    let (adb_path, params, save_dbg, eff_ms_per_force, eff_offset_ms, eff_crater_mode, fallback_team) = {
        let mut cfg = state.config.lock().unwrap();
        cfg.pvp_emulator_index = req.emulator_index as i32;
        cfg.pvp_server_id = req.server_id.clone();
        cfg.pvp_account_id = req.account_id.clone();
        cfg.pvp_max_matches = req.max_matches as i32;
        cfg.pvp_auto_start_room = req.auto_start_room;
        cfg.pvp_auto_boot = req.auto_boot;
        cfg.pvp_auto_login = req.auto_login;
        cfg.pvp_auto_room = req.auto_room;
        cfg.pvp_watchdog = req.watchdog;
        cfg.pvp_post_action = req.post_action.clone();
        cfg.pvp_tactic = req.tactic.clone();
        cfg.pvp_allow_slope_walk = req.allow_slope_walk;
        cfg.pvp_allow_flight_escape = req.allow_flight_escape;
        cfg.pvp_use_props = req.use_props;
        cfg.pvp_use_ult = req.use_ult;
        cfg.pvp_ult_pierces_terrain = req.ult_pierces_terrain;
        if let Some(ref m) = req.weapon_crater_mode {
            cfg.pvp_weapon_crater_mode = m.clone();
        }
        if let Some(v) = req.power_ms_per_force {
            cfg.pvp_power_ms_per_force = v;
        }
        if let Some(v) = req.power_offset_ms {
            cfg.pvp_power_offset_ms = v;
        }
        cfg.pvp_quick_flip = req.quick_flip;
        cfg.pvp_auto_popups = req.auto_popups;
        cfg.normalize();
        let _ = cfg.save(None);
        (
            cfg.farm_adb_path.clone(),
            cfg.get_profile(&cfg.active_profile).params,
            cfg.record_matches,
            cfg.pvp_power_ms_per_force,
            cfg.pvp_power_offset_ms,
            cfg.pvp_weapon_crater_mode.clone(),
            cfg.self_team.clone(),
        )
    };

    let pipe_cfg = AutomationPipelineConfig {
        auto_boot_emulator: req.auto_boot,
        auto_launch_and_login: req.auto_login,
        auto_daily_signin: false,
        verify_and_equip_loadout: false,
        stop_if_loadout_missing: false,
        auto_enter_hall_create_room: req.auto_room,
        run_sniper_farm: true,
        watchdog_auto_heal: req.watchdog,
        respect_daily_quota: false,
        post_finish_action: req.post_action,
        concurrent_multi_instance: false,
        adb_path,
        combat_mode: "ballistic_ai".to_string(),
        use_sniper_skill: false,
        ballistic_tactic: req.tactic,
        ballistic_allow_slope_walk: req.allow_slope_walk,
        ballistic_allow_flight_escape: req.allow_flight_escape,
        ballistic_all_in_props: req.use_props,
        ballistic_use_ultimate: req.use_ult,
        ballistic_ult_pierces_terrain: req.ult_pierces_terrain,
        ballistic_weapon_crater_mode: eff_crater_mode,
        auto_start_in_room: req.auto_start_room,
        power_ms_per_force: eff_ms_per_force,
        power_offset_ms: eff_offset_ms,
        physics_params: Some(params),
        manual_max_matches: req.max_matches,
        auto_dismiss_popups: req.auto_popups,
        quick_flip_card: req.quick_flip,
        save_debug_screens: save_dbg,
        fallback_team,
        ..Default::default()
    };

    let debug_dir = save_dbg.then(|| get_rust_user_data_dir().join("battle_logs").join("auto_farm"));
    let logs_c = Arc::clone(&state.pvp_logs);
    let stats_c = Arc::clone(&state.pvp_stats);
    let prev_c = Arc::clone(&state.pvp_preview);
    let app_log = app.clone();
    let app_stat = app.clone();
    let app_done = app.clone();

    let mut orch = TaskOrchestrator::new(
        Arc::clone(&state.registry),
        Arc::clone(&state.vault),
        pipe_cfg,
        debug_dir,
    )
    .with_on_log(Arc::new(move |line| {
        AppState::push_log(&logs_c, line);
        let _ = app_log.emit("pvp-log", line);
    }))
    .with_on_stats(Arc::new(move |st| {
        *stats_c.lock().unwrap() = st.clone();
        let _ = app_stat.emit("pvp-stats", st);
    }))
    .with_on_frame(Arc::new(move |frame, target| {
        if let Ok(mut slot) = prev_c.lock() {
            slot.update_throttled(frame, target, 380);
        }
    }))
    .with_on_stopped(Arc::new(move |reason| {
        let _ = app_done.emit("pvp-stopped", reason);
    }));

    let job = AutomationJob {
        emulator_index: req.emulator_index,
        server_id: req.server_id,
        account_id: req.account_id,
    };
    let ok = orch.start(vec![job]);
    if ok {
        *state.pvp_orch.lock().unwrap() = Some(orch);
    }
    Ok(ok)
}

#[tauri::command]
pub fn stop_battle_ai(state: State<'_, AppState>) -> bool {
    if let Some(ref orch) = *state.pvp_orch.lock().unwrap() {
        orch.stop("用户点击停止");
        return true;
    }
    false
}

#[tauri::command]
pub fn get_battle_ai_status(
    state: State<'_, AppState>,
    since_preview_seq: Option<u64>,
    include_logs: Option<bool>,
) -> WorkerStatusDto {
    let (preview_seq, preview_url) = state.pvp_preview.lock().unwrap().snapshot_since(since_preview_seq);
    let logs = if include_logs.unwrap_or(true) {
        state.pvp_logs.lock().unwrap().iter().cloned().collect()
    } else {
        Vec::new()
    };
    WorkerStatusDto {
        running: state.is_pvp_running(),
        stats: state.pvp_stats.lock().unwrap().clone(),
        logs,
        preview_url,
        preview_seq,
    }
}

#[tauri::command]
pub fn clear_battle_ai_logs(state: State<'_, AppState>) {
    state.pvp_logs.lock().unwrap().clear();
}

#[tauri::command]
pub async fn start_afk_orchestrator(
    app: AppHandle,
    state: State<'_, AppState>,
    req: StartAfkReq,
) -> Result<bool, String> {
    if state.is_afk_running() {
        return Err("挂机一条龙已在运行中".to_string());
    }
    if state.is_pvp_running() {
        return Err("请先停止【对战 AI】再启动挂机一条龙，避免争抢模拟器控制权".to_string());
    }
    if state.is_util_running() {
        return Err("请先停止【实用工具】任务再启动挂机一条龙，避免争抢模拟器控制权".to_string());
    }
    if req.jobs.is_empty() {
        return Err("请至少配置 1 个挂机任务（模拟器 + 游戏服）".to_string());
    }

    let (adb_path, params, save_dbg, stop_missing, fallback_team) = {
        let mut cfg = state.config.lock().unwrap();
        if let Some(first) = req.jobs.first() {
            cfg.auto_emulator_index = first.emulator_index as i32;
            cfg.auto_server_id = first.server_id.clone();
            cfg.auto_account_id = first.account_id.clone();
        }
        cfg.auto_boot_emulator = req.auto_boot_emulator;
        cfg.auto_launch_login = req.auto_launch_and_login;
        cfg.auto_daily_signin = req.auto_daily_signin;
        cfg.auto_verify_loadout = req.verify_and_equip_loadout;
        if let Some(sm) = req.stop_if_loadout_missing {
            cfg.auto_stop_missing_loadout = sm;
        }
        cfg.auto_enter_room = req.auto_enter_hall_create_room;
        cfg.auto_watchdog = req.watchdog_auto_heal;
        cfg.auto_respect_quota = req.respect_daily_quota;
        cfg.auto_post_action = req.post_finish_action.clone();
        cfg.auto_concurrent_multi = req.concurrent_multi_instance;
        cfg.farm_use_sniper = req.use_sniper_skill;
        cfg.farm_afk_turn_action = req.afk_turn_action.clone();
        cfg.farm_self_buff_taps = req.self_buff_taps as i32;
        cfg.farm_self_move_ms = req.self_move_hold_ms;
        cfg.farm_self_fire_hold_ms = req.self_fire_hold_ms;
        cfg.farm_max_matches = req.manual_max_matches as i32;
        cfg.farm_auto_popups = req.auto_dismiss_popups;
        cfg.farm_quick_flip = req.quick_flip_card;
        cfg.normalize();
        let _ = cfg.save(None);
        (
            cfg.farm_adb_path.clone(),
            cfg.get_profile(&cfg.active_profile).params,
            cfg.record_matches,
            cfg.auto_stop_missing_loadout,
            req.fallback_team
                .filter(|s| s == "red" || s == "blue")
                .unwrap_or_else(|| cfg.self_team.clone()),
        )
    };

    let pipe_cfg = AutomationPipelineConfig {
        auto_boot_emulator: req.auto_boot_emulator,
        auto_launch_and_login: req.auto_launch_and_login,
        auto_daily_signin: req.auto_daily_signin,
        verify_and_equip_loadout: req.verify_and_equip_loadout,
        stop_if_loadout_missing: stop_missing,
        auto_enter_hall_create_room: req.auto_enter_hall_create_room,
        run_sniper_farm: true,
        watchdog_auto_heal: req.watchdog_auto_heal,
        respect_daily_quota: req.respect_daily_quota,
        post_finish_action: req.post_finish_action,
        concurrent_multi_instance: req.concurrent_multi_instance,
        adb_path,
        combat_mode: "sniper_farm".to_string(),
        use_sniper_skill: req.use_sniper_skill,
        afk_turn_action: req.afk_turn_action,
        physics_params: Some(params),
        self_buff_taps: req.self_buff_taps,
        self_move_hold_ms: req.self_move_hold_ms,
        self_fire_hold_ms: req.self_fire_hold_ms,
        manual_max_matches: req.manual_max_matches,
        auto_dismiss_popups: req.auto_dismiss_popups,
        quick_flip_card: req.quick_flip_card,
        save_debug_screens: save_dbg,
        fallback_team,
        ..Default::default()
    };

    let debug_dir = save_dbg.then(|| get_rust_user_data_dir().join("battle_logs").join("auto_farm"));
    let logs_c = Arc::clone(&state.afk_logs);
    let stats_c = Arc::clone(&state.afk_stats);
    let prev_c = Arc::clone(&state.afk_preview);
    let app_log = app.clone();
    let app_stat = app.clone();
    let app_led = app.clone();
    let app_done = app.clone();

    let mut orch = TaskOrchestrator::new(
        Arc::clone(&state.registry),
        Arc::clone(&state.vault),
        pipe_cfg,
        debug_dir,
    )
    .with_on_log(Arc::new(move |line| {
        AppState::push_log(&logs_c, line);
        let _ = app_log.emit("afk-log", line);
    }))
    .with_on_stats(Arc::new(move |st| {
        *stats_c.lock().unwrap() = st.clone();
        let _ = app_stat.emit("afk-stats", st);
    }))
    .with_on_frame(Arc::new(move |frame, target| {
        if let Ok(mut slot) = prev_c.lock() {
            slot.update_throttled(frame, target, 380);
        }
    }))
    .with_on_ledger_updated(Arc::new(move || {
        let _ = app_led.emit("ledger-updated", true);
    }))
    .with_on_stopped(Arc::new(move |reason| {
        let _ = app_done.emit("afk-stopped", reason);
    }));

    let ok = orch.start(req.jobs);
    if ok {
        *state.afk_orch.lock().unwrap() = Some(orch);
    }
    Ok(ok)
}

#[tauri::command]
pub fn stop_afk_orchestrator(state: State<'_, AppState>) -> bool {
    if let Some(ref orch) = *state.afk_orch.lock().unwrap() {
        orch.stop("用户点击停止");
        return true;
    }
    false
}

#[tauri::command]
pub fn get_afk_status(
    state: State<'_, AppState>,
    since_preview_seq: Option<u64>,
    include_logs: Option<bool>,
) -> WorkerStatusDto {
    let (preview_seq, preview_url) = state.afk_preview.lock().unwrap().snapshot_since(since_preview_seq);
    let logs = if include_logs.unwrap_or(true) {
        state.afk_logs.lock().unwrap().iter().cloned().collect()
    } else {
        Vec::new()
    };
    WorkerStatusDto {
        running: state.is_afk_running(),
        stats: state.afk_stats.lock().unwrap().clone(),
        logs,
        preview_url,
        preview_seq,
    }
}

#[tauri::command]
pub fn clear_afk_logs(state: State<'_, AppState>) {
    state.afk_logs.lock().unwrap().clear();
}

#[tauri::command]
pub async fn start_city_utility(
    app: AppHandle,
    state: State<'_, AppState>,
    req: StartCityUtilityReq,
) -> Result<bool, String> {
    if !matches!(req.task.as_str(), "lucky_star" | "treasure_pack") {
        return Err(format!("未知实用工具任务类型: {}", req.task));
    }
    if state.is_util_running() {
        return Err("实用工具任务已在运行中，请先停止当前任务".to_string());
    }
    if state.is_pvp_running() {
        return Err("请先停止【AI 对战】再启动实用工具，避免争抢模拟器控制权".to_string());
    }
    if state.is_afk_running() {
        return Err("请先停止【日常挂机】再启动实用工具，避免争抢模拟器控制权".to_string());
    }
    if req.jobs.is_empty() {
        return Err("请先选择目标模拟器与私服，或配置轮刷队列".to_string());
    }

    let is_queue = req.run_scope == "queue" || req.jobs.len() > 1;
    let first_has_account = req
        .jobs
        .first()
        .is_some_and(|j| !j.account_id.trim().is_empty());
    let auto_boot_and_login = is_queue || first_has_account;

    let (adb_path, save_dbg) = {
        let mut cfg = state.config.lock().unwrap();
        if let Some(first) = req.jobs.first() {
            cfg.util_emulator_index = first.emulator_index as i32;
            cfg.util_server_id = first.server_id.clone();
            cfg.util_account_id = first.account_id.clone();
        }
        cfg.util_run_scope = if is_queue { "queue" } else { "current" }.to_string();
        cfg.util_lucky_max_draws = req.lucky_max_draws as i32;
        cfg.util_lucky_reserve = req.lucky_reserve_stars as i32;
        cfg.util_lucky_close_on_finish = req.lucky_close_on_finish;
        cfg.util_pack_target = req.pack_target.clone();
        cfg.util_pack_max_opens = req.pack_max_opens as i32;
        cfg.util_pack_reserve = req.pack_reserve_packs as i32;
        cfg.util_pack_close_on_finish = req.pack_close_on_finish;
        cfg.util_concurrent_multi = req.concurrent_multi_instance;
        cfg.util_post_action = req.post_finish_action.clone();
        cfg.normalize();
        let _ = cfg.save(None);
        (cfg.farm_adb_path.clone(), cfg.record_matches)
    };

    let pipe_cfg = AutomationPipelineConfig {
        auto_boot_emulator: auto_boot_and_login,
        auto_launch_and_login: auto_boot_and_login,
        auto_daily_signin: false,
        verify_and_equip_loadout: false,
        stop_if_loadout_missing: false,
        auto_enter_hall_create_room: false,
        run_sniper_farm: false,
        watchdog_auto_heal: auto_boot_and_login,
        respect_daily_quota: false,
        post_finish_action: req.post_finish_action,
        concurrent_multi_instance: is_queue && req.concurrent_multi_instance,
        adb_path,
        save_debug_screens: save_dbg,
        utility_task: req.task.clone(),
        lucky_max_draws: req.lucky_max_draws,
        lucky_reserve_stars: req.lucky_reserve_stars,
        lucky_close_on_finish: req.lucky_close_on_finish,
        pack_target: req.pack_target,
        pack_max_opens: req.pack_max_opens,
        pack_reserve_packs: req.pack_reserve_packs,
        pack_close_on_finish: req.pack_close_on_finish,
        ..Default::default()
    };

    {
        let mut st = state.util_stats.lock().unwrap();
        *st = AutoFarmStats {
            utility_task: req.task.clone(),
            ..Default::default()
        };
    }
    *state.util_task.lock().unwrap() = req.task.clone();

    let debug_dir = save_dbg.then(|| get_rust_user_data_dir().join("battle_logs").join("auto_farm"));
    let logs_c = Arc::clone(&state.util_logs);
    let stats_c = Arc::clone(&state.util_stats);
    let prev_c = Arc::clone(&state.util_preview);
    let app_log = app.clone();
    let app_stat = app.clone();
    let app_done = app.clone();

    let mut orch = TaskOrchestrator::new(
        Arc::clone(&state.registry),
        Arc::clone(&state.vault),
        pipe_cfg,
        debug_dir,
    )
    .with_on_log(Arc::new(move |line| {
        AppState::push_log(&logs_c, line);
        let _ = app_log.emit("util-log", line);
    }))
    .with_on_stats(Arc::new(move |st| {
        *stats_c.lock().unwrap() = st.clone();
        let _ = app_stat.emit("util-stats", st);
    }))
    .with_on_frame(Arc::new(move |frame, target| {
        if let Ok(mut slot) = prev_c.lock() {
            slot.update_throttled(frame, target, 380);
        }
    }))
    .with_on_stopped(Arc::new(move |reason| {
        let _ = app_done.emit("util-stopped", reason);
    }));

    let ok = orch.start(req.jobs);
    if ok {
        *state.util_orch.lock().unwrap() = Some(orch);
    }
    Ok(ok)
}

#[tauri::command]
pub fn stop_city_utility(state: State<'_, AppState>) -> bool {
    if let Some(ref orch) = *state.util_orch.lock().unwrap() {
        orch.stop("用户点击停止");
        return true;
    }
    false
}

#[tauri::command]
pub fn get_city_utility_status(
    state: State<'_, AppState>,
    since_preview_seq: Option<u64>,
    include_logs: Option<bool>,
) -> WorkerStatusDto {
    let mut stats = state.util_stats.lock().unwrap().clone();
    if stats.utility_task.is_empty() {
        stats.utility_task = state.util_task.lock().unwrap().clone();
    }
    let (preview_seq, preview_url) = state.util_preview.lock().unwrap().snapshot_since(since_preview_seq);
    let logs = if include_logs.unwrap_or(true) {
        state.util_logs.lock().unwrap().iter().cloned().collect()
    } else {
        Vec::new()
    };
    WorkerStatusDto {
        running: state.is_util_running(),
        stats,
        logs,
        preview_url,
        preview_seq,
    }
}

#[tauri::command]
pub fn clear_city_utility_logs(state: State<'_, AppState>) {
    state.util_logs.lock().unwrap().clear();
}

#[tauri::command]
pub fn list_servers(state: State<'_, AppState>) -> Vec<ServerManifest> {
    state.registry.lock().unwrap().list_servers().to_vec()
}

#[tauri::command]
pub fn upsert_server(
    state: State<'_, AppState>,
    mut manifest: ServerManifest,
) -> Result<Vec<ServerManifest>, String> {
    if manifest.server_id.trim().is_empty() || manifest.package_name.trim().is_empty() {
        return Err("私服 ID 与 Android 包名均不能为空".to_string());
    }
    let mut reg = state.registry.lock().unwrap();
    if let Some(existing) = reg.get_server(&manifest.server_id).cloned() {
        manifest.builtin = existing.builtin;
        manifest.login_layout = existing.login_layout;
        manifest.nav_layout = existing.nav_layout;
        if manifest.physics_profile.trim().is_empty() {
            manifest.physics_profile = existing.physics_profile;
        }
    }
    reg.upsert_server(manifest);
    reg.save().map_err(|e| e.to_string())?;
    Ok(reg.list_servers().to_vec())
}

#[tauri::command]
pub fn delete_server(
    state: State<'_, AppState>,
    server_id: String,
) -> Result<Vec<ServerManifest>, String> {
    let mut reg = state.registry.lock().unwrap();
    if !reg.delete_server(&server_id) {
        return Err("内置私服不可删除或未找到该私服".to_string());
    }
    reg.save().map_err(|e| e.to_string())?;
    Ok(reg.list_servers().to_vec())
}

fn sanitize_template_token(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-' || ('\u{4e00}'..='\u{9fff}').contains(c))
        .take(48)
        .collect();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned
    }
}

pub fn save_custom_equip_png_to_dir(
    data_dir: &Path,
    server_id: &str,
    filename: &str,
    png_base64: &str,
) -> Result<EquipmentRule, String> {
    let b64_payload = png_base64
        .trim()
        .split_once(',')
        .map_or(png_base64.trim(), |(_, rhs)| rhs.trim());
    let bytes = B64
        .decode(b64_payload)
        .map_err(|e| format!("PNG Base64 解码失败: {e}"))?;
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 8 || &bytes[..8] != PNG_SIG {
        return Err("仅支持标准 PNG 图像文件".to_string());
    }
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("装备图标 PNG 过大（请控制在 4 MB 以内）".to_string());
    }

    let safe_sid = sanitize_template_token(server_id, "custom");
    let raw_stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("equip");
    let safe_stem = sanitize_template_token(raw_stem, "equip");

    let dst_dir = data_dir.join("automation_templates").join(&safe_sid);
    fs::create_dir_all(&dst_dir).map_err(|e| format!("创建模板目录失败: {e}"))?;
    let dst_file = dst_dir.join(format!("{safe_stem}.png"));
    fs::write(&dst_file, &bytes).map_err(|e| format!("保存 PNG 模板失败: {e}"))?;

    let rel = format!("automation_templates/{safe_sid}/{safe_stem}.png");
    Ok(EquipmentRule {
        key: format!("custom_{safe_stem}"),
        label: safe_stem,
        slot_category: "equipment".to_string(),
        enabled: true,
        template_relpath: rel,
    })
}

#[tauri::command]
pub fn import_server_equip_template(
    server_id: String,
    filename: String,
    png_base64: String,
) -> Result<EquipmentRule, String> {
    save_custom_equip_png_to_dir(&get_rust_user_data_dir(), &server_id, &filename, &png_base64)
}

#[tauri::command]
pub fn list_accounts(
    state: State<'_, AppState>,
    server_id: Option<String>,
) -> Vec<AccountItemDto> {
    let vault = state.vault.lock().unwrap();
    vault
        .list_accounts(server_id.as_deref())
        .into_iter()
        .map(|a| AccountItemDto {
            account_id: a.account_id(),
            completed_today: vault.completed_today(&a.server_id, &a.username, None),
            signin_stage_today: vault.signin_stage_today(&a.server_id, &a.username, None),
            display_label: a.display_label(),
            has_password: !a.enc_password.is_empty(),
            server_id: a.server_id.clone(),
            username: a.username.clone(),
            remark: a.remark.clone(),
            enabled: a.enabled,
            daily_target_override: a.daily_target_override,
        })
        .collect()
}

#[tauri::command]
pub fn upsert_account(
    state: State<'_, AppState>,
    req: UpsertAccountReq,
) -> Result<Vec<AccountItemDto>, String> {
    {
        let mut vault = state.vault.lock().unwrap();
        vault
            .add_or_update_account(
                &req.server_id,
                &req.username,
                req.password.as_deref(),
                &req.remark,
                req.enabled,
                req.daily_target_override,
            )
            .map_err(|e| e.to_string())?;
        vault.save().map_err(|e| e.to_string())?;
    }
    Ok(list_accounts(state, None))
}

#[tauri::command]
pub fn delete_account(
    state: State<'_, AppState>,
    account_id: String,
) -> Result<Vec<AccountItemDto>, String> {
    {
        let mut vault = state.vault.lock().unwrap();
        if !vault.delete_account(&account_id) {
            return Err("未找到指定账号".to_string());
        }
        vault.save().map_err(|e| e.to_string())?;
    }
    Ok(list_accounts(state, None))
}

#[tauri::command]
pub fn reset_account_today(
    state: State<'_, AppState>,
    server_id: String,
    username: String,
) -> Result<Vec<AccountItemDto>, String> {
    {
        let mut vault = state.vault.lock().unwrap();
        vault.reset_today(&server_id, &username, None);
        vault.save().map_err(|e| e.to_string())?;
    }
    Ok(list_accounts(state, None))
}

#[tauri::command]
pub async fn export_feedback_zip(
    state: State<'_, AppState>,
    reveal: bool,
) -> Result<FeedbackExportDto, String> {
    let cfg = state.config.lock().unwrap().clone();
    let active_mode = state.active_tab.lock().unwrap().clone();
    let mut ui_logs = BTreeMap::new();
    let pvp_txt: String = state
        .pvp_logs
        .lock()
        .unwrap()
        .iter()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let afk_txt: String = state
        .afk_logs
        .lock()
        .unwrap()
        .iter()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    if !pvp_txt.is_empty() {
        ui_logs.insert("pvp_console".to_string(), pvp_txt);
    }
    if !afk_txt.is_empty() {
        ui_logs.insert("afk_console".to_string(), afk_txt);
    }
    let util_txt: String = state
        .util_logs
        .lock()
        .unwrap()
        .iter()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    if !util_txt.is_empty() {
        ui_logs.insert("util_console".to_string(), util_txt);
    }

    tauri::async_runtime::spawn_blocking(move || {
        let opts = FeedbackExportOptions {
            config: Some(&cfg),
            active_mode: &active_mode,
            ui_console_logs: ui_logs,
            ..Default::default()
        };
        let res = export_feedback_bundle(&opts, None, None::<fn(usize, usize, u64, u64, &str)>)
            .map_err(|e| e.to_string())?;
        if reveal {
            let _ = reveal_file_in_explorer(&res.zip_path);
        }
        Ok(FeedbackExportDto {
            zip_path: res.zip_path.to_string_lossy().into_owned(),
            size_bytes: res.size_bytes,
            file_count: res.included_files.len(),
            matches_count: res.matches_count,
            auto_matches_count: res.auto_matches_count,
            sessions_count: res.sessions_count,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Global hotkey dispatch (`F2` / `F3` / `F4` / `F6`).
pub fn dispatch_global_hotkey(app: &AppHandle, key_name: &str) {
    let state = app.state::<AppState>();
    if !state.config.lock().unwrap().global_hotkeys {
        return;
    }
    match key_name {
        "F2" => {
            let currently = state.is_live_running();
            if !currently {
                let ok = start_live_worker(app.clone());
                let auto_hud = state.config.lock().unwrap().auto_mini_hud;
                if ok && auto_hud {
                    let app_c = app.clone();
                    tauri::async_runtime::spawn(async move {
                        let st = app_c.state::<AppState>();
                        let _ = show_or_create_mini_hud(&app_c, &st);
                    });
                }
            } else {
                stop_live_worker(app);
                let auto_hud = state.config.lock().unwrap().auto_mini_hud;
                if auto_hud {
                    hide_mini_hud(app);
                }
            }
            let _ = app.emit("hotkey-triggered", "F2");
        }
        "F3" => {
            let app_c = app.clone();
            tauri::async_runtime::spawn(async move {
                let st = app_c.state::<AppState>();
                let _ = open_region_picker_inner(&app_c, &st);
            });
            let _ = app.emit("hotkey-triggered", "F3");
        }
        "F4" => {
            // Emergency stop if either PvP AI or AFK is running; otherwise emit event for active tab
            let stopped_pvp = if let Some(ref o) = *state.pvp_orch.lock().unwrap() {
                if o.is_running() {
                    o.stop("全局热键 F4 急停");
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let stopped_afk = if let Some(ref o) = *state.afk_orch.lock().unwrap() {
                if o.is_running() {
                    o.stop("全局热键 F4 急停");
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let stopped_util = if let Some(ref o) = *state.util_orch.lock().unwrap() {
                if o.is_running() {
                    o.stop("全局热键 F4 急停");
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !stopped_pvp && !stopped_afk && !stopped_util {
                let _ = app.emit("hotkey-triggered", "F4");
            }
        }
        "F6" => {
            let idx = bump_enemy_counter(&state.manual_enemy_index);
            let _ = app.emit("enemy-cycled", idx);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_ballistics_computes_three_tiers_and_trajectories() {
        let params = PhysicsParams::default();
        let req = ManualBallisticsReq {
            dx: 10.0,
            dy: 0.0,
            wind_eff: 2.5,
            angle_min: Some(10.0),
            angle_max: Some(85.0),
            custom_angle: Some(65.0),
        };
        let resp = compute_manual_ballistics_core(&params, 10.0, 85.0, &req);
        assert_eq!(resp.tiers.len(), 3);
        assert_eq!(resp.tiers[0].tier_name, "高抛");
        assert!(resp.tiers[0].points.len() >= 10);
        assert!(!resp.strategies.is_empty());
        assert!(!resp.custom_points.is_empty());
    }

    #[test]
    fn custom_equip_png_import_validates_and_saves_isolated() {
        let tmp = std::env::temp_dir().join(format!(
            "tnt_rust_equip_tpl_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        // Reject non-PNG payload
        assert!(save_custom_equip_png_to_dir(&tmp, "srv1", "bad.png", "aGVsbG8=").is_err());
        // Accept minimal PNG header payload
        let fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        let b64 = format!("data:image/png;base64,{}", B64.encode(fake_png));
        let rule = save_custom_equip_png_to_dir(&tmp, "srv_test", "寒冰之星.png", &b64)
            .expect("valid PNG header should save");
        assert_eq!(rule.key, "custom_寒冰之星");
        assert_eq!(rule.label, "寒冰之星");
        assert_eq!(
            rule.template_relpath,
            "automation_templates/srv_test/寒冰之星.png"
        );
        assert!(tmp.join(&rule.template_relpath).is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
