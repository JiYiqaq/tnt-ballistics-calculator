//! Shared thread-safe desktop application state, DTO payloads, and fast JPEG preview encoding.

use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::ExtendedColorType;
use serde::{Deserialize, Serialize};
use tnt_automation::{AutoFarmStats, TaskOrchestrator};
use tnt_core::physics::{PhysicsParams, ShotSolution};
use tnt_core::profiles::AppConfig;
use tnt_core::server_registry::ServerRegistry;
use tnt_platform::account_vault::AccountVault;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{ObstructionResult, TierRecommendation};

use crate::overlay_win32::VirtualScreenRect;

pub const MAX_UI_LOGS: usize = 300;

/// Runtime status of the bundled ONNX Runtime segmentation engines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxStatusDto {
    pub available: bool,
    #[serde(default)]
    pub initializing: bool,
    pub model_path: Option<String>,
    pub provider: String,
    pub error: String,
}

impl Default for OnnxStatusDto {
    fn default() -> Self {
        Self {
            available: false,
            initializing: true,
            model_path: None,
            provider: "ONNX 后台预热中...".to_string(),
            error: String::new(),
        }
    }
}

/// Throttled, sequence-stamped preview image cache avoiding redundant 1080p clones and IPC transfers.
#[derive(Debug, Default)]
pub struct PreviewSlot {
    pub seq: u64,
    pub url: Option<String>,
    pub last_encoded: Option<Instant>,
}

impl PreviewSlot {
    /// Downscale directly into a compact `640×360` JPEG preview (zero full-frame clone!)
    /// and throttle encoding to at most once every `min_interval_ms` unless a crosshair target is given.
    pub fn update_throttled(
        &mut self,
        frame: &RgbFrame,
        target: Option<(f64, f64)>,
        min_interval_ms: u64,
    ) -> bool {
        if target.is_none()
            && self
                .last_encoded
                .is_some_and(|t| t.elapsed().as_millis() < u128::from(min_interval_ms))
        {
            return false;
        }
        if let Some(url) = encode_annotated_preview_jpeg_data_url(frame, target, 640, 360, 68) {
            self.seq = self.seq.wrapping_add(1).max(1);
            self.url = Some(url);
            self.last_encoded = Some(Instant::now());
            return true;
        }
        false
    }

    /// Return `(seq, Option<url>)`, omitting `url` when the caller already rendered `since_seq`.
    pub fn snapshot_since(&self, since_seq: Option<u64>) -> (u64, Option<String>) {
        if since_seq.is_some_and(|s| s == self.seq) {
            (self.seq, None)
        } else {
            (self.seq, self.url.clone())
        }
    }
}

/// Serializable single tiered recommendation card (`高抛` / `半抛` / `低抛`) with trajectory points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierCardDto {
    pub tier_name: String,
    pub angle_deg: f64,
    pub force: f64,
    pub flight_time: f64,
    pub apex_y: f64,
    pub wind_drift_per_05: f64,
    pub force_sensitivity: f64,
    pub blocked: bool,
    pub ceiling_blocked: bool,
    pub out_of_bounds: bool,
    pub out_of_sector: bool,
    pub is_dig_fallback: bool,
    pub solid_distance_units: f64,
    pub hit_progress: f64,
    pub badge_text: String,
    pub badge_kind: String, // "clear" | "dig" | "blocked" | "sector"
    pub points: Vec<[f64; 2]>,
}

impl TierCardDto {
    pub fn from_tier(rec: &TierRecommendation, points: Vec<(f64, f64)>) -> Self {
        let obs: &ObstructionResult = &rec.obstruction;
        let (badge_text, badge_kind) = if rec.out_of_sector {
            ("超角".to_string(), "sector".to_string())
        } else if !obs.blocked {
            ("✓通".to_string(), "clear".to_string())
        } else if rec.is_dig_fallback {
            (
                format!("★穿{:.1}", obs.solid_distance_units),
                "dig".to_string(),
            )
        } else if obs.ceiling_blocked {
            ("顶挡".to_string(), "blocked".to_string())
        } else {
            (
                format!("挡{:.1}", obs.solid_distance_units),
                "blocked".to_string(),
            )
        };

        Self {
            tier_name: rec.tier_name.clone(),
            angle_deg: rec.solution.angle_deg,
            force: rec.solution.force,
            flight_time: rec.solution.flight_time,
            apex_y: rec.solution.apex_y,
            wind_drift_per_05: rec.solution.wind_drift_per_05,
            force_sensitivity: rec.solution.force_sensitivity,
            blocked: obs.blocked,
            ceiling_blocked: obs.ceiling_blocked,
            out_of_bounds: obs.out_of_bounds,
            out_of_sector: rec.out_of_sector,
            is_dig_fallback: rec.is_dig_fallback,
            solid_distance_units: obs.solid_distance_units,
            hit_progress: obs.hit_progress,
            badge_text,
            badge_kind,
            points: points.into_iter().map(|(x, y)| [x, y]).collect(),
        }
    }
}

/// Complete live assist telemetry snapshot pushed to both `main` and `live-hud` windows.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveAssistPayload {
    pub running: bool,
    pub capture_source: String,
    pub capture_status: String,
    pub scene: String,
    pub scene_label: String,
    pub scene_confidence: f64,
    pub self_team: String,
    pub team_auto_locked: bool,
    pub enemy_index: usize,
    pub enemy_count: usize,
    pub dx: Option<f64>,
    pub dy: Option<f64>,
    pub facing: Option<i32>,
    pub dial_facing: Option<i32>,
    pub turn_around_warning: bool,
    pub wind_dir: Option<i32>,
    pub wind_mag: Option<f64>,
    pub wind_eff: f64,
    pub wind_conf: f64,
    pub pass_visible: Option<bool>,
    pub dial_angle_deg: Option<f64>,
    pub dial_sector_min: Option<f64>,
    pub dial_sector_max: Option<f64>,
    pub live_dial_force: Option<f64>,
    pub live_dial_blocked: bool,
    pub power_fill: f64,
    pub power_mark: Option<f64>,
    pub charging_locked: bool,
    pub inworld_fusion_source: String,
    pub terrain_source: String,
    pub frame_ms: f64,
    pub tiers: Vec<TierCardDto>,
    pub strategies: Vec<ShotSolution>,
    pub minimap_preview_url: Option<String>,
    pub full_preview_url: Option<String>,
    pub units_per_screen: f64,
    #[serde(default)]
    pub view_revision: u64,
}

/// Cached desktop screenshot for the F3 fullscreen region picker.
#[derive(Debug, Clone, Serialize)]
pub struct PickerCapture {
    pub screen_rect: VirtualScreenRect,
    pub image_data_url: String,
}

/// Handle to the running live-assist capture & vision worker thread.
pub struct LiveAssistHandle {
    pub stop: Arc<AtomicBool>,
    pub join: Option<JoinHandle<()>>,
}

impl LiveAssistHandle {
    pub fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Top-level shared application state managed by Tauri.
pub struct AppState {
    pub config: Mutex<AppConfig>,
    pub registry: Arc<Mutex<ServerRegistry>>,
    pub vault: Arc<Mutex<AccountVault>>,
    pub onnx_status: Arc<Mutex<OnnxStatusDto>>,

    pub active_tab: Mutex<String>,
    pub manual_team_override: Arc<Mutex<String>>, // "auto" | "blue" | "red"
    pub manual_enemy_index: Arc<AtomicUsize>,

    pub live_handle: Mutex<Option<LiveAssistHandle>>,
    pub live_snapshot: Arc<Mutex<LiveAssistPayload>>,

    pub pvp_orch: Mutex<Option<TaskOrchestrator>>,
    pub pvp_stats: Arc<Mutex<AutoFarmStats>>,
    pub pvp_logs: Arc<Mutex<VecDeque<String>>>,
    pub pvp_preview: Arc<Mutex<PreviewSlot>>,

    pub afk_orch: Mutex<Option<TaskOrchestrator>>,
    pub afk_stats: Arc<Mutex<AutoFarmStats>>,
    pub afk_logs: Arc<Mutex<VecDeque<String>>>,
    pub afk_preview: Arc<Mutex<PreviewSlot>>,

    pub util_orch: Mutex<Option<TaskOrchestrator>>,
    pub util_task: Mutex<String>,
    pub util_stats: Arc<Mutex<AutoFarmStats>>,
    pub util_logs: Arc<Mutex<VecDeque<String>>>,
    pub util_preview: Arc<Mutex<PreviewSlot>>,

    pub picker_capture: Mutex<Option<PickerCapture>>,
}

impl AppState {
    pub fn load_default() -> Self {
        let cfg = AppConfig::load(None);
        let init_team = if cfg.self_team == "red" { "red" } else { "blue" }.to_string();
        let registry = Arc::new(Mutex::new(ServerRegistry::load(None)));
        let vault = Arc::new(Mutex::new(AccountVault::load(None)));
        Self {
            config: Mutex::new(cfg),
            registry,
            vault,
            onnx_status: Arc::new(Mutex::new(OnnxStatusDto::default())),
            active_tab: Mutex::new("assist".to_string()),
            manual_team_override: Arc::new(Mutex::new(init_team)),
            manual_enemy_index: Arc::new(AtomicUsize::new(0)),
            live_handle: Mutex::new(None),
            live_snapshot: Arc::new(Mutex::new(LiveAssistPayload::default())),
            pvp_orch: Mutex::new(None),
            pvp_stats: Arc::new(Mutex::new(AutoFarmStats::default())),
            pvp_logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_UI_LOGS))),
            pvp_preview: Arc::new(Mutex::new(PreviewSlot::default())),
            afk_orch: Mutex::new(None),
            afk_stats: Arc::new(Mutex::new(AutoFarmStats::default())),
            afk_logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_UI_LOGS))),
            afk_preview: Arc::new(Mutex::new(PreviewSlot::default())),
            util_orch: Mutex::new(None),
            util_task: Mutex::new(String::new()),
            util_stats: Arc::new(Mutex::new(AutoFarmStats::default())),
            util_logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_UI_LOGS))),
            util_preview: Arc::new(Mutex::new(PreviewSlot::default())),
            picker_capture: Mutex::new(None),
        }
    }

    pub fn active_physics_params(&self) -> PhysicsParams {
        let cfg = self.config.lock().unwrap();
        cfg.get_profile(&cfg.active_profile).params
    }

    pub fn is_live_running(&self) -> bool {
        self.live_handle.lock().unwrap().is_some()
    }

    pub fn is_pvp_running(&self) -> bool {
        self.pvp_orch
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(TaskOrchestrator::is_running)
    }

    pub fn is_afk_running(&self) -> bool {
        self.afk_orch
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(TaskOrchestrator::is_running)
    }

    pub fn is_util_running(&self) -> bool {
        self.util_orch
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(TaskOrchestrator::is_running)
    }

    pub fn push_log(buf: &Arc<Mutex<VecDeque<String>>>, line: &str) {
        if let Ok(mut g) = buf.lock() {
            if g.len() >= MAX_UI_LOGS {
                g.pop_front();
            }
            g.push_back(line.to_string());
        }
    }

    pub fn shutdown_all(&self) {
        if let Some(mut lh) = self.live_handle.lock().unwrap().take() {
            lh.stop_and_join();
        }
        if let Some(mut po) = self.pvp_orch.lock().unwrap().take() {
            po.stop("应用退出");
            po.join();
        }
        if let Some(mut ao) = self.afk_orch.lock().unwrap().take() {
            ao.stop("应用退出");
            ao.join();
        }
        if let Some(mut uo) = self.util_orch.lock().unwrap().take() {
            uo.stop("应用退出");
            uo.join();
        }
    }
}

/// Fast downscaled RGB888 -> JPEG base64 data URL encoder with optional crosshair marker.
/// Downscales FIRST into a small preview buffer before drawing the crosshair, avoiding any
/// full-resolution 6.2 MB frame clone on the automation thread.
pub fn encode_annotated_preview_jpeg_data_url(
    frame: &RgbFrame,
    target_norm: Option<(f64, f64)>,
    max_w: u32,
    max_h: u32,
    quality: u8,
) -> Option<String> {
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 || frame.data.len() < (w as usize) * (h as usize) * 3 {
        return None;
    }
    let scale = ((max_w as f64 / w as f64).min(max_h as f64 / h as f64)).min(1.0);
    let (out_w, out_h, mut rgb_bytes) = if scale < 0.999 {
        let nw = ((w as f64 * scale).round() as u32).max(2);
        let nh = ((h as f64 * scale).round() as u32).max(2);
        let mut dst = vec![0u8; (nw as usize) * (nh as usize) * 3];
        let x_ratio = w as f64 / nw as f64;
        let y_ratio = h as f64 / nh as f64;
        for dy in 0..nh {
            let sy = ((dy as f64 * y_ratio) as u32).min(h - 1) as usize;
            let row_s = sy * (w as usize) * 3;
            let row_d = (dy as usize) * (nw as usize) * 3;
            for dx in 0..nw {
                let sx = ((dx as f64 * x_ratio) as u32).min(w - 1) as usize;
                let sp = row_s + sx * 3;
                let dp = row_d + (dx as usize) * 3;
                dst[dp] = frame.data[sp];
                dst[dp + 1] = frame.data[sp + 1];
                dst[dp + 2] = frame.data[sp + 2];
            }
        }
        (nw, nh, dst)
    } else {
        (w, h, frame.data.clone())
    };

    if let Some((tx, ty)) = target_norm {
        let ow = out_w as i32;
        let oh = out_h as i32;
        let cx = (tx * ow as f64).round() as i32;
        let cy = (ty * oh as f64).round() as i32;
        let rad = ((oh as f64 * 0.032).round() as i32).clamp(6, 16);
        let mut set_px = |x: i32, y: i32| {
            if x >= 0 && x < ow && y >= 0 && y < oh {
                let p = ((y as usize) * (ow as usize) + (x as usize)) * 3;
                rgb_bytes[p] = 255;
                rgb_bytes[p + 1] = 64;
                rgb_bytes[p + 2] = 64;
            }
        };
        for d in -rad..=rad {
            set_px(cx + d, cy);
            set_px(cx, cy + d);
        }
    }

    let mut jpg = Cursor::new(Vec::with_capacity((out_w as usize * out_h as usize) / 4));
    let mut enc = JpegEncoder::new_with_quality(&mut jpg, quality.clamp(35, 95));
    enc.encode(&rgb_bytes, out_w, out_h, ExtendedColorType::Rgb8)
        .ok()?;
    Some(format!(
        "data:image/jpeg;base64,{}",
        B64.encode(jpg.into_inner())
    ))
}

/// Fast downscaled RGB888 -> JPEG base64 data URL encoder for low-latency UI previews.
pub fn encode_frame_to_jpeg_data_url(
    frame: &RgbFrame,
    max_w: u32,
    max_h: u32,
    quality: u8,
) -> Option<String> {
    encode_annotated_preview_jpeg_data_url(frame, None, max_w, max_h, quality)
}

/// Compute effective signed wind from detected direction/magnitude and player facing (`+1` right, `-1` left).
pub fn compute_effective_wind(
    wind_dir: Option<i32>,
    wind_mag: Option<f64>,
    facing: Option<i32>,
    wind_mode: &str,
) -> f64 {
    let (Some(wd), Some(wm)) = (wind_dir, wind_mag) else {
        return 0.0;
    };
    if wd == 0 || wm.abs() < 1e-4 {
        return 0.0;
    }
    if wind_mode == "relative" {
        (wd as f64) * wm
    } else {
        let f = facing.unwrap_or(1) as f64;
        (wd as f64) * wm * f
    }
}

/// Helper clamping an `AtomicUsize` increment wrap cleanly.
pub fn bump_enemy_counter(counter: &AtomicUsize) -> usize {
    counter.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_slot_throttles_dedups_and_encodes_crosshair_without_full_clone() {
        let frame = RgbFrame::filled(1920, 1080, [36, 72, 128]);
        let mut slot = PreviewSlot::default();
        assert_eq!(slot.snapshot_since(Some(0)), (0, None));

        assert!(slot.update_throttled(&frame, None, 500));
        let (seq1, url1) = slot.snapshot_since(Some(0));
        assert_eq!(seq1, 1);
        let url1 = url1.expect("first preview frame must be returned");
        assert!(url1.starts_with("data:image/jpeg;base64,"));

        // Unchanged sequence must skip returning the base64 payload
        assert_eq!(slot.snapshot_since(Some(seq1)), (seq1, None));

        // Immediate update without crosshair target is throttled within 500ms
        assert!(!slot.update_throttled(&frame, None, 500));
        assert_eq!(slot.seq, seq1);

        // Update WITH crosshair target bypasses throttle immediately
        assert!(slot.update_throttled(&frame, Some((0.5, 0.5)), 500));
        let (seq2, url2) = slot.snapshot_since(Some(seq1));
        assert_eq!(seq2, 2);
        let url2 = url2.expect("crosshair preview frame must be returned");
        assert_ne!(url1, url2);
    }
}
