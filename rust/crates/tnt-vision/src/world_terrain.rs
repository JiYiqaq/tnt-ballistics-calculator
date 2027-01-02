//! On-demand Main-Screen Wide-Band Terrain Segmentation (`assets/tnt_world_terrain.onnx`),
//! walkable top-surface contour extraction, edge-clamped camera detection, and main-screen
//! visual odometry for multi-step slope repositioning.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use tnt_core::physics::{position_at, velocity_at, PhysicsParams};
use tnt_core::profiles::{get_exe_dir, get_rust_user_data_dir};
use tnt_platform::frame::RgbFrame;

use crate::hud::InWorldHpBar;
use crate::image_ops::{GridF32, Mask2D, RgbF32};
use crate::minimap_seg::{
    build_6ch_input_f32_sized, build_shared_ort_session, current_shared_sem_and_threads,
    SharedSemaphore,
};
use crate::pipeline::FrameDetection;

/// Full playable main-screen wide band `(x1, y1, x2, y2)` inside 16:9 battle viewport.
/// Matches `ml_workspace/21_extract_world_dataset.py` & `23_train_world_terrain_onnx.py` identically.
pub const WORLD_ROI: [f64; 4] = [0.03, 0.14, 0.97, 0.86];
pub const WORLD_MODEL_H: usize = 160;
pub const WORLD_MODEL_W: usize = 384;

/// Empirically verified vertical offset from `InWorldHpBar.bar_ry` up to character shoe sole.
pub const FOOT_Y_OFFSET_FROM_BAR: f64 = -0.045;

/// Reference 16:9 aspect dimensions used to convert grid `(dx, dy)` to isotropic physical slope angles.
const WORLD_PX_PER_GRID_X_1080: f64 = (WORLD_ROI[2] - WORLD_ROI[0]) * 1920.0 / WORLD_MODEL_W as f64;
const WORLD_PX_PER_GRID_Y_1080: f64 = (WORLD_ROI[3] - WORLD_ROI[1]) * 1080.0 / WORLD_MODEL_H as f64;

struct WorldOnnxState {
    session: Option<Arc<Mutex<Session>>>,
    init_tried: bool,
    model_path: Option<String>,
    error: String,
    intra_threads: usize,
}

impl WorldOnnxState {
    fn new() -> Self {
        Self {
            session: None,
            init_tried: false,
            model_path: None,
            error: String::new(),
            intra_threads: 0,
        }
    }
}

static WORLD_STATE: OnceLock<Mutex<WorldOnnxState>> = OnceLock::new();

fn world_state_lock() -> &'static Mutex<WorldOnnxState> {
    WORLD_STATE.get_or_init(|| Mutex::new(WorldOnnxState::new()))
}

fn repo_root_fallback() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Reset cached main-screen world ONNX session (for unit tests).
pub fn reset_world_session_for_tests() {
    if let Ok(mut st) = world_state_lock().lock() {
        st.session = None;
        st.init_tried = false;
        st.model_path = None;
        st.error.clear();
        st.intra_threads = 0;
    }
}

/// Locate bundled `tnt_world_terrain.onnx` across env override, app dir, user dir, cwd, and repo root.
pub fn resolve_world_model_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var("TNT_WORLD_TERRAIN_ONNX") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return if p.is_file() { Some(p) } else { None };
        }
    }

    let mut candidates = Vec::new();
    let app_dir = get_exe_dir();
    candidates.push(app_dir.join("assets").join("tnt_world_terrain.onnx"));
    candidates.push(
        get_rust_user_data_dir()
            .join("assets")
            .join("tnt_world_terrain.onnx"),
    );
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets").join("tnt_world_terrain.onnx"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("assets").join("tnt_world_terrain.onnx"));
        }
    }
    if let Some(root) = repo_root_fallback() {
        candidates.push(root.join("assets").join("tnt_world_terrain.onnx"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn get_or_init_world_session() -> (Option<Arc<Mutex<Session>>>, Option<Arc<SharedSemaphore>>) {
    let (sem, desired_threads) = current_shared_sem_and_threads();
    let mut st = match world_state_lock().lock() {
        Ok(g) => g,
        Err(_) => return (None, sem),
    };
    if st.init_tried && (st.session.is_none() || st.intra_threads == desired_threads) {
        return (st.session.clone(), sem);
    }
    st.init_tried = true;

    if let Ok(dis) = std::env::var("TNT_DISABLE_ONNX_SEG") {
        let lower = dis.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes") {
            st.error = "disabled_by_env".to_string();
            return (None, sem);
        }
    }

    let Some(model_path) = resolve_world_model_path() else {
        st.error = "world_model_not_found".to_string();
        return (None, sem);
    };

    match build_shared_ort_session(&model_path) {
        Ok((sess, sem_new, threads)) => {
            st.session = Some(sess.clone());
            st.model_path = Some(model_path.display().to_string());
            st.error.clear();
            st.intra_threads = threads;
            (Some(sess), sem_new)
        }
        Err(e) => {
            st.session = None;
            st.error = e;
            st.intra_threads = 0;
            (None, sem)
        }
    }
}

/// Return true if `assets/tnt_world_terrain.onnx` loaded cleanly.
pub fn is_world_terrain_onnx_available() -> bool {
    get_or_init_world_session().0.is_some()
}

/// Return `(available, model_path_or_error)` for diagnostics.
pub fn get_world_terrain_onnx_status() -> (bool, String) {
    let (sess, _) = get_or_init_world_session();
    if let Ok(st) = world_state_lock().lock() {
        if sess.is_some() {
            return (true, st.model_path.clone().unwrap_or_default());
        }
        return (
            false,
            if st.error.is_empty() {
                "unavailable".to_string()
            } else {
                st.error.clone()
            },
        );
    }
    (false, "lock_poisoned".to_string())
}

/// Convert full-screen normalized `(rx, ry)` into `(WORLD_MODEL_W, WORLD_MODEL_H)` grid coordinates.
#[inline]
pub fn screen_norm_to_world_grid(rx: f64, ry: f64) -> (f64, f64) {
    let gx = (rx - WORLD_ROI[0]) / (WORLD_ROI[2] - WORLD_ROI[0]) * WORLD_MODEL_W as f64;
    let gy = (ry - WORLD_ROI[1]) / (WORLD_ROI[3] - WORLD_ROI[1]) * WORLD_MODEL_H as f64;
    (gx, gy)
}

/// Convert `(WORLD_MODEL_W, WORLD_MODEL_H)` grid coordinates back into full-screen normalized `(rx, ry)`.
#[inline]
pub fn world_grid_to_screen_norm(gx: f64, gy: f64) -> (f64, f64) {
    let rx = WORLD_ROI[0] + (gx / WORLD_MODEL_W as f64) * (WORLD_ROI[2] - WORLD_ROI[0]);
    let ry = WORLD_ROI[1] + (gy / WORLD_MODEL_H as f64) * (WORLD_ROI[3] - WORLD_ROI[1]);
    (rx, ry)
}

/// Estimate exact character shoe-contact normalized coordinates `(foot_rx, foot_ry)` from `InWorldHpBar`.
#[inline]
pub fn estimate_foot_norm_from_hp_bar(bar: &InWorldHpBar) -> (f64, f64) {
    (
        bar.body_rx.clamp(0.02, 0.98),
        (bar.bar_ry + FOOT_Y_OFFSET_FROM_BAR).clamp(0.06, 0.92),
    )
}

/// Locate the golden-yellow active-turn indicator triangle `▼` directly above our character
/// around `(hint_rx, hint_ry - 0.12)`. Unlike the HP bar, this indicator never clamps inward at map edges.
pub fn detect_yellow_turn_arrow_norm(
    frame: &RgbFrame,
    hint_rx: f64,
    hint_ry: f64,
) -> Option<(f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 420 || frame.data.len() < h * w * 3 {
        return None;
    }
    let x1 = ((hint_rx - 0.055).clamp(0.02, 0.96) * w as f64) as usize;
    let x2 = ((hint_rx + 0.055).clamp(0.04, 0.98) * w as f64) as usize;
    let y1 = ((hint_ry - 0.24).clamp(0.05, 0.80) * h as f64) as usize;
    let y2 = ((hint_ry - 0.03).clamp(0.08, 0.86) * h as f64) as usize;
    if x2 <= x1 + 4 || y2 <= y1 + 4 {
        return None;
    }
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut min_x = x2;
    let mut max_x = x1;
    let mut cnt = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let p = (y * w + x) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            if r > 215 && g > 175 && b < 78 && (r - b) > 145 {
                sum_x += x as f64;
                sum_y += y as f64;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                cnt += 1;
            }
        }
    }
    if cnt < 16 {
        return None;
    }
    let span_rx = (max_x.saturating_sub(min_x) + 1) as f64 / w as f64;
    if span_rx > 0.052 {
        return None;
    }
    Some((
        (sum_x / cnt as f64) / w as f64,
        (sum_y / cnt as f64) / h as f64,
    ))
}

/// Resolve the true unclamped main-screen shoe-contact `(foot_rx, foot_ry)` of our own character.
/// When our character stands near the left/right map edge, the client shifts the HP bar inward
/// to keep it readable; this helper detects edge clamping and anchors `foot_rx` from the exact
/// minimap viewport-box projection (refined by the overhead yellow turn arrow when visible).
pub fn resolve_unclamped_self_foot_norm(
    frame: &RgbFrame,
    det: &FrameDetection,
    self_bar: Option<&InWorldHpBar>,
) -> Option<(f64, f64)> {
    let proj_xy = det.self_dot.as_ref().zip(det.box_rect).and_then(|(sd, [bx1, by1, bx2, by2])| {
        let bw = bx2 - bx1;
        let bh = by2 - by1;
        if bw < 16.0 || bh < 10.0 {
            return None;
        }
        let u = (sd.x - bx1) / bw;
        let v = (sd.y - by1) / bh;
        if !(-0.04..=1.04).contains(&u) || !(-0.04..=1.04).contains(&v) {
            return None;
        }
        let (sx1, sx2) = crate::hud::detect_active_stage_x_norm(frame);
        let rx = (sx1 + u.clamp(0.0, 1.0) * (sx2 - sx1)).clamp(0.02, 0.98);
        let ry = v.clamp(0.08, 0.88);
        Some((rx, ry))
    });

    if let Some(bar) = self_bar {
        let (bar_fx, bar_fy) = estimate_foot_norm_from_hp_bar(bar);
        let edge_clamped = crate::pipeline::is_hp_bar_edge_clamped(bar, det, det.self_dot.as_ref());
        if edge_clamped {
            if let Some((proj_rx, proj_ry)) = proj_xy {
                let mut fx = proj_rx;
                if let Some((ax, _)) = detect_yellow_turn_arrow_norm(frame, proj_rx, proj_ry) {
                    if (ax - proj_rx).abs() <= 0.035 {
                        fx = 0.5 * (proj_rx + ax);
                    }
                }
                let fy = if (bar_fy - (proj_ry + 0.035)).abs() > 0.14 {
                    (proj_ry + 0.035).clamp(0.10, 0.88)
                } else {
                    bar_fy
                };
                return Some((fx.clamp(0.02, 0.98), fy));
            }
        }
        return Some((bar_fx, bar_fy));
    }

    if let Some((proj_rx, proj_ry)) = proj_xy {
        let mut fx = proj_rx;
        if let Some((ax, _)) = detect_yellow_turn_arrow_norm(frame, proj_rx, proj_ry) {
            if (ax - proj_rx).abs() <= 0.035 {
                fx = 0.5 * (proj_rx + ax);
            }
        }
        return Some((fx.clamp(0.02, 0.98), (proj_ry + 0.035).clamp(0.10, 0.86)));
    }
    None
}

/// Exact fixed battle-HUD exclusion mask on `(WORLD_MODEL_H, WORLD_MODEL_W)`.
/// `true` = visible playable world; `false` = occluded by fixed battle UI buttons/minimap/dial.
/// Matches `ml_workspace/22_sam2_label_world_terrain.py::build_world_valid_roi` bit-for-bit.
pub fn build_world_hud_occlusion_mask() -> Mask2D {
    let mut valid = Mask2D::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    let wx1 = WORLD_ROI[0];
    let wy1 = WORLD_ROI[1];
    let ww = WORLD_ROI[2] - WORLD_ROI[0];
    let wh = WORLD_ROI[3] - WORLD_ROI[1];

    for y in 2..(WORLD_MODEL_H - 2) {
        let ry = wy1 + ((y as f64 + 0.5) / WORLD_MODEL_H as f64) * wh;
        for x in 2..(WORLD_MODEL_W - 2) {
            let rx = wx1 + ((x as f64 + 0.5) / WORLD_MODEL_W as f64) * ww;

            let occ_mm = rx < 0.288 && ry < 0.365;
            let occ_top = (0.288..=0.785).contains(&rx) && ry < 0.215;
            let occ_info = rx > 0.782 && ry < 0.360;
            let occ_chat = rx < 0.078 && ry > 0.510 && ry < 0.610;
            let dx_d = (rx - 0.1453) / 0.106;
            let dy_d = (ry - 0.7963) / 0.178;
            let occ_dial = (dx_d * dx_d + dy_d * dy_d) <= 1.0;
            let occ_skills = rx > 0.270 && rx < 0.715 && ry > 0.735;
            let occ_fire = rx > 0.730 && ry > 0.700;

            if !(occ_mm || occ_top || occ_info || occ_chat || occ_dial || occ_skills || occ_fire) {
                valid.set(y, x, true);
            }
        }
    }
    valid
}

/// Crop `WORLD_ROI` from a full-screen `RgbFrame` into `RgbF32` `[0, 1]`.
pub fn crop_world_roi_rgb_f32(frame: &RgbFrame) -> Option<RgbF32> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 420 || frame.data.len() < h * w * 3 {
        return None;
    }
    let x1 = (WORLD_ROI[0] * w as f64).round().clamp(0.0, (w - 2) as f64) as usize;
    let y1 = (WORLD_ROI[1] * h as f64).round().clamp(0.0, (h - 2) as f64) as usize;
    let x2 = (WORLD_ROI[2] * w as f64).round().clamp((x1 + 2) as f64, w as f64) as usize;
    let y2 = (WORLD_ROI[3] * h as f64).round().clamp((y1 + 2) as f64, h as f64) as usize;
    let cw = x2 - x1;
    let ch = y2 - y1;
    let mut data = vec![0.0f32; ch * cw * 3];
    const INV255: f32 = 1.0 / 255.0;
    for ry in 0..ch {
        let src_row = (y1 + ry) * w;
        let dst_row = ry * cw;
        for rx in 0..cw {
            let si = (src_row + x1 + rx) * 3;
            let di = (dst_row + rx) * 3;
            data[di] = frame.data[si] as f32 * INV255;
            data[di + 1] = frame.data[si + 1] as f32 * INV255;
            data[di + 2] = frame.data[si + 2] as f32 * INV255;
        }
    }
    Some(RgbF32 {
        height: ch,
        width: cw,
        data,
    })
}

/// Fast 3x3 box filter matching Python `23_train_world_terrain_onnx.py::box_smooth_3x3`.
fn box_smooth_3x3(src: &GridF32) -> GridF32 {
    let h = src.height;
    let w = src.width;
    let mut dst = GridF32::zeros(h, w);
    if h == 0 || w == 0 {
        return dst;
    }
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y2 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x2 = (x + 1).min(w - 1);
            let sum = src.get(y0, x0)
                + src.get(y0, x)
                + src.get(y0, x2)
                + src.get(y, x0)
                + src.get(y, x)
                + src.get(y, x2)
                + src.get(y2, x0)
                + src.get(y2, x)
                + src.get(y2, x2);
            dst.set(y, x, sum * (1.0 / 9.0));
        }
    }
    dst
}

/// Project `det.terrain_mask` inside `det.box_rect` onto the `(WORLD_MODEL_H=160, WORLD_MODEL_W=384)`
/// main-screen wide-band grid as Channel 6 (`MinimapPrior` in `[0.0, 1.0]`), applying a 3x3 smooth and
/// optional vertical foot-anchor micro-alignment (`dy in [-10..+10]`).
pub fn build_minimap_prior_world_grid(
    det: &FrameDetection,
    self_foot_norm: Option<(f64, f64)>,
) -> Option<GridF32> {
    let mask = det.terrain_mask.as_ref()?;
    let [bx1, by1, bx2, by2] = det.box_rect?;
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    if bw < 6.0 || bh < 6.0 || mask.height < 4 || mask.width < 4 {
        return None;
    }
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let mw = mask.width as isize;
    let mh = mask.height as isize;

    let sample_mask_bilinear = |my: f64, mx: f64| -> f32 {
        let x0 = mx.floor() as isize;
        let y0 = my.floor() as isize;
        let fx = (mx - x0 as f64) as f32;
        let fy = (my - y0 as f64) as f32;
        let get_f = |yy: isize, xx: isize| -> f32 {
            if yy >= 0 && yy < mh && xx >= 0 && xx < mw && mask.get(yy as usize, xx as usize) {
                1.0
            } else {
                0.0
            }
        };
        let v00 = get_f(y0, x0);
        let v01 = get_f(y0, x0 + 1);
        let v10 = get_f(y0 + 1, x0);
        let v11 = get_f(y0 + 1, x0 + 1);
        let top = v00 + (v01 - v00) * fx;
        let bot = v10 + (v11 - v10) * fx;
        top + (bot - top) * fy
    };

    let mut raw = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    for y in 0..WORLD_MODEL_H {
        let screen_ry = WORLD_ROI[1]
            + ((y as f64 + 0.5) / WORLD_MODEL_H as f64) * (WORLD_ROI[3] - WORLD_ROI[1]);
        let mm_y = (by1 + screen_ry * bh) * scale;
        for x in 0..WORLD_MODEL_W {
            let u = (x as f64 + 0.5) / WORLD_MODEL_W as f64;
            let mm_x = (bx1 + u * bw) * scale;
            raw.set(y, x, sample_mask_bilinear(mm_y, mm_x));
        }
    }

    let mut smoothed = box_smooth_3x3(&raw);

    // Optional 0.1ms vertical micro-alignment snapping projected terrain edge to character shoes
    if let Some((frx, fry)) = self_foot_norm {
        let (fgx, fgy) = screen_norm_to_world_grid(frx, fry);
        let fx = fgx.round() as isize;
        let fy = fgy.round() as isize;
        if fx >= 6
            && fx < WORLD_MODEL_W as isize - 6
            && fy >= 16
            && fy < WORLD_MODEL_H as isize - 12
        {
            let mut best_dy = 0isize;
            let mut best_sc = f64::NEG_INFINITY;
            for dy in -10..=10isize {
                let mut sum_b = 0.0f64;
                let mut cnt_b = 0usize;
                for yy in (fy + 2 - dy)..(fy + 10 - dy) {
                    let y_c = yy.clamp(0, WORLD_MODEL_H as isize - 1) as usize;
                    for xx in (fx - 4)..=(fx + 4) {
                        sum_b += smoothed.get(y_c, xx as usize) as f64;
                        cnt_b += 1;
                    }
                }
                let mut sum_a = 0.0f64;
                let mut cnt_a = 0usize;
                for yy in (fy - 14 - dy)..(fy - 4 - dy) {
                    let y_c = yy.clamp(0, WORLD_MODEL_H as isize - 1) as usize;
                    for xx in (fx - 4)..=(fx + 4) {
                        sum_a += smoothed.get(y_c, xx as usize) as f64;
                        cnt_a += 1;
                    }
                }
                let mb = sum_b / cnt_b.max(1) as f64;
                let ma = sum_a / cnt_a.max(1) as f64;
                let sc = (mb - 0.85 * ma) - 0.015 * dy.abs() as f64;
                if sc > best_sc {
                    best_sc = sc;
                    best_dy = dy;
                }
            }
            if best_sc >= 0.25 && best_dy != 0 {
                let mut shifted = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
                for y in 0..WORLD_MODEL_H {
                    let src_y = (y as isize - best_dy).clamp(0, WORLD_MODEL_H as isize - 1) as usize;
                    for x in 0..WORLD_MODEL_W {
                        shifted.set(y, x, smoothed.get(src_y, x));
                    }
                }
                smoothed = shifted;
            }
        }
    }

    Some(smoothed)
}

/// Run on-demand 7-channel cross-view main-screen terrain inference (`world_7ch`) returning
/// `(solid_prob, top_surface_prob)` of shape `(WORLD_MODEL_H=160, WORLD_MODEL_W=384)`.
/// Channel 6 embeds the live minimap terrain projection inside `det.box_rect` (or neutral `0.0` if absent).
pub fn predict_world_terrain_probs(
    frame: &RgbFrame,
    det: Option<&FrameDetection>,
    self_foot_norm: Option<(f64, f64)>,
) -> Option<(GridF32, GridF32)> {
    let (sess_opt, sem_opt) = get_or_init_world_session();
    let sess_arc = sess_opt?;
    let crop = crop_world_roi_rgb_f32(frame)?;
    let plane = WORLD_MODEL_H * WORLD_MODEL_W;
    let mut x_in = build_6ch_input_f32_sized(&crop, WORLD_MODEL_H, WORLD_MODEL_W);
    x_in.reserve(plane);
    if let Some(prior) = det.and_then(|d| build_minimap_prior_world_grid(d, self_foot_norm)) {
        for &v in &prior.data {
            x_in.push(v.clamp(0.0, 1.0) - 0.5);
        }
    } else {
        x_in.resize(7 * plane, 0.0f32);
    }

    let _sem_guard = sem_opt.as_ref().map(|s| s.acquire());
    let mut sess = sess_arc.lock().ok()?;
    let input_tensor = TensorRef::from_array_view((
        [1usize, 7, WORLD_MODEL_H, WORLD_MODEL_W],
        x_in.as_slice(),
    ))
    .ok()?;
    let outputs = sess
        .run(ort::inputs!["world_7ch" => input_tensor])
        .ok()?;
    let (_shape, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
    if slice.len() < 2 * plane {
        return None;
    }
    Some((
        GridF32::new(WORLD_MODEL_H, WORLD_MODEL_W, slice[..plane].to_vec()),
        GridF32::new(WORLD_MODEL_H, WORLD_MODEL_W, slice[plane..2 * plane].to_vec()),
    ))
}

/// Detect whether the main game camera is already clamped against the left or right map edge
/// by comparing the minimap viewport box (`box_rect`) with `minimap_bounds`.
pub fn is_camera_clamped_at_edge(det: &FrameDetection) -> (bool, bool) {
    let (Some([bx1, _, bx2, _]), Some((mx1, _, mx2, _))) = (det.box_rect, det.minimap_bounds) else {
        return (false, false);
    };
    let mm_w = (mx2.saturating_sub(mx1) as f64).max(1.0);
    let tol = (0.040 * mm_w).max(4.0);
    let left_clamped = (bx1 - mx1 as f64) <= tol;
    let right_clamped = (mx2 as f64 - bx2) <= tol;
    (left_clamped, right_clamped)
}

/// Decide whether tapping our own player row in the top-right Battle Info panel will actually help
/// recenter the camera. Avoids wasted clicks when the camera is already clamped at a map edge!
pub fn should_tap_own_name_to_center(
    det: &FrameDetection,
    self_bar: Option<&InWorldHpBar>,
) -> bool {
    let Some(bar) = self_bar else {
        return true;
    };
    let (left_clamped, right_clamped) = is_camera_clamped_at_edge(det);
    if bar.body_rx < 0.25 && !left_clamped {
        return true;
    }
    if bar.body_rx > 0.75 && !right_clamped {
        return true;
    }
    false
}

/// Measure horizontal camera scroll (`cam_move_norm_x`, `ncc`) between two consecutive battle frames
/// via fast 1D NCC on a ground strip clear of the character body.
/// Positive `cam_move_norm_x` means the camera panned RIGHT (world pixels shifted left).
pub fn estimate_world_camera_scroll_norm_x(
    before: &RgbFrame,
    after: &RgbFrame,
    before_body_rx: f64,
) -> Option<(f64, f64)> {
    let h = before.height as usize;
    let w = before.width as usize;
    if h < 240 || w < 420 || after.height as usize != h || after.width as usize != w {
        return None;
    }
    // Downsample horizontally by stride ~4 for blazing speed (<0.3ms) while keeping ~0.003 screen accuracy
    let step_x = (w / 320).max(1);
    let step_y = (h / 180).max(1);
    let sw = w / step_x;
    let y0 = ((0.54 * h as f64) as usize) / step_y;
    let y1 = (((0.72 * h as f64) as usize) / step_y).min(h / step_y);
    if y1 <= y0 + 6 || sw < 80 {
        return None;
    }
    let sh = y1 - y0;

    let sample_strip = |f: &RgbFrame| -> Vec<f32> {
        let mut buf = vec![0.0f32; sh * sw];
        for ry in 0..sh {
            let fy = (y0 + ry) * step_y;
            for rx in 0..sw {
                let fx = rx * step_x;
                let i = (fy * w + fx) * 3;
                buf[ry * sw + rx] =
                    (f.data[i] as f32 + f.data[i + 1] as f32 + f.data[i + 2] as f32) * (1.0 / 3.0);
            }
        }
        buf
    };
    let g1 = sample_strip(before);
    let g2 = sample_strip(after);

    let (tx1, tx2) = if before_body_rx > 0.45 {
        ((0.15 * sw as f64) as usize, (0.35 * sw as f64) as usize)
    } else {
        ((0.63 * sw as f64) as usize, (0.83 * sw as f64) as usize)
    };
    let tw = tx2.saturating_sub(tx1);
    if tw < 16 {
        return None;
    }

    let n = (sh * tw) as f64;
    let mut tpl = vec![0.0f32; sh * tw];
    let mut t_mean = 0.0f64;
    for ry in 0..sh {
        for cx in 0..tw {
            let v = g1[ry * sw + tx1 + cx];
            tpl[ry * tw + cx] = v;
            t_mean += v as f64;
        }
    }
    t_mean /= n;
    let mut t_norm_sq = 0.0f64;
    for v in &mut tpl {
        *v -= t_mean as f32;
        t_norm_sq += (*v as f64) * (*v as f64);
    }
    let t_norm = t_norm_sq.sqrt();
    if t_norm < 1e-3 {
        return None;
    }

    let max_sh = ((0.22 * sw as f64) as isize).max(8);
    let mut best_sh = 0isize;
    let mut best_ncc = -1.0f64;
    for sh_x in -max_sh..=max_sh {
        let nx1 = tx1 as isize + sh_x;
        let nx2 = tx2 as isize + sh_x;
        if nx1 < 0 || nx2 > sw as isize {
            continue;
        }
        let u1 = nx1 as usize;
        let mut s_mean = 0.0f64;
        for ry in 0..sh {
            for cx in 0..tw {
                s_mean += g2[ry * sw + u1 + cx] as f64;
            }
        }
        s_mean /= n;
        let mut dot = 0.0f64;
        let mut s_norm_sq = 0.0f64;
        for ry in 0..sh {
            for cx in 0..tw {
                let sv = g2[ry * sw + u1 + cx] as f64 - s_mean;
                dot += tpl[ry * tw + cx] as f64 * sv;
                s_norm_sq += sv * sv;
            }
        }
        let denom = t_norm * s_norm_sq.sqrt();
        if denom > 1e-3 {
            let c = dot / denom;
            if c > best_ncc {
                best_ncc = c;
                best_sh = sh_x;
            }
        }
    }

    // World moved RIGHT by `best_sh` -> camera moved LEFT by `-best_sh`
    let cam_move_norm = -(best_sh as f64) / sw as f64;
    Some((cam_move_norm, best_ncc))
}

/// One reachable point along the continuous walkable main-screen ground curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSurfacePoint {
    pub grid_x: usize,
    pub surface_y: f64,
    pub screen_rx: f64,
    pub screen_ry: f64,
    /// Horizontal offset from current foot position in normalized screen width (`+` = right, `-` = left).
    pub dx_screen_norm: f64,
    /// Vertical elevation change (`+` = higher up on screen, `-` = lower down) in normalized screen height.
    pub dy_screen_norm: f64,
    /// Local ground tangent angle in degrees when facing RIGHT (`+` = uphill to the right).
    /// When facing LEFT, negate this value!
    pub slope_deg_right: f64,
    /// Solid ground thickness directly beneath `surface_y` (in grid pixels, 1 grid px ≈ 4.86 px @ 1080p).
    pub ground_thickness_px: f64,
    /// Minimum horizontal distance to the nearest cliff/void edge (in normalized screen width).
    pub cliff_margin_norm: f64,
    /// True if this column's surface was bridged across a fixed HUD corner occlusion.
    pub is_hud_occluded: bool,
}

/// Extracted continuous walkable ground profile left & right from the player's current foot position.
#[derive(Debug, Clone)]
pub struct WorldSurfaceProfile {
    pub foot_grid_x: usize,
    pub foot_surface_y: f64,
    pub foot_screen_rx: f64,
    pub foot_screen_ry: f64,
    pub foot_slope_deg_right: f64,
    pub left_min_rx: f64,
    pub right_max_rx: f64,
    pub points: Vec<WorldSurfacePoint>,
}

fn find_surface_y_in_col(
    solid: &GridF32,
    surf: &GridF32,
    valid: &Mask2D,
    x: usize,
    ref_y: isize,
    max_dy: isize,
) -> Option<f64> {
    if x >= solid.width {
        return None;
    }
    let h = solid.height as isize;
    let y_lo = (ref_y - max_dy).max(2) as usize;
    let y_hi = (ref_y + max_dy).min(h - 2) as usize;
    if y_hi < y_lo {
        return None;
    }

    let mut best_y: Option<f64> = None;
    let mut best_score = f64::NEG_INFINITY;
    for y in y_lo..=y_hi {
        if !valid.get(y, x) || !valid.get(y - 1, x) {
            continue;
        }
        let s_cur = solid.get(y, x) as f64;
        let s_prev = solid.get(y - 1, x) as f64;
        if s_cur >= 0.48 && s_prev < 0.48 {
            // Sub-pixel interpolation of the 0.48 crossing + top-surface prob bonus
            let frac = ((0.48 - s_prev) / (s_cur - s_prev).max(1e-4)).clamp(0.0, 1.0);
            let sub_y = (y as f64 - 1.0) + frac;
            let dist = (sub_y - ref_y as f64).abs();
            let surf_bonus = surf.get(y, x) as f64 * 2.5;
            let sc = surf_bonus - dist;
            if sc > best_score {
                best_score = sc;
                best_y = Some(sub_y);
            }
        }
    }
    best_y
}

fn has_head_clearance(solid: &GridF32, valid: &Mask2D, x: usize, surf_y: f64) -> bool {
    let sy = surf_y.round() as isize;
    let y_top = (sy - 15).max(1) as usize;
    let y_bot = (sy - 4).max(y_top as isize) as usize;
    if y_bot <= y_top {
        return true;
    }
    let mut vis = 0usize;
    let mut blocked = 0usize;
    for y in y_top..=y_bot {
        if valid.get(y, x) {
            vis += 1;
            if solid.get(y, x) >= 0.58 {
                blocked += 1;
            }
        }
    }
    vis == 0 || (blocked as f64 / vis as f64) < 0.45
}

fn measure_ground_thickness(solid: &GridF32, valid: &Mask2D, x: usize, surf_y: f64) -> f64 {
    let sy = (surf_y.ceil() as usize).min(solid.height.saturating_sub(1));
    let mut thick = 0.0f64;
    for y in sy..solid.height.min(sy + 26) {
        if !valid.get(y, x) {
            // Reached bottom HUD edge while still solid -> assume ground continues slightly further
            thick += 4.0;
            break;
        }
        if solid.get(y, x) >= 0.45 {
            thick += 1.0;
        } else {
            break;
        }
    }
    thick
}

fn minimap_has_ground_at_screen_x(det: &FrameDetection, screen_rx: f64) -> (bool, bool) {
    // Returns `(inside_map_bounds, has_any_solid_near_self_y)`
    let (Some([bx1, _, bx2, _]), Some((mx1, _, mx2, _))) = (det.box_rect, det.minimap_bounds) else {
        return (true, true);
    };
    let bw = (bx2 - bx1).max(1.0);
    // Map active 5:3 stage [0.03..0.97] onto [bx1..bx2]
    let t = ((screen_rx - 0.03) / 0.94).clamp(-0.05, 1.05);
    let mm_x = bx1 + t * bw;
    let inside = mm_x >= (mx1 as f64 + 2.5) && mm_x <= (mx2 as f64 - 2.5);
    if !inside {
        return (false, false);
    }
    let (Some(mask), Some(sd)) = (det.terrain_mask.as_ref(), det.self_dot.as_ref()) else {
        return (true, true);
    };
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let cx = (mm_x * scale).round() as isize;
    let sy = (sd.y * scale).round() as isize;
    if !(0 <= cx && cx < mask.width as isize) {
        return (false, false);
    }
    let y0 = (sy - (14.0 * scale) as isize).max(0) as usize;
    let y1 = (sy + (16.0 * scale) as isize).min(mask.height as isize) as usize;
    let has_solid = (y0..y1).any(|y| mask.get(y, cx as usize));
    (true, has_solid)
}

/// Extract a continuous, cliff-safe, HUD-occlusion-aware wide-band walkable ground profile
/// starting at `(foot_rx, foot_ry)` and scanning left (`→ 2%`) and right (`→ 98%`).
pub fn extract_world_surface_profile(
    solid: &GridF32,
    surf: &GridF32,
    valid: &Mask2D,
    foot_rx: f64,
    foot_ry: f64,
    det: &FrameDetection,
) -> Option<WorldSurfaceProfile> {
    if solid.height != WORLD_MODEL_H || solid.width != WORLD_MODEL_W {
        return None;
    }
    let (fgx_f, fgy_f) = screen_norm_to_world_grid(foot_rx, foot_ry);
    let foot_x = fgx_f.round().clamp(3.0, (WORLD_MODEL_W - 4) as f64) as usize;
    let foot_y = fgy_f.round().clamp(4.0, (WORLD_MODEL_H - 4) as f64) as isize;

    // 1. Anchor surface y right at (or immediately adjacent to) player's shoes
    let mut y0 = find_surface_y_in_col(solid, surf, valid, foot_x, foot_y, 16);
    if y0.is_none() {
        'anchor: for d in 1..=8isize {
            for sgn in [-1isize, 1isize] {
                let cx = (foot_x as isize + sgn * d).clamp(2, (WORLD_MODEL_W - 3) as isize) as usize;
                if let Some(yc) = find_surface_y_in_col(solid, surf, valid, cx, foot_y, 16) {
                    y0 = Some(yc);
                    break 'anchor;
                }
            }
        }
    }
    // If character shoes sit directly behind the Angle Dial or Fire button corner, use `fgy_f` as anchor
    let y0 = y0.unwrap_or_else(|| {
        if !valid.get(foot_y as usize, foot_x) {
            fgy_f
        } else {
            -1.0
        }
    });
    if y0 < 0.0 {
        return None;
    }

    // 2. Crawl left & right across full width `[2 .. WORLD_MODEL_W - 3]`
    let mut col_y: Vec<Option<(f64, bool)>> = vec![None; WORLD_MODEL_W];
    col_y[foot_x] = Some((y0, !valid.get(y0.round().clamp(0.0, 159.0) as usize, foot_x)));

    let mut left_limit_x = foot_x;
    let mut right_limit_x = foot_x;

    for dir in [-1isize, 1isize] {
        let mut yp = y0;
        let mut gap_air = 0usize;
        let mut gap_hud = 0usize;
        let mut last_valid_x = foot_x;

        for step in 1..WORLD_MODEL_W {
            let cx_i = foot_x as isize + dir * step as isize;
            if !(2 <= cx_i && cx_i <= (WORLD_MODEL_W - 3) as isize) {
                break;
            }
            let cx = cx_i as usize;
            let (srx, _) = world_grid_to_screen_norm(cx as f64, yp);
            let (in_map, mm_solid) = minimap_has_ground_at_screen_x(det, srx);
            if !in_map {
                break;
            }

            let y_chk = yp.round().clamp(2.0, (WORLD_MODEL_H - 3) as f64) as usize;
            if !valid.get(y_chk, cx) {
                // Fixed HUD occlusion (Angle Dial / Skill Bar / Fire Button): never falsely call it wall/cliff!
                // Bridge smoothly ONLY if minimap confirms ground exists and occlusion span is reasonable.
                if !mm_solid {
                    break;
                }
                gap_hud += 1;
                if gap_hud > 44 {
                    break;
                }
                col_y[cx] = Some((yp, true));
                last_valid_x = cx;
                continue;
            }

            if let Some(yc) = find_surface_y_in_col(solid, surf, valid, cx, yp.round() as isize, 9) {
                let dy_step = yc - yp;
                // Climb limit: upward (-dy) <= 7.0 grid px (~34px @ 1080p); downward (+dy) <= 9.0 grid px (~44px @ 1080p)
                if dy_step < -7.0 || dy_step > 9.0 {
                    break;
                }
                if !has_head_clearance(solid, valid, cx, yc) {
                    break;
                }
                gap_air = 0;
                gap_hud = 0;
                yp = yc;
                col_y[cx] = Some((yc, false));
                last_valid_x = cx;
            } else {
                gap_air += 1;
                // Allow bridging tiny 1-3px crater cracks or thin UI artifacts; wider gaps are real cliffs/voids!
                if gap_air > 3 {
                    break;
                }
            }
        }
        if dir < 0 {
            left_limit_x = last_valid_x;
        } else {
            right_limit_x = last_valid_x;
        }
    }

    // 3. Interpolate any tiny 1-3px air gaps inside [left_limit_x..=right_limit_x]
    //    and apply a 3-tap median denoise to suppress single-pixel shoe-contact bumps before OLS slope.
    for cx in left_limit_x..=right_limit_x {
        if col_y[cx].is_none() {
            let l = (left_limit_x..cx).rev().find_map(|x| col_y[x].map(|v| (x, v.0)));
            let r = ((cx + 1)..=right_limit_x).find_map(|x| col_y[x].map(|v| (x, v.0)));
            if let (Some((lx, ly)), Some((rx, ry))) = (l, r) {
                let t = (cx - lx) as f64 / (rx - lx).max(1) as f64;
                col_y[cx] = Some((ly + t * (ry - ly), false));
            }
        }
    }
    let col_y_raw = col_y.clone();
    for cx in (left_limit_x + 1)..right_limit_x {
        if let (Some((yl, _)), Some((yc, occ)), Some((yr, _))) =
            (col_y_raw[cx - 1], col_y_raw[cx], col_y_raw[cx + 1])
        {
            let mut tri = [yl, yc, yr];
            tri.sort_by(f64::total_cmp);
            col_y[cx] = Some((tri[1], occ));
        }
    }

    // 4. Compute OLS linear-regression wheelbase slope (`+-6` grid px ≈ 56 px @ 1080p),
    //    ground thickness & cliff margins (matches Python `23_train_world_terrain_onnx.py::_ols_slope_deg`).
    let half_span: usize = 6;
    let slope_at = |cx: usize| -> f64 {
        let xl = cx.saturating_sub(half_span).max(left_limit_x);
        let xr = (cx + half_span).min(right_limit_x);
        let mut xs_sum = 0.0f64;
        let mut ys_sum = 0.0f64;
        let mut cnt = 0usize;
        for (x, cell) in col_y.iter().enumerate().take(xr + 1).skip(xl) {
            if let Some((sy, _)) = *cell {
                xs_sum += (x as f64 - cx as f64) * WORLD_PX_PER_GRID_X_1080;
                ys_sum += sy * WORLD_PX_PER_GRID_Y_1080;
                cnt += 1;
            }
        }
        if cnt < 4 {
            return 0.0;
        }
        let xm = xs_sum / cnt as f64;
        let ym = ys_sum / cnt as f64;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (x, cell) in col_y.iter().enumerate().take(xr + 1).skip(xl) {
            if let Some((sy, _)) = *cell {
                let dx = (x as f64 - cx as f64) * WORLD_PX_PER_GRID_X_1080 - xm;
                let dy = sy * WORLD_PX_PER_GRID_Y_1080 - ym;
                num += dx * dy;
                den += dx * dx;
            }
        }
        if den < 1e-3 {
            return 0.0;
        }
        // Screen y grows downward: uphill to right means dy/dx < 0 -> slope_right = -dy/dx > 0!
        (-num / den).atan().to_degrees().clamp(-65.0, 65.0)
    };

    let (foot_srx, foot_sry) = world_grid_to_screen_norm(foot_x as f64, y0);
    let foot_slope_right = slope_at(foot_x);
    let (left_min_rx, _) = world_grid_to_screen_norm(left_limit_x as f64, y0);
    let (right_max_rx, _) = world_grid_to_screen_norm(right_limit_x as f64, y0);

    let mut points = Vec::with_capacity(right_limit_x.saturating_sub(left_limit_x) + 1);
    for (cx, cell) in col_y
        .iter()
        .enumerate()
        .take(right_limit_x + 1)
        .skip(left_limit_x)
    {
        let Some((sy, is_occ)) = *cell else {
            continue;
        };
        let (srx, sry) = world_grid_to_screen_norm(cx as f64, sy);
        let cliff_l = (srx - left_min_rx).max(0.0);
        let cliff_r = (right_max_rx - srx).max(0.0);
        let cliff_margin = cliff_l.min(cliff_r);
        let thick = if is_occ {
            10.0
        } else {
            measure_ground_thickness(solid, valid, cx, sy)
        };
        points.push(WorldSurfacePoint {
            grid_x: cx,
            surface_y: sy,
            screen_rx: srx,
            screen_ry: sry,
            dx_screen_norm: srx - foot_srx,
            dy_screen_norm: foot_sry - sry, // + = higher elevation!
            slope_deg_right: slope_at(cx),
            ground_thickness_px: thick,
            cliff_margin_norm: cliff_margin,
            is_hud_occluded: is_occ,
        });
    }

    if points.len() < 5 {
        return None;
    }

    Some(WorldSurfaceProfile {
        foot_grid_x: foot_x,
        foot_surface_y: y0,
        foot_screen_rx: foot_srx,
        foot_screen_ry: foot_sry,
        foot_slope_deg_right: foot_slope_right,
        left_min_rx,
        right_max_rx,
        points,
    })
}

/// Empirically measured vertical offset from character shoe sole (`foot_ry`) up to the
/// TNT flight-skill launch origin (mid-body / weapon hand height, ~28 px @ 1080p above shoes).
pub const FLIGHT_LAUNCH_Y_OFFSET_FROM_FOOT: f64 = -0.026;

/// C-space obstacle inflation radius (in grid pixels, `1 px ≈ 4.8 px @ 1080p`) during near-field
/// flight climb: `ONNX edge tolerance (~5.6 px) + flight projectile hitbox (~9 px) ≈ 14.5 px ≈ 3.0 grid px`.
const FLIGHT_CLIMB_CSPACE_RADIUS_GRID: f64 = 3.0;

/// Main-screen 7-ch ONNX context used to verify near-field TNT flight takeoff clearance
/// (eliminates the coarse minimap's `t < 0.28s` blind hole that caused collisions with nearby walls/spokes/lips).
#[derive(Debug, Clone)]
pub struct WorldFlightTakeoffContext<'a> {
    pub solid_prob: &'a GridF32,
    pub valid_hud: &'a Mask2D,
    pub foot_rx: f64,
    pub foot_ry: f64,
    pub viewport_aspect: f64,
}

/// Result of high-resolution main-screen flight takeoff & near-field corridor check.
#[derive(Debug, Clone)]
pub struct WorldFlightClearance {
    /// True iff the near-field takeoff/climb corridor inside the 1080p main screen is obstacle-free.
    pub takeoff_clear: bool,
    /// If blocked during takeoff, approximate 1080p pixel distance from muzzle to the blocking terrain.
    pub blocked_dist_px_1080: Option<f64>,
    /// If the plane climbed cleanly and then descended into terrain still visible inside `WORLD_ROI`,
    /// the physical unit distance of that main-screen impact (compared against minimap landing distance).
    pub in_screen_descent_hit_u: Option<f64>,
    /// Minimum grid-pixel clearance (1 grid px ≈ 4.8 px @ 1080p, capped at 8.0) along the first ~380 px of flight.
    pub min_clearance_grid_px: f64,
    /// True if the flight arc exited above the top of `WORLD_ROI` (`ry < 0.14`) into open sky.
    pub exited_top_sky: bool,
}

/// Ray-cast a candidate TNT flight-skill trajectory `(angle_deg, force, facing_sign)` across the
/// high-resolution main-screen terrain segmentation (`solid_prob`, `384x160`), starting immediately
/// outside the shooter's own chest bubble (`24 px` @ 1080p) with HUD-occlusion immunity.
pub fn check_world_flight_takeoff_clearance(
    ctx: &WorldFlightTakeoffContext<'_>,
    angle_deg: f64,
    force: f64,
    facing_sign: i32,
    flight_params: &PhysicsParams,
) -> WorldFlightClearance {
    if ctx.solid_prob.height != WORLD_MODEL_H || ctx.solid_prob.width != WORLD_MODEL_W {
        return WorldFlightClearance {
            takeoff_clear: true,
            blocked_dist_px_1080: None,
            in_screen_descent_hit_u: None,
            min_clearance_grid_px: 4.0,
            exited_top_sky: false,
        };
    }

    let launch_rx = ctx.foot_rx.clamp(0.02, 0.98);
    let launch_ry = (ctx.foot_ry + FLIGHT_LAUNCH_Y_OFFSET_FROM_FOOT).clamp(0.06, 0.88);
    let ups = flight_params.units_per_screen.max(1.0);
    let aspect = if (1.2..=2.4).contains(&ctx.viewport_aspect) {
        ctx.viewport_aspect
    } else {
        16.0 / 9.0
    };
    let norm_x_per_unit = (WORLD_ROI[2] - WORLD_ROI[0]) / ups;
    let norm_y_per_unit = norm_x_per_unit * aspect;

    let dt = 0.015f64;
    let max_t = 5.0f64;
    let mut t = dt;
    let mut min_clear_grid = 8.0f64;
    let mut exited_top_sky = false;
    let mut in_screen_descent_hit_u: Option<f64> = None;

    const DIRS8: [(isize, isize); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];

    while t <= max_t {
        let (x_u, y_u) = position_at(t, angle_deg, force, 0.0, flight_params, None);
        let (_, vy) = velocity_at(t, angle_deg, force, 0.0, flight_params);
        let rx = launch_rx + (facing_sign as f64) * x_u * norm_x_per_unit;
        let ry = launch_ry - y_u * norm_y_per_unit;

        let dist_px_1080 = ((rx - launch_rx) * 1920.0).hypot((ry - launch_ry) * 1080.0);
        // Skip only the shooter's own body sprite bubble (~28 px @ 1080p)
        if dist_px_1080 < 28.0 {
            t += dt;
            continue;
        }

        let (gx_f, gy_f) = screen_norm_to_world_grid(rx, ry);
        // Exited left/right/bottom of main screen -> far-field arc handed off to minimap
        if gx_f < 2.0 || gx_f >= (WORLD_MODEL_W - 2) as f64 || gy_f >= (WORLD_MODEL_H - 2) as f64 {
            break;
        }
        // Climbed above top of WORLD_ROI (`ry < 0.14`) into open sky; keep stepping in case
        // a steep short-force arc descends back into the main screen.
        if gy_f < 2.0 {
            if vy >= 0.0 {
                exited_top_sky = true;
            }
            t += dt;
            continue;
        }

        let gx = gx_f.round() as usize;
        let gy = gy_f.round() as usize;
        // Fixed battle HUD overlays (Angle Dial / Minimap / Skill Bar / Fire Button) are never walls
        if !ctx.valid_hud.get(gy, gx) {
            t += dt;
            continue;
        }

        // Flight projectile physical clearance disc (`3x3` grid ≈ `14x14 px` @ 1080p)
        let center_p = ctx.solid_prob.get(gy, gx);
        let mut vis_cnt = 0usize;
        let mut solid_cnt = 0usize;
        for dy_i in -1..=1isize {
            let yy = (gy as isize + dy_i).clamp(0, WORLD_MODEL_H as isize - 1) as usize;
            for dx_i in -1..=1isize {
                let xx = (gx as isize + dx_i).clamp(0, WORLD_MODEL_W as isize - 1) as usize;
                if ctx.valid_hud.get(yy, xx) {
                    vis_cnt += 1;
                    if ctx.solid_prob.get(yy, xx) >= 0.56 {
                        solid_cnt += 1;
                    }
                }
            }
        }
        let hit = center_p >= 0.55 || (vis_cnt >= 5 && solid_cnt >= 4);

        if hit {
            // Any hit while ascending/cruising (`vy >= -0.05`) OR crashing within `< 210 px` (~1.4 units)
            // directly in front of the player is a fatal near-field obstacle collision!
            if vy >= -0.05 || dist_px_1080 < 210.0 {
                return WorldFlightClearance {
                    takeoff_clear: false,
                    blocked_dist_px_1080: Some(dist_px_1080),
                    in_screen_descent_hit_u: None,
                    min_clearance_grid_px: 0.0,
                    exited_top_sky,
                };
            }
            // Cleanly climbed and now descending onto an in-screen surface -> record impact distance
            in_screen_descent_hit_u = Some(x_u.hypot(y_u));
            break;
        }

        // Measure clearance margin along the critical near-field takeoff zone (`<= 380 px`)
        if dist_px_1080 <= 380.0 && vy >= -0.10 {
            let mut local_clr = 8.0f64;
            'rad: for r in 1..=7isize {
                let rf = r as f64;
                if rf >= local_clr {
                    break;
                }
                for &(dx_d, dy_d) in &DIRS8 {
                    let xx = gx as isize + dx_d * r;
                    let yy = gy as isize + dy_d * r;
                    if (2..(WORLD_MODEL_W as isize - 2)).contains(&xx)
                        && (2..(WORLD_MODEL_H as isize - 2)).contains(&yy)
                    {
                        let xu = xx as usize;
                        let yu = yy as usize;
                        if ctx.valid_hud.get(yu, xu) && ctx.solid_prob.get(yu, xu) >= 0.56 {
                            let d_eff = if dx_d != 0 && dy_d != 0 {
                                rf * 1.414
                            } else {
                                rf
                            };
                            if d_eff < local_clr {
                                local_clr = d_eff;
                            }
                            break 'rad;
                        }
                    }
                }
            }
            if local_clr < min_clear_grid {
                min_clear_grid = local_clr;
            }
            // C-space safety check: flight projectile (~9px radius) + ONNX edge margin (~5.6px)
            // cannot skim closer than ~14.5 px (`3.0` grid px) to foreground terrain while climbing!
            if vy >= -0.05 && local_clr < FLIGHT_CLIMB_CSPACE_RADIUS_GRID {
                return WorldFlightClearance {
                    takeoff_clear: false,
                    blocked_dist_px_1080: Some(dist_px_1080),
                    in_screen_descent_hit_u: None,
                    min_clearance_grid_px: local_clr,
                    exited_top_sky,
                };
            }
        }

        t += dt;
    }

    WorldFlightClearance {
        takeoff_clear: true,
        blocked_dist_px_1080: None,
        in_screen_descent_hit_u,
        min_clearance_grid_px: min_clear_grid,
        exited_top_sky,
    }
}
