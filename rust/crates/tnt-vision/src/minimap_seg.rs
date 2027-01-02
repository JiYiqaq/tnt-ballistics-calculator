//! Lightweight ONNX Runtime minimap terrain & overhead-ceiling semantic segmentation engine.
//!
//! Runs `assets/tnt_minimap_seg.onnx` (`TNTMinimapSegNet`, 1.03M params, ~3.94 MB FP32)
//! via dynamic `onnxruntime.dll` loading (`ort` `load-dynamic`), with pure-Rust preprocessing
//! and seamless fallback to `None` whenever ONNX Runtime or the `.onnx` model is unavailable.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use tnt_core::profiles::{get_exe_dir, get_rust_user_data_dir};

use crate::image_ops::{resize_grid_bilinear, resize_rgb_bilinear, GridF32, RgbF32};

pub const MODEL_H: usize = 192;
pub const MODEL_W: usize = 320;

const IM_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IM_INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];

pub(crate) struct CountingSemaphore {
    limit: usize,
    active: Mutex<usize>,
    cvar: Condvar,
}

impl CountingSemaphore {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            active: Mutex::new(0),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn acquire(&self) -> SemaphoreGuard<'_> {
        let mut guard = self.active.lock().unwrap();
        while *guard >= self.limit {
            guard = self.cvar.wait(guard).unwrap();
        }
        *guard += 1;
        SemaphoreGuard { sem: self }
    }
}

pub(crate) struct SemaphoreGuard<'a> {
    sem: &'a CountingSemaphore,
}

impl Drop for SemaphoreGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.sem.active.lock() {
            *guard = guard.saturating_sub(1);
            self.sem.cvar.notify_one();
        }
    }
}

struct OnnxRuntimeState {
    env: Option<Environment>,
    session: Option<Arc<Mutex<Session>>>,
    init_tried: bool,
    model_path: Option<String>,
    error: String,
    intra_threads: usize,
    concurrent_instances: usize,
    infer_sem: Option<Arc<CountingSemaphore>>,
}

impl OnnxRuntimeState {
    fn new() -> Self {
        Self {
            env: None,
            session: None,
            init_tried: false,
            model_path: None,
            error: String::new(),
            intra_threads: 0,
            concurrent_instances: 1,
            infer_sem: None,
        }
    }
}

static STATE: OnceLock<Mutex<OnnxRuntimeState>> = OnceLock::new();

fn state_lock() -> &'static Mutex<OnnxRuntimeState> {
    STATE.get_or_init(|| Mutex::new(OnnxRuntimeState::new()))
}

fn cpu_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1)
}

fn compute_intra_threads(concurrent_instances: usize) -> usize {
    let cores = cpu_cores();
    let inst = concurrent_instances.max(1);
    if inst <= 1 {
        cores.clamp(1, 4)
    } else {
        (cores / inst.max(2)).clamp(1, 2)
    }
}

fn compute_infer_concurrency_limit(concurrent_instances: usize) -> Option<usize> {
    let inst = concurrent_instances.max(1);
    if inst <= 1 {
        return None;
    }
    let cores = cpu_cores();
    Some(if cores <= 6 { 1 } else { 2 })
}

/// Adjust ONNX Runtime threading and concurrent inference cap for single vs multi-instance workloads.
pub fn configure_onnx_concurrency(concurrent_instances: usize) -> (usize, Option<usize>) {
    let inst = concurrent_instances.max(1);
    let desired_threads = compute_intra_threads(inst);
    let sem_limit = compute_infer_concurrency_limit(inst);
    if let Ok(mut st) = state_lock().lock() {
        st.concurrent_instances = inst;
        st.infer_sem = sem_limit.map(|lim| Arc::new(CountingSemaphore::new(lim)));
        if st.session.is_some() && st.intra_threads != desired_threads {
            st.session = None;
            st.init_tried = false;
            st.intra_threads = 0;
        }
    }
    (desired_threads, sem_limit)
}

/// Return `(concurrent_instances, effective_intra_threads, max_simultaneous_inferences)`.
pub fn get_onnx_concurrency_config() -> (usize, usize, Option<usize>) {
    if let Ok(st) = state_lock().lock() {
        let inst = st.concurrent_instances;
        let threads = if st.intra_threads > 0 {
            st.intra_threads
        } else {
            compute_intra_threads(inst)
        };
        let sem_limit = compute_infer_concurrency_limit(inst);
        return (inst, threads, sem_limit);
    }
    (1, compute_intra_threads(1), None)
}

/// Reset cached ONNX session (for unit tests verifying fallback / custom model paths).
pub fn reset_session_for_tests() {
    if let Ok(mut st) = state_lock().lock() {
        st.session = None;
        st.init_tried = false;
        st.model_path = None;
        st.error.clear();
        st.intra_threads = 0;
        st.concurrent_instances = 1;
        st.infer_sem = None;
    }
}

fn repo_root_fallback() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Locate bundled `tnt_minimap_seg.onnx` across env override, app dir, cwd, and repo root.
pub fn resolve_model_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var("TNT_MINIMAP_SEG_ONNX") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return if p.is_file() { Some(p) } else { None };
        }
    }

    let mut candidates = Vec::new();
    let app_dir = get_exe_dir();
    candidates.push(app_dir.join("assets").join("tnt_minimap_seg.onnx"));
    candidates.push(get_rust_user_data_dir().join("assets").join("tnt_minimap_seg.onnx"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets").join("tnt_minimap_seg.onnx"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("assets").join("tnt_minimap_seg.onnx"));
        }
    }
    if let Some(root) = repo_root_fallback() {
        candidates.push(root.join("assets").join("tnt_minimap_seg.onnx"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Locate `onnxruntime.dll` for dynamic loading (`ORT_DYLIB_PATH`, exe dir, `rust/vendor`).
pub fn resolve_ort_dylib_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let mut candidates = Vec::new();
    let app_dir = get_exe_dir();
    candidates.push(app_dir.join("onnxruntime.dll"));
    candidates.push(app_dir.join("lib").join("onnxruntime.dll"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("onnxruntime.dll"));
        candidates.push(cwd.join("vendor").join("onnxruntime.dll"));
        candidates.push(cwd.join("rust").join("vendor").join("onnxruntime.dll"));
    }
    if let Some(root) = repo_root_fallback() {
        candidates.push(root.join("rust").join("vendor").join("onnxruntime.dll"));
        candidates.push(root.join("vendor").join("onnxruntime.dll"));
        candidates.push(root.join("onnxruntime.dll"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Build `(1, 6, target_h, target_w)` flat NCHW float32 tensor `[RGB_norm, CoordX, CoordY, PixelArtSharpness]`.
pub fn build_6ch_input_f32_sized(
    crop_rgb_01: &RgbF32,
    target_h: usize,
    target_w: usize,
) -> Vec<f32> {
    let mut clamped = crop_rgb_01.clone();
    for v in &mut clamped.data {
        *v = v.clamp(0.0, 1.0);
    }
    let f = resize_rgb_bilinear(&clamped, target_h, target_w);
    let plane = target_h * target_w;
    let mut out = vec![0.0f32; 6 * plane];

    let pixel_clamped = |y: isize, x: isize| -> [f32; 3] {
        let yy = y.clamp(0, (target_h - 1) as isize) as usize;
        let xx = x.clamp(0, (target_w - 1) as isize) as usize;
        f.pixel(yy, xx)
    };
    let max_abs_diff = |a: [f32; 3], b: [f32; 3]| -> f32 {
        (a[0] - b[0])
            .abs()
            .max((a[1] - b[1]).abs())
            .max((a[2] - b[2]).abs())
    };

    for y in 0..target_h {
        let coord_y = -1.0 + 2.0 * (y as f32) / ((target_h - 1).max(1) as f32);
        let yi = y as isize;
        for x in 0..target_w {
            let coord_x = -1.0 + 2.0 * (x as f32) / ((target_w - 1).max(1) as f32);
            let xi = x as isize;
            let idx = y * target_w + x;
            let p = f.pixel(y, x);
            out[idx] = (p[0] - IM_MEAN[0]) * IM_INV_STD[0];
            out[plane + idx] = (p[1] - IM_MEAN[1]) * IM_INV_STD[1];
            out[2 * plane + idx] = (p[2] - IM_MEAN[2]) * IM_INV_STD[2];
            out[3 * plane + idx] = coord_x;
            out[4 * plane + idx] = coord_y;

            let g1x = max_abs_diff(pixel_clamped(yi, xi + 1), pixel_clamped(yi, xi - 1));
            let g1y = max_abs_diff(pixel_clamped(yi + 1, xi), pixel_clamped(yi - 1, xi));
            let g1 = g1x.hypot(g1y);

            let g3x = max_abs_diff(pixel_clamped(yi, xi + 2), pixel_clamped(yi, xi - 2));
            let g3y = max_abs_diff(pixel_clamped(yi + 2, xi), pixel_clamped(yi - 2, xi));
            let g3 = g3x.hypot(g3y);

            let sharp =
                ((g1 / g3.max(0.05)) * (g1 * 4.5).clamp(0.0, 1.0)).clamp(0.0, 2.0) - 0.5;
            out[5 * plane + idx] = sharp;
        }
    }
    out
}

/// Build `(1, 6, 192, 320)` flat NCHW float32 tensor `[RGB_norm, CoordX, CoordY, PixelArtSharpness]`
/// matching `tnt_calc/minimap_seg.py::build_6ch_input_f32` bit-for-bit.
pub fn build_6ch_input_f32(crop_rgb_01: &RgbF32) -> Vec<f32> {
    build_6ch_input_f32_sized(crop_rgb_01, MODEL_H, MODEL_W)
}

pub(crate) type SharedSessionBundle = (Arc<Mutex<Session>>, Option<Arc<CountingSemaphore>>, usize);

/// Build an ORT `Session` reusing the process-global `ort::Environment`, thread config, and
/// multi-instance concurrency semaphore from `minimap_seg`.
pub(crate) fn build_shared_ort_session(
    model_path: &std::path::Path,
) -> Result<SharedSessionBundle, String> {
    let mut st = state_lock()
        .lock()
        .map_err(|_| "ort_state_lock_poisoned".to_string())?;
    if st.env.is_none() {
        let env_res: Result<Environment, String> = if let Some(dylib_path) = resolve_ort_dylib_path() {
            ort::init_from(&dylib_path)
                .map_err(|e| format!("{e}"))
                .and_then(|b| b.with_name("tnt_minimap_seg").build().map_err(|e| format!("{e}")))
        } else {
            ort::init()
                .with_name("tnt_minimap_seg")
                .build()
                .map_err(|e| format!("{e}"))
        };
        let env = env_res.map_err(|e| format!("ort_init_error: {e}"))?;
        env.set_log_level(ort::logging::LogLevel::Error);
        st.env = Some(env);
    }
    let env = st.env.as_ref().unwrap();
    let intra_threads = compute_intra_threads(st.concurrent_instances);
    let sess = (|| -> Result<Session, String> {
        let builder = Session::builder(env).map_err(|e| format!("{e}"))?;
        let builder = builder
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("{e}"))?;
        let builder = builder
            .with_intra_threads(intra_threads)
            .map_err(|e| format!("{e}"))?;
        let mut builder = builder
            .with_inter_threads(1)
            .map_err(|e| format!("{e}"))?;
        builder
            .commit_from_file(model_path)
            .map_err(|e| format!("{e}"))
    })()
    .map_err(|e| format!("ort_session_error: {e}"))?;
    Ok((Arc::new(Mutex::new(sess)), st.infer_sem.clone(), intra_threads))
}

pub(crate) fn current_shared_sem_and_threads() -> (Option<Arc<CountingSemaphore>>, usize) {
    if let Ok(st) = state_lock().lock() {
        return (st.infer_sem.clone(), compute_intra_threads(st.concurrent_instances));
    }
    (None, compute_intra_threads(1))
}

pub(crate) type SharedSemaphore = CountingSemaphore;

fn get_or_init_session() -> (Option<Arc<Mutex<Session>>>, Option<Arc<CountingSemaphore>>) {
    let mut st = match state_lock().lock() {
        Ok(g) => g,
        Err(_) => return (None, None),
    };
    if st.init_tried {
        return (st.session.clone(), st.infer_sem.clone());
    }
    st.init_tried = true;

    if let Ok(dis) = std::env::var("TNT_DISABLE_ONNX_SEG") {
        let lower = dis.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes") {
            st.error = "disabled_by_env".to_string();
            return (None, st.infer_sem.clone());
        }
    }

    let Some(model_path) = resolve_model_path() else {
        st.error = "model_not_found".to_string();
        return (None, st.infer_sem.clone());
    };

    if st.env.is_none() {
        let env_res: Result<Environment, String> = if let Some(dylib_path) = resolve_ort_dylib_path() {
            ort::init_from(&dylib_path)
                .map_err(|e| format!("{e}"))
                .and_then(|b| b.with_name("tnt_minimap_seg").build().map_err(|e| format!("{e}")))
        } else {
            ort::init()
                .with_name("tnt_minimap_seg")
                .build()
                .map_err(|e| format!("{e}"))
        };
        match env_res {
            Ok(env) => {
                env.set_log_level(ort::logging::LogLevel::Error);
                st.env = Some(env);
            }
            Err(e) => {
                st.error = format!("ort_init_error: {e}");
                return (None, st.infer_sem.clone());
            }
        }
    }

    let env = st.env.as_ref().unwrap();
    let intra_threads = compute_intra_threads(st.concurrent_instances);
    let sess_res: Result<Session, String> = (|| {
        let builder = Session::builder(env).map_err(|e| format!("{e}"))?;
        let builder = builder
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("{e}"))?;
        let builder = builder
            .with_intra_threads(intra_threads)
            .map_err(|e| format!("{e}"))?;
        let mut builder = builder
            .with_inter_threads(1)
            .map_err(|e| format!("{e}"))?;
        builder
            .commit_from_file(&model_path)
            .map_err(|e| format!("{e}"))
    })();

    match sess_res {
        Ok(sess) => {
            let arc = Arc::new(Mutex::new(sess));
            st.session = Some(arc.clone());
            st.model_path = Some(model_path.display().to_string());
            st.error.clear();
            st.intra_threads = intra_threads;
            (Some(arc), st.infer_sem.clone())
        }
        Err(e) => {
            st.session = None;
            st.error = format!("ort_session_error: {e}");
            st.intra_threads = 0;
            (None, st.infer_sem.clone())
        }
    }
}

/// Return true if the bundled ONNX minimap segmentation model loaded cleanly.
pub fn is_onnx_seg_available() -> bool {
    get_or_init_session().0.is_some()
}

/// Return `(available, model_path_or_error)` for diagnostics.
pub fn get_onnx_seg_status() -> (bool, String) {
    let (sess, _) = get_or_init_session();
    if let Ok(st) = state_lock().lock() {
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

/// Predict `(solid_prob, ceiling_prob)` float32 maps of shape `(H, W)` matching `mm_rgb`,
/// zeroed outside `bounds = (x1, y1, x2, y2)`. Returns `None` cleanly if ONNX is unavailable.
pub fn predict_minimap_probs(
    mm_rgb: &RgbF32,
    bounds: (usize, usize, usize, usize),
) -> Option<(GridF32, GridF32)> {
    let (sess_opt, sem_opt) = get_or_init_session();
    let sess_arc = sess_opt?;
    let h = mm_rgb.height;
    let w = mm_rgb.width;
    if h == 0 || w == 0 {
        return None;
    }

    let x1 = bounds.0.min(w.saturating_sub(1));
    let y1 = bounds.1.min(h.saturating_sub(1));
    let x2 = bounds.2.min(w).max(x1 + 1);
    let y2 = bounds.3.min(h).max(y1 + 1);
    let ih = y2 - y1;
    let iw = x2 - x1;
    if iw < 40 || ih < 36 {
        return None;
    }

    let crop = mm_rgb.crop(x1, y1, x2, y2);
    let x_in = build_6ch_input_f32(&crop);

    let (solid_raw, ceil_raw) = {
        let _sem_guard = sem_opt.as_ref().map(|s| s.acquire());
        let mut sess = sess_arc.lock().ok()?;
        let input_tensor =
            TensorRef::from_array_view(([1usize, 6, MODEL_H, MODEL_W], x_in.as_slice())).ok()?;
        let outputs = sess
            .run(ort::inputs!["minimap_6ch" => input_tensor])
            .ok()?;
        let (_shape, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let plane = MODEL_H * MODEL_W;
        if slice.len() < 2 * plane {
            return None;
        }
        (
            GridF32::new(MODEL_H, MODEL_W, slice[..plane].to_vec()),
            GridF32::new(MODEL_H, MODEL_W, slice[plane..2 * plane].to_vec()),
        )
    };

    let solid_nat = resize_grid_bilinear(&solid_raw, ih, iw);
    let ceil_nat = resize_grid_bilinear(&ceil_raw, ih, iw);

    let mut solid_full = GridF32::zeros(h, w);
    let mut ceil_full = GridF32::zeros(h, w);
    for ry in 0..ih {
        for rx in 0..iw {
            solid_full.set(y1 + ry, x1 + rx, solid_nat.get(ry, rx));
            ceil_full.set(y1 + ry, x1 + rx, ceil_nat.get(ry, rx));
        }
    }
    Some((solid_full, ceil_full))
}
