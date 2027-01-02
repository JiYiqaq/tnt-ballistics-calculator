//! Wind digit binary templates, cached PNG UI template loader, and exact FFT + 2D integral-image
//! multi-channel Normalized Cross-Correlation (`match_template_ncc`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use tnt_core::profiles::{get_exe_dir, get_rust_user_data_dir};
use tnt_platform::frame::RgbFrame;

use crate::image_ops::{blur3, resize_rgb_aa, GridF32, RgbF32};

/// Compact 0-9 binary templates for TNT wind indicator digit matching (exact parity with `vision_templates.py`).
pub const WIND_DIGIT_BITMAPS: [(&str, &[&str]); 10] = [
    (
        "0",
        &[
            "#########",
            "#########",
            "###...###",
            "###...###",
            "####..###",
            "###.#.###",
            "###.#.###",
            "###..####",
            "###..####",
            "###...###",
            "#########",
            "#########",
        ],
    ),
    (
        "1",
        &[
            "####", "####", ".###", ".###", ".###", ".###", ".###", ".###", ".###", ".###",
            ".###", ".###",
        ],
    ),
    (
        "2",
        &[
            "##########",
            "##########",
            "###....###",
            ".......###",
            ".......###",
            "##########",
            "##########",
            "###.......",
            "###.......",
            "###....###",
            "##########",
            "##########",
        ],
    ),
    (
        "3",
        &[
            "##########",
            "##########",
            "###....###",
            ".......###",
            ".......###",
            "..########",
            "..########",
            ".......###",
            ".......###",
            "###....###",
            "##########",
            "##########",
        ],
    ),
    (
        "4",
        &[
            "###....###",
            "###....###",
            "###....###",
            "###....###",
            "###....###",
            "##########",
            "##########",
            ".......###",
            ".......###",
            ".......###",
            ".......###",
            ".......###",
        ],
    ),
    (
        "5",
        &[
            "########..",
            "########..",
            "###.......",
            "###.......",
            "###.......",
            "##########",
            "##########",
            ".......###",
            ".......###",
            "###....###",
            "##########",
            "##########",
        ],
    ),
    (
        "6",
        &[
            "########..",
            "########..",
            "###.......",
            "###.......",
            "###.......",
            "##########",
            "##########",
            "###....###",
            "###....###",
            "###....###",
            "##########",
            "##########",
        ],
    ),
    (
        "7",
        &[
            "##########",
            "##########",
            "......####",
            ".....####.",
            ".....####.",
            "....####..",
            "....###...",
            "...####...",
            "...###....",
            "..####....",
            "..###.....",
            ".####.....",
        ],
    ),
    (
        "8",
        &[
            ".########.",
            ".########.",
            ".###..###.",
            ".###..###.",
            ".###..###.",
            "##########",
            "##########",
            "###....###",
            "###....###",
            "###....###",
            "##########",
            "##########",
        ],
    ),
    (
        "9",
        &[
            "##########",
            "##########",
            "###....###",
            "###....###",
            "###....###",
            "##########",
            "##########",
            ".......###",
            ".......###",
            "###....###",
            "##########",
            "##########",
        ],
    ),
];

/// Pre-grouped zero-mean unit-normalized wind digit templates sharing `(th, tw)`.
#[derive(Debug, Clone)]
pub struct DigitTemplateGroup {
    pub th: usize,
    pub tw: usize,
    pub digits: Vec<char>,
    pub unit_rows: Vec<Vec<f32>>,
    pub tmpl_ars: Vec<f32>,
}

static DIGIT_GROUPS: OnceLock<Vec<DigitTemplateGroup>> = OnceLock::new();

pub fn digit_template_groups() -> &'static [DigitTemplateGroup] {
    DIGIT_GROUPS.get_or_init(|| {
        let mut by_shape: HashMap<(usize, usize), Vec<(char, GridF32)>> = HashMap::new();
        for &(digit_str, rows) in &WIND_DIGIT_BITMAPS {
            let d = digit_str.chars().next().unwrap_or('0');
            let raw_h = rows.len();
            let raw_w = rows[0].len();
            let th = raw_h + 2;
            let tw = raw_w + 2;
            let mut padded = GridF32::zeros(th, tw);
            for (r, line) in rows.iter().enumerate() {
                for (c, ch) in line.chars().enumerate() {
                    if ch == '#' {
                        padded.set(r + 1, c + 1, 1.0);
                    }
                }
            }
            let blurred = blur3(&padded);
            by_shape.entry((th, tw)).or_default().push((d, blurred));
        }

        let mut shape_keys: Vec<(usize, usize)> = by_shape.keys().copied().collect();
        shape_keys.sort();
        let mut groups = Vec::with_capacity(shape_keys.len());
        for (th, tw) in shape_keys {
            let entries = by_shape.remove(&(th, tw)).unwrap_or_default();
            let ar = ((tw - 2) as f32) / ((th - 2).max(1) as f32);
            let mut digits = Vec::with_capacity(entries.len());
            let mut unit_rows = Vec::with_capacity(entries.len());
            let mut tmpl_ars = Vec::with_capacity(entries.len());
            for (d, tmpl) in entries {
                let mean = tmpl.data.iter().sum::<f32>() / (tmpl.data.len() as f32);
                let mut zm: Vec<f32> = tmpl.data.iter().map(|&v| v - mean).collect();
                let norm = zm.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if norm > 1e-6 {
                    for v in &mut zm {
                        *v /= norm;
                    }
                } else {
                    zm.fill(0.0);
                }
                digits.push(d);
                unit_rows.push(zm);
                tmpl_ars.push(ar);
            }
            groups.push(DigitTemplateGroup {
                th,
                tw,
                digits,
                unit_rows,
                tmpl_ars,
            });
        }
        groups
    })
}

static TEMPLATE_CACHE: OnceLock<Mutex<HashMap<String, Arc<RgbFrame>>>> = OnceLock::new();

fn candidate_asset_paths(rel_or_abs: &str) -> Vec<PathBuf> {
    let p = Path::new(rel_or_abs);
    if p.is_absolute() {
        return vec![p.to_path_buf()];
    }
    let mut out = vec![get_rust_user_data_dir().join(rel_or_abs), get_exe_dir().join(rel_or_abs)];
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.join(rel_or_abs));
        if let Some(parent) = cwd.parent() {
            out.push(parent.join(rel_or_abs));
        }
    }
    // Compile-time crate path fallback: `g:\tnt\rust\crates\tnt-vision` -> `g:\tnt\<rel>`
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
    {
        out.push(repo_root.join(rel_or_abs));
    }
    out
}

/// Resolve an asset file read-only across user data, app dir, cwd, and repo root.
pub fn resolve_asset_path(rel_or_abs: &str) -> Option<PathBuf> {
    if rel_or_abs.is_empty() {
        return None;
    }
    candidate_asset_paths(rel_or_abs)
        .into_iter()
        .find(|p| p.is_file())
}

/// Load an RGB888 `Arc<RgbFrame>` template PNG from disk with global zero-copy in-memory caching.
pub fn load_template_arc(rel_or_abs: &str) -> Option<Arc<RgbFrame>> {
    if rel_or_abs.is_empty() {
        return None;
    }
    let cache = TEMPLATE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(found) = guard.get(rel_or_abs) {
            return Some(Arc::clone(found));
        }
    }
    let path = resolve_asset_path(rel_or_abs)?;
    let img = image::open(&path).ok()?.to_rgb8();
    let frame = Arc::new(RgbFrame::new(img.width(), img.height(), img.into_raw())?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(rel_or_abs.to_string(), Arc::clone(&frame));
    }
    Some(frame)
}

/// Load an RGB888 `RgbFrame` template PNG from disk with global in-memory caching.
pub fn load_template_rgb(rel_or_abs: &str) -> Option<RgbFrame> {
    load_template_arc(rel_or_abs).map(|a| (*a).clone())
}

fn next_fast_fft_len(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut best = n * 2;
    let mut p5 = 1usize;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let rem = n.div_ceil(p35);
            let p2 = rem.next_power_of_two();
            let cand = p35 * p2;
            if cand < best {
                best = cand;
            }
            p35 *= 3;
        }
        p5 *= 5;
    }
    best
}

struct FftWorkspace {
    planner: FftPlanner<f32>,
    acc_spec: Vec<Complex<f32>>,
    work: Vec<Complex<f32>>,
    transposed: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl FftWorkspace {
    fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            acc_spec: Vec::new(),
            work: Vec::new(),
            transposed: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

thread_local! {
    static FFT_WS: RefCell<FftWorkspace> = RefCell::new(FftWorkspace::new());
}

/// Cache-friendly 16×16 tiled matrix transpose eliminating power-of-2 stride L1 thrashing.
#[inline]
fn transpose_tiled(src: &[Complex<f32>], dst: &mut [Complex<f32>], rows: usize, cols: usize) {
    const TILE: usize = 16;
    let mut r0 = 0usize;
    while r0 < rows {
        let r1 = (r0 + TILE).min(rows);
        let mut c0 = 0usize;
        while c0 < cols {
            let c1 = (c0 + TILE).min(cols);
            for r in r0..r1 {
                let src_row = r * cols;
                for c in c0..c1 {
                    dst[c * rows + r] = src[src_row + c];
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

fn fft2d_inplace_f32(
    buf: &mut [Complex<f32>],
    transposed: &mut Vec<Complex<f32>>,
    scratch: &mut Vec<Complex<f32>>,
    rows: usize,
    cols: usize,
    inverse: bool,
    planner: &mut FftPlanner<f32>,
) {
    let row_fft = if inverse {
        planner.plan_fft_inverse(cols)
    } else {
        planner.plan_fft_forward(cols)
    };
    let col_fft = if inverse {
        planner.plan_fft_inverse(rows)
    } else {
        planner.plan_fft_forward(rows)
    };

    let need_scratch = row_fft
        .get_inplace_scratch_len()
        .max(col_fft.get_inplace_scratch_len());
    if scratch.len() < need_scratch {
        scratch.resize(need_scratch, Complex::new(0.0, 0.0));
    }

    for r in 0..rows {
        row_fft.process_with_scratch(&mut buf[r * cols..(r + 1) * cols], scratch);
    }

    let total = rows * cols;
    if transposed.len() < total {
        transposed.resize(total, Complex::new(0.0, 0.0));
    }
    transpose_tiled(buf, &mut transposed[..total], rows, cols);

    for c in 0..cols {
        col_fft.process_with_scratch(&mut transposed[c * rows..(c + 1) * rows], scratch);
    }

    transpose_tiled(&transposed[..total], buf, cols, rows);

    if inverse {
        let inv_n = 1.0f32 / (total as f32);
        for v in buf.iter_mut() {
            v.re *= inv_n;
            v.im *= inv_n;
        }
    }
}

/// Exact resolution-adaptive multi-channel Normalized Cross-Correlation (`NCC`) via
/// cached `f32` packed-real 2D FFT (4 FFTs total vs 7) + tiled transpose + `f64` 2D integral image.
///
/// Returns `(center_rx, center_ry, ncc_score)` matching `loadout_inspector.match_template_ncc`.
pub fn match_template_ncc(
    frame: &RgbFrame,
    tpl_u8: &RgbFrame,
    roi_norm: Option<[f64; 4]>,
    ref_height: u32,
) -> Option<(f64, f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || tpl_u8.width == 0 || tpl_u8.height == 0 {
        return None;
    }

    let scale = h as f64 / (ref_height.max(1) as f64);
    let tpl_owned: Option<RgbFrame> = if (scale - 1.0).abs() > 0.03 {
        let tw = ((tpl_u8.width as f64 * scale).round() as usize).max(6);
        let th = ((tpl_u8.height as f64 * scale).round() as usize).max(6);
        let tpl_f = RgbF32::from_u8_frame(tpl_u8);
        Some(resize_rgb_aa(&tpl_f, th, tw).to_u8_frame())
    } else {
        None
    };
    let tpl: &RgbFrame = tpl_owned.as_ref().unwrap_or(tpl_u8);

    let th = tpl.height as usize;
    let tw = tpl.width as usize;
    let (x1, y1, x2, y2) = if let Some(roi) = roi_norm {
        (
            ((roi[0] * w as f64).round().max(0.0) as usize).min(w),
            ((roi[1] * h as f64).round().max(0.0) as usize).min(h),
            ((roi[2] * w as f64).round().max(0.0) as usize).min(w),
            ((roi[3] * h as f64).round().max(0.0) as usize).min(h),
        )
    } else {
        (0, 0, w, h)
    };
    if y2 <= y1 || x2 <= x1 {
        return None;
    }
    let sh = y2 - y1;
    let sw = x2 - x1;
    if sh < th || sw < tw {
        return None;
    }

    let n_elem = (th * tw * 3) as f64;
    let t_mean = tpl.data.iter().map(|&b| b as f64).sum::<f64>() / n_elem;
    let mut t_norm_sq = 0.0f64;
    let t_zm: Vec<f32> = tpl
        .data
        .iter()
        .map(|&b| {
            let v = (b as f64) - t_mean;
            t_norm_sq += v * v;
            v as f32
        })
        .collect();
    let t_norm = t_norm_sq.sqrt();
    if t_norm < 1e-3 {
        return Some((
            round4((x1 as f64 + tw as f64 * 0.5) / w as f64),
            round4((y1 as f64 + th as f64 * 0.5) / h as f64),
            0.0,
        ));
    }

    let oh = sh - th + 1;
    let ow = sw - tw + 1;

    // Exact denominator via f64 2D integral images
    let ii_w = sw + 1;
    let mut ii_s = vec![0.0f64; (sh + 1) * ii_w];
    let mut ii_sq = vec![0.0f64; (sh + 1) * ii_w];
    for ry in 0..sh {
        let mut row_s = 0.0f64;
        let mut row_sq = 0.0f64;
        let src_base = (y1 + ry) * w + x1;
        for rx in 0..sw {
            let idx = (src_base + rx) * 3;
            let r = frame.data[idx] as f64;
            let g = frame.data[idx + 1] as f64;
            let b = frame.data[idx + 2] as f64;
            row_s += r + g + b;
            row_sq += r * r + g * g + b * b;
            let cur = (ry + 1) * ii_w + (rx + 1);
            let above = ry * ii_w + (rx + 1);
            ii_s[cur] = ii_s[above] + row_s;
            ii_sq[cur] = ii_sq[above] + row_sq;
        }
    }

    let min_var_sum = 25.0 * n_elem;
    let mut best_sc = f64::NEG_INFINITY;
    let mut best_y = 0usize;
    let mut best_x = 0usize;
    let mut any_valid = false;

    // Fast spatial direct correlation when the search window is tiny (avoids FFT setup entirely).
    let spatial_ops = oh.saturating_mul(ow).saturating_mul(th).saturating_mul(tw);
    if spatial_ops <= 360_000 {
        let tw3 = tw * 3;
        for oy in 0..oh {
            for ox in 0..ow {
                let win_sum = ii_s[(oy + th) * ii_w + (ox + tw)]
                    - ii_s[oy * ii_w + (ox + tw)]
                    - ii_s[(oy + th) * ii_w + ox]
                    + ii_s[oy * ii_w + ox];
                let win_sq = ii_sq[(oy + th) * ii_w + (ox + tw)]
                    - ii_sq[oy * ii_w + (ox + tw)]
                    - ii_sq[(oy + th) * ii_w + ox]
                    + ii_sq[oy * ii_w + ox];
                let w_var = win_sq - (win_sum * win_sum) / n_elem;
                if w_var < min_var_sum {
                    continue;
                }
                any_valid = true;
                let mut acc = 0.0f32;
                for ty in 0..th {
                    let s_off = ((y1 + oy + ty) * w + (x1 + ox)) * 3;
                    let t_off = ty * tw3;
                    let s_slice = &frame.data[s_off..s_off + tw3];
                    let t_slice = &t_zm[t_off..t_off + tw3];
                    for k in 0..tw3 {
                        acc += (s_slice[k] as f32 - 128.0) * t_slice[k];
                    }
                }
                let sc = (acc as f64) / (w_var.sqrt() * t_norm);
                if sc > best_sc {
                    best_sc = sc;
                    best_y = oy;
                    best_x = ox;
                }
            }
        }
    } else {
        // Exact numerator via packed-real f32 2D FFT (packs sub + i*tpl_flipped into 1 FFT per channel!)
        // Because sum(t_zm) == 0, centering sub by -128.0 is mathematically invariant and eliminates DC error.
        let fh = next_fast_fft_len(sh);
        let fw = next_fast_fft_len(sw);
        let n_fft = fh * fw;

        FFT_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            let FftWorkspace {
                planner,
                acc_spec,
                work,
                transposed,
                scratch,
            } = &mut *ws;

            acc_spec.clear();
            acc_spec.resize(n_fft, Complex::new(0.0, 0.0));
            work.resize(n_fft, Complex::new(0.0, 0.0));

            for ch in 0..3 {
                work[..n_fft].fill(Complex::new(0.0, 0.0));
                for ry in 0..sh {
                    let src_row = (y1 + ry) * w + x1;
                    let dst_row = ry * fw;
                    for rx in 0..sw {
                        work[dst_row + rx].re = frame.data[(src_row + rx) * 3 + ch] as f32 - 128.0;
                    }
                }
                for ty in 0..th {
                    let dst_row = (th - 1 - ty) * fw;
                    let t_row = ty * tw;
                    for tx in 0..tw {
                        work[dst_row + (tw - 1 - tx)].im = t_zm[(t_row + tx) * 3 + ch];
                    }
                }

                fft2d_inplace_f32(&mut work[..n_fft], transposed, scratch, fh, fw, false, planner);

                // Exact identity: if Z = A + i*B (A, B real), then
                // F[A](u,v) * F[B](u,v) = -0.25i * (Z1^2 - Z2^2), where Z2 = conj(F[Z](-u mod H, -v mod W)).
                for u in 0..fh {
                    let u_neg = if u == 0 { 0 } else { fh - u };
                    let row_u = u * fw;
                    let row_un = u_neg * fw;
                    for v in 0..fw {
                        let v_neg = if v == 0 { 0 } else { fw - v };
                        let z1 = work[row_u + v];
                        let z2 = work[row_un + v_neg].conj();
                        let d = z1 * z1 - z2 * z2;
                        // -0.25i * (re + i*im) = 0.25 * im - 0.25i * re
                        acc_spec[row_u + v].re += 0.25 * d.im;
                        acc_spec[row_u + v].im -= 0.25 * d.re;
                    }
                }
            }

            fft2d_inplace_f32(&mut acc_spec[..n_fft], transposed, scratch, fh, fw, true, planner);

            for oy in 0..oh {
                let conv_row = (oy + th - 1) * fw;
                for ox in 0..ow {
                    let win_sum = ii_s[(oy + th) * ii_w + (ox + tw)]
                        - ii_s[oy * ii_w + (ox + tw)]
                        - ii_s[(oy + th) * ii_w + ox]
                        + ii_s[oy * ii_w + ox];
                    let win_sq = ii_sq[(oy + th) * ii_w + (ox + tw)]
                        - ii_sq[oy * ii_w + (ox + tw)]
                        - ii_sq[(oy + th) * ii_w + ox]
                        + ii_sq[oy * ii_w + ox];
                    let w_var = win_sq - (win_sum * win_sum) / n_elem;
                    if w_var < min_var_sum {
                        continue;
                    }
                    any_valid = true;
                    let num = acc_spec[conv_row + (ox + tw - 1)].re as f64;
                    let sc = num / (w_var.sqrt() * t_norm);
                    if sc > best_sc {
                        best_sc = sc;
                        best_y = oy;
                        best_x = ox;
                    }
                }
            }
        });
    }

    if !any_valid {
        return Some((
            round4((x1 as f64 + tw as f64 * 0.5) / w as f64),
            round4((y1 as f64 + th as f64 * 0.5) / h as f64),
            0.0,
        ));
    }

    let cx_norm = (x1 as f64 + best_x as f64 + tw as f64 * 0.5) / w as f64;
    let cy_norm = (y1 as f64 + best_y as f64 + th as f64 * 0.5) / h as f64;
    Some((round4(cx_norm), round4(cy_norm), round4(best_sc)))
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}
