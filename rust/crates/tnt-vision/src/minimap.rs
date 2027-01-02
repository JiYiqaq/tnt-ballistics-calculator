//! Minimap viewport box detection (6-color rainbow), bezel bounds, circular player dot detection,
//! border-merged dot rescue, classic + ONNX hybrid terrain/ceiling masks, trajectory obstruction,
//! tiered shot recommendation, and cross-frame `MinimapTerrainCache`.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tnt_core::physics::{
    sample_trajectory, solve_angle_for_target_force, solve_force_for_angle, PhysicsParams,
    ShotSolution,
};

use crate::image_ops::{
    connected_components, dilate_sep, erode_sep, max3, median_f32, median_f64, percentile_f32,
    rgb_to_hsv, rgb_to_sv, strip_large_blobs, GridF32, Mask2D, RgbF32,
};
use crate::minimap_seg::predict_minimap_probs;
use crate::pipeline::FrameDetection;

/// Canonical analysis height for DPI-invariant dot & terrain kernels.
pub const CANON_MM_H: usize = 198;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotCandidate {
    pub x: f64,
    pub y: f64,
    pub score: f64,
    pub ring_ratio: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObstructionResult {
    pub blocked: bool,
    pub hit_point: Option<(f64, f64)>,
    pub hit_progress: f64,
    pub solid_distance_units: f64,
    pub out_of_bounds: bool,
    pub ceiling_blocked: bool,
    pub minimap_points: Vec<(f64, f64)>,
    pub first_segment_units: f64,
    pub max_segment_units: f64,
    pub segment_count: usize,
    pub first_hit_dist_units: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierRecommendation {
    pub tier_name: String,
    pub solution: ShotSolution,
    pub obstruction: ObstructionResult,
    pub is_dig_fallback: bool,
    pub out_of_sector: bool,
}

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

fn detect_colored_box(
    ch: &GridF32,
    valid: &Mask2D,
    ridge_thresh: f32,
    min_cov: f64,
    min_s0: f64,
    min_s1: f64,
    allow_occluded: bool,
) -> Option<([f64; 4], f64)> {
    let h = ch.height;
    let w = ch.width;
    let pad = (w / 85).clamp(2, 4);
    if h <= 2 * pad || w <= 2 * pad {
        return None;
    }

    let mut v_ridge = GridF32::zeros(h, w);
    let mut h_ridge = GridF32::zeros(h, w);
    let mut vm = Mask2D::zeros(h, w);
    let mut hm = Mask2D::zeros(h, w);
    let mut vm_cnt = 0usize;
    let mut hm_cnt = 0usize;

    for y in 0..h {
        for x in 0..w {
            let c = ch.get(y, x);
            let vr = if x >= pad && x + pad < w {
                (c - 0.5 * (ch.get(y, x - pad) + ch.get(y, x + pad))).max(0.0)
            } else if x < pad {
                (c - ch.get(y, x + pad)).max(0.0)
            } else {
                (c - ch.get(y, x - pad)).max(0.0)
            };
            let hr = if y >= pad && y + pad < h {
                (c - 0.5 * (ch.get(y - pad, x) + ch.get(y + pad, x))).max(0.0)
            } else if y < pad {
                (c - ch.get(y + pad, x)).max(0.0)
            } else {
                (c - ch.get(y - pad, x)).max(0.0)
            };
            v_ridge.set(y, x, vr);
            h_ridge.set(y, x, hr);
            if valid.get(y, x) {
                if vr > ridge_thresh {
                    vm.set(y, x, true);
                    vm_cnt += 1;
                }
                if hr > ridge_thresh {
                    hm.set(y, x, true);
                    hm_cnt += 1;
                }
            }
        }
    }

    if vm_cnt < 24 || hm_cnt < 24 {
        return None;
    }

    let mut raw_col = vec![0.0f32; w];
    let mut raw_row = vec![0.0f32; h];
    for (y, row_acc) in raw_row.iter_mut().enumerate().take(h) {
        for (x, col_acc) in raw_col.iter_mut().enumerate().take(w) {
            if vm.get(y, x) {
                *col_acc += 1.0;
            }
            if hm.get(y, x) {
                *row_acc += 1.0;
            }
        }
    }
    let smooth3 = |src: &[f32]| -> Vec<f32> {
        let n = src.len();
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let mut s = src[i];
            if i > 0 {
                s += src[i - 1];
            }
            if i + 1 < n {
                s += src[i + 1];
            }
            out[i] = s;
        }
        out
    };
    let col_s = smooth3(&raw_col);
    let row_s = smooth3(&raw_row);

    let top_peaks = |scores: &[f32], min_val: f32, min_dist: usize| -> Vec<(f64, f64)> {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mut peaks: Vec<(f64, f64)> = Vec::new();
        for idx in order {
            if scores[idx] < min_val {
                break;
            }
            if peaks
                .iter()
                .all(|p| ((idx as f64) - p.0).abs() >= min_dist as f64)
            {
                let lo = idx.saturating_sub(2);
                let hi = (idx + 3).min(scores.len());
                let mut wsum = 0.0f64;
                let mut psum = 0.0f64;
                for (k, &sv) in scores[lo..hi].iter().enumerate() {
                    let wf = sv as f64;
                    wsum += wf;
                    psum += ((lo + k) as f64) * wf;
                }
                let pos = psum / wsum.max(1e-6);
                peaks.push((pos, scores[idx] as f64));
            }
            if peaks.len() >= 12 {
                break;
            }
        }
        peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
        peaks
    };

    let vl = top_peaks(&col_s, (h as f32 * 0.09).max(8.0), (w / 45).max(5));
    let mut hl = top_peaks(&row_s, (w as f32 * 0.09).max(12.0), (h / 35).max(5));
    let mut synth_h_ys: HashSet<usize> = HashSet::new();

    if allow_occluded && vl.len() >= 2 && !hl.is_empty() {
        if !hl.iter().any(|p| p.0 <= 10.0) {
            let has_top_v = vl.iter().any(|p| {
                let cx = p.0.round() as usize;
                let c0 = cx.saturating_sub(2);
                let c1 = (cx + 3).min(w);
                (0..10.min(h)).any(|y| (c0..c1).any(|x| vm.get(y, x)))
            });
            if has_top_v {
                hl.insert(0, (4.0, 0.0));
                synth_h_ys.insert(4);
            }
        }
        if !hl.iter().any(|p| p.0 >= (h as f64) - 11.0) {
            let has_bot_v = vl.iter().any(|p| {
                let cx = p.0.round() as usize;
                let c0 = cx.saturating_sub(2);
                let c1 = (cx + 3).min(w);
                (h.saturating_sub(10)..h).any(|y| (c0..c1).any(|x| vm.get(y, x)))
            });
            if has_bot_v {
                let sy_bot = h - 4;
                hl.push((sy_bot as f64, 0.0));
                synth_h_ys.insert(sy_bot);
            }
        }
    }

    if vl.len() < 2 || hl.len() < 2 {
        return None;
    }

    let v_xs: Vec<usize> = vl.iter().map(|p| (p.0.round() as usize).min(w - 1)).collect();
    let h_ys: Vec<usize> = hl.iter().map(|p| (p.0.round() as usize).min(h - 1)).collect();

    let mut v_cs = Vec::with_capacity(v_xs.len());
    let mut v_rcs = Vec::with_capacity(v_xs.len());
    for &ix in &v_xs {
        let c0 = ix.saturating_sub(2);
        let c1 = (ix + 3).min(w);
        let mut cs = vec![0i32; h + 1];
        let mut rcs = vec![0.0f64; h + 1];
        for y in 0..h {
            let mut any_v = false;
            let mut mx_r = 0.0f32;
            for x in c0..c1 {
                if vm.get(y, x) {
                    any_v = true;
                }
                mx_r = mx_r.max(v_ridge.get(y, x));
            }
            cs[y + 1] = cs[y] + i32::from(any_v);
            rcs[y + 1] = rcs[y] + mx_r as f64;
        }
        v_cs.push(cs);
        v_rcs.push(rcs);
    }

    let mut h_cs = Vec::with_capacity(h_ys.len());
    let mut h_rcs = Vec::with_capacity(h_ys.len());
    for &iy in &h_ys {
        let r0 = iy.saturating_sub(2);
        let r1 = (iy + 3).min(h);
        let mut cs = vec![0i32; w + 1];
        let mut rcs = vec![0.0f64; w + 1];
        for x in 0..w {
            let mut any_h = false;
            let mut mx_r = 0.0f32;
            for y in r0..r1 {
                if hm.get(y, x) {
                    any_h = true;
                }
                mx_r = mx_r.max(h_ridge.get(y, x));
            }
            cs[x + 1] = cs[x] + i32::from(any_h);
            rcs[x + 1] = rcs[x] + mx_r as f64;
        }
        h_cs.push(cs);
        h_rcs.push(rcs);
    }

    // Lazy 2D prefix sum of `ch`
    let mut ch_int: Option<Vec<f64>> = None;
    let mut best_rect: Option<[f64; 4]> = None;
    let mut best_sc = -1.0f64;

    for i in 0..vl.len() {
        let x1 = vl[i].0;
        let ix1 = v_xs[i];
        for j in (i + 1)..vl.len() {
            let x2 = vl[j].0;
            let bw = x2 - x1;
            if !(w as f64 * 0.21..=w as f64 * 0.94).contains(&bw) {
                continue;
            }
            let ix2 = v_xs[j];
            let dx_len = (ix2.saturating_sub(ix1) + 1).max(1) as f64;
            for a in 0..hl.len() {
                let y1 = hl[a].0;
                let iy1 = h_ys[a];
                for c in (a + 1)..hl.len() {
                    let y2 = hl[c].0;
                    let bh = y2 - y1;
                    if bh < h as f64 * 0.10 {
                        continue;
                    }
                    let ar = bw / bh;
                    if !(1.10..=2.45).contains(&ar) {
                        continue;
                    }
                    let iy2 = h_ys[c];
                    let dy_len = (iy2.saturating_sub(iy1) + 1).max(1) as f64;
                    let top = (h_cs[a][ix2 + 1] - h_cs[a][ix1]) as f64 / dx_len;
                    let bot = (h_cs[c][ix2 + 1] - h_cs[c][ix1]) as f64 / dx_len;
                    let lft = (v_cs[i][iy2 + 1] - v_cs[i][iy1]) as f64 / dy_len;
                    let rgt = (v_cs[j][iy2 + 1] - v_cs[j][iy1]) as f64 / dy_len;
                    let is_synth_top = synth_h_ys.contains(&iy1);
                    let is_synth_bot = synth_h_ys.contains(&iy2);
                    if is_synth_top && is_synth_bot {
                        continue;
                    }
                    if is_synth_top || is_synth_bot {
                        let real3 = if is_synth_top {
                            [bot, lft, rgt]
                        } else {
                            [top, lft, rgt]
                        };
                        let mn3 = real3[0].min(real3[1]).min(real3[2]);
                        let avg3 = (real3[0] + real3[1] + real3[2]) / 3.0;
                        if mn3 < 0.72 || avg3 < 0.80 || !(1.35..=2.15).contains(&ar) {
                            continue;
                        }
                        let h_part = if is_synth_top {
                            (h_rcs[c][ix2 + 1] - h_rcs[c][ix1]) / dx_len
                        } else {
                            (h_rcs[a][ix2 + 1] - h_rcs[a][ix1]) / dx_len
                        };
                        let mean_r3 = (h_part
                            + (v_rcs[i][iy2 + 1] - v_rcs[i][iy1]) / dy_len
                            + (v_rcs[j][iy2 + 1] - v_rcs[j][iy1]) / dy_len)
                            / 3.0;
                        let sc = 0.88 * avg3 + 0.45 * (mean_r3 * 3.0).min(1.0);
                        if sc > best_sc {
                            best_sc = sc;
                            best_rect = Some([x1, y1, x2, y2]);
                        }
                        continue;
                    }

                    let cov = 0.25 * (top + bot + lft + rgt);
                    if cov < min_cov - 0.04 {
                        continue;
                    }
                    let mut sides = [top, bot, lft, rgt];
                    sides.sort_by(|u, v| u.total_cmp(v));
                    if sides[1] < min_s1 - 0.04 {
                        continue;
                    }

                    let in_y1 = (iy1 + 3).min(h - 1);
                    let in_y2 = iy2.saturating_sub(2).max(iy1 + 4).min(h);
                    let in_x1 = (ix1 + 3).min(w - 1);
                    let in_x2 = ix2.saturating_sub(2).max(ix1 + 4).min(w);
                    let in_val = if in_y2 > in_y1 && in_x2 > in_x1 {
                        let ii = ch_int.get_or_insert_with(|| {
                            let iw = w + 1;
                            let mut sat = vec![0.0f64; (h + 1) * iw];
                            for y in 0..h {
                                let mut rs = 0.0f64;
                                for x in 0..w {
                                    rs += ch.get(y, x) as f64;
                                    sat[(y + 1) * iw + (x + 1)] = sat[y * iw + (x + 1)] + rs;
                                }
                            }
                            sat
                        });
                        let iw = w + 1;
                        let sum = ii[in_y2 * iw + in_x2]
                            - ii[in_y1 * iw + in_x2]
                            - ii[in_y2 * iw + in_x1]
                            + ii[in_y1 * iw + in_x1];
                        sum / ((in_y2 - in_y1) * (in_x2 - in_x1)) as f64
                    } else {
                        0.0
                    };

                    let strong_4 = sides[0] > min_s0 && sides[1] > min_s1 && cov > min_cov;
                    let occluded_1 = allow_occluded
                        && sides[0] > 0.06
                        && sides[1] > min_s1 - 0.04
                        && sides[2] > 0.50
                        && cov > min_cov - 0.04
                        && in_val > 0.020;
                    if !(strong_4 || occluded_1) {
                        continue;
                    }
                    let mean_r = 0.25
                        * ((h_rcs[a][ix2 + 1] - h_rcs[a][ix1]) / dx_len
                            + (h_rcs[c][ix2 + 1] - h_rcs[c][ix1]) / dx_len
                            + (v_rcs[i][iy2 + 1] - v_rcs[i][iy1]) / dy_len
                            + (v_rcs[j][iy2 + 1] - v_rcs[j][iy1]) / dy_len);
                    let mut sc = cov
                        + 0.50 * (mean_r * 3.0).min(1.0)
                        + 0.08 * (in_val * 4.0).clamp(0.0, 1.0);
                    let touches_tb = y1 <= 8.0 || y2 >= (h as f64) - 8.0;
                    let touches_lr = x1 <= 8.0 || x2 >= (w as f64) - 8.0;
                    if !touches_tb && ar > 2.08 {
                        sc -= 0.24 * ((ar - 2.08) / 0.35).min(1.0);
                    }
                    if !touches_lr && ar < 1.32 {
                        sc -= 0.24 * ((1.32 - ar) / 0.22).min(1.0);
                    }
                    if sc > best_sc {
                        best_sc = sc;
                        best_rect = Some([x1, y1, x2, y2]);
                    }
                }
            }
        }
    }

    best_rect.map(|r| (r, best_sc))
}

/// Detect the 1-screen viewport box on the minimap across ALL rainbow border hues.
pub fn detect_viewport_box(
    mm_rgb: &RgbF32,
    hint_color: Option<&str>,
) -> (Option<[f64; 4]>, Option<String>) {
    let h = mm_rgb.height;
    let w = mm_rgb.width;
    if h < 30 || w < 40 {
        return (None, None);
    }

    let build_ch_valid = |f: fn(f32, f32, f32) -> (f32, bool)| -> (GridF32, Mask2D, usize) {
        let mut ch = Vec::with_capacity(h * w);
        let mut vm = vec![0u8; h * w];
        let mut cnt = 0usize;
        for (idx, px) in mm_rgb.data.as_chunks::<3>().0.iter().enumerate() {
            let (cv, ok) = f(px[0], px[1], px[2]);
            ch.push(cv);
            if ok {
                vm[idx] = 1;
                cnt += 1;
            }
        }
        (
            GridF32::new(h, w, ch),
            Mask2D {
                height: h,
                width: w,
                data: vm,
            },
            cnt,
        )
    };

    let mut cands: Vec<(f64, [f64; 4], &'static str)> = Vec::new();
    let mut tried: HashSet<&'static str> = HashSet::new();

    let try_color = |name: &'static str,
                     f: fn(f32, f32, f32) -> (f32, bool),
                     ridge_thresh: f32,
                     min_cov: f64,
                     min_s0: f64,
                     min_s1: f64,
                     bias: f64,
                     cands: &mut Vec<(f64, [f64; 4], &'static str)>|
     -> Option<([f64; 4], String)> {
        let (ch, valid, cnt) = build_ch_valid(f);
        if cnt < 60 {
            return None;
        }
        if let Some((rect, sc)) =
            detect_colored_box(&ch, &valid, ridge_thresh, min_cov, min_s0, min_s1, true)
        {
            cands.push((sc + bias, rect, name));
            let r_ar = (rect[2] - rect[0]) / (rect[3] - rect[1]).max(1.0);
            if sc >= 1.28 && (1.32..=2.05).contains(&r_ar) {
                return Some((rect, name.to_string()));
            }
        }
        None
    };

    let mut run_primary = |name: &'static str,
                           cands: &mut Vec<(f64, [f64; 4], &'static str)>|
     -> Option<([f64; 4], String)> {
        if !tried.insert(name) {
            return None;
        }
        match name {
            "green" => try_color(
                "green",
                |r, g, b| (g - 0.5 * (r + b), g >= 0.62 && (g - b) >= 0.14 && (g - r) >= 0.08),
                0.068,
                0.50,
                0.18,
                0.36,
                0.04,
                cands,
            ),
            "yellow" => try_color(
                "yellow",
                |r, g, b| {
                    let rg = r.min(g);
                    (rg - b, r >= 0.78 && g >= 0.72 && (rg - b) >= 0.34)
                },
                0.10,
                0.52,
                0.20,
                0.38,
                0.03,
                cands,
            ),
            "cyan" => try_color(
                "cyan",
                |r, g, b| {
                    let gb = g.min(b);
                    (gb - r, g >= 0.72 && b >= 0.75 && (gb - r) >= 0.26)
                },
                0.09,
                0.52,
                0.20,
                0.38,
                0.02,
                cands,
            ),
            "orange" => try_color(
                "orange",
                |r, g, b| {
                    (
                        0.65 * r + 0.35 * g - b,
                        r >= 0.74
                            && (0.20..=0.82).contains(&g)
                            && b <= 0.56
                            && (r - g) >= 0.14
                            && (r - b) >= 0.28,
                    )
                },
                0.09,
                0.52,
                0.20,
                0.38,
                0.0,
                cands,
            ),
            "red" => {
                let (ch, valid, cnt) = build_ch_valid(|r, g, b| {
                    (
                        r - 0.5 * (g + b),
                        r >= 0.56 && g <= 0.42 && b <= 0.42 && (r - g.max(b)) >= 0.24,
                    )
                });
                if cnt >= 60 {
                    if let Some((r_rect, r_sc)) =
                        detect_colored_box(&ch, &valid, 0.075, 0.46, 0.18, 0.36, true)
                    {
                        let r_bw = r_rect[2] - r_rect[0];
                        let r_bh = r_rect[3] - r_rect[1];
                        let r_asp = r_bw / r_bh.max(1.0);
                        let touches_tb = r_rect[1] <= 8.0 || r_rect[3] >= (h as f64) - 8.0;
                        if touches_tb || ((1.25..=2.10).contains(&r_asp) && r_bh >= 42.0) {
                            cands.push((r_sc + 0.01, r_rect, "red"));
                            if r_sc >= 1.28 {
                                return Some((r_rect, "red".to_string()));
                            }
                        }
                    }
                }
                None
            }
            "magenta" => try_color(
                "magenta",
                |r, g, b| {
                    let m = 0.5 * (r + b) - g;
                    (m, m >= 0.040 && (r - g) >= 0.025 && (b - g) >= 0.025)
                },
                0.048,
                0.42,
                0.14,
                0.30,
                0.0,
                cands,
            ),
            _ => None,
        }
    };

    const PRIMARY_ORDER: [&str; 6] = ["green", "yellow", "cyan", "orange", "red", "magenta"];
    if let Some(hc) = hint_color {
        if let Some(&canon) = PRIMARY_ORDER.iter().find(|&&c| c == hc) {
            if let Some((r, c)) = run_primary(canon, &mut cands) {
                return (Some(r), Some(c));
            }
        }
    }
    for &col in &PRIMARY_ORDER {
        if let Some((r, c)) = run_primary(col, &mut cands) {
            return (Some(r), Some(c));
        }
    }

    let run_fallbacks = cands.is_empty()
        || cands.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max) < 1.18
        || cands
            .iter()
            .map(|c| c.1[2] - c.1[0])
            .fold(f64::NEG_INFINITY, f64::max)
            < w as f64 * 0.26;
    if run_fallbacks {
        let _ = try_color(
            "green",
            |r, g, b| (g - 0.5 * (r + b), g >= 0.26 && (g - b) >= 0.12 && (g - r) >= 0.10),
            0.060,
            0.45,
            0.16,
            0.32,
            0.02,
            &mut cands,
        );
        let _ = try_color(
            "yellow",
            |r, g, b| {
                let rg = r.min(g);
                (
                    rg - b,
                    r >= 0.52 && g >= 0.50 && (rg - b) >= 0.16 && (r - b) >= 0.18,
                )
            },
            0.065,
            0.45,
            0.16,
            0.32,
            0.02,
            &mut cands,
        );
        let _ = try_color(
            "orange",
            |r, g, b| {
                (
                    0.65 * r + 0.35 * g - b,
                    r >= 0.66
                        && (0.35..=0.80).contains(&g)
                        && b <= 0.68
                        && (r - b) >= 0.14
                        && (r - g) >= 0.06,
                )
            },
            0.055,
            0.45,
            0.16,
            0.32,
            0.0,
            &mut cands,
        );
        let _ = try_color(
            "cyan",
            |r, g, b| {
                let gb = g.min(b);
                (gb - r, g >= 0.72 && b >= 0.65 && (gb - r) >= 0.16)
            },
            0.065,
            0.44,
            0.16,
            0.32,
            0.0,
            &mut cands,
        );
        let _ = try_color(
            "yellow",
            |r, g, b| {
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                let rg_max = r.max(g);
                (
                    lum,
                    rg_max >= 0.74 && g >= 0.68 && b >= 0.50 && (rg_max - b) >= 0.08,
                )
            },
            0.072,
            0.48,
            0.16,
            0.34,
            -0.06,
            &mut cands,
        );
        let _ = try_color(
            "cyan",
            |r, g, b| {
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                (lum, g >= 0.68 && b >= 0.55 && (g - r) >= 0.06)
            },
            0.070,
            0.46,
            0.16,
            0.32,
            -0.08,
            &mut cands,
        );
        let _ = try_color(
            "orange",
            |r, g, b| {
                (
                    0.70 * r + 0.30 * g - 0.35 * b,
                    r >= 0.65
                        && (0.46..=0.76).contains(&g)
                        && (0.38..=0.70).contains(&b)
                        && (r - g) >= 0.055
                        && (r - b) >= 0.055,
                )
            },
            0.065,
            0.48,
            0.16,
            0.34,
            -0.04,
            &mut cands,
        );
    }

    cands
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, rect, col)| (Some(rect), Some(col.to_string())))
        .unwrap_or((None, None))
}

/// Locate inner minimap frame `(x1, y1, x2, y2)` inside `mm_rgb` AND return `bezel_quality` in `[0, 1]`.
pub fn detect_minimap_bounds_ex(
    mm_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
) -> ((usize, usize, usize, usize), f64) {
    let h = mm_rgb.height;
    let w = mm_rgb.width;
    if h < 10 || w < 10 {
        return ((0, 0, w.saturating_sub(1), h.saturating_sub(1)), 0.0);
    }
    let v = max3(mm_rgb);
    let [bx1, _by1, bx2, by2] = box_rect.unwrap_or([0.0; 4]);
    let has_box = box_rect.is_some();

    // 1. Left bezel / pillarbox strip
    let mut x1 = 2usize;
    let left_lim = ((w as f64 * 0.22) as usize).max(8).min(w);
    let mut chs = [Vec::new(), Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..3.min(w) {
            let p = mm_rgb.pixel(y, x);
            chs[0].push(p[0]);
            chs[1].push(p[1]);
            chs[2].push(p[2]);
        }
    }
    let ref_bar = [median_f32(&chs[0]), median_f32(&chs[1]), median_f32(&chs[2])];
    let mut has_left_bar = false;
    if ref_bar[0].max(ref_bar[1]).max(ref_bar[2]) < 0.38 {
        let mut col_same = vec![0.0f64; left_lim];
        for (x, cs) in col_same.iter_mut().enumerate() {
            let mut cnt = 0usize;
            for y in 0..h {
                let p = mm_rgb.pixel(y, x);
                let d = (p[0] - ref_bar[0])
                    .abs()
                    .max((p[1] - ref_bar[1]).abs())
                    .max((p[2] - ref_bar[2]).abs());
                if d < 0.09 {
                    cnt += 1;
                }
            }
            *cs = cnt as f64 / h as f64;
        }
        if col_same[0] > 0.80 {
            if let Some(nb) = col_same.iter().position(|&c| c < 0.65) {
                if nb >= 4 && nb <= left_lim.saturating_sub(2) {
                    let cand_x1 = (nb + 1).max(2);
                    if !has_box || (cand_x1 as f64) <= bx1 + 4.0 {
                        x1 = cand_x1;
                        has_left_bar = true;
                    }
                }
            }
        }
    }

    let mut left_bezel_score = 0.0f64;
    if has_left_bar {
        left_bezel_score = 0.85;
    } else {
        let ly0 = ((h as f64 * 0.12) as usize).max(2);
        let ly1 = (h as f64 * 0.80) as usize;
        let rows = ly1.saturating_sub(ly0);
        if rows > 0 {
            let mut mx_d = 0.0f64;
            for x in 0..w.min(8) {
                let mut cnt = 0usize;
                for y in ly0..ly1 {
                    if v.get(y, x) < 0.36 {
                        cnt += 1;
                    }
                }
                mx_d = mx_d.max(cnt as f64 / rows as f64);
            }
            if mx_d >= 0.65 {
                left_bezel_score = 0.85;
            }
        }
    }

    // 2. Top bezel
    let span_x2 = (x1 + 30)
        .max(
            w.min(
                (if has_box { bx2 } else { 0.0 })
                    .max(x1 as f64 + (w.saturating_sub(x1)) as f64 * 0.72) as usize,
            ),
        )
        .min(w);
    let span_cols = span_x2.saturating_sub(x1).max(1);
    let top_search_h = ((h as f64 * 0.14) as usize).max(8).min(h);
    let mut top_cands = Vec::new();
    let mut row_dark_top0 = 0.0f64;
    for y in 0..top_search_h {
        let mut cnt = 0usize;
        for x in x1..span_x2 {
            if v.get(y, x) < 0.38 {
                cnt += 1;
            }
        }
        let frac = cnt as f64 / span_cols as f64;
        if y == 0 {
            row_dark_top0 = frac;
        }
        if frac > 0.50 {
            top_cands.push(y);
        }
    }
    let (y1, top_bezel_score) =
        if !top_cands.is_empty() && top_cands.len() <= ((top_search_h as f64 * 0.45) as usize).max(6)
        {
            (top_cands[top_cands.len() - 1] + 1, 0.90)
        } else {
            (1usize, if row_dark_top0 > 0.50 { 0.40 } else { 0.0 })
        };

    // 3. Bottom bezel
    let r_span_x1 = (x1 + ((span_x2.saturating_sub(x1)) as f64 * 0.45) as usize)
        .min(span_x2.saturating_sub(15).max(x1));
    let r_span_cols = span_x2.saturating_sub(r_span_x1).max(1);
    let mut row_dark_full = vec![0.0f64; h];
    let mut row_dark_40 = vec![0.0f64; h];
    for y in 0..h {
        let mut c32 = 0usize;
        let mut c40 = 0usize;
        let mut cr34 = 0usize;
        for x in x1..span_x2 {
            let vv = v.get(y, x);
            if vv < 0.32 {
                c32 += 1;
            }
            if vv < 0.40 {
                c40 += 1;
            }
            if x >= r_span_x1 && vv < 0.34 {
                cr34 += 1;
            }
        }
        row_dark_full[y] = (c32 as f64 / span_cols as f64).min(cr34 as f64 / r_span_cols as f64);
        row_dark_40[y] = c40 as f64 / span_cols as f64;
    }

    let bot_min_y = ((h as f64 * 0.42) as usize).max(if has_box { (by2 as usize) + 1 } else { 0 });
    let bot_max_y = h - 1;
    let full_cands: Vec<usize> = (bot_min_y..=bot_max_y)
        .filter(|&y| row_dark_full[y] > 0.62)
        .collect();

    let mut bot_bezel_score = 0.0f64;
    let y2: usize;
    if !full_cands.is_empty() {
        let mut cand_y = full_cands[full_cands.len() - 1];
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        for &cy in &full_cands {
            if let Some(last) = clusters.last_mut() {
                if cy - *last.last().unwrap() >= 8 {
                    clusters.push(vec![cy]);
                } else {
                    last.push(cy);
                }
            } else {
                clusters.push(vec![cy]);
            }
        }
        if clusters.len() >= 2 {
            for cl in &clusters[..clusters.len() - 1] {
                let peak_y = *cl
                    .iter()
                    .max_by(|&&a, &&b| row_dark_full[a].total_cmp(&row_dark_full[b]))
                    .unwrap();
                let cy_end = *cl.last().unwrap();
                if row_dark_full[peak_y] >= 0.78 && cy_end + 12 < h {
                    let zx2 = (x1 + ((span_x2 - x1) as f64 * 0.68) as usize).min(w);
                    let zy1 = cy_end + 4;
                    let zy2 = (cy_end + 48).min(h);
                    if zy2 > zy1 && zx2 > x1 {
                        let sub_z = mm_rgb.crop(x1, zy1, zx2, zy2);
                        let (zh, zs, zv) = rgb_to_hsv(&sub_z);
                        let mut st_cnt = 0usize;
                        for k in 0..zh.data.len() {
                            if (185.0..=228.0).contains(&zh.data[k])
                                && zs.data[k] >= 0.24
                                && (0.20..=0.68).contains(&zv.data[k])
                            {
                                st_cnt += 1;
                            }
                        }
                        if (st_cnt as f64 / zh.data.len().max(1) as f64) >= 0.14 {
                            cand_y = peak_y;
                            break;
                        }
                    }
                }
            }
        }

        let bot_band_len = (bot_max_y + 1).saturating_sub(bot_min_y).max(1);
        let bot_band_dark = full_cands.len() as f64 / bot_band_len as f64;
        y2 = cand_y.saturating_sub(1);

        let mean_v_rect = |ry0: usize, ry1: usize, rx0: usize, rx1: usize| -> f64 {
            let total = ry1.saturating_sub(ry0) * rx1.saturating_sub(rx0);
            if total == 0 {
                return 0.0;
            }
            let mut s = 0.0f64;
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    s += v.get(y, x) as f64;
                }
            }
            s / total as f64
        };
        let line_v = mean_v_rect(cand_y, cand_y + 1, x1, span_x2);

        if bot_band_dark < 0.45 {
            let below_v = if cand_y + 3 < h {
                mean_v_rect((cand_y + 3).min(h - 1), (cand_y + 8).min(h), r_span_x1, span_x2)
            } else {
                0.4
            };
            let above_v = mean_v_rect(
                cand_y.saturating_sub(6),
                cand_y.saturating_sub(1).max(1),
                x1,
                span_x2,
            );
            if below_v.max(above_v) - line_v >= 0.08 {
                bot_bezel_score = row_dark_full[cand_y].min(1.0);
            } else {
                bot_bezel_score = 0.35;
            }
        } else if cand_y + 4 < h {
            let below_v = mean_v_rect(cand_y + 2, (cand_y + 7).min(h), r_span_x1, span_x2);
            if below_v - line_v >= 0.14 {
                bot_bezel_score = 0.70;
            }
        }
    } else {
        let bot_zone: Vec<usize> = (bot_min_y..=bot_max_y)
            .filter(|&y| row_dark_40[y] > 0.50)
            .collect();
        if let Some(&last_z) = bot_zone.last() {
            y2 = last_z.saturating_sub(1);
            bot_bezel_score = 0.45;
        } else {
            let mut row_edge = vec![0.0f64; h];
            for (y, slot) in row_edge.iter_mut().enumerate().take(h).skip(1) {
                let mut s = 0.0f64;
                for x in x1..span_x2 {
                    s += (v.get(y, x) - v.get(y - 1, x)).abs() as f64;
                }
                *slot = s / span_cols as f64;
            }
            if has_box {
                let b0 = (by2 as usize).saturating_sub(4);
                let b1 = ((by2 as usize) + 5).min(h);
                for re in &mut row_edge[b0..b1] {
                    *re = 0.0;
                }
            }
            let start_e = bot_min_y.max((h as f64 * 0.52) as usize);
            let edge_last = (start_e..=bot_max_y).rfind(|&y| row_edge[y] > 0.12);
            y2 = edge_last.map(|y| y.saturating_sub(1)).unwrap_or(h - 2);
        }
    }

    // 4. Right bezel
    let mm_h = y2.saturating_sub(y1).max(20);
    let y_mid1 = y1 + ((mm_h as f64 * 0.06) as usize).max(2);
    let y_mid2 = y2
        .saturating_sub(((mm_h as f64 * 0.06) as usize).max(2))
        .max(y_mid1 + 10)
        .min(h);
    let mid_rows = y_mid2.saturating_sub(y_mid1).max(1);
    let mut col_dark_36 = vec![0.0f64; w];
    let mut col_dark_44 = vec![0.0f64; w];
    for x in 0..w {
        let mut c36 = 0usize;
        let mut c44 = 0usize;
        for y in y_mid1..y_mid2 {
            let vv = v.get(y, x);
            if vv < 0.36 {
                c36 += 1;
            }
            if vv < 0.44 {
                c44 += 1;
            }
        }
        col_dark_36[x] = c36 as f64 / mid_rows as f64;
        col_dark_44[x] = c44 as f64 / mid_rows as f64;
    }

    let min_rgt = ((if has_box { bx2 + 1.0 } else { 0.0 }).max(x1 as f64 + mm_h as f64 * 0.52)
        as usize)
        .min(w - 1);
    let max_rgt = (x1 + (mm_h as f64 * 2.35).round() as usize).min(w - 1);
    let mut rgt_cands: Vec<usize> = (min_rgt..=max_rgt)
        .filter(|&x| col_dark_36[x] > 0.64)
        .collect();
    let col_dark = if rgt_cands.is_empty() {
        rgt_cands = (min_rgt..=max_rgt)
            .filter(|&x| col_dark_44[x] > 0.78)
            .collect();
        &col_dark_44
    } else {
        &col_dark_36
    };

    let mut rgt_bezel_score = 0.0f64;
    let x2 = if !rgt_cands.is_empty() {
        let mean_col_v = |c0: usize, c1: usize| -> f64 {
            let cols = c1.saturating_sub(c0);
            if cols == 0 {
                return 0.0;
            }
            let mut s = 0.0f64;
            for y in y_mid1..y_mid2 {
                for x in c0..c1 {
                    s += v.get(y, x) as f64;
                }
            }
            s / (mid_rows * cols) as f64
        };
        let mut best_rx = None;
        let mut best_r_sc = -1.0f64;
        for &ix in &rgt_cands {
            let c_v = mean_col_v(ix, ix + 1);
            let lft_v = mean_col_v(ix.saturating_sub(5), ix.saturating_sub(1).max(1));
            let rgt_v = if ix + 2 < w {
                mean_col_v((ix + 2).min(w - 1), (ix + 7).min(w))
            } else {
                lft_v
            };
            let contrast = lft_v.max(rgt_v) - c_v;
            if contrast >= 0.06 {
                let sc = col_dark[ix] + 0.5 * contrast.min(0.5) + 0.0005 * ix as f64;
                if sc > best_r_sc {
                    best_r_sc = sc;
                    best_rx = Some(ix);
                }
            }
        }
        if let Some(brx) = best_rx {
            rgt_bezel_score = col_dark[brx].min(1.0);
            brx.saturating_sub(2)
        } else {
            let rc_last = rgt_cands[rgt_cands.len() - 1];
            let span_len = (max_rgt + 1).saturating_sub(min_rgt).max(1);
            let dark_cnt = (min_rgt..=max_rgt).filter(|&x| col_dark[x] > 0.64).count();
            rgt_bezel_score = if (dark_cnt as f64 / span_len as f64) < 0.35 {
                0.65
            } else {
                0.15
            };
            rc_last.saturating_sub(2)
        }
    } else {
        let fb = (if has_box { (bx2 + 4.0) as usize } else { 0 })
            .max(x1 + (mm_h as f64 * 1.76).round() as usize);
        fb.min(w - 2)
    };

    let out_x2 = x2.min(w - 2).max((x1 + 30).min(w - 1));
    let out_y2 = y2.min(h - 2).max((y1 + 30).min(h - 1));
    let bezel_quality = (0.45 * bot_bezel_score
        + 0.40 * rgt_bezel_score
        + 0.10 * left_bezel_score
        + 0.05 * top_bezel_score)
        .clamp(0.0, 1.0);
    ((x1, y1, out_x2, out_y2), bezel_quality)
}

pub fn detect_minimap_bounds(
    mm_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
) -> (usize, usize, usize, usize) {
    detect_minimap_bounds_ex(mm_rgb, box_rect).0
}

/// Detect circular blue & red player markers with black outline rings on the minimap.
pub fn detect_minimap_dots(
    mm_rgb: &RgbF32,
    _box_w: f64,
    bounds: Option<(usize, usize, usize, usize)>,
    mm_native: Option<&RgbF32>,
) -> (Vec<DotCandidate>, Vec<DotCandidate>) {
    let h = mm_rgb.height;
    let w = mm_rgb.width;
    if h < 16 || w < 16 {
        return (Vec::new(), Vec::new());
    }
    let (h_g, s_g, v_g) = rgb_to_hsv(mm_rgb);

    let (nat_v, nat_sy, nat_sx) = if let Some(nat) = mm_native {
        if nat.height > h + 12 {
            (
                Some(max3(nat)),
                nat.height as f64 / h as f64,
                nat.width as f64 / w as f64,
            )
        } else {
            (None, 1.0, 1.0)
        }
    } else {
        (None, 1.0, 1.0)
    };

    let mut smooth_bg = Mask2D::zeros(h, w);
    for y in 0..h {
        for x in 0..w {
            let p = mm_rgb.pixel(y, x);
            let px = if x > 0 { mm_rgb.pixel(y, x - 1) } else { p };
            let py = if y > 0 { mm_rgb.pixel(y - 1, x) } else { p };
            let gx = (p[0] - px[0])
                .abs()
                .max((p[1] - px[1]).abs())
                .max((p[2] - px[2]).abs());
            let gy = (p[0] - py[0])
                .abs()
                .max((p[1] - py[1]).abs())
                .max((p[2] - py[2]).abs());
            if gx.hypot(gy) < 0.28 {
                smooth_bg.set(y, x, true);
            }
        }
    }

    let r_est = (h as f64 * 0.017).clamp(2.2, 6.5);
    let min_px = ((0.14 * std::f64::consts::PI * r_est * r_est) as usize).clamp(4, 12);
    let max_px = ((2.5 * std::f64::consts::PI * r_est * r_est) as usize).max(62);
    let max_dim = ((3.4 * r_est).round() as usize).max(11);

    let (bx1, by1, bx2, by2) = bounds.unwrap_or((0, 0, w - 1, h - 1));
    let mut blue_raw = Mask2D::zeros(h, w);
    let mut red_raw = Mask2D::zeros(h, w);
    for y in by1..=by2.min(h - 1) {
        for x in bx1..=bx2.min(w - 1) {
            let hv = h_g.get(y, x);
            let sv = s_g.get(y, x);
            let vv = v_g.get(y, x);
            let [r, g, b] = mm_rgb.pixel(y, x);
            if (178.0..=222.0).contains(&hv) && sv >= 0.34 && vv >= 0.36 && (b - r) >= 0.16 {
                blue_raw.set(y, x, true);
            }
            if (hv <= 20.0 || hv >= 341.0)
                && sv >= 0.42
                && vv >= 0.38
                && (r - b) >= 0.21
                && (r - g) >= 0.24
            {
                red_raw.set(y, x, true);
            }
        }
    }

    let core_rad = ((4.0 * h as f64 / 198.0).round() as usize).max(4);
    let blue_mask = strip_large_blobs(&blue_raw, core_rad, Some(&smooth_bg));
    let red_mask = strip_large_blobs(&red_raw, core_rad, Some(&smooth_bg));

    let mut cos_a = [0.0f64; 16];
    let mut sin_a = [0.0f64; 16];
    for k in 0..16 {
        let ang = (k as f64) * 2.0 * std::f64::consts::PI / 16.0;
        cos_a[k] = ang.cos();
        sin_a[k] = ang.sin();
    }

    let eval_component = |x1: usize,
                          y1: usize,
                          x2: usize,
                          y2: usize,
                          xs: &[usize],
                          ys: &[usize],
                          is_red: bool,
                          from_split: bool|
     -> Option<DotCandidate> {
        let n = xs.len();
        let bw = (x2 - x1 + 1) as f64;
        let bh = (y2 - y1 + 1) as f64;
        if !(min_px..=max_px).contains(&n) || bw.max(bh) > max_dim as f64 {
            return None;
        }
        let aspect = bw.min(bh) / bw.max(bh);
        if aspect < 0.56 {
            return None;
        }
        let fill_ratio = n as f64 / (bw * bh).max(1.0);
        if fill_ratio < 0.46 {
            return None;
        }
        let cx = xs.iter().sum::<usize>() as f64 / n as f64;
        let cy = ys.iter().sum::<usize>() as f64 / n as f64;

        let cy_i = (cy.round() as usize).min(h - 1);
        let cx_i = (cx.round() as usize).min(w - 1);
        let center_v = v_g.get(cy_i, cx_i) as f64;
        let mut vs = Vec::with_capacity(n);
        let mut ss = Vec::with_capacity(n);
        let mut sin_h = 0.0f64;
        let mut cos_h = 0.0f64;
        for (&x, &y) in xs.iter().zip(ys) {
            vs.push(v_g.get(y, x));
            ss.push(s_g.get(y, x));
            let rad_h = (h_g.get(y, x) as f64).to_radians();
            sin_h += rad_h.sin();
            cos_h += rad_h.cos();
        }
        let core_v = center_v.max(percentile_f32(&vs, 80.0) as f64);
        let core_s = percentile_f32(&ss, 75.0) as f64;
        if center_v < 0.44 || core_v < 0.47 || core_s < 0.40 {
            return None;
        }

        let scale = (h as f64 / 198.0).max(1.0);
        let rad = 0.25 * (bw + bh) + 0.6 * scale;
        let mut ring_vs = [1.0f32; 16];
        for dr in [0.0, 0.7 * scale, 1.4 * scale] {
            for k in 0..16 {
                let rx = (cx + (rad + dr) * cos_a[k]).round() as isize;
                let ry = (cy + (rad + dr) * sin_a[k]).round() as isize;
                if rx >= 0 && rx < w as isize && ry >= 0 && ry < h as isize {
                    ring_vs[k] = ring_vs[k].min(v_g.get(ry as usize, rx as usize));
                }
            }
        }
        let ring_ratio = ring_vs.iter().filter(|&&vv| vv < 0.46).count() as f64 / 16.0;
        let rr_black = ring_vs.iter().filter(|&&vv| vv < 0.26).count() as f64 / 16.0;
        let mean_ring_v = ring_vs.iter().map(|&vv| vv as f64).sum::<f64>() / 16.0;
        let contrast = core_v - mean_ring_v;

        let rr_jet = if let Some(ref nv) = nat_v {
            let nh = nv.height;
            let nw = nv.width;
            let ncx = cx * nat_sx;
            let ncy = cy * nat_sy;
            let nrad = rad * 0.5 * (nat_sx + nat_sy);
            let mut n_ring = [1.0f32; 16];
            for dr_n in [-0.8, 0.0, 0.9, 1.8] {
                for k in 0..16 {
                    let rx = (ncx + (nrad + dr_n) * cos_a[k]).round() as isize;
                    let ry = (ncy + (nrad + dr_n) * sin_a[k]).round() as isize;
                    if rx >= 0 && rx < nw as isize && ry >= 0 && ry < nh as isize {
                        n_ring[k] = n_ring[k].min(nv.get(ry as usize, rx as usize));
                    }
                }
            }
            n_ring.iter().filter(|&&vv| vv < 0.20).count() as f64 / 16.0
        } else {
            ring_vs.iter().filter(|&&vv| vv < 0.20).count() as f64 / 16.0
        };

        if from_split && rr_jet < 0.44 {
            return None;
        }
        let min_rrb_dim = if core_v >= 0.68 { 0.60 } else { 0.72 };
        if (center_v < 0.52 || core_v < 0.54) && (rr_black < min_rrb_dim || fill_ratio < 0.58) {
            return None;
        }
        if n < 6 && (rr_black < 0.56 || fill_ratio < 0.55 || aspect < 0.66) {
            return None;
        }

        let mut outer_sum = 0.0f64;
        let mut outer_cnt = 0usize;
        for k in (0..16).step_by(2) {
            let ox = (cx + (rad + 3.0 * scale) * cos_a[k]).round() as isize;
            let oy = (cy + (rad + 3.0 * scale) * sin_a[k]).round() as isize;
            if ox >= 0 && ox < w as isize && oy >= 0 && oy < h as isize {
                outer_sum += v_g.get(oy as usize, ox as usize) as f64;
                outer_cnt += 1;
            }
        }
        let outer_bright = if outer_cnt > 0 {
            outer_sum / outer_cnt as f64
        } else {
            0.0
        };
        let ring_dip = outer_bright - mean_ring_v;

        let near_bezel = x1 <= bx1 + 2
            || x2 + 2 >= bx2
            || y1 <= by1 + 2
            || y2 + 2 >= by2;
        if near_bezel
            && (fill_ratio < 0.58 || ring_ratio < 0.65 || (core_v < 0.65 && rr_black < 0.75))
        {
            return None;
        }

        // Reject in-world segmented HP bars bleeding across bottom edge of translucent minimaps
        if y2 + 14 >= by2 && by2.saturating_sub(by1) >= 80 {
            let comb_x1 = bx1.max((cx.round() as usize).saturating_sub(34));
            let comb_x2 = (bx2 + 1).min(w).min((cx.round() as usize) + 35);
            let comb_y1 = by1.max(y1.saturating_sub(1));
            let comb_y2 = h.min(y2 + 2);
            if comb_x2.saturating_sub(comb_x1) >= 36 && comb_y2.saturating_sub(comb_y1) >= 3 {
                let rows = comb_y2 - comb_y1;
                let cols = comb_x2 - comb_x1;
                let mut col_is_t = vec![false; cols];
                let mut dark_cols = 0usize;
                for (dx, ct) in col_is_t.iter_mut().enumerate() {
                    let x = comb_x1 + dx;
                    let mut tc = 0usize;
                    let mut dc = 0usize;
                    for y in comb_y1..comb_y2 {
                        let [r, g, b] = mm_rgb.pixel(y, x);
                        if is_red {
                            if (r - g) > 0.18 && r > 0.22 {
                                tc += 1;
                            }
                        } else if (b - r) > 0.18 && b > 0.28 {
                            tc += 1;
                        }
                        if v_g.get(y, x) < 0.18 {
                            dc += 1;
                        }
                    }
                    *ct = (tc as f64 / rows as f64) > 0.35;
                    if (dc as f64 / rows as f64) > 0.45 {
                        dark_cols += 1;
                    }
                }
                let trans_comb = (1..cols).filter(|&i| col_is_t[i] != col_is_t[i - 1]).count();
                if trans_comb >= 6 && dark_cols >= 6 {
                    return None;
                }
            }
        }

        let bright_bg_ok = ring_ratio >= 0.28 && contrast >= 0.16 && ring_dip >= 0.04;
        let dark_crater_ok = outer_bright < 0.46
            && core_v >= 0.48
            && contrast >= 0.22
            && ring_ratio >= 0.50
            && (rr_black >= 0.68 || ring_dip >= 0.04)
            && fill_ratio >= 0.56;
        let box_overlap_ok = ring_ratio >= 0.25
            && contrast >= 0.20
            && core_v >= 0.64
            && core_s >= 0.50
            && fill_ratio >= 0.64
            && aspect >= 0.72;
        if !(bright_bg_ok || dark_crater_ok || box_overlap_ok) {
            return None;
        }
        if rr_jet < 0.18 && rr_black < 0.35 && ring_dip < 0.12 {
            return None;
        }

        let mean_h = ((sin_h / n as f64).atan2(cos_h / n as f64).to_degrees() + 360.0) % 360.0;
        let hue_bonus = if is_red {
            let signed_h = if mean_h > 180.0 {
                mean_h - 360.0
            } else {
                mean_h
            };
            if (-10.0..=10.0).contains(&signed_h) {
                0.75
            } else if signed_h > 13.5 {
                -0.95
            } else {
                0.0
            }
        } else if (192.0..=212.0).contains(&mean_h) {
            0.65
        } else {
            0.0
        };

        let score = ring_ratio * 2.0
            + rr_black * 1.6
            + rr_jet * 2.2
            + aspect * 0.8
            + fill_ratio * 1.1
            + contrast.max(0.0) * 1.5
            + ring_dip.max(0.0) * 1.3
            + core_v * 0.8
            + core_s * 0.5
            + hue_bonus;
        Some(DotCandidate {
            x: cx,
            y: cy,
            score,
            ring_ratio,
        })
    };

    let score_mask = |mask: &Mask2D, is_red: bool| -> Vec<DotCandidate> {
        let mut cands = Vec::new();
        for c in connected_components(mask) {
            let bw = c.width();
            let bh = c.height();
            if c.len() > max_px || bw.max(bh) > max_dim {
                let split_scale = (h as f64 / 198.0).max(1.0);
                if c.len() <= (320.0 * split_scale * split_scale).round() as usize
                    && bw.max(bh) <= (48.0 * split_scale).round() as usize
                {
                    let mut sub_m = Mask2D::zeros(bh, bw);
                    for (&x, &y) in c.xs.iter().zip(&c.ys) {
                        let ok_v = v_g.get(y, x) >= 0.52;
                        let ok_rg = if is_red {
                            let [r, g, _] = mm_rgb.pixel(y, x);
                            (r - g) >= 0.28
                        } else {
                            true
                        };
                        if ok_v && ok_rg {
                            sub_m.set(y - c.y1, x - c.x1, true);
                        }
                    }
                    for sc in connected_components(&sub_m) {
                        let sxs: Vec<usize> = sc.xs.iter().map(|&v| v + c.x1).collect();
                        let sys: Vec<usize> = sc.ys.iter().map(|&v| v + c.y1).collect();
                        if let Some(cand) = eval_component(
                            c.x1 + sc.x1,
                            c.y1 + sc.y1,
                            c.x1 + sc.x2,
                            c.y1 + sc.y2,
                            &sxs,
                            &sys,
                            is_red,
                            true,
                        ) {
                            cands.push(cand);
                        }
                    }
                }
                continue;
            }
            if let Some(cand) = eval_component(c.x1, c.y1, c.x2, c.y2, &c.xs, &c.ys, is_red, false)
            {
                cands.push(cand);
            }
        }
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        if let Some(first) = cands.first() {
            let thresh = 4.5f64.max(first.score * 0.78);
            cands.retain(|c| c.score >= thresh);
        }
        cands
    };

    (score_mask(&blue_mask, false), score_mask(&red_mask, true))
}

/// Rescue a red/blue minimap dot whose core merged with a same-colored viewport box border.
pub fn detect_border_merged_dot(
    mm_rgb: &RgbF32,
    box_rect: [f64; 4],
    team: &str,
    bounds: Option<(usize, usize, usize, usize)>,
    roi_h_frac: f64,
    existing_dots: &[DotCandidate],
) -> Option<DotCandidate> {
    if team != "red" && team != "blue" {
        return None;
    }
    let mh = mm_rgb.height;
    let mw = mm_rgb.width;
    if mh < 40 || mw < 50 {
        return None;
    }
    let [bx1, by1, bx2, by2] = box_rect;
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    if bw < 20.0 || bh < 12.0 {
        return None;
    }

    let est_full_h = mh as f64 / roi_h_frac.max(0.20);
    let scale = (est_full_h / 900.0).max(0.55);
    let pad = ((5.0 * scale).round() as usize).max(5);

    let (min_x, min_y, max_x, max_y) = if let Some((b0, b1, b2, b3)) = bounds {
        (b0.min(mw), b1.min(mh), (b2 + 1).min(mw), (b3 + 1).min(mh))
    } else {
        (0, 0, mw, mh)
    };

    let x1 = min_x.max((bx1 as usize).saturating_sub(pad));
    let x2 = max_x.min((bx2 as usize) + pad + 1);
    let y1 = min_y.max((by1 as usize).saturating_sub(pad));
    let y2 = max_y.min((by2 as usize) + pad + 1);
    if y2.saturating_sub(y1) < 12 || x2.saturating_sub(x1) < 12 {
        return None;
    }

    let ch = y2 - y1;
    let cw = x2 - x1;
    let b_tol = 1.6 * scale;
    let mut core_m = vec![0i32; ch * cw];
    let mut dark_m = vec![false; ch * cw];

    for ry in 0..ch {
        let gy = (y1 + ry) as f64;
        let on_y = (gy - by1).abs() <= b_tol || (gy - by2).abs() <= b_tol;
        for rx in 0..cw {
            let gx = (x1 + rx) as f64;
            let [r, g, b] = mm_rgb.pixel(y1 + ry, x1 + rx);
            let is_t = if team == "red" {
                r > 145.0 / 255.0 && (r - g) > 55.0 / 255.0 && (r - b) > 55.0 / 255.0
            } else {
                b > 130.0 / 255.0 && (b - r) > 45.0 / 255.0 && g > 70.0 / 255.0
            };
            let is_d = r < 62.0 / 255.0 && g < 62.0 / 255.0 && b < 62.0 / 255.0;
            let on_b = on_y || (gx - bx1).abs() <= b_tol || (gx - bx2).abs() <= b_tol;
            core_m[ry * cw + rx] = i32::from(is_t && !on_b);
            dark_m[ry * cw + rx] = is_d;
        }
    }

    let cr = ((2.0 * scale).round() as usize).max(1);
    let margin = ((4.0 * scale).round() as usize).max(3);
    if ch <= 2 * margin || cw <= 2 * margin || ch <= 2 * cr || cw <= 2 * cr {
        return None;
    }

    let iw = cw + 1;
    let mut c_ii = vec![0i32; (ch + 1) * iw];
    for ry in 0..ch {
        let mut rs = 0i32;
        for rx in 0..cw {
            rs += core_m[ry * cw + rx];
            c_ii[(ry + 1) * iw + (rx + 1)] = c_ii[ry * iw + (rx + 1)] + rs;
        }
    }

    let box_side = 2 * cr + 1;
    let box_area = (box_side * box_side) as f64;
    let dup_r = (10.0 * scale).max(9.0);

    let mut cos_a = [0.0f64; 16];
    let mut sin_a = [0.0f64; 16];
    for k in 0..16 {
        let ang = (k as f64) * 2.0 * std::f64::consts::PI / 16.0;
        cos_a[k] = ang.cos();
        sin_a[k] = ang.sin();
    }
    let r1 = 4.8 * scale;
    let r2 = 5.6 * scale;
    let rdx1: [isize; 16] = std::array::from_fn(|k| (r1 * cos_a[k]).round() as isize);
    let rdy1: [isize; 16] = std::array::from_fn(|k| (r1 * sin_a[k]).round() as isize);
    let rdx2: [isize; 16] = std::array::from_fn(|k| (r2 * cos_a[k]).round() as isize);
    let rdy2: [isize; 16] = std::array::from_fn(|k| (r2 * sin_a[k]).round() as isize);

    let mut best: Option<(f64, usize, usize, f64)> = None; // (score, rx, ry, ring)
    for ry in margin..(ch - margin) {
        for rx in margin..(cw - margin) {
            if core_m[ry * cw + rx] == 0 {
                continue;
            }
            let by0 = ry - cr;
            let bx0 = rx - cr;
            let csum = c_ii[(by0 + box_side) * iw + (bx0 + box_side)]
                - c_ii[by0 * iw + (bx0 + box_side)]
                - c_ii[(by0 + box_side) * iw + bx0]
                + c_ii[by0 * iw + bx0];
            let core_fill = csum as f64 / box_area;
            if core_fill < 0.48 {
                continue;
            }
            let gx = (x1 + rx) as f64;
            let gy = (y1 + ry) as f64;
            if existing_dots
                .iter()
                .any(|d| (gx - d.x).hypot(gy - d.y) < dup_r)
            {
                continue;
            }
            let mut dark_hits = 0usize;
            for k in 0..16 {
                let nx1 = rx as isize + rdx1[k];
                let ny1 = ry as isize + rdy1[k];
                let nx2 = rx as isize + rdx2[k];
                let ny2 = ry as isize + rdy2[k];
                let h1 = nx1 >= 0
                    && (nx1 as usize) < cw
                    && ny1 >= 0
                    && (ny1 as usize) < ch
                    && dark_m[ny1 as usize * cw + nx1 as usize];
                let h2 = nx2 >= 0
                    && (nx2 as usize) < cw
                    && ny2 >= 0
                    && (ny2 as usize) < ch
                    && dark_m[ny2 as usize * cw + nx2 as usize];
                if h1 || h2 {
                    dark_hits += 1;
                }
            }
            if dark_hits < 5 {
                continue;
            }
            let ring = dark_hits as f64 / 16.0;
            let sc = core_fill * 1.2 + ring * 2.0;
            if sc >= 1.35 && best.is_none_or(|b| sc > b.0) {
                best = Some((sc, rx, ry, ring));
            }
        }
    }

    best.map(|(sc, rx, ry, ring)| DotCandidate {
        x: (x1 + rx) as f64,
        y: (y1 + ry) as f64,
        score: 4.8 + sc,
        ring_ratio: ring,
    })
}

/// Classic gradient + sky-flood-fill solid foreground terrain mask.
pub fn build_terrain_mask(
    mm_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
    blue_dots: &[DotCandidate],
    red_dots: &[DotCandidate],
    bounds: Option<(usize, usize, usize, usize)>,
) -> (Mask2D, (usize, usize, usize, usize)) {
    let h = mm_rgb.height;
    let w = mm_rgb.width;
    let bnds = bounds.unwrap_or_else(|| detect_minimap_bounds(mm_rgb, box_rect));
    let (x1, y1, x2, y2) = bnds;

    let mut grad = GridF32::zeros(h, w);
    for y in 0..h {
        for x in 0..w {
            let p = mm_rgb.pixel(y, x);
            let px = if x > 0 { mm_rgb.pixel(y, x - 1) } else { p };
            let py = if y > 0 { mm_rgb.pixel(y - 1, x) } else { p };
            let gx = (p[0] - px[0])
                .abs()
                .max((p[1] - px[1]).abs())
                .max((p[2] - px[2]).abs());
            let gy = (p[0] - py[0])
                .abs()
                .max((p[1] - py[1]).abs())
                .max((p[2] - py[2]).abs());
            grad.set(y, x, gx.hypot(gy));
        }
    }

    // Suppress viewport box borders (±2px)
    if let Some([bx1f, by1f, bx2f, by2f]) = box_rect {
        let bx1 = bx1f.round().max(0.0) as usize;
        let by1 = by1f.round().max(0.0) as usize;
        let bx2 = bx2f.round().max(0.0) as usize;
        let by2 = by2f.round().max(0.0) as usize;
        let zero_rect = |g: &mut GridF32, r0: usize, r1: usize, c0: usize, c1: usize| {
            for y in r0..r1.min(h) {
                for x in c0..c1.min(w) {
                    g.set(y, x, 0.0);
                }
            }
        };
        zero_rect(&mut grad, by1.saturating_sub(2), by1 + 3, bx1.saturating_sub(2), bx2 + 3);
        zero_rect(&mut grad, by2.saturating_sub(2), by2 + 3, bx1.saturating_sub(2), bx2 + 3);
        zero_rect(&mut grad, by1.saturating_sub(2), by2 + 3, bx1.saturating_sub(2), bx1 + 3);
        zero_rect(&mut grad, by1.saturating_sub(2), by2 + 3, bx2.saturating_sub(2), bx2 + 3);
    }

    let sc_h = (h as f64 / CANON_MM_H as f64).max(0.5);
    let top_pad = ((5.0 * sc_h).round() as usize).max(4);
    let side_pad = ((3.0 * sc_h).round() as usize).max(2);
    let bot_pad = ((2.0 * sc_h).round() as usize).max(1);
    let y_valid_top = (y1 + top_pad).min(h);
    let y_valid_bot = (y2 + 1).saturating_sub(bot_pad).min(h).max(y_valid_top);
    let x_valid_l = (x1 + side_pad).min(w);
    let x_valid_r = (x2 + 1).saturating_sub(side_pad).min(w).max(x_valid_l);

    let mut valid = Mask2D::zeros(h, w);
    for y in y_valid_top..y_valid_bot {
        for x in x_valid_l..x_valid_r {
            valid.set(y, x, true);
        }
    }
    let mm_w = x2.saturating_sub(x1).max(1);
    let mm_h = y2.saturating_sub(y1).max(1);
    let hud_y2 = (y1 + (mm_h as f64 * 0.28) as usize).min(h);
    let hud_x2 = (x1 + (mm_w as f64 * 0.18) as usize).min(w);
    for y in y1..hud_y2 {
        for x in x1..hud_x2 {
            valid.set(y, x, false);
        }
    }

    for i in 0..grad.data.len() {
        if valid.data[i] == 0 {
            grad.data[i] = 0.0;
        }
    }

    let (s_mm, v_mm) = rgb_to_sv(mm_rgb);
    let mut pure_white = Mask2D::zeros(h, w);
    for i in 0..s_mm.data.len() {
        if s_mm.data[i] < 0.18 && v_mm.data[i] > 0.88 {
            pure_white.data[i] = 1;
        }
    }
    let pure_white_dil = dilate_sep(&pure_white, 2);
    let dot_r = (7.6 * sc_h).max(7.0);
    let dot_r_sq = dot_r * dot_r;

    for d in blue_dots.iter().chain(red_dots.iter()) {
        let r_ceil = dot_r.ceil() as isize;
        let ix = d.x.round() as isize;
        let iy = d.y.round() as isize;
        let dy0 = (iy - r_ceil).max(0) as usize;
        let dy1 = (iy + r_ceil + 1).min(h as isize) as usize;
        let dx0 = (ix - r_ceil).max(0) as usize;
        let dx1 = (ix + r_ceil + 1).min(w as isize) as usize;
        for y in dy0..dy1 {
            for x in dx0..dx1 {
                let d2 = (x as f64 - d.x).powi(2) + (y as f64 - d.y).powi(2);
                if d2 <= dot_r_sq {
                    grad.set(y, x, 0.0);
                }
            }
        }
        let wy1 = (iy - 22).max(0) as usize;
        let wy2 = (iy - 4).max(0).min(h as isize) as usize;
        let wx1 = (ix - 14).max(0) as usize;
        let wx2 = (ix + 15).max(0).min(w as isize) as usize;
        for y in wy1..wy2 {
            for x in wx1..wx2 {
                if pure_white_dil.get(y, x) {
                    grad.set(y, x, 0.0);
                }
            }
        }
    }

    let mut raw_edge = Mask2D::zeros(h, w);
    for y in 0..h {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        let ym2 = y.saturating_sub(2);
        let yp2 = (y + 2).min(h - 1);
        for x in 0..w {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xm2 = x.saturating_sub(2);
            let xp2 = (x + 2).min(w - 1);
            let g_val = grad.get(y, x);
            if g_val <= 0.165 {
                continue;
            }
            let mut min_v3 = f32::INFINITY;
            let mut max_v3 = f32::NEG_INFINITY;
            for ny in [ym1, y, yp1] {
                for nx in [xm1, x, xp1] {
                    let vv = v_mm.get(ny, nx);
                    min_v3 = min_v3.min(vv);
                    max_v3 = max_v3.max(vv);
                }
            }
            let pxp = mm_rgb.pixel(y, xp2);
            let pxm = mm_rgb.pixel(y, xm2);
            let pyp = mm_rgb.pixel(yp2, x);
            let pym = mm_rgb.pixel(ym2, x);
            let gx3 = (pxp[0] - pxm[0])
                .abs()
                .max((pxp[1] - pxm[1]).abs())
                .max((pxp[2] - pxm[2]).abs());
            let gy3 = (pyp[0] - pym[0])
                .abs()
                .max((pyp[1] - pym[1]).abs())
                .max((pyp[2] - pym[2]).abs());
            let sharp = g_val / gx3.hypot(gy3).max(0.05);
            let ok = (g_val > 0.165 && min_v3 < 0.23)
                || (g_val > 0.21 && min_v3 < 0.28)
                || (g_val > 0.21 && sharp >= 0.52 && (max_v3 - min_v3) >= 0.28)
                || g_val > 0.38;
            if ok {
                raw_edge.set(y, x, true);
            }
        }
    }

    let mut strong = Mask2D::zeros(h, w);
    for y in 0..h {
        for x in 0..w {
            if !raw_edge.get(y, x) {
                continue;
            }
            let mut nb = 0usize;
            let r0 = y.saturating_sub(1);
            let r1 = (y + 1).min(h - 1);
            let c0 = x.saturating_sub(1);
            let c1 = (x + 1).min(w - 1);
            for ny in r0..=r1 {
                for nx in c0..=c1 {
                    if raw_edge.get(ny, nx) {
                        nb += 1;
                    }
                }
            }
            if nb >= 3 {
                strong.set(y, x, true);
            }
        }
    }

    let closed = erode_sep(&dilate_sep(&strong, 3), 2);
    let mut clean = dilate_sep(&erode_sep(&closed, 1), 1).bitand(&valid);

    // Post-closing isolated pickup/chest filter
    let max_iso_dim = ((12.0 * sc_h).round() as usize).max(7);
    let max_iso_area = ((88.0 * sc_h * sc_h).round() as usize).max(36);
    let max_chest_dim = ((13.5 * sc_h).round() as usize).max(9);
    let max_chest_area = ((135.0 * sc_h * sc_h).round() as usize).max(64);
    if clean.any() {
        for comp in connected_components(&clean) {
            let cw = comp.width();
            let ch = comp.height();
            let area = comp.len();
            let is_tiny = area <= max_iso_area && cw <= max_iso_dim && ch <= max_iso_dim;
            let is_bright_chest = if !is_tiny
                && area <= max_chest_area
                && cw <= max_chest_dim
                && ch <= max_chest_dim
            {
                let vs: Vec<f32> = comp
                    .xs
                    .iter()
                    .zip(&comp.ys)
                    .map(|(&x, &y)| v_mm.get(y, x))
                    .collect();
                percentile_f32(&vs, 88.0) >= 0.86
            } else {
                false
            };
            if is_tiny || is_bright_chest {
                for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                    clean.set(y, x, false);
                }
            }
        }
    }

    // Sky-flood-fill solid interior sealing
    let y_top_seed = (y1 + top_pad).min(h - 1);
    let x_l_seed = (x1 + side_pad).min(w - 1);
    let x_r_seed = (x2.saturating_sub(side_pad)).min(w - 1).max(x_l_seed);
    let y_bot_lim = y_valid_bot.saturating_sub(1).min(h - 1).max(y_top_seed);
    let valid_px = valid.count();
    if valid_px > 0 && clean.any() {
        let barrier = dilate_sep(&clean, 1);
        let rh = y_bot_lim - y_top_seed + 1;
        let rw = x_r_seed - x_l_seed + 1;
        let s_ff = rw + 2;
        let mut flat_g = vec![1u8; (rh + 2) * s_ff];
        for ry in 0..rh {
            for rx in 0..rw {
                flat_g[(ry + 1) * s_ff + (rx + 1)] =
                    u8::from(barrier.get(y_top_seed + ry, x_l_seed + rx));
            }
        }
        let mut stack_ff = Vec::with_capacity(rh * rw / 2);
        for ox in 0..rw {
            let p = s_ff + 1 + ox;
            if flat_g[p] == 0 {
                flat_g[p] = 2;
                stack_ff.push(p);
            }
        }
        let side_rows = rh.min(((y_bot_lim - y_top_seed) as f64 * 0.78) as usize + 1);
        for oy in 0..side_rows {
            let base = (oy + 1) * s_ff;
            if flat_g[base + 1] == 0 {
                flat_g[base + 1] = 2;
                stack_ff.push(base + 1);
            }
            if flat_g[base + rw] == 0 {
                flat_g[base + rw] = 2;
                stack_ff.push(base + rw);
            }
        }
        while let Some(idx) = stack_ff.pop() {
            for ni in [idx - s_ff, idx + s_ff, idx - 1, idx + 1] {
                if flat_g[ni] == 0 {
                    flat_g[ni] = 2;
                    stack_ff.push(ni);
                }
            }
        }

        let mut filled = Mask2D::zeros(h, w);
        let mut filled_cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                if !valid.get(y, x) {
                    continue;
                }
                let is_air = y >= y_top_seed
                    && y <= y_bot_lim
                    && x >= x_l_seed
                    && x <= x_r_seed
                    && flat_g[(y - y_top_seed + 1) * s_ff + (x - x_l_seed + 1)] == 2;
                if !is_air {
                    filled.set(y, x, true);
                    filled_cnt += 1;
                }
            }
        }
        if (filled_cnt as f64 / valid_px as f64) <= 0.78 {
            let inner_r_sq = (dot_r * 0.9).powi(2);
            let ir_ceil = (dot_r * 0.9).ceil() as isize;
            for d in blue_dots.iter().chain(red_dots.iter()) {
                let ix = d.x.round() as isize;
                let iy = d.y.round() as isize;
                let dy0 = (iy - ir_ceil).max(0) as usize;
                let dy1 = (iy + ir_ceil + 1).min(h as isize) as usize;
                let dx0 = (ix - ir_ceil).max(0) as usize;
                let dx1 = (ix + ir_ceil + 1).min(w as isize) as usize;
                for y in dy0..dy1 {
                    for x in dx0..dx1 {
                        if (x as f64 - d.x).powi(2) + (y as f64 - d.y).powi(2) <= inner_r_sq {
                            filled.set(y, x, false);
                        }
                    }
                }
            }
            clean = clean.bitor(&filled);
        }
    }

    // Clear residual upper-hemisphere halo around player dots
    clear_dot_upper_halos(&mut clean, blue_dots, red_dots, sc_h, 8.0, 7.2, 1.0);
    (clean, bnds)
}

fn clear_dot_upper_halos(
    mask: &mut Mask2D,
    blue_dots: &[DotCandidate],
    red_dots: &[DotCandidate],
    sc_h: f64,
    r_mult: f64,
    r_min: f64,
    foot_mult: f64,
) {
    let h = mask.height;
    let w = mask.width;
    let halo_r = (r_mult * sc_h).max(r_min);
    let halo_r_sq = halo_r * halo_r;
    let foot_margin = foot_mult * sc_h;
    let r_ceil = halo_r.ceil() as isize;
    for d in blue_dots.iter().chain(red_dots.iter()) {
        let ix = d.x.round() as isize;
        let iy = d.y.round() as isize;
        let dy0 = (iy - r_ceil).max(0) as usize;
        let dy1 = ((d.y + foot_margin).floor() as isize + 1)
            .max(0)
            .min(h as isize) as usize;
        let dx0 = (ix - r_ceil).max(0) as usize;
        let dx1 = (ix + r_ceil + 1).min(w as isize) as usize;
        for y in dy0..dy1 {
            if (y as f64) > d.y + foot_margin {
                continue;
            }
            for x in dx0..dx1 {
                if (x as f64 - d.x).powi(2) + (y as f64 - d.y).powi(2) <= halo_r_sq {
                    mask.set(y, x, false);
                }
            }
        }
    }
}

/// Build foreground solid terrain mask + verified overhead-ceiling mask (ONNX hybrid + classic fallback).
pub fn build_terrain_and_ceiling_masks(
    mm_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
    blue_dots: &[DotCandidate],
    red_dots: &[DotCandidate],
    bounds: Option<(usize, usize, usize, usize)>,
    use_onnx: bool,
) -> (Mask2D, Option<Mask2D>, (usize, usize, usize, usize), String) {
    let (classic_mask, bnds) = build_terrain_mask(mm_rgb, box_rect, blue_dots, red_dots, bounds);
    if !use_onnx {
        return (classic_mask, None, bnds, "classic".to_string());
    }
    let Some((solid_prob, ceil_prob)) = predict_minimap_probs(mm_rgb, bnds) else {
        return (classic_mask, None, bnds, "classic".to_string());
    };

    let h = classic_mask.height;
    let w = classic_mask.width;
    let (x1, y1, x2, y2) = bnds;
    let sc_h = (h as f64 / CANON_MM_H as f64).max(0.5);
    let mm_w = x2.saturating_sub(x1).max(1);
    let mm_h = y2.saturating_sub(y1).max(1);

    let mut valid = Mask2D::zeros(h, w);
    let iy1 = (y1 + ((2.5 * sc_h).round() as usize).max(2)).min(h);
    let iy2 = (y2 + 1)
        .saturating_sub(((1.5 * sc_h).round() as usize).max(1))
        .min(h)
        .max(iy1);
    let ix1 = (x1 + ((2.0 * sc_h).round() as usize).max(1)).min(w);
    let ix2 = (x2 + 1)
        .saturating_sub(((2.0 * sc_h).round() as usize).max(1))
        .min(w)
        .max(ix1);
    for y in iy1..iy2 {
        for x in ix1..ix2 {
            valid.set(y, x, true);
        }
    }

    let mut onnx_solid = Mask2D::zeros(h, w);
    for i in 0..onnx_solid.data.len() {
        if valid.data[i] != 0 && solid_prob.data[i] >= 0.58 {
            onnx_solid.data[i] = 1;
        }
    }

    // Universal anti-blur parallax background guard
    let classic_dil2 = dilate_sep(&classic_mask, 2);
    let mut extra_onnx = Mask2D::zeros(h, w);
    for i in 0..extra_onnx.data.len() {
        if onnx_solid.data[i] != 0 && classic_dil2.data[i] == 0 {
            extra_onnx.data[i] = 1;
        }
    }

    if extra_onnx.any() {
        let mut g1 = GridF32::zeros(h, w);
        let mut sharp_map = GridF32::zeros(h, w);
        for y in 0..h {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(h - 1);
            let ym2 = y.saturating_sub(2);
            let yp2 = (y + 2).min(h - 1);
            for x in 0..w {
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(w - 1);
                let xm2 = x.saturating_sub(2);
                let xp2 = (x + 2).min(w - 1);
                let d3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
                    (a[0] - b[0])
                        .abs()
                        .max((a[1] - b[1]).abs())
                        .max((a[2] - b[2]).abs())
                };
                let g1v = d3(mm_rgb.pixel(y, xp1), mm_rgb.pixel(y, xm1))
                    .hypot(d3(mm_rgb.pixel(yp1, x), mm_rgb.pixel(ym1, x)));
                let g3v = d3(mm_rgb.pixel(y, xp2), mm_rgb.pixel(y, xm2))
                    .hypot(d3(mm_rgb.pixel(yp2, x), mm_rgb.pixel(ym2, x)));
                g1.set(y, x, g1v);
                sharp_map.set(y, x, g1v / g3v.max(0.05));
            }
        }
        let (s_mm, v_mm) = rgb_to_sv(mm_rgb);
        let not_onnx_dil = dilate_sep(&onnx_solid.invert(), 1);
        let cm_dil4 = dilate_sep(&classic_mask, 4);

        for comp in connected_components(&extra_onnx) {
            if comp.len() < 80 {
                continue;
            }
            let max_cp = comp
                .xs
                .iter()
                .zip(&comp.ys)
                .map(|(&x, &y)| ceil_prob.get(y, x))
                .fold(0.0f32, f32::max);
            if max_cp >= 0.45 {
                continue;
            }
            let mut sub_m = Mask2D::zeros(h, w);
            for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                sub_m.set(y, x, true);
            }
            let mut sh_edge = Vec::new();
            let mut g1_edge = Vec::new();
            let mut v_edge = Vec::new();
            for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                if not_onnx_dil.get(y, x) && !cm_dil4.get(y, x) {
                    sh_edge.push(sharp_map.get(y, x));
                    g1_edge.push(g1.get(y, x));
                    v_edge.push(v_mm.get(y, x));
                }
            }
            if sh_edge.len() < 24 {
                continue;
            }
            let is_blurred_edge = median_f32(&sh_edge) < 0.46
                && median_f32(&g1_edge) < 0.085
                && percentile_f32(&v_edge, 10.0) > 0.28;

            let not_sub_dil2 = dilate_sep(&sub_m.invert(), 2);
            let mut in_g1 = Vec::new();
            let mut all_g1 = Vec::with_capacity(comp.len());
            let mut all_s = Vec::with_capacity(comp.len());
            let mut all_v = Vec::with_capacity(comp.len());
            let mut mean_y = 0.0f64;
            for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                let gv = g1.get(y, x);
                all_g1.push(gv);
                all_s.push(s_mm.get(y, x));
                all_v.push(v_mm.get(y, x));
                mean_y += y as f64;
                if !not_sub_dil2.get(y, x) {
                    in_g1.push(gv);
                }
            }
            mean_y /= comp.len() as f64;
            let in_g1_med = if !in_g1.is_empty() {
                median_f32(&in_g1)
            } else {
                median_f32(&all_g1)
            };
            let is_hazy_parallax = in_g1_med < 0.068
                && median_f32(&all_s) < 0.22
                && percentile_f32(&all_v, 10.0) > 0.28
                && mean_y < (y1 as f64 + 0.65 * mm_h as f64);

            if is_blurred_edge || is_hazy_parallax {
                for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                    onnx_solid.set(y, x, false);
                }
            }
        }
    }

    // Probability-gated fusion
    let mut fused = Mask2D::zeros(h, w);
    for i in 0..fused.data.len() {
        if valid.data[i] != 0
            && (onnx_solid.data[i] != 0
                || (classic_mask.data[i] != 0 && solid_prob.data[i] >= 0.25))
        {
            fused.data[i] = 1;
        }
    }
    clear_dot_upper_halos(&mut fused, blue_dots, red_dots, sc_h, 7.5, 6.8, 0.5);

    // Post-filter ONNX ceiling channel
    let mut raw_ceil = Mask2D::zeros(h, w);
    for i in 0..raw_ceil.data.len() {
        if ceil_prob.data[i] >= 0.50 && fused.data[i] != 0 {
            raw_ceil.data[i] = 1;
        }
    }
    let mut ceil_clean = Mask2D::zeros(h, w);
    if raw_ceil.any() {
        let y_anchor_max = y1 + ((0.15 * mm_h as f64).round() as usize).max(10);
        let y_floor_cut = y1 + (0.76 * mm_h as f64).round() as usize;
        let min_area = ((75.0 * sc_h * sc_h).round() as usize).max(60);
        let min_cw = ((0.16 * mm_w as f64).round() as usize).max(16);
        let min_ch = ((0.12 * mm_h as f64).round() as usize).max(12);
        for comp in connected_components(&raw_ceil) {
            let cw = comp.width();
            let ch = comp.height();
            if comp.len() < min_area || comp.y1 > y_anchor_max || comp.y2 >= y_floor_cut {
                continue;
            }
            if cw < min_cw || ch < min_ch {
                continue;
            }
            let top_cut = comp.y1 + (ch / 3).max(3);
            let bot_cut = comp.y2.saturating_sub((ch / 3).max(3));
            let mut top_min = usize::MAX;
            let mut top_max = 0usize;
            let mut bot_min = usize::MAX;
            let mut bot_max = 0usize;
            for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                if y <= top_cut {
                    top_min = top_min.min(x);
                    top_max = top_max.max(x);
                }
                if y >= bot_cut {
                    bot_min = bot_min.min(x);
                    bot_max = bot_max.max(x);
                }
            }
            if top_min > top_max || bot_min > bot_max {
                continue;
            }
            let top_w = (top_max - top_min + 1) as f64;
            let bot_w = (bot_max - bot_min + 1) as f64;
            if top_w < (cw as f64 * 0.48).max(mm_w as f64 * 0.14).max(bot_w * 0.72) {
                continue;
            }
            let gap_y1 = (comp.y2 + 2).min(h - 1);
            let gap_y2 = h.min(
                y2.min(comp.y2 + ((0.16 * mm_h as f64).round() as usize).max(12))
                    .max(gap_y1 + 1),
            );
            if gap_y2 > gap_y1 + 3 {
                let bx_lo = x1.max(bot_min);
                let bx_hi = x2.min(bot_max + 1);
                if bx_hi > bx_lo + 4 {
                    let cols = bx_hi - bx_lo;
                    let mut max_air_row = 0.0f64;
                    for y in gap_y1..gap_y2 {
                        let mut air_cnt = 0usize;
                        for x in bx_lo..bx_hi {
                            if !fused.get(y, x) {
                                air_cnt += 1;
                            }
                        }
                        max_air_row = max_air_row.max(air_cnt as f64 / cols as f64);
                    }
                    if max_air_row < 0.45 {
                        continue;
                    }
                }
            }
            for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
                ceil_clean.set(y, x, true);
            }
        }
    }

    (fused, Some(ceil_clean), bnds, "onnx_hybrid".to_string())
}

pub(crate) fn vertical_ppu(det: &FrameDetection, params: &PhysicsParams) -> f64 {
    let bw = det.box_width.unwrap_or(100.0);
    let ppu_x = bw / params.units_per_screen.max(1.0);
    if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
        if bh > 12.0 && (1.1..=2.6).contains(&va) {
            let vert_ups = params.units_per_screen / va;
            let ppu_y = bh / vert_ups.max(1.0);
            if (0.55 * ppu_x..=1.50 * ppu_x).contains(&ppu_y) {
                return ppu_y;
            }
        }
    }
    ppu_x
}

/// Detect whether the minimap has a true overhanging roof/ceiling canopy above `[self_dot..enemy_dot]`.
/// Returns `(has_ceiling, ceiling_bottom_y_orig, roof_coverage_ratio)`.
pub fn detect_overhead_ceiling(det: &FrameDetection) -> (bool, f64, f64) {
    let (Some(mask), Some((bx1, by1, bx2, by2)), Some(sd), Some(ed)) = (
        det.terrain_mask.as_ref(),
        det.minimap_bounds,
        det.self_dot.as_ref(),
        det.enemy_dot.as_ref(),
    ) else {
        return (false, 0.0, 0.0);
    };

    let mh = mask.height;
    let mw = mask.width;
    let scale = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let mm_h = (by2.saturating_sub(by1)).max(1) as f64;
    let mm_w = (bx2.saturating_sub(bx1)).max(1) as f64;

    let mut span_x1 = (sd.x.min(ed.x) * scale).round().max(0.0) as usize;
    let mut span_x2 = (sd.x.max(ed.x) * scale).round().max(0.0) as usize;
    if span_x2.saturating_sub(span_x1) < 12 {
        let mid_x = (0.5 * (sd.x + ed.x) * scale).round() as usize;
        let half = ((0.12 * mm_w * scale).round() as usize).max(12);
        span_x1 = mid_x.saturating_sub(half);
        span_x2 = (mid_x + half).min(mw - 1);
    }
    span_x1 = span_x1.max((bx1 as f64 * scale).round() as usize).min(mw - 1);
    span_x2 = span_x2.min((bx2 as f64 * scale).round() as usize).min(mw - 1);
    if span_x2 <= span_x1 + 4 {
        return (false, 0.0, 0.0);
    }

    let y_top_c = ((by1 as f64 * scale).round() as usize).min(mh - 1);
    let y_roof_anchor_max = y_top_c + ((0.18 * mm_h * scale).round() as usize).max(10);
    let y_players_min = (sd.y.min(ed.y) * scale).round().max(0.0) as usize;
    let y_upper_max = y_players_min
        .saturating_sub(((0.06 * mm_h * scale).round() as usize).max(6))
        .min(mh - 1);
    if y_upper_max <= y_roof_anchor_max {
        return (false, 0.0, 0.0);
    }

    let check_ceil_mask = |cm: &Mask2D| -> Option<(bool, f64, f64)> {
        if cm.height != mh || cm.width != mw {
            return None;
        }
        let cols = span_x2 - span_x1 + 1;
        let mut hit_cols = 0usize;
        let mut max_y = 0usize;
        let mut any = false;
        for x in span_x1..=span_x2 {
            let mut col_hit = false;
            for y in y_top_c..=y_upper_max {
                if cm.get(y, x) {
                    any = true;
                    col_hit = true;
                    max_y = max_y.max(y);
                }
            }
            if col_hit {
                hit_cols += 1;
            }
        }
        if any {
            let cov = hit_cols as f64 / cols as f64;
            if cov >= 0.22 && max_y > y_top_c + (0.15 * mm_h * scale).round() as usize {
                return Some((true, max_y as f64 / scale.max(1e-3), round_n(cov, 3)));
            }
        }
        Some((false, 0.0, 0.0))
    };

    if det.terrain_source == "onnx_hybrid" {
        if let Some(ref cm) = det.ceiling_mask {
            if let Some(res) = check_ceil_mask(cm) {
                return res;
            }
        }
    } else if let Some(ref cm) = det.ceiling_mask {
        if cm.any() {
            if let Some((true, bot_y, cov)) = check_ceil_mask(cm) {
                return (true, bot_y, cov);
            }
        }
    }

    let band_h = y_upper_max - y_top_c + 1;
    let span_w = span_x2 - span_x1 + 1;
    let mut upper_band = Mask2D::zeros(band_h, span_w);
    for ry in 0..band_h {
        for rx in 0..span_w {
            upper_band.set(ry, rx, mask.get(y_top_c + ry, span_x1 + rx));
        }
    }
    if !upper_band.any() {
        return (false, 0.0, 0.0);
    }

    let mut roof_cols = vec![false; span_w];
    let mut max_roof_bot = 0usize;
    let min_ch = ((0.14 * mm_h * scale).round() as usize).max(14);
    let min_cw = ((0.16 * mm_w * scale).round() as usize).max(16);

    for comp in connected_components(&upper_band) {
        let comp_w = comp.width();
        let comp_h = comp.height();
        let anchored_top = (y_top_c + comp.y1) <= y_roof_anchor_max;
        if !(anchored_top && comp_h >= min_ch && comp_w >= min_cw) {
            continue;
        }
        let top_cut = comp.y1 + (comp_h / 3).max(4);
        let bot_cut = comp.y2.saturating_sub((comp_h / 3).max(4));
        let mut top_min = usize::MAX;
        let mut top_max = 0usize;
        let mut bot_min = usize::MAX;
        let mut bot_max = 0usize;
        for (&x, &y) in comp.xs.iter().zip(&comp.ys) {
            if y <= top_cut {
                top_min = top_min.min(x);
                top_max = top_max.max(x);
            }
            if y >= bot_cut {
                bot_min = bot_min.min(x);
                bot_max = bot_max.max(x);
            }
        }
        if top_min > top_max {
            continue;
        }
        let top_w = (top_max - top_min + 1) as f64;
        let bot_w = if bot_min <= bot_max {
            (bot_max - bot_min + 1) as f64
        } else {
            comp_w as f64
        };
        if top_w < (comp_w as f64 * 0.50).max(mm_w * scale * 0.14).max(bot_w * 0.78) {
            continue;
        }
        let bot_abs = y_top_c + comp.y2;
        let gap_y1 = (bot_abs + 2).min(mh - 1);
        let gap_y2 = mh.min(y_players_min.saturating_sub(2).max(gap_y1 + 1));
        if gap_y2 > gap_y1 {
            let mut max_air = 0.0f64;
            for y in gap_y1..gap_y2 {
                let mut air_cnt = 0usize;
                for rx in comp.x1..=comp.x2 {
                    if !mask.get(y, span_x1 + rx) {
                        air_cnt += 1;
                    }
                }
                max_air = max_air.max(air_cnt as f64 / comp_w as f64);
            }
            if max_air < 0.45 {
                continue;
            }
        }
        for rc in &mut roof_cols[comp.x1..=comp.x2] {
            *rc = true;
        }
        max_roof_bot = max_roof_bot.max(bot_abs);
    }

    let cov = roof_cols.iter().filter(|&&b| b).count() as f64 / span_w as f64;
    let has_ceil = cov >= 0.25 && max_roof_bot > y_top_c + (0.18 * mm_h * scale).round() as usize;
    (has_ceil, max_roof_bot as f64 / scale.max(1e-3), round_n(cov, 3))
}

/// Project a firing solution onto the live minimap and measure terrain/building collisions.
#[allow(clippy::too_many_arguments)]
pub fn check_trajectory_obstruction(
    det: &FrameDetection,
    solution: &ShotSolution,
    dx: f64,
    dy: f64,
    wind_eff: f64,
    params: &PhysicsParams,
    num_points: usize,
    shell_radius_px: usize,
    overhead_ceiling: Option<(bool, f64, f64)>,
) -> ObstructionResult {
    let (Some(sd), Some(ed), Some(bw), Some(facing)) = (
        det.self_dot.as_ref(),
        det.enemy_dot.as_ref(),
        det.box_width,
        det.facing,
    ) else {
        return ObstructionResult::default();
    };
    if bw <= 20.0 {
        return ObstructionResult::default();
    }

    let ppu_x = bw / params.units_per_screen.max(1.0);
    let ppu_y = vertical_ppu(det, params);
    let lift = (bw * 0.026).max(2.2);
    let sx = sd.x;
    let sy = sd.y - lift;
    let ex = ed.x;
    let ey = ed.y - lift;

    let traj = sample_trajectory(solution, dx, dy, wind_eff, params, num_points);
    let mm_pts: Vec<(f64, f64)> = traj
        .iter()
        .map(|&(wx, wy)| (sx + wx * (facing as f64) * ppu_x, sy - wy * ppu_y))
        .collect();

    let (Some(base_mask), Some((bx1, by1, bx2, by2))) =
        (det.terrain_mask.as_ref(), det.minimap_bounds)
    else {
        return ObstructionResult {
            blocked: false,
            minimap_points: mm_pts,
            hit_progress: 1.0,
            ..Default::default()
        };
    };

    let dilated;
    let t_mask = if shell_radius_px > 0 {
        dilated = dilate_sep(base_mask, shell_radius_px);
        &dilated
    } else {
        base_mask
    };
    let mh = t_mask.height;
    let mw = t_mask.width;
    let (has_ceil, ceil_bot_y, _) =
        overhead_ceiling.unwrap_or_else(|| detect_overhead_ceiling(det));

    let self_clr_sq = (bw * 0.028).max(4.2).powi(2);
    let target_clr_sq = (bw * 0.036).max(4.8).powi(2);
    let scale = det.terrain_scale;
    let total = mm_pts.len().saturating_sub(1).max(1) as f64;

    let mut first_hit: Option<(f64, f64)> = None;
    let mut first_prog = 1.0f64;
    let mut first_hit_dist_u = 0.0f64;
    let mut solid_dist_u = 0.0f64;
    let mut first_seg_u = 0.0f64;
    let mut max_seg_u = 0.0f64;
    let mut seg_count = 0usize;
    let mut in_solid = false;
    let mut cur_seg_u = 0.0f64;
    let mut gap_air_u = 0.0f64;
    let mut oob = false;
    let mut ceil_hit = false;
    let launch_skip_idx = (mm_pts.len() / 8).max(12);

    let close_seg = |in_solid: &mut bool,
                     cur_seg_u: &mut f64,
                     gap_air_u: &mut f64,
                     seg_count: &mut usize,
                     first_seg_u: &mut f64,
                     max_seg_u: &mut f64| {
        if *in_solid && *cur_seg_u > 0.0 {
            *seg_count += 1;
            if *seg_count == 1 {
                *first_seg_u = *cur_seg_u;
            }
            if *cur_seg_u > *max_seg_u {
                *max_seg_u = *cur_seg_u;
            }
        }
        *in_solid = false;
        *cur_seg_u = 0.0;
        *gap_air_u = 0.0;
    };

    let inv_ppu_x = 1.0 / ppu_x.max(1e-3);
    let inv_ppu_y = 1.0 / ppu_y.max(1e-3);
    let (mut prev_mx, mut prev_my) = mm_pts.first().copied().unwrap_or((sx, sy));

    for (idx, &(mx, my)) in mm_pts.iter().enumerate() {
        if idx < launch_skip_idx
            && my <= sy + 2.5
            && (mx - sx).powi(2) + (my - sy).powi(2) < self_clr_sq
        {
            if in_solid {
                let step_du = if idx > 0 {
                    ((mx - prev_mx) * inv_ppu_x).hypot((my - prev_my) * inv_ppu_y)
                } else {
                    0.15
                };
                gap_air_u += step_du.max(0.05);
                if gap_air_u > 0.22 {
                    close_seg(
                        &mut in_solid,
                        &mut cur_seg_u,
                        &mut gap_air_u,
                        &mut seg_count,
                        &mut first_seg_u,
                        &mut max_seg_u,
                    );
                }
            }
            prev_mx = mx;
            prev_my = my;
            continue;
        }
        if (mx - ex).powi(2) + (my - ey).powi(2) < target_clr_sq {
            if in_solid {
                close_seg(
                    &mut in_solid,
                    &mut cur_seg_u,
                    &mut gap_air_u,
                    &mut seg_count,
                    &mut first_seg_u,
                    &mut max_seg_u,
                );
            }
            prev_mx = mx;
            prev_my = my;
            continue;
        }
        if my < by1 as f64 {
            if has_ceil {
                if first_hit.is_none() {
                    first_hit = Some((mx, by1 as f64));
                    first_prog = idx as f64 / total;
                    first_hit_dist_u =
                        ((mx - sx) * inv_ppu_x).hypot((by1 as f64 - sy) * inv_ppu_y);
                }
                oob = true;
                ceil_hit = true;
                solid_dist_u += 0.25;
                in_solid = true;
                cur_seg_u += 0.25;
                gap_air_u = 0.0;
            } else if in_solid {
                close_seg(
                    &mut in_solid,
                    &mut cur_seg_u,
                    &mut gap_air_u,
                    &mut seg_count,
                    &mut first_seg_u,
                    &mut max_seg_u,
                );
            }
            prev_mx = mx;
            prev_my = my;
            continue;
        }
        if my > by2 as f64 || mx < bx1 as f64 || mx > bx2 as f64 {
            if first_hit.is_none() {
                first_hit = Some((mx, my));
                first_prog = idx as f64 / total;
                first_hit_dist_u = ((mx - sx) * inv_ppu_x).hypot((my - sy) * inv_ppu_y);
            }
            oob = true;
            solid_dist_u += 0.25;
            in_solid = true;
            cur_seg_u += 0.25;
            gap_air_u = 0.0;
            prev_mx = mx;
            prev_my = my;
            continue;
        }
        let ix = (mx * scale).round() as isize;
        let iy = (my * scale).round() as isize;
        if iy >= 0
            && (iy as usize) < mh
            && ix >= 0
            && (ix as usize) < mw
            && t_mask.get(iy as usize, ix as usize)
        {
            let step_du = if idx > 0 {
                ((mx - prev_mx) * inv_ppu_x).hypot((my - prev_my) * inv_ppu_y)
            } else {
                0.15
            };
            if first_hit.is_none() {
                first_hit = Some((mx, my));
                first_prog = idx as f64 / total;
                first_hit_dist_u = ((mx - sx) * inv_ppu_x).hypot((my - sy) * inv_ppu_y);
            }
            if has_ceil && my <= ceil_bot_y + 4.0 {
                ceil_hit = true;
            }
            let d_add = step_du.max(0.08);
            solid_dist_u += d_add;
            in_solid = true;
            cur_seg_u += d_add;
            gap_air_u = 0.0;
        } else if in_solid {
            let step_du = if idx > 0 {
                ((mx - prev_mx) * inv_ppu_x).hypot((my - prev_my) * inv_ppu_y)
            } else {
                0.15
            };
            gap_air_u += step_du.max(0.05);
            if gap_air_u > 0.22 {
                close_seg(
                    &mut in_solid,
                    &mut cur_seg_u,
                    &mut gap_air_u,
                    &mut seg_count,
                    &mut first_seg_u,
                    &mut max_seg_u,
                );
            }
        }
        prev_mx = mx;
        prev_my = my;
    }

    close_seg(
        &mut in_solid,
        &mut cur_seg_u,
        &mut gap_air_u,
        &mut seg_count,
        &mut first_seg_u,
        &mut max_seg_u,
    );

    ObstructionResult {
        blocked: first_hit.is_some(),
        hit_point: first_hit,
        hit_progress: first_prog,
        solid_distance_units: solid_dist_u,
        out_of_bounds: oob,
        ceiling_blocked: ceil_hit,
        minimap_points: mm_pts,
        first_segment_units: first_seg_u,
        max_segment_units: max_seg_u,
        segment_count: seg_count,
        first_hit_dist_units: first_hit_dist_u,
    }
}

/// Recommend all reachable tiers (`高抛 / 半抛 / 低抛`) with obstruction metadata & easiest-to-dig fallback.
#[allow(clippy::too_many_arguments)]
pub fn recommend_tiered_shots(
    dx: f64,
    dy: f64,
    wind_eff: f64,
    angle_min: f64,
    angle_max: f64,
    params: &PhysicsParams,
    det: Option<&FrameDetection>,
    sector_min: Option<f64>,
    sector_max: Option<f64>,
) -> Vec<TierRecommendation> {
    let a_lo = (angle_min.round() as i32).max(1);
    let a_hi = (angle_max.round() as i32).min(89);
    if a_lo > a_hi || dx <= 1e-4 {
        return Vec::new();
    }

    let (has_sector, sec_lo, sec_hi) = match (sector_min, sector_max) {
        (Some(lo), Some(hi)) if hi - lo >= 6.0 => {
            (true, (lo - 0.5).ceil() as i32, (hi + 0.5).floor() as i32)
        }
        _ => (false, a_lo, a_hi),
    };
    let in_sector = |ang: i32| !has_sector || (sec_lo <= ang && ang <= sec_hi);

    let has_terrain = det.is_some_and(|d| {
        d.terrain_mask.is_some()
            && d.self_dot.is_some()
            && d.enemy_dot.is_some()
            && d.box_width.is_some()
    });
    let ceil_info = if has_terrain {
        det.map(detect_overhead_ceiling).unwrap_or((false, 0.0, 0.0))
    } else {
        (false, 0.0, 0.0)
    };

    let mut sol_cache: HashMap<i32, Option<ShotSolution>> = HashMap::new();
    let mut obs_cache: HashMap<i32, ObstructionResult> = HashMap::new();

    let eval_angle = |ang: i32,
                      label: &str,
                      sol_cache: &mut HashMap<i32, Option<ShotSolution>>,
                      obs_cache: &mut HashMap<i32, ObstructionResult>|
     -> Option<(ShotSolution, ObstructionResult)> {
        if ang < a_lo || ang > a_hi {
            return None;
        }
        let sol = sol_cache
            .entry(ang)
            .or_insert_with(|| {
                solve_force_for_angle(dx, dy, wind_eff, ang as f64, params, 100.0, false, Some(label))
            })
            .clone()?;
        let obs = obs_cache
            .entry(ang)
            .or_insert_with(|| {
                if has_terrain {
                    if let Some(d) = det {
                        return check_trajectory_obstruction(
                            d,
                            &sol,
                            dx,
                            dy,
                            wind_eff,
                            params,
                            140,
                            0,
                            Some(ceil_info),
                        );
                    }
                }
                ObstructionResult {
                    blocked: false,
                    hit_progress: 1.0,
                    ..Default::default()
                }
            })
            .clone();
        Some((sol, obs))
    };

    let dig_cost = |ang: i32, obs: &ObstructionResult, pref: f64| -> f64 {
        let sec_pen = if in_sector(ang) { 0.0 } else { 0.85 };
        let ceil_pen = if obs.ceiling_blocked { 24.0 } else { 0.0 };
        let multi_wall = obs.segment_count.saturating_sub(1) as f64 * 0.35;
        let self_blast = if obs.first_hit_dist_units > 0.0
            && obs.first_hit_dist_units < 1.05
            && obs.first_segment_units >= 0.70
        {
            0.65
        } else {
            0.0
        };
        let crust_bonus = if obs.hit_progress >= 0.78
            && obs.solid_distance_units <= 1.25
            && !obs.ceiling_blocked
        {
            -0.22
        } else {
            0.0
        };
        (if obs.out_of_bounds { 500.0 } else { 0.0 })
            + ceil_pen
            + obs.solid_distance_units
            + 0.45 * obs.first_segment_units
            + multi_wall
            + self_blast
            + crust_bonus
            + sec_pen
            + 0.004 * (ang as f64 - pref).abs()
    };

    let pick_tier = |tier_name: &str,
                         order: &[i32],
                         pref_angle: f64,
                         used: &mut HashSet<i32>,
                         sol_cache: &mut HashMap<i32, Option<ShotSolution>>,
                         obs_cache: &mut HashMap<i32, ObstructionResult>|
     -> Option<TierRecommendation> {
        let ordered: Vec<i32> = if has_sector {
            order
                .iter()
                .copied()
                .filter(|&a| in_sector(a))
                .chain(order.iter().copied().filter(|&a| !in_sector(a)))
                .collect()
        } else {
            order.to_vec()
        };
        let mut best_blocked: Option<(f64, ShotSolution, ObstructionResult, bool)> = None;
        let mut first_clear_fb: Option<(ShotSolution, ObstructionResult, bool)> = None;
        let mut saw_blocked = false;
        for ang in ordered {
            if used.contains(&ang) {
                continue;
            }
            let Some((mut sol, obs)) = eval_angle(ang, tier_name, sol_cache, obs_cache) else {
                continue;
            };
            let oos = !in_sector(ang);
            if !obs.blocked {
                if saw_blocked && has_terrain {
                    let n_lo = eval_angle(ang - 1, tier_name, sol_cache, obs_cache);
                    let n_hi = eval_angle(ang + 1, tier_name, sol_cache, obs_cache);
                    let lip_graze = n_lo.is_some_and(|(_, o)| o.blocked)
                        || n_hi.is_some_and(|(_, o)| o.blocked);
                    if lip_graze {
                        if first_clear_fb.is_none() {
                            first_clear_fb = Some((sol, obs, oos));
                        }
                        continue;
                    }
                }
                sol.label = tier_name.to_string();
                sol.tag = tier_name.to_string();
                used.insert(sol.angle_deg.round() as i32);
                return Some(TierRecommendation {
                    tier_name: tier_name.to_string(),
                    solution: sol,
                    obstruction: obs,
                    is_dig_fallback: false,
                    out_of_sector: oos,
                });
            }
            saw_blocked = true;
            let cost = dig_cost(ang, &obs, pref_angle);
            if best_blocked.as_ref().is_none_or(|b| cost < b.0) {
                sol.label = tier_name.to_string();
                sol.tag = tier_name.to_string();
                best_blocked = Some((cost, sol, obs, oos));
            }
        }
        if let Some((mut sol, obs, oos)) = first_clear_fb {
            sol.label = tier_name.to_string();
            sol.tag = tier_name.to_string();
            used.insert(sol.angle_deg.round() as i32);
            return Some(TierRecommendation {
                tier_name: tier_name.to_string(),
                solution: sol,
                obstruction: obs,
                is_dig_fallback: false,
                out_of_sector: oos,
            });
        }
        if let Some((_, sol, obs, oos)) = best_blocked {
            used.insert(sol.angle_deg.round() as i32);
            return Some(TierRecommendation {
                tier_name: tier_name.to_string(),
                solution: sol,
                obstruction: obs,
                is_dig_fallback: false,
                out_of_sector: oos,
            });
        }
        None
    };

    let mut recs: Vec<TierRecommendation> = Vec::new();
    let mut used: HashSet<i32> = HashSet::new();

    // 1. 高抛
    let hi_lo = a_lo.max(66);
    if hi_lo <= a_hi {
        let ideal_hi = solve_angle_for_target_force(
            dx,
            dy,
            wind_eff,
            95.0,
            hi_lo as f64,
            a_hi as f64,
            params,
            true,
            None,
        );
        let seed_hi = ideal_hi
            .map(|s| s.angle_deg.round() as i32)
            .unwrap_or_else(|| ((90.0 - dx).round() as i32).clamp(hi_lo, a_hi));
        let mut hi_order: Vec<i32> = (hi_lo..=a_hi).collect();
        hi_order.sort_by_key(|&a| (a - seed_hi).abs());
        if let Some(rec) = pick_tier(
            "高抛",
            &hi_order,
            seed_hi as f64,
            &mut used,
            &mut sol_cache,
            &mut obs_cache,
        ) {
            recs.push(rec);
        }
    }

    // 2. 半抛
    let mid_lo = a_lo.max(46);
    let mid_hi = a_hi.min(65);
    if mid_lo <= mid_hi {
        let ideal_mid = solve_angle_for_target_force(
            dx,
            dy,
            wind_eff,
            60.0,
            mid_lo as f64,
            mid_hi as f64,
            params,
            true,
            None,
        );
        let seed_mid = ideal_mid
            .map(|s| s.angle_deg.round() as i32)
            .unwrap_or_else(|| 55.clamp(mid_lo, mid_hi));
        let mut mid_order: Vec<i32> = (mid_lo..=mid_hi).collect();
        mid_order.sort_by_key(|&a| (a - seed_mid).abs());
        if let Some(rec) = pick_tier(
            "半抛",
            &mid_order,
            seed_mid as f64,
            &mut used,
            &mut sol_cache,
            &mut obs_cache,
        ) {
            recs.push(rec);
        }
    }

    // 3. 低抛
    let low_lo = a_lo.max(15);
    let low_hi = a_hi.min(45);
    if low_lo <= low_hi {
        let mut low_order: Vec<i32> = (low_lo..=low_hi).collect();
        low_order.sort_by_key(|&a| ((a - 32).abs(), a));
        if a_lo < low_lo {
            for a in (a_lo..low_lo).rev() {
                low_order.push(a);
            }
        }
        if let Some(rec) = pick_tier(
            "低抛",
            &low_order,
            32.0,
            &mut used,
            &mut sol_cache,
            &mut obs_cache,
        ) {
            recs.push(rec);
        }
    } else if a_lo <= low_hi {
        let low_order: Vec<i32> = (a_lo..=low_hi).rev().collect();
        if let Some(rec) = pick_tier(
            "低抛",
            &low_order,
            32.0,
            &mut used,
            &mut sol_cache,
            &mut obs_cache,
        ) {
            recs.push(rec);
        }
    }

    if recs.is_empty() {
        return recs;
    }

    // 4. All-blocked fallback marking
    if recs.iter().all(|r| r.obstruction.blocked) {
        let mut best_idx = (0..recs.len())
            .min_by(|&i, &j| {
                let ci = dig_cost(
                    recs[i].solution.angle_deg.round() as i32,
                    &recs[i].obstruction,
                    48.0,
                );
                let cj = dig_cost(
                    recs[j].solution.angle_deg.round() as i32,
                    &recs[j].obstruction,
                    48.0,
                );
                ci.total_cmp(&cj)
            })
            .unwrap_or(0);
        let mut best_cost = dig_cost(
            recs[best_idx].solution.angle_deg.round() as i32,
            &recs[best_idx].obstruction,
            48.0,
        );
        if a_lo < 15 {
            for ang in a_lo..15.min(a_hi + 1) {
                if let Some((mut sol, obs)) = eval_angle(ang, "低抛", &mut sol_cache, &mut obs_cache)
                {
                    let c = dig_cost(ang, &obs, 48.0);
                    if c + 0.05 < best_cost {
                        best_cost = c;
                        sol.label = "低抛".to_string();
                        sol.tag = "低抛".to_string();
                        let new_rec = TierRecommendation {
                            tier_name: "低抛".to_string(),
                            solution: sol,
                            obstruction: obs,
                            is_dig_fallback: false,
                            out_of_sector: !in_sector(ang),
                        };
                        if let Some(low_idx) = recs.iter().position(|r| r.tier_name == "低抛") {
                            recs[low_idx] = new_rec;
                            best_idx = low_idx;
                        } else {
                            recs.push(new_rec);
                            best_idx = recs.len() - 1;
                        }
                    }
                }
            }
        }
        recs[best_idx].is_dig_fallback = true;
    }

    recs
}

#[derive(Debug)]
struct TerrainCacheInner {
    last_box_color: Option<String>,
    shape: Option<(usize, usize)>,
    bounds: Option<(usize, usize, usize, usize)>,
    thumb: Option<RgbF32>,
    box_work: Option<[f64; 4]>,
    dots_xy: Vec<(f64, f64)>,
    solid_mask: Option<Mask2D>,
    ceil_mask: Option<Mask2D>,
    source: String,
    reuse_count: usize,
    hits: usize,
    misses: usize,
}

/// Thread-safe cross-frame cache for minimap terrain/ceiling segmentation & viewport box hint.
#[derive(Debug)]
pub struct MinimapTerrainCache {
    max_reuse: usize,
    stride: usize,
    inner: Mutex<TerrainCacheInner>,
}

impl Default for MinimapTerrainCache {
    fn default() -> Self {
        Self::new(6, 5)
    }
}

impl MinimapTerrainCache {
    pub fn new(max_reuse_frames: usize, stride: usize) -> Self {
        Self {
            max_reuse: max_reuse_frames.max(1),
            stride: stride.max(2),
            inner: Mutex::new(TerrainCacheInner {
                last_box_color: None,
                shape: None,
                bounds: None,
                thumb: None,
                box_work: None,
                dots_xy: Vec::new(),
                solid_mask: None,
                ceil_mask: None,
                source: String::new(),
                reuse_count: 0,
                hits: 0,
                misses: 0,
            }),
        }
    }

    pub fn reset(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.last_box_color = None;
            g.shape = None;
            g.bounds = None;
            g.thumb = None;
            g.box_work = None;
            g.dots_xy.clear();
            g.solid_mask = None;
            g.ceil_mask = None;
            g.source.clear();
            g.reuse_count = 0;
        }
    }

    pub fn last_box_color(&self) -> Option<String> {
        self.inner.lock().ok().and_then(|g| g.last_box_color.clone())
    }

    pub fn set_last_box_color(&self, color: Option<String>) {
        if let Ok(mut g) = self.inner.lock() {
            if color.is_some() {
                g.last_box_color = color;
            }
        }
    }

    pub fn stats(&self) -> (usize, usize) {
        self.inner.lock().map(|g| (g.hits, g.misses)).unwrap_or((0, 0))
    }

    fn build_ignore_mask(
        &self,
        th: usize,
        tw: usize,
        x1: usize,
        y1: usize,
        box_work: Option<[f64; 4]>,
        dots_xy: &[(f64, f64)],
    ) -> Mask2D {
        let mut ig = Mask2D::zeros(th, tw);
        let st = self.stride as f64;
        if let Some([bx1f, by1f, bx2f, by2f]) = box_work {
            let bx1 = ((bx1f - x1 as f64) / st).round() as isize;
            let by1 = ((by1f - y1 as f64) / st).round() as isize;
            let bx2 = ((bx2f - x1 as f64) / st).round() as isize;
            let by2 = ((by2f - y1 as f64) / st).round() as isize;
            for r_y in [by1, by2] {
                let ry_lo = (r_y - 1).max(0) as usize;
                let ry_hi = (r_y + 2).max(0).min(th as isize) as usize;
                let rx_lo = (bx1 - 1).max(0) as usize;
                let rx_hi = (bx2 + 2).max(0).min(tw as isize) as usize;
                for y in ry_lo..ry_hi {
                    for x in rx_lo..rx_hi {
                        ig.set(y, x, true);
                    }
                }
            }
            for c_x in [bx1, bx2] {
                let ry_lo = (by1 - 1).max(0) as usize;
                let ry_hi = (by2 + 2).max(0).min(th as isize) as usize;
                let rx_lo = (c_x - 1).max(0) as usize;
                let rx_hi = (c_x + 2).max(0).min(tw as isize) as usize;
                for y in ry_lo..ry_hi {
                    for x in rx_lo..rx_hi {
                        ig.set(y, x, true);
                    }
                }
            }
        }
        for &(dx, dy) in dots_xy {
            let cx = ((dx - x1 as f64) / st).round() as isize;
            let cy = ((dy - y1 as f64) / st).round() as isize;
            let ry_lo = (cy - 2).max(0) as usize;
            let ry_hi = (cy + 3).max(0).min(th as isize) as usize;
            let rx_lo = (cx - 2).max(0) as usize;
            let rx_hi = (cx + 3).max(0).min(tw as isize) as usize;
            for y in ry_lo..ry_hi {
                for x in rx_lo..rx_hi {
                    ig.set(y, x, true);
                }
            }
        }
        ig
    }

    pub fn get_or_build(
        &self,
        mm_work: &RgbF32,
        box_work: Option<[f64; 4]>,
        blues_w: &[DotCandidate],
        reds_w: &[DotCandidate],
        bounds: (usize, usize, usize, usize),
    ) -> (Mask2D, Option<Mask2D>, (usize, usize, usize, usize), String) {
        let h = mm_work.height;
        let w = mm_work.width;
        let (x1, y1, x2, y2) = bounds;
        let cropped = mm_work.crop(x1, y1, (x2 + 1).min(w), (y2 + 1).min(h));
        let thumb = cropped.downsample_step(self.stride, self.stride);
        let cur_dots: Vec<(f64, f64)> = blues_w
            .iter()
            .chain(reds_w.iter())
            .map(|d| (d.x, d.y))
            .collect();

        if let Ok(mut g) = self.inner.lock() {
            let can_check = g.solid_mask.is_some()
                && g.thumb.is_some()
                && g.shape == Some((h, w))
                && g.bounds == Some(bounds)
                && g.thumb
                    .as_ref()
                    .is_some_and(|t| t.height == thumb.height && t.width == thumb.width)
                && g.reuse_count < self.max_reuse;
            if can_check {
                let prev_thumb = g.thumb.as_ref().unwrap();
                let th = thumb.height;
                let tw = thumb.width;
                let ig1 = self.build_ignore_mask(th, tw, x1, y1, box_work, &cur_dots);
                let ig2 = self.build_ignore_mask(th, tw, x1, y1, g.box_work, &g.dots_xy);
                let mut valid_n = 0usize;
                let mut diff_sum = 0.0f64;
                let mut changed_n = 0usize;
                for y in 0..th {
                    for x in 0..tw {
                        if ig1.get(y, x) || ig2.get(y, x) {
                            continue;
                        }
                        let p1 = thumb.pixel(y, x);
                        let p2 = prev_thumb.pixel(y, x);
                        let d = (p1[0] - p2[0])
                            .abs()
                            .max((p1[1] - p2[1]).abs())
                            .max((p1[2] - p2[2]).abs());
                        valid_n += 1;
                        diff_sum += d as f64;
                        if d > 0.13 {
                            changed_n += 1;
                        }
                    }
                }
                if valid_n >= 60
                    && (diff_sum / valid_n as f64) < 0.020
                    && (changed_n as f64 / valid_n as f64) < 0.012
                {
                    g.reuse_count += 1;
                    g.hits += 1;
                    let mut solid_out = g.solid_mask.as_ref().unwrap().clone();
                    let ceil_out = g.ceil_mask.clone();
                    let src_out = g.source.clone();
                    if !cur_dots.is_empty() {
                        let sc_h = (h as f64 / CANON_MM_H as f64).max(0.5);
                        clear_dot_upper_halos(&mut solid_out, blues_w, reds_w, sc_h, 7.5, 6.8, 0.5);
                    }
                    return (solid_out, ceil_out, bounds, src_out);
                }
            }
        }

        let (t_mask, c_mask, out_bnds, t_src) =
            build_terrain_and_ceiling_masks(mm_work, box_work, blues_w, reds_w, Some(bounds), true);
        if let Ok(mut g) = self.inner.lock() {
            g.shape = Some((h, w));
            g.bounds = Some(bounds);
            g.thumb = Some(thumb);
            g.box_work = box_work;
            g.dots_xy = cur_dots;
            g.solid_mask = Some(t_mask.clone());
            g.ceil_mask = c_mask.clone();
            g.source = t_src.clone();
            g.reuse_count = 0;
            g.misses += 1;
        }
        (t_mask, c_mask, out_bnds, t_src)
    }
}

/// Structural terrain foundation analysis beneath any character (`self_dot` or `enemy_dot`),
/// quantifying pit-drop lethality (enemy) and void-fall survival risk (self).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TerrainFoundationAnalysis {
    /// Vertical thickness of continuous solid floor beneath the character (in physical screen units).
    pub floor_thickness_u: f64,
    /// True iff open void lies directly beneath this floor slab all the way to the map bottom
    /// (punching through drops the character out of the map for an instant kill!).
    pub true_void_to_bottom: bool,
    /// True iff another lower solid platform/deck exists below this floor slab
    /// (digging drops them to a lower level rather than instant out-of-map death).
    pub has_lower_shelf: bool,
    /// True iff solid terrain extends continuously to the bottom border of the map.
    pub grounded_to_bottom: bool,
    /// Open vertical void drop height below the bottom of this floor slab (in physical units).
    pub void_drop_u: f64,
    /// Distance to the nearest horizontal cliff edge over open void (`>= 3.0` if far from cliffs).
    pub cliff_edge_dist_u: f64,
    /// Direction of nearest cliff edge (`-1` left, `+1` right, `0` none within 3.0 units).
    pub cliff_side: i32,
    /// True iff steep solid walls enclose the character on BOTH left and right sides (vertical pit/shaft).
    pub in_narrow_shaft: bool,
    /// Local solid fraction directly beneath the character (`0.0..1.0`), used for online crater/indestructible checks.
    pub under_solid_ratio: f64,
}

/// Analyze the structural terrain foundation beneath `dot_xy_orig` (original minimap coordinates)
/// using `det.terrain_mask` and `det.minimap_bounds`.
pub fn analyze_terrain_foundation(
    det: &FrameDetection,
    dot_xy_orig: (f64, f64),
    units_per_screen: f64,
) -> Option<TerrainFoundationAnalysis> {
    let mask = det.terrain_mask.as_ref()?;
    let (bx1_u, by1_u, bx2_u, by2_u) = det.minimap_bounds?;
    let bw = det.box_width.filter(|&w| w > 15.0)?;
    let sc = if det.terrain_scale > 0.0 {
        det.terrain_scale
    } else {
        1.0
    };
    let h = mask.height;
    let w = mask.width;
    if h < 12 || w < 12 {
        return None;
    }

    let ups = units_per_screen.max(1.0);
    let ppu_x = bw / ups;
    let mut ppu_y = ppu_x;
    if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
        if bh > 12.0 && (1.1..=2.6).contains(&va) {
            let cand_y = bh / (ups / va).max(1.0);
            if 0.55 * ppu_x <= cand_y && cand_y <= 1.50 * ppu_x {
                ppu_y = cand_y;
            }
        }
    }
    let ppu_x_s = (ppu_x * sc).max(2.0);
    let ppu_y_s = (ppu_y * sc).max(2.0);

    let bx1_s = ((bx1_u as f64 * sc).round() as usize).min(w.saturating_sub(2));
    let by1_s = ((by1_u as f64 * sc).round() as usize).min(h.saturating_sub(2));
    let bx2_s = ((bx2_u as f64 * sc).round() as usize).clamp(bx1_s + 2, w - 1);
    let by2_s = ((by2_u as f64 * sc).round() as usize).clamp(by1_s + 2, h - 1);

    let cx = ((dot_xy_orig.0 * sc).round() as isize).clamp(bx1_s as isize, bx2_s as isize) as usize;
    let cy = ((dot_xy_orig.1 * sc).round() as isize).clamp(by1_s as isize, by2_s as isize) as usize;

    let max_foot_search = (cy + (2.8 * ppu_y_s).round() as usize).min(by2_s);
    let y_start = cy.saturating_sub(3).max(by1_s);

    let mut col_thicks = Vec::with_capacity(5);
    let mut col_tops = Vec::with_capacity(5);
    let mut col_bots = Vec::with_capacity(5);
    let mut void_votes = 0usize;
    let mut shelf_votes = 0usize;
    let mut col_void_drops = Vec::with_capacity(5);

    // Real open void chasms beneath floating islands/bridges exceed ~1.55 screen units and sit
    // clearly above the minimap's bottom bezel; a 0.5..1.0u dark band at the bottom edge of a
    // grounded map (e.g. MushroomForest / decorative grass border) is NOT a void drop!
    let mm_h_s = by2_s.saturating_sub(by1_s).max(1) as f64;
    let min_void_gap_px = ((1.55 * ppu_y_s).round() as usize)
        .max((0.10 * mm_h_s).round() as usize)
        .max(10);
    let min_shelf_thick_px = (0.45 * ppu_y_s).round().max(3.0) as usize;

    let mut probe_cols = |offsets: &[isize]| -> usize {
        for &dx_i in offsets {
            let col_x = (cx as isize + dx_i).clamp(bx1_s as isize, bx2_s as isize) as usize;
            let Some(y_top) = (y_start..=max_foot_search).find(|&y| mask.get(y, col_x)) else {
                continue;
            };
            let mut y_bot = y_top;
            let mut air_streak = 0usize;
            for y in y_top..=by2_s {
                if mask.get(y, col_x) {
                    y_bot = y + 1;
                    air_streak = 0;
                } else {
                    air_streak += 1;
                    if air_streak >= 2 {
                        break;
                    }
                }
            }
            let thick_px = y_bot.saturating_sub(y_top);
            col_tops.push(y_top as f64);
            col_bots.push(y_bot as f64);
            col_thicks.push(thick_px as f64 / ppu_y_s);

            let rem_below = by2_s.saturating_sub(y_bot);
            if rem_below >= min_void_gap_px {
                let mut air_below = 0usize;
                let mut lower_solid_run = 0usize;
                let mut max_lower_run = 0usize;
                for y in y_bot..=by2_s {
                    if mask.get(y, col_x) {
                        lower_solid_run += 1;
                        if lower_solid_run > max_lower_run {
                            max_lower_run = lower_solid_run;
                        }
                    } else {
                        air_below += 1;
                        lower_solid_run = 0;
                    }
                }
                if max_lower_run >= min_shelf_thick_px {
                    shelf_votes += 1;
                } else if (air_below as f64 / rem_below.max(1) as f64) >= 0.78 {
                    void_votes += 1;
                }
                col_void_drops.push(air_below as f64 / ppu_y_s);
            } else {
                col_void_drops.push(0.0);
            }
        }
        col_thicks.len()
    };

    if probe_cols(&[-1, 0, 1]) == 0 {
        // Retry slightly wider (±2 px) to catch narrow floating platforms before concluding unsegmented.
        probe_cols(&[-2, 2]);
    }

    if col_thicks.is_empty() {
        // Zero solid pixels segmented beneath a living player's feet -> unsegmented thin crate/cloud
        // or dot jitter, NOT a proven 0.00u destructible crust! Return None so callers stay safe.
        return None;
    }

    let floor_thickness_u = median_f64(&col_thicks);
    let y_top_med = median_f64(&col_tops).round() as usize;
    let y_bot_med = median_f64(&col_bots).round() as usize;
    let void_drop_u = median_f64(&col_void_drops);
    let req_votes = if col_thicks.len() >= 2 { 2 } else { 1 };
    let true_void_to_bottom = void_votes >= req_votes && void_drop_u >= 1.55;
    let has_lower_shelf = !true_void_to_bottom && shelf_votes >= req_votes;
    let grounded_to_bottom = !true_void_to_bottom
        && !has_lower_shelf
        && (by2_s.saturating_sub(y_bot_med) <= min_void_gap_px || floor_thickness_u >= 4.2);

    // Lateral cliff-edge search over open void (up to 3.0 units left & right)
    let max_lat_px = (3.0 * ppu_x_s).round().max(4.0) as usize;
    let y_band_lo = y_top_med.saturating_sub((0.6 * ppu_y_s).round() as usize).max(by1_s);
    let y_band_hi = (y_top_med + (1.8 * ppu_y_s).round() as usize).min(by2_s);
    let col_is_void_drop = |col_x: usize| -> bool {
        let has_floor = (y_band_lo..=y_band_hi).any(|y| mask.get(y, col_x));
        if has_floor {
            return false;
        }
        let rem = by2_s.saturating_sub(y_band_lo);
        if rem < min_void_gap_px {
            return false;
        }
        let solid_cnt = (y_band_lo..=by2_s).filter(|&y| mask.get(y, col_x)).count();
        (solid_cnt as f64 / rem.max(1) as f64) <= 0.18
    };

    let mut left_cliff_u = 3.5f64;
    for step in 1..=max_lat_px {
        if cx < bx1_s + step {
            break;
        }
        if col_is_void_drop(cx - step) {
            left_cliff_u = step as f64 / ppu_x_s;
            break;
        }
    }
    let mut right_cliff_u = 3.5f64;
    for step in 1..=max_lat_px {
        if cx + step > bx2_s {
            break;
        }
        if col_is_void_drop(cx + step) {
            right_cliff_u = step as f64 / ppu_x_s;
            break;
        }
    }
    let (cliff_edge_dist_u, cliff_side) = if left_cliff_u < right_cliff_u && left_cliff_u <= 3.0 {
        (left_cliff_u, -1)
    } else if right_cliff_u <= 3.0 {
        (right_cliff_u, 1)
    } else {
        (3.5, 0)
    };

    // Narrow shaft check: steep solid walls rising above feet on BOTH sides within 1.3 units
    let wall_y_lo = y_top_med.saturating_sub((1.1 * ppu_y_s).round() as usize).max(by1_s);
    let wall_y_hi = y_top_med.saturating_sub((0.25 * ppu_y_s).round().max(2.0) as usize).max(wall_y_lo);
    let shaft_span = (1.3 * ppu_x_s).round().max(3.0) as usize;
    let has_wall_side = |dir: isize| -> bool {
        if wall_y_hi <= wall_y_lo {
            return false;
        }
        for step in 2..=shaft_span {
            let xx = cx as isize + dir * step as isize;
            if xx < bx1_s as isize || xx > bx2_s as isize {
                continue;
            }
            let solid_h = (wall_y_lo..=wall_y_hi)
                .filter(|&y| mask.get(y, xx as usize))
                .count();
            if (solid_h as f64 / (wall_y_hi - wall_y_lo + 1) as f64) >= 0.55 {
                return true;
            }
        }
        false
    };
    let in_narrow_shaft = has_wall_side(-1) && has_wall_side(1);

    // Local solid ratio directly beneath the character (for indestructible-floor verification)
    let r_u = (0.55 * ppu_x_s).round().max(2.0) as usize;
    let uy1 = y_top_med.min(by2_s);
    let uy2 = (y_top_med + (0.9 * ppu_y_s).round().max(3.0) as usize).min(by2_s);
    let ux1 = cx.saturating_sub(r_u).max(bx1_s);
    let ux2 = (cx + r_u).min(bx2_s);
    let mut u_on = 0usize;
    let mut u_tot = 0usize;
    for y in uy1..=uy2 {
        for x in ux1..=ux2 {
            u_tot += 1;
            if mask.get(y, x) {
                u_on += 1;
            }
        }
    }
    let under_solid_ratio = if u_tot > 0 {
        u_on as f64 / u_tot as f64
    } else {
        0.0
    };

    Some(TerrainFoundationAnalysis {
        floor_thickness_u,
        true_void_to_bottom,
        has_lower_shelf,
        grounded_to_bottom,
        void_drop_u,
        cliff_edge_dist_u,
        cliff_side,
        in_narrow_shaft,
        under_solid_ratio,
    })
}
