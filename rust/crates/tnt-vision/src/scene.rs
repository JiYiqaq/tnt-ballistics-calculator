//! Full-screen & ROI game scene classification, PASS button detection, auto-team inference,
//! and hysteresis `SceneTracker` (faithful 1:1 port of `vision.py` scene subsystems).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::image_ops::{
    connected_components, max3, median_f32, min3, percentile_f32, resize_rgb_aa, rgb_to_hsv,
    rgb_to_sv, GridF32, Mask2D, RgbF32,
};
use crate::minimap::{detect_minimap_bounds_ex, DotCandidate};
use crate::{MINIMAP_ROI, WIND_ROI};

pub const SCENE_BATTLE: &str = "battle";
pub const SCENE_ROOM: &str = "room";
pub const SCENE_LOADING: &str = "loading";
pub const SCENE_LOBBY: &str = "lobby";
pub const SCENE_UNKNOWN: &str = "unknown";

pub fn scene_label(scene: &str) -> &'static str {
    match scene {
        SCENE_BATTLE => "战斗中",
        SCENE_ROOM => "房间中",
        SCENE_LOADING => "匹配/加载中",
        SCENE_LOBBY => "大厅/非战斗",
        _ => "识别中",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneClassification {
    pub scene: String,
    pub confidence: f64,
    pub battle_score: f64,
    pub battle_hits: usize,
    pub room_score: f64,
    pub loading_score: f64,
    pub cues: BTreeMap<String, f64>,
    pub full_screen: bool,
}

impl Default for SceneClassification {
    fn default() -> Self {
        Self {
            scene: SCENE_UNKNOWN.to_string(),
            confidence: 0.0,
            battle_score: 0.0,
            battle_hits: 0,
            room_score: 0.0,
            loading_score: 0.0,
            cues: BTreeMap::new(),
            full_screen: false,
        }
    }
}

impl SceneClassification {
    pub fn label(&self) -> &'static str {
        scene_label(&self.scene)
    }
}

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Detect whether the own-turn 'PASS' button is visible at top-center (`x=44..56%, y=19..32%`).
pub fn detect_pass_button(pass_rgb: &RgbF32) -> bool {
    let h = pass_rgb.height;
    let w = pass_rgb.width;
    if h < 18 || w < 24 {
        return false;
    }
    let work = if h > 90 {
        let sc = 72.0 / h as f64;
        resize_rgb_aa(pass_rgb, 72, ((w as f64 * sc).round() as usize).max(24))
    } else {
        pass_rgb.clone()
    };
    let wh = work.height;
    let ww = work.width;

    // Path 1: Classic opaque light-gray rounded pill + dark text
    let mx = max3(&work);
    let mn = min3(&work);
    let mut gray = Mask2D::zeros(wh, ww);
    let mut gray_cnt = 0usize;
    for y in 0..wh {
        for x in 0..ww {
            let mv = mx.get(y, x);
            let nv = mn.get(y, x);
            let sat = if mv > 1e-6 { (mv - nv) / mv } else { 0.0 };
            if sat < 0.18 && (0.54..=0.87).contains(&mv) {
                gray.set(y, x, true);
                gray_cnt += 1;
            }
        }
    }
    if (gray_cnt as f64 / (wh * ww) as f64) >= 0.08 {
        let comps = connected_components(&gray);
        if let Some(best) = comps.iter().max_by_key(|c| c.len()) {
            let bw = best.width();
            let bh = best.height();
            let cx = best.xs.iter().sum::<usize>() as f64 / best.len() as f64;
            let fill = best.len() as f64 / ((bw * bh).max(1) as f64);
            if (bw as f64) >= ww as f64 * 0.35
                && (bh as f64) >= wh as f64 * 0.18
                && (bw as f64) >= (bh as f64) * 1.45
                && (ww as f64 * 0.25..=ww as f64 * 0.75).contains(&cx)
                && fill >= 0.35
            {
                let ix1 = (best.x1 + (bw / 10).max(2)).min(ww - 1);
                let ix2 = best.x2.saturating_sub((bw / 10).max(2)).max(best.x1 + 2).min(ww - 1);
                let iy1 = (best.y1 + (bh / 6).max(1)).min(wh - 1);
                let iy2 = best.y2.saturating_sub((bh / 6).max(1)).max(best.y1 + 1).min(wh - 1);
                if ix2 > ix1 && iy2 > iy1 {
                    let mut iv = Vec::with_capacity((iy2 - iy1 + 1) * (ix2 - ix1 + 1));
                    for y in iy1..=iy2 {
                        for x in ix1..=ix2 {
                            iv.push(mx.get(y, x));
                        }
                    }
                    let med_v = median_f32(&iv);
                    let text_thresh = (med_v - 0.12).clamp(0.46, 0.58);
                    let dark_cnt = iv.iter().filter(|&&v| v < text_thresh).count();
                    let dark_ratio = dark_cnt as f64 / iv.len() as f64;
                    if (0.05..=0.50).contains(&dark_ratio) {
                        return true;
                    }
                }
            }
        }
    }

    // Path 2: Translucent glass rounded-rectangle border + crisp 'PASS' lettering
    let pa_c = resize_rgb_aa(pass_rgb, 72, 128);
    let mut lum = GridF32::zeros(72, 128);
    for y in 0..72 {
        for x in 0..128 {
            let [r, g, b] = pa_c.pixel(y, x);
            lum.set(y, x, 0.299 * r + 0.587 * g + 0.114 * b);
        }
    }
    let mut gx = GridF32::zeros(72, 128);
    let mut gy = GridF32::zeros(72, 128);
    for y in 0..72 {
        for x in 0..128 {
            let prev_x = if x > 0 { lum.get(y, x - 1) } else { lum.get(y, x) };
            let prev_y = if y > 0 { lum.get(y - 1, x) } else { lum.get(y, x) };
            gx.set(y, x, (lum.get(y, x) - prev_x).abs());
            gy.set(y, x, (lum.get(y, x) - prev_y).abs());
        }
    }

    let mut best_ty = 8usize;
    let mut top_max = -1.0f64;
    for y in 8..26 {
        let mut s = 0.0f64;
        for x in 34..94 {
            s += gy.get(y, x) as f64;
        }
        let m = s / 60.0;
        if m > top_max {
            top_max = m;
            best_ty = y;
        }
    }
    if top_max < 0.08 {
        return false;
    }
    let ty = best_ty;
    let by_lo = (ty + 18).clamp(34, 55);
    let by_hi = (ty + 37).max(by_lo + 1).min(58);
    let mut by = by_lo;
    let mut bot_max = -1.0f64;
    for y in by_lo..by_hi {
        let mut s = 0.0f64;
        for x in 34..94 {
            s += gy.get(y, x) as f64;
        }
        let m = s / 60.0;
        if m > bot_max {
            bot_max = m;
            by = y;
        }
    }
    let bh_c = by.saturating_sub(ty);
    if !(18..=38).contains(&bh_c) {
        return false;
    }

    let mut lx = 18usize;
    let mut l_max = -1.0f64;
    for x in 18..38 {
        let mut s = 0.0f64;
        for y in (ty + 3)..by.saturating_sub(2) {
            s += gx.get(y, x) as f64;
        }
        let m = s / (by.saturating_sub(2).saturating_sub(ty + 3).max(1) as f64);
        if m > l_max {
            l_max = m;
            lx = x;
        }
    }
    let mut rx = 90usize;
    let mut r_max = -1.0f64;
    for x in 90..112 {
        let mut s = 0.0f64;
        for y in (ty + 3)..by.saturating_sub(2) {
            s += gx.get(y, x) as f64;
        }
        let m = s / (by.saturating_sub(2).saturating_sub(ty + 3).max(1) as f64);
        if m > r_max {
            r_max = m;
            rx = x;
        }
    }
    let bw_c = rx.saturating_sub(lx);
    if !(52..=84).contains(&bw_c) {
        return false;
    }

    let horiz_cov = |row_c: usize| -> f64 {
        let x0 = lx + 4;
        let x1 = rx.saturating_sub(3);
        if x1 <= x0 {
            return 0.0;
        }
        let r0 = row_c.saturating_sub(1);
        let r1 = (row_c + 2).min(72);
        let mut hits = 0usize;
        for x in x0..x1 {
            let mut mxv = 0.0f32;
            for y in r0..r1 {
                mxv = mxv.max(gy.get(y, x));
            }
            if mxv > 0.065 {
                hits += 1;
            }
        }
        hits as f64 / (x1 - x0) as f64
    };
    let vert_cov = |col_c: usize| -> f64 {
        let y0 = ty + 3;
        let y1 = by.saturating_sub(2);
        if y1 <= y0 {
            return 0.0;
        }
        let c0 = col_c.saturating_sub(1);
        let c1 = (col_c + 2).min(128);
        let mut hits = 0usize;
        for y in y0..y1 {
            let mut mxv = 0.0f32;
            for x in c0..c1 {
                mxv = mxv.max(gx.get(y, x));
            }
            if mxv > 0.065 {
                hits += 1;
            }
        }
        hits as f64 / (y1 - y0) as f64
    };

    let top_cov = horiz_cov(ty);
    let bot_cov = horiz_cov(by);
    let lft_cov = vert_cov(lx);
    let rgt_cov = vert_cov(rx);
    let edge_mean = 0.25 * (top_cov + bot_cov + lft_cov + rgt_cov);

    let in_y1 = ty + 4;
    let in_y2 = by.saturating_sub(3);
    let in_x1 = lx + 6;
    let in_x2 = rx.saturating_sub(5);
    if in_y2 <= in_y1 || in_x2 <= in_x1 + 15 {
        return false;
    }

    let check_inner = |x0: usize, x1: usize, min_contrast: f32, min_strokes: f64, gx_thresh: f32| -> bool {
        let iw = x1.saturating_sub(x0);
        if iw < 2 {
            return false;
        }
        let mut vals = Vec::with_capacity((in_y2 - in_y1) * iw);
        let mut sharp = 0usize;
        let mut total_dx = 0usize;
        for y in in_y1..in_y2 {
            for x in x0..x1 {
                let v = lum.get(y, x);
                vals.push(v);
                if x > x0 {
                    total_dx += 1;
                    if (v - lum.get(y, x - 1)).abs() > gx_thresh {
                        sharp += 1;
                    }
                }
            }
        }
        let contrast = percentile_f32(&vals, 95.0) - percentile_f32(&vals, 10.0);
        let stroke_frac = sharp as f64 / total_dx.max(1) as f64;
        contrast >= min_contrast && stroke_frac >= min_strokes
    };

    // 2a. Full unoccluded 4-border check
    if top_cov >= 0.78
        && lft_cov >= 0.72
        && rgt_cov >= 0.72
        && edge_mean >= 0.78
        && check_inner(in_x1, in_x2, 0.30, 0.06, 0.12)
    {
        return true;
    }

    // 2b. 1-side occluded pill rescue
    let mut sides_hi = [top_cov, bot_cov, lft_cov, rgt_cov];
    sides_hi.sort_by(|a, b| b.total_cmp(a));
    if top_cov >= 0.72 && sides_hi[0] >= 0.78 && sides_hi[1] >= 0.75 && sides_hi[2] >= 0.72 {
        let mid_x = in_x1 + (in_x2 - in_x1) / 2;
        let (sx0, sx1) = if lft_cov + 0.04 < rgt_cov {
            (mid_x, in_x2)
        } else if rgt_cov + 0.04 < lft_cov {
            (in_x1, mid_x)
        } else {
            (in_x1, in_x2)
        };
        if check_inner(sx0, sx1, 0.28, 0.045, 0.095) {
            return true;
        }
    }

    false
}

/// Infer self team (`"blue"` / `"red"`) and confidence tier (`0`, `1`, `2`) from minimap & turn cues.
pub fn infer_self_team(
    mm_work: &RgbF32,
    box_work: Option<[f64; 4]>,
    box_color: Option<&str>,
    blues_w: &[DotCandidate],
    reds_w: &[DotCandidate],
    pass_visible: Option<bool>,
) -> (Option<String>, u8) {
    let Some([bx1, by1, bx2, by2]) = box_work else {
        return (None, 0);
    };
    if blues_w.is_empty() && reds_w.is_empty() {
        return (None, 0);
    }
    if pass_visible != Some(true) && (blues_w.is_empty() || reds_w.is_empty()) {
        return (None, 0);
    }

    let pad = 4.0;
    let in_box = |d: &DotCandidate| {
        (bx1 - pad) <= d.x && d.x <= (bx2 + pad) && (by1 - pad) <= d.y && d.y <= (by2 + pad)
    };
    let blue_in: Vec<&DotCandidate> = blues_w.iter().filter(|d| in_box(d)).collect();
    let red_in: Vec<&DotCandidate> = reds_w.iter().filter(|d| in_box(d)).collect();

    let unambiguous_single = (!blue_in.is_empty()) != (!red_in.is_empty());
    let mut active_in_box: Option<&'static str> = None;

    if !blue_in.is_empty() && red_in.is_empty() {
        active_in_box = Some("blue");
    } else if !red_in.is_empty() && blue_in.is_empty() {
        active_in_box = Some("red");
    } else if !blue_in.is_empty() && !red_in.is_empty() {
        let (s_mm, v_mm) = rgb_to_sv(mm_work);
        let h = mm_work.height;
        let w = mm_work.width;
        let has_white_arrow = |d: &DotCandidate| -> bool {
            let ix = d.x.round() as isize;
            let iy = d.y.round() as isize;
            let wy1 = (iy - 22).max(0) as usize;
            let wy2 = (iy - 5).max(0).min(h as isize) as usize;
            let wx1 = (ix - 14).max(0) as usize;
            let wx2 = (ix + 15).max(0).min(w as isize) as usize;
            if wy2 <= wy1 || wx2 <= wx1 {
                return false;
            }
            let mut cnt = 0usize;
            for y in wy1..wy2 {
                for x in wx1..wx2 {
                    if s_mm.get(y, x) < 0.18 && v_mm.get(y, x) > 0.88 {
                        cnt += 1;
                    }
                }
            }
            (4..=45).contains(&cnt)
        };
        let b_arr = blue_in.iter().any(|d| has_white_arrow(d));
        let r_arr = red_in.iter().any(|d| has_white_arrow(d));
        if b_arr && !r_arr {
            active_in_box = Some("blue");
        } else if r_arr && !b_arr {
            active_in_box = Some("red");
        } else {
            let bcx = 0.5 * (bx1 + bx2);
            let bcy = 0.5 * (by1 + by2);
            let bw = (bx2 - bx1).max(1.0);
            let bd = blue_in
                .iter()
                .map(|d| (d.x - bcx).hypot(d.y - bcy))
                .fold(f64::INFINITY, f64::min);
            let rd = red_in
                .iter()
                .map(|d| (d.x - bcx).hypot(d.y - bcy))
                .fold(f64::INFINITY, f64::min);
            if bd < rd * 0.45 && bd < bw * 0.18 {
                active_in_box = Some("blue");
            } else if rd < bd * 0.45 && rd < bw * 0.18 {
                active_in_box = Some("red");
            }
        }
    }

    let Some(active) = active_in_box else {
        return (None, 0);
    };
    if pass_visible == Some(true) {
        return (Some(active.to_string()), 2);
    }
    if pass_visible.is_none() && box_color == Some("green") {
        return (Some(active.to_string()), 2);
    }
    if pass_visible == Some(false) && unambiguous_single {
        let opp = if active == "blue" { "red" } else { "blue" };
        return (Some(opp.to_string()), 1);
    }
    (None, 0)
}

fn active_stage_x_bounds(rgb: &RgbF32) -> (usize, usize) {
    let h = rgb.height;
    let w = rgb.width;
    if w < 80 || h < 40 {
        return (0, w);
    }
    let max_bar = ((w as f64 * 0.09) as usize).max(4).min(w);
    let mut x1 = 0usize;
    let mut x2 = w;

    let median_strip_rgb = |c0: usize, c1: usize| -> [f32; 3] {
        let mut chs = [Vec::new(), Vec::new(), Vec::new()];
        for y in 0..h {
            for x in c0..c1 {
                let p = rgb.pixel(y, x);
                chs[0].push(p[0]);
                chs[1].push(p[1]);
                chs[2].push(p[2]);
            }
        }
        [median_f32(&chs[0]), median_f32(&chs[1]), median_f32(&chs[2])]
    };

    let ref_l = median_strip_rgb(0, 3.min(w));
    if ref_l[0].max(ref_l[1]).max(ref_l[2]) < 0.38 {
        let mut same0 = 0usize;
        for y in 0..h {
            let p = rgb.pixel(y, 0);
            let d = (p[0] - ref_l[0])
                .abs()
                .max((p[1] - ref_l[1]).abs())
                .max((p[2] - ref_l[2]).abs());
            if d < 0.09 {
                same0 += 1;
            }
        }
        if (same0 as f64 / h as f64) > 0.80 {
            for x in 0..max_bar {
                let mut cnt = 0usize;
                for y in 0..h {
                    let p = rgb.pixel(y, x);
                    let d = (p[0] - ref_l[0])
                        .abs()
                        .max((p[1] - ref_l[1]).abs())
                        .max((p[2] - ref_l[2]).abs());
                    if d < 0.09 {
                        cnt += 1;
                    }
                }
                if (cnt as f64 / h as f64) < 0.65 {
                    if x >= 3 {
                        x1 = x;
                    }
                    break;
                }
            }
        }
    }

    let ref_r = median_strip_rgb(w.saturating_sub(3), w);
    if ref_r[0].max(ref_r[1]).max(ref_r[2]) < 0.38 {
        let mut same_last = 0usize;
        for y in 0..h {
            let p = rgb.pixel(y, w - 1);
            let d = (p[0] - ref_r[0])
                .abs()
                .max((p[1] - ref_r[1]).abs())
                .max((p[2] - ref_r[2]).abs());
            if d < 0.09 {
                same_last += 1;
            }
        }
        if (same_last as f64 / h as f64) > 0.80 {
            for rel in (0..max_bar).rev() {
                let x = w - max_bar + rel;
                let mut cnt = 0usize;
                for y in 0..h {
                    let p = rgb.pixel(y, x);
                    let d = (p[0] - ref_r[0])
                        .abs()
                        .max((p[1] - ref_r[1]).abs())
                        .max((p[2] - ref_r[2]).abs());
                    if d < 0.09 {
                        cnt += 1;
                    }
                }
                if (cnt as f64 / h as f64) < 0.65 {
                    if rel + 4 <= max_bar {
                        x2 = x + 1;
                    }
                    break;
                }
            }
        }
    }

    if x2.saturating_sub(x1) < (w as f64 * 0.65) as usize {
        return (0, w);
    }
    (x1, x2)
}

fn detect_power_bar_cue(
    stage_rgb: &RgbF32,
    stage_hsv: &(GridF32, GridF32, GridF32),
) -> (f64, BTreeMap<String, f64>) {
    let h = stage_rgb.height;
    let w = stage_rgb.width;
    let y1 = (h as f64 * 0.82) as usize;
    let y2 = ((h as f64 * 0.97) as usize).min(h);
    let x1 = (w as f64 * 0.21) as usize;
    let x2 = ((w as f64 * 0.79) as usize).min(w);
    let mut cues = BTreeMap::new();
    if y2.saturating_sub(y1) < 8 || x2.saturating_sub(x1) < 32 {
        cues.insert("pb_cyan".to_string(), 0.0);
        return (0.0, cues);
    }
    let cols = x2 - x1;
    let mut max_row = 0.0f64;
    let mut n_rows = 0usize;
    let mut n_rows_cr = 0usize;
    let mut gx_sum = 0.0f64;
    let mut gx_cnt = 0usize;

    let ty1 = (h as f64 * 0.915) as usize;
    let ty2 = ((h as f64 * 0.958) as usize).min(h);
    let tx1 = (w as f64 * 0.26) as usize;
    let tx2 = ((w as f64 * 0.72) as usize).min(w);
    let check_trk = ty2.saturating_sub(ty1) >= 3 && tx2.saturating_sub(tx1) >= 24;
    let mut trk_cyan_cnt = 0usize;
    let mut trk_total = 0usize;
    let mut trk_gx_sum = 0.0f64;
    let mut trk_gx_cnt = 0usize;

    for y in y1..y2 {
        let mut r_cyan = 0usize;
        let mut r_cr = 0usize;
        let mut prev_gray = 0.0f32;
        for x in x1..x2 {
            let hv = stage_hsv.0.get(y, x);
            let sv = stage_hsv.1.get(y, x);
            let vv = stage_hsv.2.get(y, x);
            let is_c = (172.0..=232.0).contains(&hv) && sv >= 0.22 && vv >= 0.26;
            let is_r = (hv <= 22.0 || hv >= 338.0) && sv >= 0.38 && vv >= 0.28;
            if is_c {
                r_cyan += 1;
            }
            if is_c || is_r {
                r_cr += 1;
            }
            let p = stage_rgb.pixel(y, x);
            let g = (p[0] + p[1] + p[2]) / 3.0;
            if x > x1 {
                gx_sum += (g - prev_gray).abs() as f64;
                gx_cnt += 1;
            }
            if check_trk && y >= ty1 && y < ty2 && x >= tx1 && x < tx2 {
                trk_total += 1;
                if is_c {
                    trk_cyan_cnt += 1;
                }
                if x > tx1 {
                    trk_gx_sum += (g - prev_gray).abs() as f64;
                    trk_gx_cnt += 1;
                }
            }
            prev_gray = g;
        }
        let rc = r_cyan as f64 / cols as f64;
        let rcr = r_cr as f64 / cols as f64;
        max_row = max_row.max(rc);
        if rc >= 0.42 {
            n_rows += 1;
        }
        if rcr >= 0.65 {
            n_rows_cr += 1;
        }
    }

    let gx_mean = if gx_cnt > 0 {
        gx_sum / gx_cnt as f64
    } else {
        0.0
    };
    let trk_cyan = if trk_total > 0 {
        trk_cyan_cnt as f64 / trk_total as f64
    } else {
        0.0
    };
    let trk_gx = if trk_gx_cnt > 0 {
        trk_gx_sum / trk_gx_cnt as f64
    } else {
        1.0
    };

    cues.insert("pb_cyan".to_string(), round_n(max_row, 3));
    cues.insert("pb_rows".to_string(), n_rows as f64);
    if n_rows >= 8 && trk_cyan >= 0.34 && trk_gx < 0.034 {
        cues.insert("pb_solid_ui".to_string(), 1.0);
        return (0.0, cues);
    }

    // After Turn 1 fires, the red last-shot power mark fills the left portion of the ruler so only
    // 1 crisp full-width cyan border row (`max_row >= 0.72`) remains alongside >=2 red+cyan bar rows.
    let score = if max_row >= 0.55
        && (n_rows >= 2 || (max_row >= 0.72 && n_rows_cr >= 2 && gx_mean >= 0.018))
    {
        2.2
    } else if max_row >= 0.40 && n_rows >= 2 && gx_mean >= 0.014 {
        1.6
    } else if max_row >= 0.34 && n_rows >= 1 && gx_mean >= 0.018 {
        0.8
    } else {
        0.0
    };
    (score, cues)
}

fn detect_angle_dial_cue(
    stage_rgb: &RgbF32,
    stage_hsv: &(GridF32, GridF32, GridF32),
) -> (f64, BTreeMap<String, f64>) {
    let h = stage_rgb.height;
    let w = stage_rgb.width;
    let y1 = (h as f64 * 0.58) as usize;
    let y2 = ((h as f64 * 0.97) as usize).min(h);
    let x1 = 0usize;
    let x2 = ((w as f64 * 0.25) as usize).min(w);
    let mut cues = BTreeMap::new();
    let ah = y2.saturating_sub(y1);
    let aw = x2.saturating_sub(x1);
    if ah < 24 || aw < 24 {
        cues.insert("ad_oct".to_string(), 0.0);
        cues.insert("ad_red".to_string(), 0.0);
        return (0.0, cues);
    }

    let mut cyan_xs = Vec::new();
    let mut cyan_ys = Vec::new();
    let mut red_cnt = 0usize;
    let total = ah * aw;
    for ry in 0..ah {
        let y = y1 + ry;
        for rx in 0..aw {
            let x = x1 + rx;
            let hv = stage_hsv.0.get(y, x);
            let sv = stage_hsv.1.get(y, x);
            let vv = stage_hsv.2.get(y, x);
            if (175.0..=226.0).contains(&hv) && sv >= 0.32 && vv >= 0.36 {
                cyan_xs.push(rx as f32);
                cyan_ys.push(ry as f32);
            }
            if (hv <= 20.0 || hv >= 340.0) && sv >= 0.50 && vv >= 0.40 {
                red_cnt += 1;
            }
        }
    }
    let cyan_ratio = cyan_xs.len() as f64 / total as f64;
    let red_ratio = red_cnt as f64 / total as f64;

    let mut octants = 0usize;
    if cyan_xs.len() >= 35 && (0.013..=0.42).contains(&cyan_ratio) {
        let cx = cyan_xs.iter().sum::<f32>() / cyan_xs.len() as f32;
        let cy = cyan_ys.iter().sum::<f32>() / cyan_ys.len() as f32;
        let mut rads = Vec::with_capacity(cyan_xs.len());
        for (&x, &y) in cyan_xs.iter().zip(&cyan_ys) {
            rads.push((x - cx).hypot(y - cy));
        }
        let r_med = median_f32(&rads);
        if r_med >= (ah.min(aw) as f32) * 0.16 {
            let mut bins = [false; 8];
            let mut ring_cnt = 0usize;
            for ((&x, &y), &rad) in cyan_xs.iter().zip(&cyan_ys).zip(&rads) {
                if rad >= r_med * 0.55 && rad <= r_med * 1.45 {
                    ring_cnt += 1;
                    let ang = (y - cy).atan2(x - cx);
                    let bin = ((((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI))
                        * 8.0)
                        .floor() as isize)
                        .rem_euclid(8) as usize;
                    bins[bin] = true;
                }
            }
            if ring_cnt >= 24 {
                octants = bins.iter().filter(|&&b| b).count();
            }
        }
    }

    // On bright lava/orange maps, the translucent dial ring can dip just below 0.018 (0.013..0.018);
    // accept that band ONLY when a near-complete circular ring (>=7/8 octants) + clear red wedge exist.
    let score = if cyan_ratio >= 0.018 {
        if octants >= 6 && red_ratio >= 0.010 {
            1.6
        } else if octants >= 5 && (red_ratio >= 0.008 || cyan_ratio >= 0.045) {
            1.1
        } else {
            0.0
        }
    } else if octants >= 7 && red_ratio >= 0.015 {
        1.6
    } else {
        0.0
    };
    cues.insert("ad_oct".to_string(), octants as f64);
    cues.insert("ad_red".to_string(), round_n(red_ratio, 3));
    (score, cues)
}

fn steel_mean_in_hsv(
    hsv: &(GridF32, GridF32, GridF32),
    y1: usize,
    y2: usize,
    x1: usize,
    x2: usize,
) -> f64 {
    let total = y2.saturating_sub(y1) * x2.saturating_sub(x1);
    if total == 0 {
        return 0.0;
    }
    let mut cnt = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let h = hsv.0.get(y, x);
            let s = hsv.1.get(y, x);
            let v = hsv.2.get(y, x);
            if (185.0..=228.0).contains(&h)
                && (0.24..=0.80).contains(&s)
                && (0.20..=0.68).contains(&v)
            {
                cnt += 1;
            }
        }
    }
    cnt as f64 / total as f64
}

fn detect_minimap_frame_cue(
    mm_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
    bounds: Option<(usize, usize, usize, usize)>,
    bezel_quality: f64,
    stage_hsv: Option<&(GridF32, GridF32, GridF32)>,
) -> (f64, BTreeMap<String, f64>) {
    let mut score: f64 = if bezel_quality >= 0.65 {
        1.25
    } else if bezel_quality >= 0.45 {
        0.65
    } else {
        0.0
    };
    let mut zb_steel = 0.0f64;

    if let Some(shsv) = stage_hsv {
        let sh = shsv.0.height;
        let sw = shsv.0.width;
        let zb_y1 = (sh as f64 * 0.26) as usize;
        let zb_y2 = (sh as f64 * 0.37) as usize;
        let zb_x2 = (sw as f64 * 0.25) as usize;
        if zb_y2.saturating_sub(zb_y1) >= 6 && zb_x2 >= 20 {
            zb_steel = steel_mean_in_hsv(shsv, zb_y1, zb_y2, 0, zb_x2);
            if zb_steel < 0.26 {
                let zbt_y1 = (sh as f64 * 0.33) as usize;
                let zbt_y2 = (sh as f64 * 0.44) as usize;
                let zbt_x2 = (sw as f64 * 0.21) as usize;
                if zbt_y2.saturating_sub(zbt_y1) >= 6 && zbt_x2 >= 16 {
                    zb_steel = zb_steel.max(steel_mean_in_hsv(shsv, zbt_y1, zbt_y2, 0, zbt_x2));
                }
            }
            if zb_steel >= 0.26 {
                score += 0.55;
            } else if zb_steel >= 0.16 {
                score += 0.25;
            }
        }
    } else if let Some((x1, _, x2, y2)) = bounds {
        let h = mm_rgb.height;
        let w = mm_rgb.width;
        if y2 + 4 < h && x2 > x1 + 20 {
            let zx2 = (x1 + ((x2 - x1) as f64 * 0.72) as usize).min(w);
            if h.saturating_sub(y2 + 3) >= 4 && zx2.saturating_sub(x1) >= 16 {
                let sub_z = mm_rgb.crop(x1, y2 + 3, zx2, h);
                let zhsv = rgb_to_hsv(&sub_z);
                zb_steel = steel_mean_in_hsv(&zhsv, 0, sub_z.height, 0, sub_z.width);
                if zb_steel >= 0.24 {
                    score += 0.45;
                }
            }
        }
    }

    if box_rect.is_some() && bezel_quality >= 0.40 {
        score += 0.45;
    }
    let mut cues = BTreeMap::new();
    cues.insert("bezel".to_string(), round_n(bezel_quality, 3));
    cues.insert("zb_steel".to_string(), round_n(zb_steel, 3));
    (score.min(2.0), cues)
}

fn detect_wind_hud_cue(
    wind_rgb: &RgbF32,
    wind_rect: Option<(usize, usize, usize, usize)>,
    wind_conf: f64,
    wind_sv: Option<&(GridF32, GridF32)>,
) -> (f64, BTreeMap<String, f64>) {
    let h = wind_rgb.height;
    let w = wind_rgb.width;
    let mut cues = BTreeMap::new();
    if h < 14 || w < 20 {
        cues.insert("w_arrow".to_string(), 0.0);
        cues.insert("w_pill".to_string(), 0.0);
        return (0.0, cues);
    }

    let mut arrow_ok = 0.0f64;
    if let Some((ax1, ay1, ax2, ay2)) = wind_rect {
        let aw = (ax2.saturating_sub(ax1) + 1) as f64;
        let ah = (ay2.saturating_sub(ay1) + 1) as f64;
        let acx = 0.5 * (ax1 + ax2) as f64 / w.max(1) as f64;
        let ar = aw / ah.max(1.0);
        if (1.15..=4.0).contains(&ar)
            && (0.22..=0.78).contains(&acx)
            && ah <= h as f64 * 0.52
            && aw >= w as f64 * 0.18
        {
            if wind_conf >= 0.35 {
                arrow_ok = 1.15;
            } else {
                let sy1 = ay1.min(h);
                let sy2 = (ay2 + 1).min(h);
                let sx1 = ax1.min(w);
                let sx2 = (ax2 + 1).min(w);
                let total = sy2.saturating_sub(sy1) * sx2.saturating_sub(sx1);
                if total > 0 {
                    let mut w_cnt = 0usize;
                    for y in sy1..sy2 {
                        for x in sx1..sx2 {
                            let [r, _, b] = wind_rgb.pixel(y, x);
                            if b > 0.68 && r > 0.72 {
                                w_cnt += 1;
                            }
                        }
                    }
                    if (w_cnt as f64 / total as f64) >= 0.06 {
                        arrow_ok = 0.85;
                    }
                }
            }
        }
    }

    let mut pill_ok = 0.0f64;
    let py1 = ((h as f64 * 0.38) as usize).max(
        wind_rect
            .map(|r| r.3 + 2)
            .unwrap_or((h as f64 * 0.42) as usize),
    );
    let py2 = ((h as f64 * 0.88) as usize).min(h);
    if py2.saturating_sub(py1) >= 6 {
        let px1 = (w as f64 * 0.10) as usize;
        let px2 = (w as f64 * 0.90) as usize;
        let owned_sv;
        let sv_ref = if let Some(sv) = wind_sv {
            sv
        } else {
            owned_sv = rgb_to_sv(wind_rgb);
            &owned_sv
        };
        let cols = px2.saturating_sub(px1);
        let rows = py2 - py1;
        if cols > 0 {
            let mut g_cnt = 0usize;
            let mut w_cnt = 0usize;
            let mut max_row_w = 0.0f64;
            for y in py1..py2 {
                let mut rw_cnt = 0usize;
                for x in px1..px2 {
                    let ps = sv_ref.0.get(y, x);
                    let pv = sv_ref.1.get(y, x);
                    if ps < 0.22 && (0.26..=0.74).contains(&pv) {
                        g_cnt += 1;
                    }
                    if ps < 0.20 && pv >= 0.78 {
                        w_cnt += 1;
                        rw_cnt += 1;
                    }
                }
                max_row_w = max_row_w.max(rw_cnt as f64 / cols as f64);
            }
            let total = (rows * cols) as f64;
            let g_ratio = g_cnt as f64 / total;
            let w_ratio = w_cnt as f64 / total;
            if (0.14..=0.85).contains(&g_ratio)
                && (0.03..=0.45).contains(&w_ratio)
                && max_row_w >= 0.08
            {
                pill_ok = 0.75;
            }
        }
    }

    let score = (arrow_ok + pill_ok).min(1.6);
    cues.insert("w_arrow".to_string(), round_n(arrow_ok, 2));
    cues.insert("w_pill".to_string(), round_n(pill_ok, 2));
    (score, cues)
}

fn detect_room_cue(
    mm_rgb: &RgbF32,
    wind_rgb: &RgbF32,
    stage_rgb: Option<&RgbF32>,
    stage_hsv: Option<&(GridF32, GridF32, GridF32)>,
    wind_sv: Option<&(GridF32, GridF32)>,
) -> (f64, BTreeMap<String, f64>) {
    let mut score = 0.0f64;
    let mh = mm_rgb.height;
    let mw = mm_rgb.width;
    let mut mm_blue_card = 0.0f64;
    let mut mm_dark_slot = 0.0f64;

    if mh >= 40 && mw >= 60 {
        let mut mx1 = 0usize;
        let mut chs = [Vec::new(), Vec::new(), Vec::new()];
        for y in 0..mh {
            for x in 0..3.min(mw) {
                let p = mm_rgb.pixel(y, x);
                chs[0].push(p[0]);
                chs[1].push(p[1]);
                chs[2].push(p[2]);
            }
        }
        let ref_l = [median_f32(&chs[0]), median_f32(&chs[1]), median_f32(&chs[2])];
        if ref_l[0].max(ref_l[1]).max(ref_l[2]) < 0.38 {
            let lim = (mw as f64 * 0.20) as usize;
            for x in 0..lim {
                let mut same = 0usize;
                for y in 0..mh {
                    let p = mm_rgb.pixel(y, x);
                    let d = (p[0] - ref_l[0])
                        .abs()
                        .max((p[1] - ref_l[1]).abs())
                        .max((p[2] - ref_l[2]).abs());
                    if d < 0.09 {
                        same += 1;
                    }
                }
                if (same as f64 / mh as f64) < 0.65 {
                    if x >= 4 {
                        mx1 = x;
                    }
                    break;
                }
            }
        }
        let cropped = mm_rgb.crop(mx1, 0, mw, mh);
        let act = if mh > 180 {
            cropped.downsample_step(2, 1)
        } else {
            cropped
        };
        let ah = act.height;
        let aw = act.width;
        if ah >= 20 && aw >= 50 {
            let (h_g, s_g, v_g) = rgb_to_hsv(&act);
            let mut bot_cnt = 0usize;
            let by0 = (ah as f64 * 0.60) as usize;
            let bx0 = (aw as f64 * 0.15) as usize;
            let bx1 = (aw as f64 * 0.82) as usize;
            let bot_total = (ah - by0) * bx1.saturating_sub(bx0);
            for y in by0..ah {
                for x in bx0..bx1 {
                    let hv = h_g.get(y, x);
                    let sv = s_g.get(y, x);
                    let vv = v_g.get(y, x);
                    if (195.0..=232.0).contains(&hv) && sv >= 0.34 && (0.22..=0.78).contains(&vv) {
                        bot_cnt += 1;
                    }
                }
            }
            let bot_blue = if bot_total > 0 {
                bot_cnt as f64 / bot_total as f64
            } else {
                0.0
            };

            let cy0 = (ah as f64 * 0.14) as usize;
            let cy1 = (ah as f64 * 0.96) as usize;
            let cx0 = (aw as f64 * 0.10) as usize;
            let cx1 = (aw as f64 * 0.88) as usize;
            let mut tall_blue_cols = 0usize;
            let c_rows = cy1.saturating_sub(cy0).max(1);
            for x in cx0..cx1 {
                let mut col_cnt = 0usize;
                for y in cy0..cy1 {
                    let hv = h_g.get(y, x);
                    let sv = s_g.get(y, x);
                    let vv = v_g.get(y, x);
                    if (195.0..=232.0).contains(&hv) && sv >= 0.34 && (0.22..=0.78).contains(&vv) {
                        col_cnt += 1;
                    }
                }
                if (col_cnt as f64 / c_rows as f64) >= 0.55 {
                    tall_blue_cols += 1;
                }
            }
            if bot_blue >= 0.14 && tall_blue_cols >= 3 {
                mm_blue_card = 1.15;
                score += mm_blue_card;
            }

            let ry0 = (ah as f64 * 0.10) as usize;
            let ry1 = (ah as f64 * 0.90) as usize;
            let rx0 = (aw as f64 * 0.78) as usize;
            let r_total = ry1.saturating_sub(ry0) * aw.saturating_sub(rx0);
            if r_total > 0 {
                let mut ch_cnt = 0usize;
                for y in ry0..ry1 {
                    for x in rx0..aw {
                        let sv = s_g.get(y, x);
                        let vv = v_g.get(y, x);
                        if sv < 0.18 && (0.14..=0.44).contains(&vv) {
                            ch_cnt += 1;
                        }
                    }
                }
                if (ch_cnt as f64 / r_total as f64) >= 0.55 {
                    mm_dark_slot = 0.55;
                    score += mm_dark_slot;
                }
            }
        }
    }

    let mut wi_room = 0.0f64;
    let wh = wind_rgb.height;
    let ww = wind_rgb.width;
    if wh >= 16 && ww >= 24 {
        let owned_sv;
        let (ws, wv) = if let Some(sv) = wind_sv {
            (&sv.0, &sv.1)
        } else {
            owned_sv = rgb_to_sv(wind_rgb);
            (&owned_sv.0, &owned_sv.1)
        };
        let total = (wh * ww) as f64;
        let mut ch_cnt = 0usize;
        let mut rg_cnt = 0usize;
        for i in 0..ws.data.len() {
            let s = ws.data[i];
            let v = wv.data[i];
            if s < 0.20 && (0.14..=0.46).contains(&v) {
                ch_cnt += 1;
            }
            if s < 0.18 && (0.52..=0.92).contains(&v) {
                rg_cnt += 1;
            }
        }
        let charcoal_w = ch_cnt as f64 / total;
        let ring_w = rg_cnt as f64 / total;
        if charcoal_w >= 0.48 && (0.015..=0.24).contains(&ring_w) {
            let mut max_col_g = 0.0f64;
            for x in 1..ww {
                let mut gsum = 0.0f64;
                for y in 0..wh {
                    gsum += (wv.get(y, x) - wv.get(y, x - 1)).abs() as f64;
                }
                max_col_g = max_col_g.max(gsum / wh as f64);
            }
            if max_col_g >= 0.045 {
                wi_room = 0.85;
                score += wi_room;
            }
        }
    }

    let mut fs_room = 0.0f64;
    if let (Some(st), Some(shsv)) = (stage_rgb, stage_hsv) {
        if st.height >= 80 && st.width >= 120 {
            let sh = st.height;
            let sw = st.width;
            let uy1 = (sh as f64 * 0.06) as usize;
            let uy2 = (sh as f64 * 0.52) as usize;
            let ux1 = (sw as f64 * 0.06) as usize;
            let ux2 = (sw as f64 * 0.94) as usize;
            let rows = uy2.saturating_sub(uy1);
            let cols = ux2.saturating_sub(ux1);
            if rows > 0 && cols > 1 {
                let mut col_edge = vec![0.0f64; cols - 1];
                let mut ch_cnt = 0usize;
                let mut bl_cnt = 0usize;
                for y in uy1..uy2 {
                    for dx in 0..cols {
                        let x = ux1 + dx;
                        let hv = shsv.0.get(y, x);
                        let sv = shsv.1.get(y, x);
                        let vv = shsv.2.get(y, x);
                        if sv < 0.22 && (0.14..=0.46).contains(&vv) {
                            ch_cnt += 1;
                        }
                        if (195.0..=232.0).contains(&hv) && sv >= 0.34 && (0.24..=0.78).contains(&vv)
                        {
                            bl_cnt += 1;
                        }
                    }
                    for (dx, slot) in col_edge.iter_mut().enumerate() {
                        let x = ux1 + dx;
                        if (shsv.2.get(y, x + 1) - shsv.2.get(y, x)).abs() > 0.055 {
                            *slot += 1.0;
                        }
                    }
                }
                for ce in &mut col_edge {
                    *ce /= rows as f64;
                }
                let mut order: Vec<usize> = (0..col_edge.len()).collect();
                order.sort_by(|&a, &b| col_edge[b].total_cmp(&col_edge[a]));
                let min_gap = ((cols as f64 * 0.07) as usize).max(6);
                let mut peaks: Vec<usize> = Vec::new();
                for idx in order {
                    if col_edge[idx] < 0.42 {
                        break;
                    }
                    if peaks.iter().all(|&p| p.abs_diff(idx) >= min_gap) {
                        peaks.push(idx);
                    }
                    if peaks.len() >= 8 {
                        break;
                    }
                }
                let total = (rows * cols) as f64;
                let charcoal_u = ch_cnt as f64 / total;
                let blue_u = bl_cnt as f64 / total;
                if peaks.len() >= 3 && (charcoal_u >= 0.28 || blue_u >= 0.10) {
                    fs_room = 1.05;
                    score += fs_room;
                }
            }
        }
    }

    let mut cues = BTreeMap::new();
    cues.insert("rm_blue".to_string(), round_n(mm_blue_card, 2));
    cues.insert("rm_slot".to_string(), round_n(mm_dark_slot, 2));
    cues.insert("rm_wi".to_string(), round_n(wi_room, 2));
    cues.insert("rm_fs".to_string(), round_n(fs_room, 2));
    (score.min(3.0), cues)
}

fn detect_loading_cue(
    mm_sv: &(GridF32, GridF32),
    wind_sv: &(GridF32, GridF32),
    stage_sv: Option<(&GridF32, &GridF32)>,
) -> (f64, BTreeMap<String, f64>) {
    let scrim_frac = |s: &GridF32, v: &GridF32, s_max: f32, v_max: f32| -> f64 {
        if s.data.is_empty() {
            return 0.0;
        }
        let cnt = s
            .data
            .iter()
            .zip(&v.data)
            .filter(|&(&sv, &vv)| sv < s_max && (0.14..=v_max).contains(&vv))
            .count();
        cnt as f64 / s.data.len() as f64
    };
    let mean_grid = |g: &GridF32| -> f64 {
        if g.data.is_empty() {
            0.0
        } else {
            g.data.iter().map(|&v| v as f64).sum::<f64>() / g.data.len() as f64
        }
    };
    let std_grid = |g: &GridF32| -> f64 {
        if g.data.is_empty() {
            return 0.0;
        }
        let m = mean_grid(g);
        let var = g
            .data
            .iter()
            .map(|&v| {
                let d = v as f64 - m;
                d * d
            })
            .sum::<f64>()
            / g.data.len() as f64;
        var.sqrt()
    };

    let mm_scrim = scrim_frac(&mm_sv.0, &mm_sv.1, 0.36, 0.52);
    let wi_scrim = scrim_frac(&wind_sv.0, &wind_sv.1, 0.40, 0.52);
    let wi_std = std_grid(&wind_sv.1);

    let mut score = 0.0f64;
    if mean_grid(&mm_sv.1) < 0.12 && mean_grid(&wind_sv.1) < 0.12 {
        score = 2.2;
    } else if mm_scrim >= 0.46 && wi_scrim >= 0.50 && wi_std < 0.105 {
        score = 1.85;
    } else if let Some((ss, sv)) = stage_sv {
        let fs_scrim = scrim_frac(ss, sv, 0.38, 0.50);
        if mean_grid(sv) < 0.13 {
            score = 2.2;
        } else if fs_scrim >= 0.50 && wi_scrim >= 0.55 && wi_std < 0.12 {
            score = 1.65;
        }
    }

    let mut cues = BTreeMap::new();
    cues.insert("ld_mm".to_string(), round_n(mm_scrim, 2));
    cues.insert("ld_wi".to_string(), round_n(wi_scrim, 2));
    cues.insert("ld_std".to_string(), round_n(wi_std, 3));
    (score, cues)
}

fn quick_wind_arrow_presence(wind_rgb: &RgbF32) -> (Option<(usize, usize, usize, usize)>, f64) {
    let h = wind_rgb.height;
    let w = wind_rgb.width;
    if h < 14 || w < 20 {
        return (None, 0.0);
    }
    let step = if h >= 80 { 2 } else { 1 };
    let small = wind_rgb.downsample_step(step, step);
    let sh = small.height;
    let sw = small.width;
    let (hh, ss, vv) = rgb_to_hsv(&small);
    let scan_band = |y_end: usize, x_start: usize, x_end: usize| -> Option<(usize, usize, usize, usize)> {
        let mut x1 = sw;
        let mut x2 = 0usize;
        let mut y1 = sh;
        let mut y2 = 0usize;
        let mut cnt = 0usize;
        for y in 0..y_end {
            for x in x_start..x_end {
                if (32.0..=68.0).contains(&hh.get(y, x))
                    && ss.get(y, x) >= 0.44
                    && vv.get(y, x) >= 0.56
                {
                    cnt += 1;
                    x1 = x1.min(x);
                    x2 = x2.max(x);
                    y1 = y1.min(y);
                    y2 = y2.max(y);
                }
            }
        }
        let min_cnt = (25 / (step * step)).max(12);
        if cnt < min_cnt {
            return None;
        }
        Some((
            x1 * step,
            y1 * step,
            (x2 * step).min(w - 1),
            (y2 * step).min(h - 1),
        ))
    };

    let y_lim = ((sh as f64 * 0.72).round() as usize).max(8).min(sh);
    let x_lo = (sw as f64 * 0.12).round() as usize;
    let x_hi = ((sw as f64 * 0.88).round() as usize).min(sw);
    let Some(mut rect) = scan_band(y_lim, x_lo, x_hi) else {
        return (None, 0.0);
    };
    // If bright background lava/glow below the wind bar stretched the bbox past 50% ROI height,
    // re-isolate the clean upper wind-arrow band (`y=0..46%, x=22..78%`).
    let ah = rect.3.saturating_sub(rect.1) + 1;
    if ah as f64 > h as f64 * 0.50 {
        let y_top = ((sh as f64 * 0.46).round() as usize).max(6).min(sh);
        let x_lo2 = (sw as f64 * 0.22).round() as usize;
        let x_hi2 = ((sw as f64 * 0.78).round() as usize).min(sw);
        if let Some(tight) = scan_band(y_top, x_lo2, x_hi2) {
            rect = tight;
        }
    }
    (Some(rect), 0.55)
}

/// Classify scene from minimap + wind ROIs only (fallback when full frame unavailable).
pub fn classify_rois_scene(
    mm_rgb: &RgbF32,
    wind_rgb: &RgbF32,
    box_rect: Option<[f64; 4]>,
    bounds: Option<(usize, usize, usize, usize)>,
    bezel_quality: f64,
    wind_rect: Option<(usize, usize, usize, usize)>,
    wind_conf: f64,
) -> SceneClassification {
    let wind_sv = rgb_to_sv(wind_rgb);
    let mm_sv = rgb_to_sv(mm_rgb);
    let (mm_sc, mm_cues) = detect_minimap_frame_cue(mm_rgb, box_rect, bounds, bezel_quality, None);
    let (wi_sc, wi_cues) = detect_wind_hud_cue(wind_rgb, wind_rect, wind_conf, Some(&wind_sv));
    let (rm_sc, rm_cues) = detect_room_cue(mm_rgb, wind_rgb, None, None, Some(&wind_sv));
    let (ld_sc, ld_cues) = detect_loading_cue(&mm_sv, &wind_sv, None);

    let battle_hits = usize::from(mm_sc >= 1.0) + usize::from(wi_sc >= 0.70);
    let battle_score = mm_sc + wi_sc;
    let mut cues = BTreeMap::new();
    cues.extend(mm_cues);
    cues.extend(wi_cues);
    cues.extend(rm_cues);
    cues.extend(ld_cues);

    if (battle_hits >= 2 && battle_score >= 1.9) || (mm_sc >= 1.65 && rm_sc < 1.0) {
        return SceneClassification {
            scene: SCENE_BATTLE.to_string(),
            confidence: (battle_score / 3.2).clamp(0.55, 0.99),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: false,
        };
    }
    if rm_sc >= 1.35 && rm_sc >= ld_sc {
        return SceneClassification {
            scene: SCENE_ROOM.to_string(),
            confidence: (rm_sc / 2.4).clamp(0.55, 0.96),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: false,
        };
    }
    if ld_sc >= 1.30 {
        return SceneClassification {
            scene: SCENE_LOADING.to_string(),
            confidence: (ld_sc / 2.2).clamp(0.55, 0.95),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: false,
        };
    }
    SceneClassification {
        scene: SCENE_LOBBY.to_string(),
        confidence: 0.60,
        battle_score: round_n(battle_score, 2),
        battle_hits,
        room_score: round_n(rm_sc, 2),
        loading_score: round_n(ld_sc, 2),
        cues,
        full_screen: false,
    }
}

/// Classify game scene using the entire game viewport.
#[allow(clippy::too_many_arguments)]
pub fn classify_game_scene(
    game_rgb: &RgbF32,
    mm_rgb_opt: Option<&RgbF32>,
    wind_rgb_opt: Option<&RgbF32>,
    box_rect: Option<[f64; 4]>,
    bounds_opt: Option<(usize, usize, usize, usize)>,
    bezel_quality_opt: Option<f64>,
    wind_rect_opt: Option<(usize, usize, usize, usize)>,
    wind_conf_in: f64,
) -> SceneClassification {
    let h = game_rgb.height;
    let w = game_rgb.width;
    if h < 60 || w < 100 {
        return SceneClassification {
            full_screen: true,
            ..Default::default()
        };
    }

    let small = if h > 320 {
        let step = ((h as f64 / 225.0).round() as usize).max(2);
        game_rgb.downsample_step(step, step)
    } else {
        game_rgb.clone()
    };
    let (sx1, sx2) = active_stage_x_bounds(&small);
    let stage = small.crop(sx1, 0, sx2, small.height);

    let owned_mm;
    let mm_rgb = if let Some(m) = mm_rgb_opt {
        m
    } else {
        owned_mm = game_rgb.crop(
            (w as f64 * MINIMAP_ROI[0]) as usize,
            (h as f64 * MINIMAP_ROI[1]) as usize,
            (w as f64 * MINIMAP_ROI[2]) as usize,
            (h as f64 * MINIMAP_ROI[3]) as usize,
        );
        &owned_mm
    };
    let owned_wind;
    let wind_rgb = if let Some(wi) = wind_rgb_opt {
        wi
    } else {
        owned_wind = game_rgb.crop(
            (w as f64 * WIND_ROI[0]) as usize,
            (h as f64 * WIND_ROI[1]) as usize,
            (w as f64 * WIND_ROI[2]) as usize,
            (h as f64 * WIND_ROI[3]) as usize,
        );
        &owned_wind
    };

    let (bounds, bezel_quality) = match (bounds_opt, bezel_quality_opt) {
        (Some(b), Some(bq)) => (b, bq),
        _ => detect_minimap_bounds_ex(mm_rgb, box_rect),
    };
    let (wind_rect, wind_conf) = if let Some(wr) = wind_rect_opt {
        (Some(wr), wind_conf_in)
    } else {
        quick_wind_arrow_presence(wind_rgb)
    };

    let stage_hsv = rgb_to_hsv(&stage);
    let wind_sv = rgb_to_sv(wind_rgb);
    let mm_sv = rgb_to_sv(mm_rgb);

    let (pb_sc, pb_cues) = detect_power_bar_cue(&stage, &stage_hsv);
    let (ad_sc, ad_cues) = detect_angle_dial_cue(&stage, &stage_hsv);
    let (mm_sc, mm_cues) =
        detect_minimap_frame_cue(mm_rgb, box_rect, Some(bounds), bezel_quality, Some(&stage_hsv));
    let (wi_sc, wi_cues) = detect_wind_hud_cue(wind_rgb, wind_rect, wind_conf, Some(&wind_sv));
    let (rm_sc, rm_cues) =
        detect_room_cue(mm_rgb, wind_rgb, Some(&stage), Some(&stage_hsv), Some(&wind_sv));
    let (ld_sc, ld_cues) =
        detect_loading_cue(&mm_sv, &wind_sv, Some((&stage_hsv.1, &stage_hsv.2)));

    let battle_hits = usize::from(pb_sc >= 1.4)
        + usize::from(ad_sc >= 1.0)
        + usize::from(mm_sc >= 1.0)
        + usize::from(wi_sc >= 0.70);
    let battle_score = pb_sc + ad_sc + mm_sc + wi_sc;
    let zb_steel = *mm_cues.get("zb_steel").unwrap_or(&0.0);

    let mut cues = BTreeMap::new();
    cues.extend(pb_cues);
    cues.extend(ad_cues);
    cues.extend(mm_cues);
    cues.extend(wi_cues);
    cues.extend(rm_cues);
    cues.extend(ld_cues);

    if (rm_sc >= 2.40 && pb_sc < 1.0)
        || (rm_sc >= 2.10 && pb_sc < 1.0 && wi_sc < 0.70)
        || (rm_sc >= 2.10 && wi_sc < 0.50 && zb_steel < 0.20)
        || (rm_sc >= 1.35 && pb_sc < 1.0 && wi_sc < 0.50 && zb_steel < 0.18)
    {
        return SceneClassification {
            scene: SCENE_ROOM.to_string(),
            confidence: (rm_sc / 2.6).clamp(0.72, 0.98),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: true,
        };
    }

    if (battle_hits >= 2 && battle_score >= 2.7) || (pb_sc >= 2.0 && battle_score >= 2.4) {
        return SceneClassification {
            scene: SCENE_BATTLE.to_string(),
            confidence: (battle_score / 6.2).clamp(0.65, 0.99),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: true,
        };
    }
    if rm_sc >= 1.35 && rm_sc >= ld_sc {
        return SceneClassification {
            scene: SCENE_ROOM.to_string(),
            confidence: (rm_sc / 2.6).clamp(0.60, 0.97),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: true,
        };
    }
    if ld_sc >= 1.30 {
        return SceneClassification {
            scene: SCENE_LOADING.to_string(),
            confidence: (ld_sc / 2.2).clamp(0.60, 0.96),
            battle_score: round_n(battle_score, 2),
            battle_hits,
            room_score: round_n(rm_sc, 2),
            loading_score: round_n(ld_sc, 2),
            cues,
            full_screen: true,
        };
    }
    SceneClassification {
        scene: SCENE_LOBBY.to_string(),
        confidence: 0.70,
        battle_score: round_n(battle_score, 2),
        battle_hits,
        room_score: round_n(rm_sc, 2),
        loading_score: round_n(ld_sc, 2),
        cues,
        full_screen: true,
    }
}

/// Hysteresis state machine keeping scene transitions responsive yet flicker-free.
#[derive(Debug, Clone)]
pub struct SceneTracker {
    pub scene: String,
    pub in_battle: bool,
    battle_streak: usize,
    room_streak: usize,
    non_battle_streak: usize,
    cand_scene: String,
    cand_streak: usize,
    last_battle_ts: f64,
}

impl Default for SceneTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneTracker {
    pub const ROOM_EXIT_FRAMES: usize = 4;
    /// Grace window for super-move / pet cutscenes, dark-sky follow cams, and brief lag spikes.
    pub const NON_BATTLE_HOLD_S: f64 = 9.0;
    /// Require at least 3 consecutive non-battle frames before timeout exit so a single frame
    /// immediately after a long blocking turn/stall can never split a live match.
    pub const MIN_NON_BATTLE_EXIT_FRAMES: usize = 3;

    pub fn new() -> Self {
        Self {
            scene: SCENE_UNKNOWN.to_string(),
            in_battle: false,
            battle_streak: 0,
            room_streak: 0,
            non_battle_streak: 0,
            cand_scene: SCENE_UNKNOWN.to_string(),
            cand_streak: 0,
            last_battle_ts: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Refresh the active-battle heartbeat timestamp without forcing entry (call after long
    /// blocking turns or when authoritative in-battle HUD cues confirm the match is still live).
    pub fn touch_battle(&mut self, now: f64) {
        if self.in_battle {
            self.last_battle_ts = now;
            self.non_battle_streak = 0;
            self.room_streak = 0;
        }
    }

    /// Advance scene state machine -> `(stable_scene, in_battle, just_exited_battle)`.
    pub fn update(&mut self, raw: &SceneClassification, now: f64) -> (String, bool, bool) {
        let was_battle = self.in_battle;
        if raw.scene == SCENE_BATTLE {
            self.battle_streak += 1;
            self.room_streak = 0;
            self.non_battle_streak = 0;
            self.last_battle_ts = now;
            let instant_ok = (raw.full_screen
                && raw.room_score < 1.8
                && ((raw.battle_hits >= 3 && raw.battle_score >= 3.6) || raw.battle_score >= 4.2))
                || (!raw.full_screen && raw.battle_hits >= 2 && raw.battle_score >= 2.2);
            if self.in_battle || instant_ok || self.battle_streak >= 2 {
                self.in_battle = true;
                self.scene = SCENE_BATTLE.to_string();
            }
            return (self.scene.clone(), self.in_battle, false);
        }

        self.battle_streak = 0;
        self.non_battle_streak += 1;
        if raw.scene == SCENE_ROOM {
            self.room_streak += 1;
        } else {
            self.room_streak = 0;
        }

        if self.in_battle {
            if self.room_streak >= Self::ROOM_EXIT_FRAMES {
                self.in_battle = false;
                self.scene = SCENE_ROOM.to_string();
                self.cand_scene = SCENE_ROOM.to_string();
                self.cand_streak = self.room_streak;
                self.non_battle_streak = 0;
                return (self.scene.clone(), false, true);
            }
            if self.non_battle_streak < Self::MIN_NON_BATTLE_EXIT_FRAMES
                || (self.last_battle_ts > 0.0 && (now - self.last_battle_ts) < Self::NON_BATTLE_HOLD_S)
            {
                return (SCENE_BATTLE.to_string(), true, false);
            }
            self.in_battle = false;
            self.scene = raw.scene.clone();
            self.cand_scene = raw.scene.clone();
            self.cand_streak = 1;
            self.non_battle_streak = 0;
            return (self.scene.clone(), false, was_battle);
        }

        if self.scene == SCENE_UNKNOWN {
            self.scene = raw.scene.clone();
            self.cand_scene = raw.scene.clone();
            self.cand_streak = 1;
        } else if raw.scene == self.cand_scene {
            self.cand_streak += 1;
            if self.cand_streak >= 2 {
                self.scene = raw.scene.clone();
            }
        } else {
            self.cand_scene = raw.scene.clone();
            self.cand_streak = 1;
        }
        (self.scene.clone(), false, false)
    }

    pub fn force_exit_battle(&mut self, scene: &str) -> (String, bool, bool) {
        let was_battle = self.in_battle;
        self.in_battle = false;
        self.scene = scene.to_string();
        self.battle_streak = 0;
        self.room_streak = 0;
        self.non_battle_streak = 0;
        self.cand_scene = scene.to_string();
        self.cand_streak = 2;
        self.last_battle_ts = 0.0;
        (self.scene.clone(), false, was_battle)
    }
}
