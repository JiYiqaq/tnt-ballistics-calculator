//! Wind indicator detector: stripe-resistant yellow arrow isolation, multi-cue direction
//! inference, and multi-shear 2-digit / 3-digit ('10.0') template + structural topology OCR.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::image_ops::{
    connected_components, horizontal_shear_bilinear, median_f32, percentile_f32,
    resize_grid_bilinear, Component, GridF32, Mask2D, RgbF32,
};
use crate::templates::digit_template_groups;

/// Detected wind reading from the top-center wind ROI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindDetection {
    /// `-1` left, `0` none, `+1` right.
    pub direction: i32,
    /// Wind magnitude in `[0.0, 10.0]`.
    pub magnitude: f64,
    /// Minimum digit template confidence.
    pub confidence: f64,
    /// Optional tight bounding box `(x1, y1, x2, y2)` of the wind arrow inside the wind ROI.
    pub arrow_rect: Option<(usize, usize, usize, usize)>,
}

fn match_digit_glyph(raw: &GridF32) -> (char, f32, HashMap<char, f32>) {
    let ch = raw.height;
    let cw = raw.width;
    let ph = ch + 2;
    let pw = cw + 2;
    let mut patch = GridF32::zeros(ph, pw);
    for y in 0..ch {
        for x in 0..cw {
            patch.set(y + 1, x + 1, raw.get(y, x));
        }
    }
    let obs_ar = cw as f32 / (ch.max(1) as f32);

    let mut scores_d: HashMap<char, f32> = HashMap::with_capacity(10);
    let mut best_d = '0';
    let mut best_sc = f32::NEG_INFINITY;

    for grp in digit_template_groups() {
        let obs = resize_grid_bilinear(&patch, grp.th, grp.tw);
        let mean = obs.data.iter().sum::<f32>() / (obs.data.len() as f32);
        let mut a: Vec<f32> = obs.data.iter().map(|&v| v - mean).collect();
        let na = a.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if na > 1e-6 {
            for v in &mut a {
                *v /= na;
            }
        } else {
            a.fill(0.0);
        }
        for (i, &d) in grp.digits.iter().enumerate() {
            let ncc: f32 = if na > 1e-6 {
                grp.unit_rows[i]
                    .iter()
                    .zip(&a)
                    .map(|(&u, &av)| u * av)
                    .sum()
            } else {
                0.0
            };
            let sc = ncc - 0.65 * (obs_ar - grp.tmpl_ars[i]).abs();
            scores_d.insert(d, sc);
            if sc > best_sc {
                best_sc = sc;
                best_d = d;
            }
        }
    }

    // Structural topology disambiguation for bold/striped TNT digits
    if ch >= 8 && cw >= 5 {
        let d_max = raw
            .data
            .iter()
            .copied()
            .fold(0.35f32, f32::max);

        let min_of_row_max = |y0: usize, y1: usize, x0: usize, x1: usize| -> f32 {
            if y1 <= y0 || x1 <= x0 {
                return 0.0;
            }
            let mut mn = f32::INFINITY;
            for y in y0..y1 {
                let mut rmax = f32::NEG_INFINITY;
                for x in x0..x1 {
                    rmax = rmax.max(raw.get(y, x));
                }
                mn = mn.min(rmax);
            }
            if mn.is_finite() { mn / d_max } else { 0.0 }
        };

        let min_of_col_max = |y0: usize, y1: usize, x0: usize, x1: usize| -> f32 {
            if y1 <= y0 || x1 <= x0 {
                return 0.0;
            }
            let mut mn = f32::INFINITY;
            for x in x0..x1 {
                let mut cmax = f32::NEG_INFINITY;
                for y in y0..y1 {
                    cmax = cmax.max(raw.get(y, x));
                }
                mn = mn.min(cmax);
            }
            if mn.is_finite() { mn / d_max } else { 0.0 }
        };

        let region_mean = |y0: usize, y1: usize, x0: usize, x1: usize| -> f32 {
            if y1 <= y0 || x1 <= x0 {
                return 0.0;
            }
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += raw.get(y, x);
                    cnt += 1;
                }
            }
            if cnt == 0 { 0.0 } else { (sum / cnt as f32) / d_max }
        };

        let w36 = ((cw as f32 * 0.36) as usize).max(2).min(cw);
        let rx0 = cw.saturating_sub(w36);
        let ll_min = min_of_row_max((ch as f32 * 0.56) as usize, (ch as f32 * 0.85) as usize, 0, w36);
        let ul_min = min_of_row_max((ch as f32 * 0.16) as usize, (ch as f32 * 0.46) as usize, 0, w36);
        let ur_min = min_of_row_max((ch as f32 * 0.16) as usize, (ch as f32 * 0.44) as usize, rx0, cw);
        let lr_min = min_of_row_max((ch as f32 * 0.52) as usize, (ch as f32 * 0.78) as usize, rx0, cw);
        let mid_bar = min_of_col_max(
            (ch as f32 * 0.36) as usize,
            (ch as f32 * 0.64) as usize,
            (cw as f32 * 0.30) as usize,
            (cw as f32 * 0.70) as usize,
        );

        let sc_of = |c: char| -> f32 { *scores_d.get(&c).unwrap_or(&-1e9) };

        if (best_d == '0' || best_d == '8') && (sc_of('0') - sc_of('8')).abs() < 0.25 {
            if mid_bar < 0.40 && ll_min >= 0.55 {
                best_d = '0';
                best_sc = sc_of('0').max(sc_of('8') - 0.01);
            } else if best_d == '8' && (sc_of('8') - sc_of('0')) < 0.12 && ch >= 12 && cw >= 9 {
                let tl_m = region_mean(
                    (ch as f32 * 0.20) as usize,
                    (ch as f32 * 0.42) as usize,
                    (cw as f32 * 0.22) as usize,
                    (cw as f32 * 0.50) as usize,
                );
                let tr_m = region_mean(
                    (ch as f32 * 0.20) as usize,
                    (ch as f32 * 0.42) as usize,
                    (cw as f32 * 0.50) as usize,
                    (cw as f32 * 0.78) as usize,
                );
                let bl_m = region_mean(
                    (ch as f32 * 0.58) as usize,
                    (ch as f32 * 0.80) as usize,
                    (cw as f32 * 0.22) as usize,
                    (cw as f32 * 0.50) as usize,
                );
                let br_m = region_mean(
                    (ch as f32 * 0.58) as usize,
                    (ch as f32 * 0.80) as usize,
                    (cw as f32 * 0.50) as usize,
                    (cw as f32 * 0.78) as usize,
                );
                if (tl_m - tr_m) + (br_m - bl_m) >= 0.09
                    && (tl_m >= tr_m + 0.05 || br_m >= bl_m + 0.12)
                {
                    best_d = '0';
                    best_sc = sc_of('0').max(sc_of('8') - 0.01);
                }
            }
        }
        if (best_d == '0' || best_d == '9') && (sc_of('0') - sc_of('9')).abs() < 0.28 {
            if ll_min < 0.42 && mid_bar >= 0.55 {
                best_d = '9';
                best_sc = sc_of('9').max(sc_of('0') - 0.01);
            } else if ll_min >= 0.62 && mid_bar < 0.40 {
                best_d = '0';
                best_sc = sc_of('0').max(sc_of('9') - 0.01);
            }
        }
        if (best_d == '6' || best_d == '8') && (sc_of('6') - sc_of('8')).abs() < 0.28 {
            if ur_min < 0.35 {
                best_d = '6';
                best_sc = sc_of('6').max(sc_of('8') - 0.01);
            } else if ur_min >= 0.65 {
                best_d = '8';
                best_sc = sc_of('8').max(sc_of('6') - 0.01);
            }
        }
        if (best_d == '2' || best_d == '8')
            && (sc_of('2') - sc_of('8')).abs() < 0.28
            && lr_min < 0.42
            && ll_min >= 0.48
        {
            best_d = '2';
            best_sc = sc_of('2').max(sc_of('8') - 0.01);
        }
        if (best_d == '2' || best_d == '3') && (sc_of('2') - sc_of('3')).abs() < 0.28 {
            if ll_min >= 0.48 && lr_min <= 0.38 {
                best_d = '2';
                best_sc = sc_of('2').max(sc_of('3') - 0.01);
            } else if lr_min >= 0.50 && ll_min <= 0.35 {
                best_d = '3';
                best_sc = sc_of('3').max(sc_of('2') - 0.01);
            }
        }
        if (best_d == '5' || best_d == '6') && (sc_of('5') - sc_of('6')).abs() < 0.22 {
            if ll_min < 0.55 {
                best_d = '5';
                best_sc = sc_of('5').max(sc_of('6') - 0.01);
            } else if ll_min >= 0.72 {
                best_d = '6';
                best_sc = sc_of('6').max(sc_of('5') - 0.01);
            }
        }
        if (best_d == '8' || best_d == '9') && (sc_of('8') - sc_of('9')).abs() < 0.22 {
            if ul_min < 0.30 && ll_min < 0.35 && (sc_of(best_d) - sc_of('3')) < 0.22 {
                best_d = '3';
                best_sc = sc_of('3').max(sc_of('9') - 0.01);
            } else if ll_min < 0.48 && ul_min >= 0.45 {
                best_d = '9';
                best_sc = sc_of('9').max(sc_of('8') - 0.01);
            } else if ll_min >= 0.72 && ul_min >= 0.45 {
                best_d = '8';
                best_sc = sc_of('8').max(sc_of('9') - 0.01);
            }
        }
        if (best_d == '3' || best_d == '9') && (sc_of('3') - sc_of('9')).abs() < 0.24 {
            if ul_min >= 0.55 {
                best_d = '9';
                best_sc = sc_of('9').max(sc_of('3') - 0.01);
            } else if ul_min < 0.32 {
                best_d = '3';
                best_sc = sc_of('3').max(sc_of('9') - 0.01);
            }
        }
    }

    (best_d, best_sc, scores_d)
}

/// Detect wind direction (`-1` left, `0` none, `+1` right), magnitude (`0.0..=10.0`), and confidence.
pub fn detect_wind(wind_rgb: &RgbF32) -> WindDetection {
    let h = wind_rgb.height;
    let w = wind_rgb.width;
    if h < 14 || w < 20 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: None,
        };
    }

    let y_bot = ((h as f64 * 0.86).round() as usize).max(14).min(h - 1);
    let x_lo = (w as f64 * 0.12).round() as usize;
    let x_hi = (w as f64 * 0.88).round() as usize;

    let mut yel = Mask2D::zeros(h, w);
    let mut bright_y = Mask2D::zeros(h, w);
    let mut pure_y = Mask2D::zeros(h, w);
    let mut yel_cnt = 0usize;
    let mut bright_cnt = 0usize;

    for y in 1..y_bot {
        for x in x_lo..x_hi.min(w) {
            let [r, g, b] = wind_rgb.pixel(y, x);
            if r > 0.50 && g > 0.35 && (r - b) > 0.16 && (g - b) > 0.10 {
                yel.set(y, x, true);
                yel_cnt += 1;
            }
            if r > 0.84 && g > 0.58 && (r - b) > 0.34 && (g - b) > 0.18 {
                bright_y.set(y, x, true);
                bright_cnt += 1;
            }
            if r > 0.80 && g > 0.58 && (r - b) > 0.55 && b < 0.42 {
                pure_y.set(y, x, true);
            }
        }
    }

    if yel_cnt < 25 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.9,
            arrow_rect: None,
        };
    }

    let cx_target = 0.50 * w as f64;
    let cy_target = 0.35 * h as f64;
    let min_bw = ((h as f64 * 0.38).round() as usize).max(16);
    let min_bh = ((h as f64 * 0.22).round() as usize).max(10);
    let max_bh = (h as f64 * 0.54).round() as usize;

    let pick_arrow = |mask: &Mask2D, relaxed_bh: bool| -> Option<Component> {
        let mut best_c: Option<Component> = None;
        let mut best_sc = -1.0f64;
        for c in connected_components(mask) {
            let cbw = c.width();
            let cbh = c.height();
            if c.len() < 90 || cbw < min_bw || cbh < min_bh {
                continue;
            }
            if !relaxed_bh && cbh > max_bh {
                continue;
            }
            let cx = c.xs.iter().sum::<usize>() as f64 / c.len() as f64;
            let cy = c.ys.iter().sum::<usize>() as f64 / c.len() as f64;
            let dist_pen = (1.0 - (cx - cx_target).abs() / (w as f64 * 0.45)).max(0.05)
                * (1.0 - (cy - cy_target).abs() / (h as f64 * 0.65)).max(0.15);
            let w_pen = if (cbw as f64) <= h as f64 * 0.90 {
                1.0
            } else {
                ((h as f64 * 0.90) / cbw as f64).max(0.35)
            };
            let sc = c.len() as f64 * dist_pen * w_pen;
            if sc > best_sc {
                best_sc = sc;
                best_c = Some(c);
            }
        }
        best_c
    };

    let scan_area = (y_bot.saturating_sub(1) * x_hi.min(w).saturating_sub(x_lo)).max(1);
    let golden_bg = (bright_cnt as f64 / scan_area as f64) > 0.24;
    let mut used_pure_y = false;
    let best_c = if golden_bg {
        if let Some(pc) = pick_arrow(&pure_y, false) {
            used_pure_y = true;
            Some(pc)
        } else {
            pick_arrow(&bright_y, false)
                .or_else(|| pick_arrow(&bright_y, true))
                .or_else(|| pick_arrow(&yel, false))
                .or_else(|| pick_arrow(&yel, true))
        }
    } else {
        pick_arrow(&bright_y, false)
            .or_else(|| pick_arrow(&bright_y, true))
            .or_else(|| pick_arrow(&yel, false))
            .or_else(|| pick_arrow(&yel, true))
    };

    let Some(best_c) = best_c else {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: None,
        };
    };

    let mut x1 = best_c.x1;
    let mut y1 = best_c.y1;
    let mut x2 = best_c.x2;
    let mut y2 = best_c.y2;
    let mut bw = x2 - x1 + 1;
    let mut bh = y2 - y1 + 1;

    // Surgical digit-anchored clamp when bright golden background merges with arrow
    if bw > (h as f64 * 0.84) as usize || bh > (h as f64 * 0.45) as usize {
        let gx_lo = ((w as f64 * 0.33) as usize).saturating_sub(x1);
        let gx_hi = ((w as f64 * 0.72) as usize).saturating_sub(x1).min(bw);
        let mut w_ink = Mask2D::zeros(bh, bw);
        if gx_hi > gx_lo {
            let gy_hi = if y1 < (h as f64 * 0.25) as usize {
                ((h as f64 * 0.50) as usize).saturating_sub(y1).min(bh)
            } else {
                bh
            };
            if gy_hi > 8 {
                for ry in 0..gy_hi {
                    for rx in gx_lo..gx_hi {
                        let [r, g, b] = wind_rgb.pixel(y1 + ry, x1 + rx);
                        let yd = (r.max(g) - b).max(0.0);
                        if b > 0.74 && yd < 0.22 {
                            w_ink.set(ry, rx, true);
                        }
                    }
                }
            }
        }
        let max_area = ((h * h) as f64 * 0.08) as usize;
        let max_h = (h as f64 * 0.30) as usize;
        let w_comps: Vec<Component> = connected_components(&w_ink)
            .into_iter()
            .filter(|c| c.len() >= 10 && c.len() <= max_area && c.height() >= 6 && c.height() <= max_h)
            .collect();
        if !w_comps.is_empty() {
            let cys: Vec<f32> = w_comps
                .iter()
                .map(|c| 0.5 * (c.y1 + c.y2) as f32)
                .collect();
            let med_y = median_f32(&cys);
            let w_good: Vec<&Component> = w_comps
                .iter()
                .filter(|c| (0.5 * (c.y1 + c.y2) as f32 - med_y).abs() <= 8.0)
                .collect();
            if !w_good.is_empty() {
                let d_x1 = w_good.iter().map(|c| c.x1).min().unwrap_or(0);
                let d_x2 = w_good.iter().map(|c| c.x2).max().unwrap_or(0);
                let d_y1 = w_good.iter().map(|c| c.y1).min().unwrap_or(0);
                let d_y2 = w_good.iter().map(|c| c.y2).max().unwrap_or(0);
                let pad_x = (h as f64 * 0.25).round() as usize;
                let pad_y = (h as f64 * 0.13).round() as usize;
                let nx1 = x1.max((x1 + d_x1).saturating_sub(pad_x));
                let nx2 = x2.min(x1 + d_x2 + pad_x);
                let ny1 = y1.max((y1 + d_y1).saturating_sub(pad_y));
                let ny2 = y2.min(y1 + d_y2 + pad_y);
                if nx2 >= nx1 && ny2 >= ny1 {
                    x1 = nx1;
                    x2 = nx2;
                    y1 = ny1;
                    y2 = ny2;
                    bw = x2 - x1 + 1;
                    bh = y2 - y1 + 1;
                }
            }
        }
    }

    if bw < 16 || bh < 10 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: None,
        };
    }

    // Black-outline firewall & thin-neck pinch cutter
    let crop_mask = |src: &Mask2D, rx1: usize, ry1: usize, cw: usize, ch: usize| -> Mask2D {
        let mut m = Mask2D::zeros(ch, cw);
        for ry in 0..ch {
            for rx in 0..cw {
                m.set(ry, rx, src.get(ry1 + ry, rx1 + rx));
            }
        }
        m
    };

    let mut sub_y = if used_pure_y {
        crop_mask(&pure_y, x1, y1, bw, bh)
    } else {
        crop_mask(&bright_y, x1, y1, bw, bh)
    };
    if sub_y.count() < 60 {
        sub_y = crop_mask(&yel, x1, y1, bw, bh);
    } else {
        let mut w_in = Mask2D::zeros(bh, bw);
        let mut w_cnt = 0usize;
        let mut ux1 = bw;
        let mut ux2 = 0usize;
        for ry in 0..bh {
            for rx in 0..bw {
                let [r, g, b] = wind_rgb.pixel(y1 + ry, x1 + rx);
                let yd = (r.max(g) - b).max(0.0);
                if b > 0.72 && yd < 0.25 {
                    w_in.set(ry, rx, true);
                    w_cnt += 1;
                    ux1 = ux1.min(rx);
                    ux2 = ux2.max(rx);
                }
            }
        }
        let mut arrow_union = sub_y.bitor(&w_in);
        if w_cnt >= 12 {
            let mut col_c = vec![0usize; bw];
            for ry in 0..bh {
                for (rx, cc) in col_c.iter_mut().enumerate() {
                    if arrow_union.get(ry, rx) {
                        *cc += 1;
                    }
                }
            }
            let max_arm = (h as f64 * 0.27) as usize;
            let mut lx_cut = ux1;
            while lx_cut > 0 && (ux1 - lx_cut) < max_arm {
                if col_c[lx_cut - 1] <= 3 {
                    break;
                }
                lx_cut -= 1;
            }
            let mut rx_cut = ux2;
            while rx_cut + 1 < bw && (rx_cut - ux2) < max_arm {
                if col_c[rx_cut + 1] <= 3 {
                    break;
                }
                rx_cut += 1;
            }
            if rx_cut.saturating_sub(lx_cut) >= 24 {
                for ry in 0..bh {
                    for rx in 0..lx_cut {
                        sub_y.set(ry, rx, false);
                    }
                    for rx in (rx_cut + 1)..bw {
                        sub_y.set(ry, rx, false);
                    }
                }
                arrow_union = sub_y.bitor(&w_in);
            }
        }
        let u_comps = connected_components(&arrow_union);
        if u_comps.len() > 1 {
            if let Some(best_u) = u_comps.iter().max_by_key(|c| {
                let w_hits = c
                    .xs
                    .iter()
                    .zip(&c.ys)
                    .filter(|&(&cx, &cy)| w_in.get(cy, cx))
                    .count();
                (w_hits, c.len())
            }) {
                let mut keep_u = Mask2D::zeros(bh, bw);
                for (&cx, &cy) in best_u.xs.iter().zip(&best_u.ys) {
                    keep_u.set(cy, cx, true);
                }
                let masked = sub_y.bitand(&keep_u);
                if masked.count() >= 80 {
                    sub_y = masked;
                }
            }
        }
    }

    // Tighten bounding box
    let mut col_has = Vec::new();
    for rx in 0..bw {
        let mut s = 0usize;
        for ry in 0..bh {
            s += usize::from(sub_y.get(ry, rx));
        }
        if s >= 2 {
            col_has.push(rx);
        }
    }
    let mut row_has = Vec::new();
    for ry in 0..bh {
        let mut s = 0usize;
        for rx in 0..bw {
            s += usize::from(sub_y.get(ry, rx));
        }
        if s >= 2 {
            row_has.push(ry);
        }
    }
    if col_has.len() >= 16 && row_has.len() >= 10 {
        let dc1 = col_has[0];
        let dc2 = col_has[col_has.len() - 1];
        let dr1 = row_has[0];
        let dr2 = row_has[row_has.len() - 1];
        let nw = dc2 - dc1 + 1;
        let nh = dr2 - dr1 + 1;
        let mut next_y = Mask2D::zeros(nh, nw);
        for ry in 0..nh {
            for rx in 0..nw {
                next_y.set(ry, rx, sub_y.get(dr1 + ry, dc1 + rx));
            }
        }
        x2 = x1 + dc2;
        x1 += dc1;
        y2 = y1 + dr2;
        y1 += dr1;
        bw = nw;
        bh = nh;
        sub_y = next_y;
    }

    if bw < 16 || bh < 10 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: None,
        };
    }

    // Filled horizontal interior of the yellow arrow
    let margin_x = (bw / 30).max(2);
    let mut interior = Mask2D::zeros(bh, bw);
    let mut interior_cnt = 0usize;
    let mut b_vals = Vec::new();
    for ry in 0..bh {
        let mut first = None;
        let mut last = 0usize;
        for rx in 0..bw {
            if sub_y.get(ry, rx) {
                if first.is_none() {
                    first = Some(rx);
                }
                last = rx;
            }
        }
        if let Some(c0) = first {
            if last > c0 {
                let start = (c0 + margin_x).min(bw);
                let end = (last + 1).saturating_sub(margin_x).max(start).min(bw);
                for rx in start..end {
                    interior.set(ry, rx, true);
                    interior_cnt += 1;
                    b_vals.push(wind_rgb.pixel(y1 + ry, x1 + rx)[2]);
                }
            }
        }
    }

    if b_vals.len() < 20 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: Some((x1, y1, x2, y2)),
        };
    }

    let b_hi = percentile_f32(&b_vals, 97.0);
    let b_lo = percentile_f32(&b_vals, 40.0);
    if b_hi - b_lo < 0.15 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: Some((x1, y1, x2, y2)),
        };
    }

    let mut stripe_cnt = 0usize;
    for ry in 0..bh {
        for rx in 0..bw {
            if interior.get(ry, rx) {
                let [r, g, b] = wind_rgb.pixel(y1 + ry, x1 + rx);
                let yd = (r.max(g) - b).max(0.0);
                if (0.42..=0.74).contains(&b) && yd >= 0.26 {
                    stripe_cnt += 1;
                }
            }
        }
    }
    let has_stripes = (stripe_cnt as f64 / interior_cnt.max(1) as f64) >= 0.14;

    let mut b_norm = GridF32::zeros(bh, bw);
    for ry in 0..bh {
        for rx in 0..bw {
            if !interior.get(ry, rx) {
                continue;
            }
            let [r, g, b] = wind_rgb.pixel(y1 + ry, x1 + rx);
            let v = if has_stripes {
                let yd = (r.max(g) - b).max(0.0);
                let b_ramp = ((b - 0.64 * b_hi) / (0.16 * b_hi).max(0.08)).clamp(0.0, 1.0);
                let w_ramp = ((0.29 * b_hi - yd) / (0.10 * b_hi).max(0.05)).clamp(0.0, 1.0);
                b_ramp.min(w_ramp)
            } else {
                ((b - (b_lo + 0.35 * (b_hi - b_lo))) / (0.65 * (b_hi - b_lo)).max(0.12))
                    .clamp(0.0, 1.0)
            };
            b_norm.set(ry, rx, v);
        }
    }

    // Multi-cue arrowhead direction
    let third = (bw / 3).max(3).min(bw);
    let mut col_sp = vec![0i32; bw];
    for (c, sp) in col_sp.iter_mut().enumerate() {
        let mut mn = bh;
        let mut mx = 0usize;
        let mut any = false;
        for r in 0..bh {
            if sub_y.get(r, c) {
                any = true;
                mn = mn.min(r);
                mx = mx.max(r);
            }
        }
        *sp = if any { (mx - mn) as i32 } else { 0 };
    }
    let l_max = col_sp[..third].iter().copied().max().unwrap_or(0);
    let r_max = col_sp[bw - third..].iter().copied().max().unwrap_or(0);

    let span_y_in_cols = |c0: usize, c1: usize| -> i32 {
        let mut mn = bh;
        let mut mx = 0usize;
        let mut any = false;
        for r in 0..bh {
            for c in c0..c1 {
                if sub_y.get(r, c) {
                    any = true;
                    mn = mn.min(r);
                    mx = mx.max(r);
                }
            }
        }
        if any { (mx - mn) as i32 } else { 0 }
    };
    let lh = span_y_in_cols(0, third);
    let rh = span_y_in_cols(bw - third, bw);
    let edge_k = (bw / 8).max(3).min(bw);
    let l_edge = col_sp[..edge_k].iter().sum::<i32>() as f64 / edge_k as f64;
    let r_edge = col_sp[bw - edge_k..].iter().sum::<i32>() as f64 / edge_k as f64;
    let mut dir_score = ((r_max - l_max) + (rh - lh)) as f64 + 0.5 * (l_edge - r_edge);

    let mut d_cnt = 0usize;
    let mut dx1_l = bw;
    let mut dx2_l = 0usize;
    let mut dy1_l = bh;
    let mut dy2_l = 0usize;
    for ry in 0..bh {
        for rx in 0..bw {
            if b_norm.get(ry, rx) > 0.45 {
                d_cnt += 1;
                dx1_l = dx1_l.min(rx);
                dx2_l = dx2_l.max(rx);
                dy1_l = dy1_l.min(ry);
                dy2_l = dy2_l.max(ry);
            }
        }
    }
    if d_cnt >= 15 {
        let mid_x = (dx1_l + dx2_l) / 2;
        let l_pad = dx1_l as i32;
        let r_pad = (bw - 1 - dx2_l) as i32;
        dir_score += 0.35 * (r_pad - l_pad) as f64;
        let top_cut = dy1_l.saturating_sub(2);
        let bot_start = (dy2_l + 3).min(bh);
        let mut barb_l = 0usize;
        let mut barb_r = 0usize;
        for ry in (0..top_cut).chain(bot_start..bh) {
            for rx in 0..mid_x {
                if sub_y.get(ry, rx) {
                    barb_l += 1;
                }
            }
            for rx in mid_x..bw {
                if sub_y.get(ry, rx) {
                    barb_r += 1;
                }
            }
        }
        if barb_l + barb_r >= 8 {
            dir_score += 5.0 * (barb_r as f64 - barb_l as f64) / (barb_l + barb_r) as f64;
        }
    }

    let mut direction = if dir_score >= 1.2 {
        1
    } else if dir_score <= -1.2 {
        -1
    } else {
        0
    };

    // Multi-shear OCR
    const SHEARS: [f32; 7] = [-0.28, -0.20, -0.08, 0.0, 0.08, 0.20, 0.28];
    let mut best_overall: Option<(f64, f64, f64)> = None; // (rank_sc, val, min_conf)

    for &shear_k in &SHEARS {
        let u_arr = horizontal_shear_bilinear(&b_norm, shear_k);
        let row_thresh = (bw as f32 * 0.02).max(1.2);
        let mut active_rows = Vec::new();
        for ry in 0..bh {
            let mut rsum = 0.0f32;
            for rx in 0..bw {
                rsum += u_arr.get(ry, rx);
            }
            if rsum > row_thresh {
                active_rows.push(ry);
            }
        }
        if active_rows.len() < 5 {
            continue;
        }
        let ry1 = active_rows[0];
        let ry2 = active_rows[active_rows.len() - 1];
        let band = u_arr.crop(0, ry1, bw, ry2 + 1);
        let bh_b = band.height;
        let mut bm = Mask2D::zeros(bh_b, bw);
        for y in 0..bh_b {
            for x in 0..bw {
                if band.get(y, x) > 0.35 {
                    bm.set(y, x, true);
                }
            }
        }
        let comps = connected_components(&bm);
        let min_digit_px = (((bh_b * bh_b) as f64 * 0.04) as usize).max(8);
        let min_tall_h = ((bh_b as f64 * 0.55) as usize).max(5);
        let mut tall: Vec<Component> = comps
            .into_iter()
            .filter(|c| c.height() >= min_tall_h && c.len() >= min_digit_px)
            .collect();
        tall.sort_by_key(|c| c.x1);

        // 3-digit gale-force wind '10.0'
        if tall.len() == 3 {
            let g0 = band.crop(tall[0].x1, tall[0].y1, tall[0].x2 + 1, tall[0].y2 + 1);
            let g1 = band.crop(tall[1].x1, tall[1].y1, tall[1].x2 + 1, tall[1].y2 + 1);
            let g2 = band.crop(tall[2].x1, tall[2].y1, tall[2].x2 + 1, tall[2].y2 + 1);
            let (d0, s0, sc0) = match_digit_glyph(&g0);
            let (d1, s1, sc1) = match_digit_glyph(&g1);
            let (d2, s2, sc2) = match_digit_glyph(&g2);
            let g0_ar = g0.width as f32 / (g0.height.max(1) as f32);
            if (d0 == '1' || (g0_ar <= 0.62 && *sc0.get(&'1').unwrap_or(&-1.0) >= 0.45))
                && (d1 == '0' || d1 == '8')
                && (d2 == '0' || d2 == '8')
            {
                let c0 = s0.max(*sc0.get(&'1').unwrap_or(&s0)) as f64;
                let c1 = s1.max(*sc1.get(&'0').unwrap_or(&s1)) as f64;
                let c2 = s2.max(*sc2.get(&'0').unwrap_or(&s2)) as f64;
                let min_c = c0.min(c1).min(c2);
                let mean_c = (c0 + c1 + c2) / 3.0;
                let rank_sc = min_c + 0.3 * mean_c + 0.05;
                if best_overall.is_none_or(|b| rank_sc > b.0) {
                    best_overall = Some((rank_sc, 10.0, min_c));
                }
                continue;
            }
        }

        if tall.len() > 2 {
            tall.sort_by_key(|c| std::cmp::Reverse(c.len()));
            tall.truncate(2);
            tall.sort_by_key(|c| c.x1);
        }
        if tall.len() != 2 {
            continue;
        }

        let mut digits_out = ['0'; 2];
        let mut confs_out = [0.0f64; 2];
        for (idx_d, comp) in tall.iter().enumerate() {
            let mut bx1 = comp.x1;
            let by1 = comp.y1;
            let mut bx2 = comp.x2;
            let by2 = comp.y2;
            let cw = bx2 - bx1 + 1;
            let ch = by2 - by1 + 1;
            if idx_d == 0 && (cw as f64) > (ch as f64) * 0.98 {
                let top_h = ((ch as f64 * 0.68) as usize).max(1);
                let mut last_col = None;
                for x in bx1..=bx2 {
                    let mut mx = 0.0f32;
                    for y in by1..(by1 + top_h).min(bh_b) {
                        mx = mx.max(band.get(y, x));
                    }
                    if mx > 0.35 {
                        last_col = Some(x);
                    }
                }
                if let Some(lc) = last_col {
                    bx2 = lc;
                }
            } else if idx_d == 1 && (cw as f64) > (ch as f64) * 0.98 {
                let top_h = ((ch as f64 * 0.65) as usize).max(1);
                let mut first_col = None;
                for x in bx1..=bx2 {
                    let mut mx = 0.0f32;
                    for y in by1..(by1 + top_h).min(bh_b) {
                        mx = mx.max(band.get(y, x));
                    }
                    if mx > 0.35 {
                        first_col = Some(x);
                        break;
                    }
                }
                if let Some(fc) = first_col {
                    bx1 = fc;
                }
            }
            let glyph = band.crop(bx1, by1, bx2 + 1, by2 + 1);
            let (d, sc, _) = match_digit_glyph(&glyph);
            digits_out[idx_d] = d;
            confs_out[idx_d] = sc as f64;
        }

        let min_c = confs_out[0].min(confs_out[1]);
        let mean_c = 0.5 * (confs_out[0] + confs_out[1]);
        let d0 = digits_out[0].to_digit(10).unwrap_or(0) as f64;
        let d1 = digits_out[1].to_digit(10).unwrap_or(0) as f64;
        let val = d0 + 0.1 * d1;
        let rank_sc = min_c + 0.3 * mean_c;
        if best_overall.is_none_or(|b| rank_sc > b.0) {
            best_overall = Some((rank_sc, val, min_c));
        }
    }

    let Some((_, val, min_conf)) = best_overall else {
        return WindDetection {
            direction,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: Some((x1, y1, x2, y2)),
        };
    };

    if min_conf < 0.22 {
        return WindDetection {
            direction: 0,
            magnitude: 0.0,
            confidence: 0.0,
            arrow_rect: Some((x1, y1, x2, y2)),
        };
    }

    if val < 0.05 {
        direction = 0;
    }
    WindDetection {
        direction,
        magnitude: (val * 10.0).round() / 10.0,
        confidence: min_conf,
        arrow_rect: Some((x1, y1, x2, y2)),
    }
}
