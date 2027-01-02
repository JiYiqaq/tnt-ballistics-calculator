//! Bottom power-bar estimator (`estimate_power_bar_state`) and online 2-parameter
//! self-calibrating charge hold controller (`PowerChargeCalibrator`).

use serde::{Deserialize, Serialize};
use tnt_platform::frame::RgbFrame;

/// Calibrated on live 1920x1080 / 1736x976 TNT 16:9 gameplay frames.
pub const REAL_POWER_BAR_ROI: [f64; 4] = [0.2586, 0.920, 0.7252, 0.956];
/// Legacy synthetic ROI retained as automatic fallback.
pub const POWER_BAR_ROI: [f64; 4] = [0.240, 0.878, 0.743, 0.912];

#[inline]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn scan_power_bar_patch(
    frame: &RgbFrame,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    strict_red_tick: bool,
) -> (f64, Option<f64>) {
    let bar_w = x2.saturating_sub(x1);
    let bar_h = y2.saturating_sub(y1);
    if bar_w < 30 || bar_h < 4 {
        return (0.0, None);
    }

    let fw = frame.width as usize;
    let start_zone = ((bar_w as f64 * 0.045) as usize).max(3).min(bar_w);
    let mh_c = bar_h / 2;

    let mut gold_col = vec![false; bar_w];
    let mut crimson_col = vec![false; bar_w];
    let mut red_col = vec![false; bar_w];
    let mut red_col_frac = vec![0.0f64; bar_w];

    for col in 0..bar_w {
        let fx = x1 + col;
        let mut gold_cnt = 0usize;
        let mut crim_top_cnt = 0usize;
        let mut crim_bot_cnt = 0usize;
        let mut red_top_cnt = 0usize;
        let mut red_bot_cnt = 0usize;

        for row in 0..bar_h {
            let fy = y1 + row;
            let idx = (fy * fw + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;

            if r > 185 && g > 105 && (r - b) > 80 {
                gold_cnt += 1;
            }
            let is_crim_top = r > 100 && (r - g) > 34 && (r - b) > 22 && g < 155;
            let is_crim_bot = r > 94 && (r - g) > 26 && (r - b) > 14 && g < 145;
            let is_red = r > 155 && g < 68 && b < 68;

            if bar_h >= 6 {
                if row < mh_c {
                    if is_crim_top {
                        crim_top_cnt += 1;
                    }
                    if is_red {
                        red_top_cnt += 1;
                    }
                } else {
                    if is_crim_bot {
                        crim_bot_cnt += 1;
                    }
                    if is_red {
                        red_bot_cnt += 1;
                    }
                }
            } else {
                if is_crim_top {
                    crim_top_cnt += 1;
                }
                if is_red {
                    red_top_cnt += 1;
                }
            }
        }

        gold_col[col] = (gold_cnt as f64 / bar_h as f64) > 0.38;
        if bar_h >= 6 {
            let bot_h = bar_h - mh_c;
            crimson_col[col] = (crim_top_cnt as f64 / mh_c as f64) > 0.30
                && (crim_bot_cnt as f64 / bot_h as f64) > 0.30;
            if strict_red_tick {
                let top_f = red_top_cnt as f64 / mh_c as f64;
                let bot_f = red_bot_cnt as f64 / bot_h as f64;
                let ok = top_f > 0.40 && bot_f > 0.40;
                red_col[col] = ok;
                red_col_frac[col] = if ok { 1.0 } else { 0.0 };
            } else {
                let frac = (red_top_cnt + red_bot_cnt) as f64 / bar_h as f64;
                let ok = frac > 0.35;
                red_col[col] = ok;
                red_col_frac[col] = if ok { 1.0 } else { 0.0 };
            }
        } else {
            crimson_col[col] = (crim_top_cnt as f64 / bar_h as f64) > 0.45;
            let frac = red_top_cnt as f64 / bar_h as f64;
            let ok = frac > 0.35;
            red_col[col] = ok;
            red_col_frac[col] = if ok { 1.0 } else { 0.0 };
        }
    }

    // 1. Live charging fill
    let mut power_fill = 0.0f64;
    let mut gold_last_on: isize = -1;
    if gold_col[..start_zone].iter().any(|&v| v) {
        let mut last_on: isize = -1;
        let mut gap = 0usize;
        for (idx, &on) in gold_col.iter().enumerate() {
            if on {
                last_on = idx as isize;
                gap = 0;
            } else if last_on >= 0 {
                gap += 1;
                if gap > 4 {
                    break;
                }
            }
        }
        if last_on >= 2 {
            gold_last_on = last_on;
            let pct = (last_on as f64 / (bar_w - 1).max(1) as f64) * 100.0;
            power_fill = round1(pct.clamp(0.0, 100.0));
        }
    }

    // 2a. Persistent last-shot crimson bar
    let mut power_mark: Option<f64> = None;
    let scan_start = if gold_last_on < 0 {
        0usize
    } else {
        (gold_last_on as usize + 2).min(bar_w - 1)
    };
    let probe_end = (scan_start + start_zone.max(8)).min(bar_w);
    if probe_end > scan_start && crimson_col[scan_start..probe_end].iter().any(|&v| v) {
        let mut c_last: isize = -1;
        let mut gap = 0usize;
        for (idx, &on) in crimson_col.iter().enumerate().skip(scan_start) {
            if on {
                c_last = idx as isize;
                gap = 0;
            } else if c_last >= 0 {
                gap += 1;
                if gap > 7 {
                    break;
                }
            }
        }
        let min_valid_idx = if gold_last_on < 0 {
            2isize
        } else {
            gold_last_on + ((bar_w as f64 * 0.03) as isize).max(6)
        };
        let max_valid_idx = if strict_red_tick {
            bar_w as isize
        } else {
            (bar_w as f64 * 0.995) as isize
        };
        if c_last >= min_valid_idx && c_last < max_valid_idx {
            let pct = (c_last as f64 / (bar_w - 1).max(1) as f64) * 100.0;
            power_mark = Some(round1(pct.clamp(0.0, 100.0)));
        }
    }

    // 2b. Narrow vertical red tick fallback
    if power_mark.is_none() {
        let edge_guard = if gold_last_on >= 0 {
            gold_last_on + ((bar_w as f64 * 0.045) as isize).max(8)
        } else {
            -1
        };
        let red_xs: Vec<usize> = red_col
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| {
                if on && (gold_last_on < 0 || i as isize > edge_guard) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if !red_xs.is_empty() {
            let max_cluster_len = ((bar_w as f64 * 0.025) as usize).max(6);
            let mut clusters: Vec<Vec<usize>> = Vec::new();
            let mut cur = vec![red_xs[0]];
            for &x in &red_xs[1..] {
                if x - *cur.last().unwrap() > 3 {
                    clusters.push(cur);
                    cur = vec![x];
                } else {
                    cur.push(x);
                }
            }
            clusters.push(cur);
            let narrow: Vec<&Vec<usize>> = clusters
                .iter()
                .filter(|c| !c.is_empty() && c.len() <= max_cluster_len)
                .collect();
            if let Some(best) = narrow.into_iter().max_by(|a, b| {
                let sa: f64 = a.iter().map(|&i| red_col_frac[i]).sum::<f64>() / a.len() as f64;
                let sb: f64 = b.iter().map(|&i| red_col_frac[i]).sum::<f64>() / b.len() as f64;
                sa.total_cmp(&sb)
            }) {
                let mean_x = best.iter().map(|&i| i as f64).sum::<f64>() / best.len() as f64;
                let pct = (mean_x / (bar_w - 1).max(1) as f64) * 100.0;
                power_mark = Some(round1(pct.clamp(0.0, 100.0)));
            }
        }
    }

    (power_fill, power_mark)
}

/// Passively estimate bottom power-bar `(live_charge_fill_0_100, last_shot_red_mark_0_100, anchored_16_9)`.
pub fn estimate_power_bar_state_ex(frame: &RgbFrame) -> (f64, Option<f64>, bool) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return (0.0, None, false);
    }

    let ry1 = (h as f64 * REAL_POWER_BAR_ROI[1]) as usize;
    let ry2 = ((h as f64 * REAL_POWER_BAR_ROI[3]) as usize).min(h);
    let mut rx1 = (w as f64 * REAL_POWER_BAR_ROI[0]) as usize;
    let mut rx2 = ((w as f64 * REAL_POWER_BAR_ROI[2]) as usize).min(w);
    let mut anchored_16_9 = false;

    if ry2.saturating_sub(ry1) >= 4 {
        let band_h = (ry2 - ry1) as f64;
        let lx_lo = (0.242 * w as f64) as usize;
        let lx_hi = ((0.282 * w as f64) as usize).min(w);
        let rx_lo = (0.705 * w as f64) as usize;
        let rx_hi = ((0.738 * w as f64) as usize).min(w);

        let mut c_hit: Option<usize> = None;
        for fx in lx_lo..lx_hi {
            let mut cnt = 0usize;
            for fy in ry1..ry2 {
                let idx = (fy * w + fx) * 3;
                let r = frame.data[idx] as i16;
                let g = frame.data[idx + 1] as i16;
                let b = frame.data[idx + 2] as i16;
                if (b - r) > 45 && g > 80 {
                    cnt += 1;
                }
            }
            if (cnt as f64 / band_h) > 0.55 {
                c_hit = Some(fx - lx_lo);
                break;
            }
        }

        // Scan right-to-left so a full 98..100% crimson charge fill never triggers the anchor
        // early at rx_lo (~96% mark); the genuine 100-tick red border is always the rightmost match.
        let mut r_hit: Option<usize> = None;
        for fx in (rx_lo..rx_hi).rev() {
            let mut cnt = 0usize;
            for fy in ry1..ry2 {
                let idx = (fy * w + fx) * 3;
                let r = frame.data[idx] as i16;
                let g = frame.data[idx + 1] as i16;
                let b = frame.data[idx + 2] as i16;
                if (r - b) > 85 && (r - g) > 85 && r > 140 {
                    cnt += 1;
                }
            }
            if (cnt as f64 / band_h) > 0.55 {
                r_hit = Some(fx - rx_lo);
                break;
            }
        }

        if let (Some(ch), Some(rh)) = (c_hit, r_hit) {
            let cand_x1 = lx_lo + ch + 2;
            let cand_x2 = (rx_lo + rh).saturating_sub(2);
            if cand_x2 > cand_x1 && (cand_x2 - cand_x1) >= (0.38 * w as f64) as usize {
                rx1 = cand_x1;
                rx2 = cand_x2;
                anchored_16_9 = true;
            }
        }
    }

    if rx2.saturating_sub(rx1) >= 40 && ry2.saturating_sub(ry1) >= 4 {
        let (pf, pm) = scan_power_bar_patch(frame, rx1, ry1, rx2, ry2, anchored_16_9);
        if pf > 0.0 || pm.is_some() {
            return (pf, pm, anchored_16_9);
        }
        if anchored_16_9 {
            return (0.0, None, true);
        }
    }

    let lx1 = (w as f64 * POWER_BAR_ROI[0]) as usize;
    let ly1 = (h as f64 * POWER_BAR_ROI[1]) as usize;
    let lx2 = ((w as f64 * POWER_BAR_ROI[2]) as usize).min(w);
    let ly2 = ((h as f64 * POWER_BAR_ROI[3]) as usize).min(h);
    if lx2.saturating_sub(lx1) >= 40 && ly2.saturating_sub(ly1) >= 4 {
        let (pf, pm) = scan_power_bar_patch(frame, lx1, ly1, lx2, ly2, false);
        return (pf, pm, false);
    }
    (0.0, None, false)
}

/// Passively estimate bottom power-bar `(live_charge_fill_0_100, last_shot_red_mark_0_100)`.
pub fn estimate_power_bar_state(frame: &RgbFrame) -> (f64, Option<f64>) {
    let (pf, pm, _) = estimate_power_bar_state_ex(frame);
    (pf, pm)
}

/// Detect the TNT `力度制约` power-bar cap (currently 50% cap) directly from the bottom power bar:
/// a crisp vertical yellow-black caution post at `x ≈ 0.494..0.498, y ≈ 0.913..0.956`
/// combined with 45° diagonal hazard stripes across the `50..100` half (`x ≈ 0.508..0.718`).
/// Verified on 259 real Q7 frames with 100% recall and 0% false positives.
pub fn detect_power_bar_cap(frame: &RgbFrame) -> Option<f64> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 420 || frame.data.len() < h * w * 3 {
        return None;
    }

    // 1. Scan narrow window around the 50-mark for the vertical yellow-black striped barrier post
    let bx1 = (w as f64 * 0.488) as usize;
    let bx2 = ((w as f64 * 0.504) as usize).min(w);
    let by1 = (h as f64 * 0.913) as usize;
    let by2 = ((h as f64 * 0.956) as usize).min(h);
    let bw = bx2.saturating_sub(bx1);
    let bh = by2.saturating_sub(by1);
    if bw < 3 || bh < 10 {
        return None;
    }

    let mut yel_mask = vec![false; bh * bw];
    let mut blk_mask = vec![false; bh * bw];
    let mut col_yel = vec![0usize; bw];
    for ry in 0..bh {
        let fy = by1 + ry;
        for (rx, cy_slot) in col_yel.iter_mut().enumerate().take(bw) {
            let fx = bx1 + rx;
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            let idx = ry * bw + rx;
            if r > 175 && g > 145 && b < 80 && (r - b) > 105 {
                yel_mask[idx] = true;
                *cy_slot += 1;
            }
            if r < 52 && g < 52 && b < 52 {
                blk_mask[idx] = true;
            }
        }
    }

    let best_c = col_yel
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let c_lo = best_c.saturating_sub(1);
    let c_hi = (best_c + 2).min(bw);
    let win_cols = (c_hi - c_lo).max(1);
    let mut y_cnt = 0usize;
    let mut b_cnt = 0usize;
    let mut row_has_y = vec![false; bh];
    for (ry, row_flag) in row_has_y.iter_mut().enumerate().take(bh) {
        let mut r_y = 0usize;
        for cx in c_lo..c_hi {
            let idx = ry * bw + cx;
            if yel_mask[idx] {
                y_cnt += 1;
                r_y += 1;
            }
            if blk_mask[idx] {
                b_cnt += 1;
            }
        }
        *row_flag = (r_y as f64 / win_cols as f64) > 0.30;
    }
    let tot = (bh * win_cols) as f64;
    let yel_frac = y_cnt as f64 / tot;
    let blk_frac = b_cnt as f64 / tot;
    let mut transitions = 0usize;
    for ry in 1..bh {
        if row_has_y[ry] != row_has_y[ry - 1] {
            transitions += 1;
        }
    }
    if yel_frac < 0.18 || blk_frac < 0.14 || transitions < 4 {
        return None;
    }

    // 2. Confirm 45° diagonal hazard stripes across the right half (`50..100`)
    let rx1 = (w as f64 * 0.508) as usize;
    let rx2 = ((w as f64 * 0.718) as usize).min(w);
    let ry1 = (h as f64 * 0.914) as usize;
    let ry2 = ((h as f64 * 0.952) as usize).min(h);
    let rw = rx2.saturating_sub(rx1);
    let rh = ry2.saturating_sub(ry1);
    let d = ((h as f64 * 0.0055).round() as usize).clamp(2, 6);
    if rw <= d + 4 || rh <= d + 2 {
        return Some(50.0);
    }

    let mut lum = vec![0.0f32; rh * rw];
    for ry in 0..rh {
        let fy = ry1 + ry;
        for rx in 0..rw {
            let fx = rx1 + rx;
            let p = (fy * w + fx) * 3;
            lum[ry * rw + rx] = (frame.data[p] as f32
                + frame.data[p + 1] as f32
                + frame.data[p + 2] as f32)
                / 3.0;
        }
    }
    let mut d_ur = 0.0f64;
    let mut d_dr = 0.0f64;
    let mut n_diag = 0usize;
    for ry in d..rh {
        for rx in 0..(rw - d) {
            let v_cur = lum[ry * rw + rx];
            let v_ur = lum[(ry - d) * rw + (rx + d)];
            d_ur += (v_cur - v_ur).abs() as f64;
            if rx >= d {
                let v_ul = lum[(ry - d) * rw + (rx - d)];
                d_dr += (v_cur - v_ul).abs() as f64;
                n_diag += 1;
            }
        }
    }
    if n_diag > 0 {
        let mean_ur = d_ur / ((rh - d) * (rw - d)) as f64;
        let mean_dr = d_dr / n_diag as f64;
        let ratio = mean_dr / mean_ur.max(1.0);
        if ratio < 1.25 {
            return None;
        }
    }
    Some(50.0)
}

/// Online self-calibrating mapping from target force (`0..100`) to ADB fire-hold duration (`ms`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PowerChargeCalibrator {
    pub ms_per_force: f64,
    pub offset_ms: f64,
    pub samples: usize,
    min_offset_ms: f64,
    history: Vec<(f64, f64)>,
}

impl Default for PowerChargeCalibrator {
    fn default() -> Self {
        Self::new(50.95, 152.0, None)
    }
}

impl PowerChargeCalibrator {
    pub fn new(ms_per_force: f64, offset_ms: f64, min_offset_ms: Option<f64>) -> Self {
        let min_off = min_offset_ms.unwrap_or(if offset_ms >= 20.0 { 20.0 } else { -140.0 });
        Self {
            ms_per_force: ms_per_force.clamp(42.0, 60.0),
            offset_ms: offset_ms.clamp(min_off, 380.0),
            samples: 0,
            min_offset_ms: min_off,
            history: Vec::new(),
        }
    }

    pub fn hold_ms_for_force(&self, target_force: f64) -> i32 {
        let f = target_force.clamp(2.0, 99.5);
        let raw_ms = self.offset_ms + self.ms_per_force * f;
        raw_ms.clamp(45.0, 5400.0).round() as i32
    }

    pub fn observe_actual_force(
        &mut self,
        target_force: f64,
        held_ms: i32,
        actual_force: Option<f64>,
        prev_force: Option<f64>,
    ) {
        let Some(actual) = actual_force else {
            return;
        };
        if !(12.0..=95.0).contains(&target_force) || !(6.0..=98.5).contains(&actual) {
            return;
        }
        if let Some(prev) = prev_force {
            if (actual - prev).abs() <= 0.9 && (target_force - prev).abs() >= 5.0 {
                return;
            }
        }
        let err_force = actual - target_force;
        let max_err = if self.samples >= 5 { 6.5 } else { 9.5 };
        if err_force.abs() > max_err || (held_ms >= 3300 && err_force < -6.5) {
            return;
        }
        let implied_offset = held_ms as f64 - self.ms_per_force * actual;
        let alpha = if self.samples < 3 { 0.55 } else { 0.35 };
        let mut target_offset = (1.0 - alpha) * self.offset_ms + alpha * implied_offset;
        if self.samples >= 3 {
            let delta_off = (target_offset - self.offset_ms).clamp(-45.0, 45.0);
            target_offset = self.offset_ms + delta_off;
        }
        self.offset_ms = target_offset.clamp(self.min_offset_ms, 320.0);
        self.samples += 1;

        self.history.push((actual, held_ms as f64));
        if self.history.len() > 20 {
            let excess = self.history.len() - 20;
            self.history.drain(0..excess);
        }
        if self.history.len() >= 4 {
            let mut f_min = f64::INFINITY;
            let mut f_max = f64::NEG_INFINITY;
            let mut f_sum = 0.0;
            let mut m_sum = 0.0;
            for &(f, m) in &self.history {
                f_min = f_min.min(f);
                f_max = f_max.max(f);
                f_sum += f;
                m_sum += m;
            }
            if (f_max - f_min) >= 22.0 {
                let n = self.history.len() as f64;
                let f_mean = f_sum / n;
                let m_mean = m_sum / n;
                let mut denom = 0.0;
                let mut numer = 0.0;
                for &(f, m) in &self.history {
                    let df = f - f_mean;
                    denom += df * df;
                    numer += df * (m - m_mean);
                }
                if denom > 1e-3 {
                    let fit_slope = numer / denom;
                    let fit_offset = m_mean - fit_slope * f_mean;
                    if (45.0..=56.0).contains(&fit_slope)
                        && (self.min_offset_ms..=320.0).contains(&fit_offset)
                    {
                        self.ms_per_force =
                            (0.70 * self.ms_per_force + 0.30 * fit_slope).clamp(45.0, 56.0);
                        self.offset_ms = (0.70 * self.offset_ms + 0.30 * fit_offset)
                            .clamp(self.min_offset_ms, 320.0);
                    }
                }
            }
        }
    }
}
