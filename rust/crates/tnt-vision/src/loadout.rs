//! Pure visual detectors for startup crash reports, login/splash screens, bag/dock headers,
//! paper-doll occupancy, and grid stability (extracted cleanly from `loadout_inspector.py`).

use tnt_platform::frame::RgbFrame;

use crate::hud::{detect_room_matching_countdown, detect_start_game_button};
use crate::image_ops::RgbF32;
use crate::scene::{classify_game_scene, SCENE_ROOM};
use crate::templates::{load_template_rgb, match_template_ncc};
use crate::{MINIMAP_ROI, WIND_ROI};

/// Calibrated 1920x1080 normalized centers of the 6x6 item grid inside `我的背包`.
pub const BAG_GRID_COLS: [f64; 6] = [0.5109, 0.5698, 0.6289, 0.6880, 0.7471, 0.8063];
pub const BAG_GRID_ROWS: [f64; 6] = [0.2661, 0.3710, 0.4759, 0.5808, 0.6857, 0.7907];

pub const BAG_HEADER_DISMISS_XY: (f64, f64) = (0.350, 0.072);
pub const BAG_CLOSE_X_XY: (f64, f64) = (0.816, 0.071);
pub const BAG_TAB_ALL_XY: (f64, f64) = (0.518, 0.130);
pub const BAG_TAB_WEAPON_XY: (f64, f64) = (0.571, 0.130);
pub const BAG_TAB_TALISMAN_XY: (f64, f64) = (0.624, 0.130);
pub const BAG_TAB_COSTUME_XY: (f64, f64) = (0.676, 0.130);
pub const BAG_TAB_OTHER_XY: (f64, f64) = (0.7201, 0.1329);
pub const BAG_PAGE_PREV_XY: (f64, f64) = (0.597, 0.910);
pub const BAG_PAGE_NEXT_XY: (f64, f64) = (0.723, 0.910);

pub const SLOT_HEAD_XY: (f64, f64) = (0.194, 0.273);
pub const SLOT_TOP_XY: (f64, f64) = (0.194, 0.377);
pub const SLOT_BOTTOM_XY: (f64, f64) = (0.194, 0.481);
pub const SLOT_RING_XY: (f64, f64) = (0.194, 0.585);
pub const SLOT_TALISMAN_XY: (f64, f64) = (0.194, 0.695);
pub const SLOT_WEAPON_XY: (f64, f64) = (0.312, 0.695);
pub const SLOT_FACE_XY: (f64, f64) = (0.431, 0.273);
pub const SLOT_EYEWEAR_XY: (f64, f64) = (0.431, 0.377);
pub const SLOT_WINGS_XY: (f64, f64) = (0.431, 0.481);
pub const SLOT_NECKLACE_XY: (f64, f64) = (0.431, 0.585);

pub const STRIP_ALWAYS_SLOTS: [(&str, (f64, f64)); 6] = [
    ("头部", SLOT_HEAD_XY),
    ("上身", SLOT_TOP_XY),
    ("下身", SLOT_BOTTOM_XY),
    ("戒指", SLOT_RING_XY),
    ("翅膀", SLOT_WINGS_XY),
    ("项链", SLOT_NECKLACE_XY),
];

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

#[inline]
fn is_navy(r: i16, g: i16, b: i16) -> bool {
    (4..=42).contains(&r) && (14..=54).contains(&g) && (26..=76).contains(&b) && (b - r) >= 10
}

/// Detect Q-Seven's post-crash `ExitReportActivity` (`TNT · 启动检查`) screen.
/// Returns normalized `(cx, cy)` of the rightmost `继续进入游戏` button if matched.
pub fn detect_startup_crash_report_screen(frame: &RgbFrame) -> Option<(f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return None;
    }

    let frac_navy = |y0: usize, y1: usize, sy: usize, x0: usize, x1: usize, sx: usize| -> f64 {
        let mut cnt = 0usize;
        let mut total = 0usize;
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let i = (y * w + x) * 3;
                if is_navy(
                    frame.data[i] as i16,
                    frame.data[i + 1] as i16,
                    frame.data[i + 2] as i16,
                ) {
                    cnt += 1;
                }
                total += 1;
                x += sx;
            }
            y += sy;
        }
        if total == 0 {
            0.0
        } else {
            cnt as f64 / total as f64
        }
    };

    if frac_navy(
        (h as f64 * 0.02) as usize,
        (h as f64 * 0.25) as usize,
        2,
        (w as f64 * 0.60) as usize,
        (w as f64 * 0.96) as usize,
        2,
    ) < 0.80
    {
        return None;
    }
    if frac_navy(
        (h as f64 * 0.04) as usize,
        (h as f64 * 0.84) as usize,
        4,
        0,
        w,
        4,
    ) < 0.58
    {
        return None;
    }

    let band_y0 = (h as f64 * 0.83) as usize;
    let bh = h - band_y0;
    let mut gray_m = vec![false; bh * w];
    let mut gw_m = vec![false; bh * w];
    for ry in 0..bh {
        let fy = band_y0 + ry;
        for x in 0..w {
            let i = (fy * w + x) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            let is_g = (58..=138).contains(&r)
                && (58..=138).contains(&g)
                && (58..=144).contains(&b)
                && (r - b).abs() <= 22
                && (r - g).abs() <= 18;
            let is_w = r >= 165 && g >= 165 && b >= 165 && (r - b).abs() <= 26;
            gray_m[ry * w + x] = is_g;
            gw_m[ry * w + x] = is_g || is_w;
        }
    }

    let sx0 = (w as f64 * 0.03) as usize;
    let sx1 = (w as f64 * 0.97) as usize;
    let scol = sx1.saturating_sub(sx0).max(1);
    let mut best_r0: isize = -1;
    let mut best_r1: isize = -1;
    let mut cur_r0: isize = -1;
    for ry in 0..bh {
        let mut cnt = 0usize;
        for x in sx0..sx1 {
            if gw_m[ry * w + x] {
                cnt += 1;
            }
        }
        let val = cnt as f64 / scol as f64;
        if val >= 0.78 {
            if cur_r0 < 0 {
                cur_r0 = ry as isize;
            }
        } else if cur_r0 >= 0 {
            if (ry as isize - 1 - cur_r0) > (best_r1 - best_r0) {
                best_r0 = cur_r0;
                best_r1 = ry as isize - 1;
            }
            cur_r0 = -1;
        }
    }
    if cur_r0 >= 0 && (bh as isize - 1 - cur_r0) > (best_r1 - best_r0) {
        best_r0 = cur_r0;
        best_r1 = bh as isize - 1;
    }
    if best_r0 < 0 {
        return None;
    }

    let r0 = best_r0 as usize;
    let r1 = best_r1 as usize;
    let btn_h = r1 - r0 + 1;
    if btn_h < ((h as f64 * 0.025) as usize).max(6) || btn_h > (h as f64 * 0.125) as usize {
        return None;
    }

    let y0 = band_y0 + r0;
    let y1 = band_y0 + r1 + 1;
    let pad = (btn_h / 8).max(1);
    let (iy0, iy1) = if r1 + 1 > r0 + 2 * pad {
        (r0 + pad, r1 + 1 - pad)
    } else {
        (r0, r1 + 1)
    };

    for (bx0, bx1) in [(0.030, 0.322), (0.355, 0.645), (0.678, 0.970)] {
        let c0 = (w as f64 * bx0) as usize;
        let c1 = (w as f64 * bx1) as usize;
        let total = (iy1 - iy0) * c1.saturating_sub(c0);
        if total == 0 {
            return None;
        }
        let mut g_cnt = 0usize;
        let mut gw_cnt = 0usize;
        for ry in iy0..iy1 {
            for x in c0..c1 {
                if gray_m[ry * w + x] {
                    g_cnt += 1;
                }
                if gw_m[ry * w + x] {
                    gw_cnt += 1;
                }
            }
        }
        if (g_cnt as f64 / total as f64) < 0.68 || (gw_cnt as f64 / total as f64) < 0.84 {
            return None;
        }
    }

    let min_gap_cols = ((w as f64 * 0.002) as usize).max(2);
    for (gx0, gx1) in [(0.326, 0.350), (0.650, 0.674)] {
        let c0 = (w as f64 * gx0) as usize;
        let c1 = (w as f64 * gx1) as usize;
        let mut navy_cols = 0usize;
        for x in c0..c1 {
            let mut n_cnt = 0usize;
            for ry in iy0..iy1 {
                let fy = band_y0 + ry;
                let i = (fy * w + x) * 3;
                if is_navy(
                    frame.data[i] as i16,
                    frame.data[i + 1] as i16,
                    frame.data[i + 2] as i16,
                ) {
                    n_cnt += 1;
                }
            }
            if (n_cnt as f64 / (iy1 - iy0) as f64) >= 0.65 {
                navy_cols += 1;
            }
        }
        if navy_cols < min_gap_cols {
            return None;
        }
    }

    if y1 + 3 < h {
        let bm0 = (y1 + ((h as f64 * 0.004) as usize).max(2)).min(h - 2);
        let bm1 = (y1 + ((h as f64 * 0.028) as usize).max(4)).min(h);
        if bm1 > bm0
            && frac_navy(
                bm0,
                bm1,
                1,
                (w as f64 * 0.05) as usize,
                (w as f64 * 0.95) as usize,
                1,
            ) < 0.75
        {
            return None;
        }
    }

    let right_x0 = (w as f64 * 0.66) as usize;
    let mut r_xs = Vec::new();
    for x in right_x0..w {
        let mut cnt = 0usize;
        for ry in iy0..iy1 {
            if gw_m[ry * w + x] {
                cnt += 1;
            }
        }
        if (cnt as f64 / (iy1 - iy0) as f64) >= 0.60 {
            r_xs.push(x - right_x0);
        }
    }
    let cx_norm = if r_xs.len() >= 10 {
        (right_x0 as f64 + 0.5 * (r_xs[0] + r_xs[r_xs.len() - 1]) as f64) / w as f64
    } else {
        0.824
    };
    let cy_norm = (0.5 * (y0 + y1) as f64) / h as f64;
    Some((
        round4(cx_norm.clamp(0.74, 0.90)),
        round4(cy_norm.clamp(0.85, 0.97)),
    ))
}

/// Detect `"exit_report"`, `"login_form"`, `"splash_gate"`, or `"none"`.
pub fn detect_login_or_splash_screen(frame: &RgbFrame) -> &'static str {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return "none";
    }
    if detect_startup_crash_report_screen(frame).is_some() {
        return "exit_report";
    }

    let frac_pred = |fy1: f64, fy2: f64, fx1: f64, fx2: f64, pred: fn(i16, i16, i16) -> bool| -> f64 {
        let y1 = (h as f64 * fy1) as usize;
        let y2 = (h as f64 * fy2) as usize;
        let x1 = (w as f64 * fx1) as usize;
        let x2 = (w as f64 * fx2) as usize;
        let total = y2.saturating_sub(y1) * x2.saturating_sub(x1);
        if total == 0 {
            return 0.0;
        }
        let mut cnt = 0usize;
        for y in y1..y2 {
            for x in x1..x2 {
                let i = (y * w + x) * 3;
                if pred(
                    frame.data[i] as i16,
                    frame.data[i + 1] as i16,
                    frame.data[i + 2] as i16,
                ) {
                    cnt += 1;
                }
            }
        }
        cnt as f64 / total as f64
    };

    let gold_btn = frac_pred(0.646, 0.706, 0.365, 0.635, |r, g, b| {
        r > 175 && g > 135 && b > 65 && b < 175 && (r - b) > 50
    });
    let green_btn = frac_pred(0.646, 0.706, 0.365, 0.635, |r, g, b| {
        g > 165 && r > 95 && r < 175 && b < 85 && (g - b) > 100
    });

    if gold_btn >= 0.55 {
        let dark_card = frac_pred(0.34, 0.45, 0.36, 0.64, |r, g, b| r < 30 && g < 38 && b < 48);
        if dark_card >= 0.60 {
            return "login_form";
        }
    }
    if green_btn >= 0.55 {
        let light_box = frac_pred(0.475, 0.532, 0.37, 0.63, |r, g, b| {
            r > 155 && g > 170 && b > 190
        });
        if light_box >= 0.50 {
            return "login_form";
        }
    }

    let cyan_btn = frac_pred(0.805, 0.935, 0.415, 0.613, |r, g, b| {
        b > 185 && g > 115 && (b - r) > 70
    });
    let yellow_txt = frac_pred(0.805, 0.935, 0.415, 0.613, |r, g, b| {
        r > 205 && g > 165 && b < 95
    });
    if cyan_btn >= 0.26 && yellow_txt >= 0.015 {
        return "splash_gate";
    }

    let sp_dark = frac_pred(0.805, 0.935, 0.415, 0.613, |r, g, b| r < 32 && g < 42 && b < 55);
    let sp_gold_warm = frac_pred(0.805, 0.935, 0.415, 0.613, |r, g, b| {
        r > 140 && g > 120 && b < 195 && (r - b) > 25
    });
    let sp_gold_rim = frac_pred(0.805, 0.935, 0.415, 0.613, |r, g, b| {
        r > 155 && g > 125 && b < 120 && (r - b) > 45
    });
    let my1 = (h as f64 * 0.64) as usize;
    let my2 = (h as f64 * 0.72) as usize;
    let mx1 = (w as f64 * 0.38) as usize;
    let mx2 = (w as f64 * 0.62) as usize;
    let mut sum = 0u64;
    let mut cnt = 0u64;
    for y in my1..my2 {
        for x in mx1..mx2 {
            let i = (y * w + x) * 3;
            sum += frame.data[i] as u64 + frame.data[i + 1] as u64 + frame.data[i + 2] as u64;
            cnt += 3;
        }
    }
    let no_login_btn = cnt > 0 && (sum as f64 / cnt as f64) < 48.0;
    if sp_dark >= 0.62
        && ((0.030..=0.25).contains(&sp_gold_warm) || (0.018..=0.16).contains(&sp_gold_rim))
        && no_login_btn
    {
        return "splash_gate";
    }
    "none"
}

pub fn is_bag_open(frame: &RgbFrame) -> bool {
    let Some(tpl) = load_template_rgb("assets/templates/common/hdr_my_bag.png") else {
        return false;
    };
    match_template_ncc(frame, &tpl, Some([0.13, 0.03, 0.32, 0.12]), 1080)
        .is_some_and(|(_, _, sc)| sc >= 0.70)
}

pub fn is_bag_content_ready(frame: &RgbFrame) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return false;
    }
    let bright_frac = |fy1: f64, fy2: f64, fx1: f64, fx2: f64| -> f64 {
        let y1 = (h as f64 * fy1) as usize;
        let y2 = (h as f64 * fy2) as usize;
        let x1 = (w as f64 * fx1) as usize;
        let x2 = (w as f64 * fx2) as usize;
        let total = y2.saturating_sub(y1) * x2.saturating_sub(x1);
        if total == 0 {
            return 0.0;
        }
        let mut cnt = 0usize;
        for y in y1..y2 {
            for x in x1..x2 {
                let i = (y * w + x) * 3;
                if frame.data[i].max(frame.data[i + 1]).max(frame.data[i + 2]) >= 135 {
                    cnt += 1;
                }
            }
        }
        cnt as f64 / total as f64
    };
    if bright_frac(0.110, 0.155, 0.490, 0.760) >= 0.20 {
        return true;
    }
    bright_frac(0.220, 0.850, 0.170, 0.840) >= 0.002
}

pub fn find_dock_bag_button(frame: &RgbFrame) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    for rel in [
        "assets/templates/common/dock_bag_btn.png",
        "assets/templates/common/room_dock_bag_btn.png",
    ] {
        if let Some(tpl) = load_template_rgb(rel) {
            if let Some((cx, cy, sc)) =
                match_template_ncc(frame, &tpl, Some([0.42, 0.87, 0.96, 0.998]), 1080)
            {
                if sc >= 0.66 && best.is_none_or(|b| sc > b.2) {
                    best = Some((cx, cy, sc));
                }
            }
        }
    }
    best.map(|(x, y, _)| (x, y))
}

pub fn is_room_or_hall_dock_screen(frame: &RgbFrame) -> bool {
    if detect_login_or_splash_screen(frame) != "none" {
        return false;
    }
    if detect_start_game_button(frame).0 || detect_room_matching_countdown(frame).0 {
        return true;
    }
    if let Some(tpl) = load_template_rgb("assets/templates/common/btn_create_room.png") {
        if match_template_ncc(frame, &tpl, Some([0.55, 0.75, 0.66, 0.82]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.80)
        {
            return true;
        }
    }
    if let Some(tpl) = load_template_rgb("assets/templates/common/hall_arena_mode_hdr.png") {
        if match_template_ncc(frame, &tpl, Some([0.20, 0.22, 0.40, 0.35]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.70)
        {
            return true;
        }
    }
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h >= 120 && w >= 200 {
        let step = ((h as f64 / 225.0).round() as usize).max(1);
        let full_f = RgbF32::from_u8_frame(frame);
        let small = full_f.downsample_step(step, step);
        let mm_rgb = RgbF32::crop_from_u8_frame(
            frame,
            (w as f64 * MINIMAP_ROI[0]) as usize,
            (h as f64 * MINIMAP_ROI[1]) as usize,
            (w as f64 * MINIMAP_ROI[2]) as usize,
            (h as f64 * MINIMAP_ROI[3]) as usize,
        );
        let wind_rgb = RgbF32::crop_from_u8_frame(
            frame,
            (w as f64 * WIND_ROI[0]) as usize,
            (h as f64 * WIND_ROI[1]) as usize,
            (w as f64 * WIND_ROI[2]) as usize,
            (h as f64 * WIND_ROI[3]) as usize,
        );
        let sc = classify_game_scene(&small, Some(&mm_rgb), Some(&wind_rgb), None, None, None, None, 0.0);
        if sc.scene == SCENE_ROOM
            && (*sc.cues.get("rm_slot").unwrap_or(&0.0) > 0.0
                || *sc.cues.get("rm_wi").unwrap_or(&0.0) > 0.0)
        {
            return true;
        }
    }
    false
}

pub fn is_cell_occupied(frame: &RgbFrame, rx: f64, ry: f64) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let hw = ((w as f64 * 0.016).round() as usize).max(6);
    let hh = ((h as f64 * 0.025).round() as usize).max(6);
    let cx = (rx * w as f64).round() as usize;
    let cy = (ry * h as f64).round() as usize;
    let y0 = cy.saturating_sub(hh);
    let y1 = (cy + hh).min(h);
    let x0 = cx.saturating_sub(hw);
    let x1 = (cx + hw).min(w);
    let total = (y1.saturating_sub(y0) * x1.saturating_sub(x0) * 3) as f64;
    if total == 0.0 {
        return false;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            for c in 0..3 {
                let v = frame.data[i + c] as f64;
                sum += v;
                sum_sq += v * v;
            }
        }
    }
    let mean = sum / total;
    let std = (sum_sq / total - mean * mean).max(0.0).sqrt();
    mean > 29.0 || std > 16.0
}

pub fn is_paperdoll_slot_occupied(frame: &RgbFrame, rx: f64, ry: f64) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let hw = ((w as f64 * 0.022).round() as usize).max(8);
    let hh = ((h as f64 * 0.036).round() as usize).max(8);
    let cx = (rx * w as f64).round() as usize;
    let cy = (ry * h as f64).round() as usize;
    let y0 = cy.saturating_sub(hh);
    let y1 = (cy + hh).min(h);
    let x0 = cx.saturating_sub(hw);
    let x1 = (cx + hw).min(w);
    let pixels = y1.saturating_sub(y0) * x1.saturating_sub(x0);
    if pixels == 0 {
        return false;
    }
    let mut vivid_cnt = 0usize;
    let mut sum = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            if (mx - mn) >= 55 && mx >= 90 {
                vivid_cnt += 1;
            }
            sum += (r + g + b) as u64;
        }
    }
    let vivid = vivid_cnt as f64 / pixels as f64;
    let mean = sum as f64 / (pixels * 3) as f64;
    vivid >= 0.08 || mean >= 56.0
}

pub fn bag_grid_unchanged(f_prev: &RgbFrame, f_next: &RgbFrame) -> bool {
    if f_prev.width != f_next.width || f_prev.height != f_next.height {
        return false;
    }
    let h = f_prev.height as usize;
    let w = f_prev.width as usize;
    let y0 = (h as f64 * 0.20) as usize;
    let y1 = (h as f64 * 0.93) as usize;
    let x0 = (w as f64 * 0.47) as usize;
    let x1 = (w as f64 * 0.85) as usize;
    let total = y1.saturating_sub(y0) * x1.saturating_sub(x0);
    if total == 0 {
        return true;
    }
    let mut changed = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            let dr = (f_prev.data[i] as i16 - f_next.data[i] as i16).abs();
            let dg = (f_prev.data[i + 1] as i16 - f_next.data[i + 1] as i16).abs();
            let db = (f_prev.data[i + 2] as i16 - f_next.data[i + 2] as i16).abs();
            if dr.max(dg).max(db) > 16 {
                changed += 1;
            }
        }
    }
    (changed as f64 / total as f64) < 0.0015
}

pub fn paperdoll_slots_changed(f_prev: &RgbFrame, f_next: &RgbFrame) -> bool {
    if f_prev.width != f_next.width || f_prev.height != f_next.height {
        return true;
    }
    let h = f_prev.height as usize;
    let w = f_prev.width as usize;
    let hw = ((w as f64 * 0.022).round() as usize).max(8);
    let hh = ((h as f64 * 0.036).round() as usize).max(8);
    let all_slots = [
        SLOT_HEAD_XY,
        SLOT_TOP_XY,
        SLOT_BOTTOM_XY,
        SLOT_RING_XY,
        SLOT_WINGS_XY,
        SLOT_NECKLACE_XY,
        SLOT_FACE_XY,
        SLOT_EYEWEAR_XY,
    ];
    for (rx, ry) in all_slots {
        let cx = (rx * w as f64).round() as usize;
        let cy = (ry * h as f64).round() as usize;
        let y0 = cy.saturating_sub(hh);
        let y1 = (cy + hh).min(h);
        let x0 = cx.saturating_sub(hw);
        let x1 = (cx + hw).min(w);
        let cnt = (y1.saturating_sub(y0) * x1.saturating_sub(x0) * 3) as f64;
        if cnt == 0.0 {
            continue;
        }
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * w + x) * 3;
                s1 += f_prev.data[i] as u64
                    + f_prev.data[i + 1] as u64
                    + f_prev.data[i + 2] as u64;
                s2 += f_next.data[i] as u64
                    + f_next.data[i + 1] as u64
                    + f_next.data[i + 2] as u64;
            }
        }
        if ((s1 as f64 - s2 as f64).abs() / cnt) > 6.0 {
            return true;
        }
    }
    false
}
