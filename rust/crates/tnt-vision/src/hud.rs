//! Shared pure-Rust full-screen HUD, character HP bar, and settlement visual detectors
//! (faithful 1:1 port of `tnt_calc/hud_detectors.py`).

use serde::{Deserialize, Serialize};
use tnt_platform::frame::RgbFrame;

use crate::image_ops::{percentile_f32, GridF32};

/// Tall minimap fallback ROI (maps such as Lotus Lantern extend down to y≈0.331).
pub const TALL_MINIMAP_ROI: [f64; 4] = [0.00, 0.00, 0.28, 0.338];

/// Bottom-row middle reward card tap coordinate.
pub const CARD_REWARD_TAP: (f64, f64) = (0.500, 0.620);

/// Discrete vertical centers of player rows in the top-right '战斗信息' panel.
const BATTLE_INFO_SLOTS: [f64; 7] = [0.1394, 0.1861, 0.2328, 0.2795, 0.3262, 0.3729, 0.4196];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BattleInfoRow {
    pub team: String, // "red" or "blue"
    pub ry: f64,
    pub tap_rx: f64,
    pub hp_green_frac: f64,
    pub badge_strength: f64,
}

impl BattleInfoRow {
    pub fn is_alive(&self) -> bool {
        self.hp_green_frac >= 0.004
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InWorldHpBar {
    pub team: String, // "red" or "blue"
    pub body_rx: f64,
    pub body_ry: f64,
    pub bar_rx: f64,
    pub bar_ry: f64,
    pub span_ratio: f64,
    pub score: f64,
}

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Detect normalized horizontal `(stage_x1, stage_x2)` of the active 5:3 / 16:9 game canvas.
pub fn detect_active_stage_x_norm(frame: &RgbFrame) -> (f64, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if w < 160 || h < 90 {
        return (0.0, 1.0);
    }
    let max_bar = (w as f64 * 0.065) as usize;
    if max_bar < 6 {
        return (0.0, 1.0);
    }
    let y0 = (h as f64 * 0.12) as usize;
    let y1 = (h as f64 * 0.88) as usize;
    let rows: Vec<usize> = (y0..y1).step_by(4).collect();
    if rows.len() < 8 {
        return (0.0, 1.0);
    }

    let bar_width = |from_right: bool| -> usize {
        for col in 0..max_bar {
            let x = if from_right { w - 1 - col } else { col };
            let mut cmax = Vec::with_capacity(rows.len());
            let mut sum = [0.0f64; 3];
            let mut sum_sq = [0.0f64; 3];
            for &y in &rows {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as f32;
                let g = frame.data[i + 1] as f32;
                let b = frame.data[i + 2] as f32;
                cmax.push(r.max(g).max(b));
                for (c, v) in [r as f64, g as f64, b as f64].iter().enumerate() {
                    sum[c] += v;
                    sum_sq[c] += v * v;
                }
            }
            let p95 = percentile_f32(&cmax, 95.0);
            let n = rows.len() as f64;
            let mut max_std = 0.0f64;
            for c in 0..3 {
                let mean = sum[c] / n;
                let var = (sum_sq[c] / n - mean * mean).max(0.0);
                max_std = max_std.max(var.sqrt());
            }
            let is_bar = p95 < 76.0 && max_std < 11.5;
            if col == 0 && !is_bar {
                return 0;
            }
            if !is_bar {
                return col;
            }
        }
        max_bar
    };

    let mut lx = bar_width(false);
    let mut rx_bar = bar_width(true);
    let min_sym = ((w as f64 * 0.015) as usize).max(4);
    if lx >= min_sym && rx_bar >= min_sym {
        let sym = lx.min(rx_bar);
        lx = sym;
        rx_bar = sym;
    }
    let rx = w - rx_bar;
    if rx.saturating_sub(lx) < (w as f64 * 0.84) as usize {
        return (0.0, 1.0);
    }
    (
        round_n(lx as f64 / w as f64, 5),
        round_n(rx as f64 / w as f64, 5),
    )
}

/// Keep enemy tap coordinate safely clear of bottom HUD / angle wheel / Sniper E / Fire / zoom-bar.
pub fn clamp_safe_target_xy(rx: f64, ry: f64) -> (f64, f64) {
    let mut tx = rx.clamp(0.06, 0.94);
    let raw_ty = ry;
    let ty = if tx >= 0.845 {
        if raw_ty >= 0.615 {
            if raw_ty <= 0.655 {
                0.598
            } else {
                0.730
            }
        } else {
            raw_ty.clamp(0.16, 0.615)
        }
    } else if tx >= 0.800 && raw_ty >= 0.615 {
        0.598
    } else {
        let mut t = raw_ty.clamp(0.16, 0.69);
        if tx <= 0.215 && (0.335..=0.448).contains(&t) {
            t = 0.456;
        }
        if tx <= 0.305 && t >= 0.600 {
            t = 0.592;
        }
        if tx <= 0.070 && (0.525..=0.600).contains(&t) {
            tx = 0.074;
        }
        t
    };
    (round_n(tx, 4), round_n(ty, 4))
}

/// Detect whether character faces `"left"` or `"right"` from red aiming wedge on the Angle Dial.
pub fn detect_angle_dial_facing(frame: &RgbFrame) -> Option<&'static str> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return None;
    }
    let red_frac = |fx1: f64, fx2: f64| -> f64 {
        let y1 = (h as f64 * 0.64) as usize;
        let y2 = (h as f64 * 0.80) as usize;
        let x1 = (w as f64 * fx1) as usize;
        let x2 = (w as f64 * fx2) as usize;
        let total = (y2.saturating_sub(y1)) * (x2.saturating_sub(x1));
        if total == 0 {
            return 0.0;
        }
        let mut cnt = 0usize;
        for y in y1..y2 {
            for x in x1..x2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                if r > 155 && (r - g) > 65 && (r - b) > 65 {
                    cnt += 1;
                }
            }
        }
        cnt as f64 / total as f64
    };

    let l_red = red_frac(0.055, 0.145);
    let r_red = red_frac(0.145, 0.235);
    if l_red >= 0.035 && l_red > r_red * 2.0 {
        return Some("left");
    }
    if r_red >= 0.035 && r_red > l_red * 2.0 {
        return Some("right");
    }
    None
}

/// Detect active-turn team from golden active-turn border on top HUD cards (`"blue"` or `"red"`).
pub fn detect_active_turn_team_from_top_bar(frame: &RgbFrame) -> Option<&'static str> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return None;
    }
    let warm_border_peak = |fx1: f64, fx2: f64| -> f64 {
        let y1 = (h as f64 * 0.01) as usize;
        let y2 = (h as f64 * 0.08) as usize;
        let x1 = (w as f64 * fx1) as usize;
        let x2 = (w as f64 * fx2) as usize;
        let cols = x2.saturating_sub(x1);
        if y2 <= y1 || cols == 0 {
            return 0.0;
        }
        let mut best = 0.0f64;
        for y in y1..y2 {
            let mut cnt = 0usize;
            for x in x1..x2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                if r > 155 && g > 115 && (r - b) > 50 {
                    cnt += 1;
                }
            }
            best = best.max(cnt as f64 / cols as f64);
        }
        best
    };

    let l_peak = warm_border_peak(0.33, 0.42);
    let r_peak = warm_border_peak(0.61, 0.70);
    if l_peak >= 0.38 && l_peak > r_peak + 0.20 {
        return Some("blue");
    }
    if r_peak >= 0.38 && r_peak > l_peak + 0.20 {
        return Some("red");
    }
    None
}

/// Detect the orange circular '开始游戏' button in the waiting room (bottom-right).
pub fn detect_start_game_button(frame: &RgbFrame) -> (bool, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return (false, 0.0);
    }
    let y1 = (h as f64 * 0.58) as usize;
    let y2 = (h as f64 * 0.76) as usize;
    let x1 = (w as f64 * 0.84) as usize;
    let x2 = (w as f64 * 0.95) as usize;
    let total = (y2.saturating_sub(y1)) * (x2.saturating_sub(x1));
    if total == 0 {
        return (false, 0.0);
    }
    let mut cnt = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let i = (y * w + x) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            if r > 155 && g > 55 && g < 160 && b < 65 && (r - b) > 95 {
                cnt += 1;
            }
        }
    }
    let frac = cnt as f64 / total as f64;
    (frac >= 0.032, round_n(frac, 4))
}

/// Detect the centered dark '倒计时 30..00' box shown in the waiting room while actively matchmaking.
pub fn detect_room_matching_countdown(frame: &RgbFrame) -> (bool, f64, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return (false, 0.0, 0.0);
    }

    let mean_pred = |fy1: f64, fy2: f64, fx1: f64, fx2: f64, pred: fn(i16, i16, i16) -> bool| -> f64 {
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

    let box_dark = mean_pred(0.560, 0.755, 0.435, 0.565, |r, g, b| r < 45 && g < 45 && b < 45);
    let dig_cream = mean_pred(0.600, 0.735, 0.445, 0.555, |r, g, b| {
        r > 205 && g > 195 && b > 160 && (r - g).abs() < 35
    });
    let hdr_white = mean_pred(0.562, 0.598, 0.470, 0.530, |r, g, b| {
        r > 180 && g > 175 && b > 155
    });
    let hdr_dark = mean_pred(0.562, 0.598, 0.470, 0.530, |r, g, b| r < 55 && g < 55 && b < 55);
    let active = box_dark >= 0.32 && dig_cream >= 0.08 && hdr_white >= 0.06 && hdr_dark >= 0.35;
    (active, round_n(box_dark, 4), round_n(dig_cream, 4))
}

/// Detect active orange countdown timer (15..0) above PASS button.
/// Returns `(active, orange_frac, x_span, optional_downsampled_signature)`.
pub fn detect_turn_countdown(frame: &RgbFrame) -> (bool, f64, f64, Option<GridF32>) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return (false, 0.0, 0.0, None);
    }
    let y1 = (h as f64 * 0.105) as usize;
    let y2 = (h as f64 * 0.200) as usize;
    let x1 = (w as f64 * 0.455) as usize;
    let x2 = (w as f64 * 0.545) as usize;
    let rh = y2.saturating_sub(y1);
    let rw = x2.saturating_sub(x1);
    if rh == 0 || rw == 0 {
        return (false, 0.0, 0.0, None);
    }
    let mut orange = vec![0u8; rh * rw];
    let mut cnt = 0usize;
    let mut red_cnt = 0usize;
    let mut top_cnt = 0usize;
    let mut bot_cnt = 0usize;
    let mut red_top_cnt = 0usize;
    let mut red_bot_cnt = 0usize;
    let edge_rows = 3usize.min(rh);
    let mut col_any = vec![false; rw];
    let mut red_col_any = vec![false; rw];
    for ry in 0..rh {
        for rx in 0..rw {
            let i = ((y1 + ry) * w + (x1 + rx)) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            if r > 170 && g > 70 && g < 165 && b < 60 && (r - b) > 120 {
                orange[ry * rw + rx] = 1;
                col_any[rx] = true;
                cnt += 1;
                if ry < edge_rows {
                    top_cnt += 1;
                }
                if ry + edge_rows >= rh {
                    bot_cnt += 1;
                }
            } else if r > 175 && g < 80 && b < 65 && (r - g) > 105 {
                orange[ry * rw + rx] = 1;
                red_col_any[rx] = true;
                red_cnt += 1;
                if ry < edge_rows {
                    red_top_cnt += 1;
                }
                if ry + edge_rows >= rh {
                    red_bot_cnt += 1;
                }
            }
        }
    }
    let tot = (rh * rw) as f64;
    let edge_tot = (edge_rows * rw) as f64;
    let frac = cnt as f64 / tot;
    let top_o = top_cnt as f64 / edge_tot;
    let bot_o = bot_cnt as f64 / edge_tot;
    // Reject continuous bright-orange map plumes (e.g. Volcano lava columns bleeding into top/bottom
    // edges with frac > 0.28), whereas real floating countdown digits sit cleanly inside the ROI.
    let is_bg_plume = frac > 0.28 || bot_o >= 0.25 || (top_o >= 0.08 && bot_o >= 0.15);
    let orange_ok = frac >= 0.050 && !is_bg_plume;

    let red_frac = red_cnt as f64 / tot;
    let red_top = red_top_cnt as f64 / edge_tot;
    let red_bot = red_bot_cnt as f64 / edge_tot;
    let red_plume = red_frac > 0.28 || red_bot >= 0.25 || (red_top >= 0.10 && red_bot >= 0.15);
    let red_ok = !orange_ok && red_frac >= 0.032 && !red_plume;
    let active = orange_ok || red_ok;
    let eff_frac = if red_ok { red_frac } else { frac };
    let span_cols = if red_ok { &red_col_any } else { &col_any };
    let xs: Vec<usize> = span_cols
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v { Some(i) } else { None })
        .collect();
    let x_span = if xs.len() > 3 {
        (xs[xs.len() - 1] - xs[0]) as f64 / rw.max(1) as f64
    } else {
        0.0
    };
    let step_y = (rh / 24).max(1);
    let step_x = (rw / 36).max(1);
    let sh = rh.div_ceil(step_y);
    let sw = rw.div_ceil(step_x);
    let mut sig = Vec::with_capacity(sh * sw);
    let mut ry = 0;
    while ry < rh {
        let mut rx = 0;
        while rx < rw {
            sig.push(orange[ry * rw + rx] as f32);
            rx += step_x;
        }
        ry += step_y;
    }
    (
        active,
        round_n(eff_frac, 4),
        round_n(x_span, 3),
        Some(GridF32::new(sh, sw, sig)),
    )
}

/// Detect whether the in-battle chat overlay (and right-side '投降'/'撤票' buttons) is open.
pub fn detect_battle_chat_open(frame: &RgbFrame) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return false;
    }
    let blue_pill_frac = |fx1: f64, fx2: f64| -> f64 {
        let y1 = (h as f64 * 0.538) as usize;
        let y2 = (h as f64 * 0.580) as usize;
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
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                if b > 120 && g > 65 && r < 65 && (b - r) > 65 {
                    cnt += 1;
                }
            }
        }
        cnt as f64 / total as f64
    };
    if blue_pill_frac(0.710, 0.760) < 0.22 || blue_pill_frac(0.768, 0.816) < 0.22 {
        return false;
    }
    let y1 = (h as f64 * 0.634) as usize;
    let y2 = (h as f64 * 0.646) as usize;
    let x1 = (w as f64 * 0.308) as usize;
    let x2 = (w as f64 * 0.690) as usize;
    let cols = x2.saturating_sub(x1);
    if y2 <= y1 || cols == 0 {
        return false;
    }
    let mut sep_dark = 0.0f64;
    for y in y1..y2 {
        let mut cnt = 0usize;
        for x in x1..x2 {
            let i = (y * w + x) * 3;
            if frame.data[i] < 38 && frame.data[i + 1] < 42 && frame.data[i + 2] < 48 {
                cnt += 1;
            }
        }
        sep_dark = sep_dark.max(cnt as f64 / cols as f64);
    }
    sep_dark >= 0.55
}

/// Detect player rows in the top-right '战斗信息' action-queue panel.
pub fn detect_battle_info_rows(frame: &RgbFrame) -> Vec<BattleInfoRow> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return Vec::new();
    }

    let cool_row_max = |y1: usize, y2: usize, x1: usize, x2: usize| -> f64 {
        let cols = x2.saturating_sub(x1);
        if y2 <= y1 || cols == 0 {
            return 0.0;
        }
        let mut best = 0.0f64;
        for y in y1..y2 {
            let mut cnt = 0usize;
            for x in x1..x2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let b = frame.data[i + 2] as i16;
                if b >= r + 8 && b > 55 && b < 190 {
                    cnt += 1;
                }
            }
            best = best.max(cnt as f64 / cols as f64);
        }
        best
    };

    let cool_col_max = |y1: usize, y2: usize, x1: usize, x2: usize| -> f64 {
        let rows = y2.saturating_sub(y1);
        if rows == 0 || x2 <= x1 {
            return 0.0;
        }
        let mut best = 0.0f64;
        for x in x1..x2 {
            let mut cnt = 0usize;
            for y in y1..y2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let b = frame.data[i + 2] as i16;
                if b >= r + 8 && b > 55 && b < 190 {
                    cnt += 1;
                }
            }
            best = best.max(cnt as f64 / rows as f64);
        }
        best
    };

    let cool_top = cool_row_max(
        (h as f64 * 0.108) as usize,
        (h as f64 * 0.124) as usize,
        (w as f64 * 0.822) as usize,
        (w as f64 * 0.955) as usize,
    );
    let cool_left = cool_col_max(
        (h as f64 * 0.120) as usize,
        (h as f64 * 0.250) as usize,
        (w as f64 * 0.813) as usize,
        (w as f64 * 0.821) as usize,
    );
    if cool_top < 0.45 || cool_left < 0.45 {
        return Vec::new();
    }

    let mut rows = Vec::new();
    let bx1 = (w as f64 * 0.827) as usize;
    let bx2 = (w as f64 * 0.844) as usize;
    let hx1 = (w as f64 * 0.850) as usize;
    let hx2 = (w as f64 * 0.946) as usize;
    let lx1 = (w as f64 * 0.813) as usize;
    let lx2 = (w as f64 * 0.821) as usize;
    let rx1 = (w as f64 * 0.956) as usize;
    let rx2 = (w as f64 * 0.966) as usize;

    for &cy in &BATTLE_INFO_SLOTS {
        let gy1 = (h as f64 * (cy - 0.014)) as usize;
        let gy2 = (h as f64 * (cy + 0.014)) as usize;
        if gy2 > h || gy2 <= gy1 {
            break;
        }
        let slot_left = cool_col_max(gy1, gy2, lx1, lx2);
        let slot_right = cool_col_max(gy1, gy2, rx1, rx2);
        if slot_left < 0.65 || slot_right < 0.65 {
            break;
        }

        let hy1 = (h as f64 * (cy + 0.007)) as usize;
        let hy2 = ((h as f64 * (cy + 0.021)) as usize).min(h);
        if hy2 <= hy1 || hx2 <= hx1 {
            continue;
        }
        let mut green_cnt = 0usize;
        let mut max_dark_row = 0.0f64;
        let hp_cols = hx2 - hx1;
        for y in hy1..hy2 {
            let mut row_dark = 0usize;
            for x in hx1..hx2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                if g > 115 && (g - r) > 35 && (g - b) > 35 {
                    green_cnt += 1;
                }
                if r < 55 && g < 65 && b < 75 {
                    row_dark += 1;
                }
            }
            max_dark_row = max_dark_row.max(row_dark as f64 / hp_cols as f64);
        }
        let hp_green = green_cnt as f64 / ((hy2 - hy1) * hp_cols) as f64;
        if hp_green < 0.008 && max_dark_row < 0.48 {
            continue;
        }

        if bx2 <= bx1 {
            continue;
        }
        let badge_total = (gy2 - gy1) * (bx2 - bx1);
        let mut red_cnt = 0usize;
        let mut blue_cnt = 0usize;
        for y in gy1..gy2 {
            for x in bx1..bx2 {
                let i = (y * w + x) * 3;
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                if r > 115 && (r - g) > 45 && (r - b) > 45 {
                    red_cnt += 1;
                }
                if r < 90 && b > 115 && (b - r) > 65 && (g - r) > 18 && g > 55 {
                    blue_cnt += 1;
                }
            }
        }
        let red_fill = red_cnt as f64 / badge_total as f64;
        let blue_fill = blue_cnt as f64 / badge_total as f64;

        if red_fill >= 0.35 && red_fill > blue_fill + 0.15 {
            rows.push(BattleInfoRow {
                team: "red".to_string(),
                ry: round_n(cy, 4),
                tap_rx: 0.892,
                hp_green_frac: round_n(hp_green, 4),
                badge_strength: round_n(red_fill, 3),
            });
        } else if blue_fill >= 0.35 && blue_fill > red_fill + 0.15 {
            rows.push(BattleInfoRow {
                team: "blue".to_string(),
                ry: round_n(cy, 4),
                tap_rx: 0.892,
                hp_green_frac: round_n(hp_green, 4),
                badge_strength: round_n(blue_fill, 3),
            });
        }
    }
    rows
}

/// Return `(alive_blue, alive_red)` when the BattleInfo panel shows a valid multi-player battle.
pub fn summarize_battle_info_alive_counts(rows: &[BattleInfoRow]) -> Option<(usize, usize)> {
    if rows.len() < 2 {
        return None;
    }
    let alive_blue = rows
        .iter()
        .filter(|r| r.team == "blue" && r.is_alive())
        .count();
    let alive_red = rows
        .iter()
        .filter(|r| r.team == "red" && r.is_alive())
        .count();
    if alive_blue + alive_red == 0 {
        return None;
    }
    Some((alive_blue, alive_red))
}

struct HpBarGrid {
    h: usize,
    w: usize,
    y_min: usize,
    x_min: usize,
    sw: usize,
    scan_h: usize,
    win_w: usize,
    full_w: usize,
    border_gap: usize,
    b_band: usize,
    st_off: usize,
    st_band: usize,
    ys: Vec<usize>,
    xs: Vec<usize>,
    blue_cands: Vec<(usize, usize)>,
    red_cands: Vec<(usize, usize)>,
}

fn prepare_hp_bar_grid(
    frame: &RgbFrame,
    minimap_hidden: bool,
    battle_info_hidden: bool,
) -> Option<HpBarGrid> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let y_min = (h as f64 * 0.18) as usize;
    let y_max = (h as f64 * 0.84) as usize;
    let x_min = (w as f64 * 0.04) as usize;
    let x_max = (w as f64 * 0.96) as usize;
    if y_max <= y_min || x_max <= x_min {
        return None;
    }

    let win_w = ((w as f64 * 0.050).round() as usize).max(24);
    let full_w = ((w as f64 * 0.096).round() as usize).max(48);
    let border_gap = ((h as f64 * 0.0145).round() as usize).max(6);
    let b_band = ((h as f64 * 0.0033).round() as usize).max(2);
    let st_off = ((h as f64 * 0.021).round() as usize).max(8);
    let st_band = ((h as f64 * 0.0055).round() as usize).max(2);

    let sh = y_max - y_min;
    let sw = x_max - x_min;
    let scan_h = sh.min(((h as f64 * 0.80) as usize).saturating_sub(y_min).max(1) + st_off + st_band);

    let sx = if w >= 1500 {
        3
    } else if w >= 1000 {
        2
    } else {
        1
    };

    let sw_c = sw.div_ceil(sx);
    let win_w_c = (win_w / sx).max(8);
    let step_x_c = if sx > 1 {
        ((((win_w / 12).max(3) as f64) / sx as f64).round() as usize).max(2)
    } else {
        (win_w / 12).max(3)
    };
    let step_y = (b_band / 2).max(1);

    let y_lim = scan_h
        .saturating_sub(st_off + st_band)
        .min(scan_h.saturating_sub(border_gap + b_band));
    let max_x_c = sw_c
        .saturating_sub(win_w_c)
        .min(sw.saturating_sub(win_w) / sx);
    if y_lim == 0 || max_x_c == 0 {
        return None;
    }

    let xs_c: Vec<usize> = (0..max_x_c).step_by(step_x_c).collect();
    let ys: Vec<usize> = (0..y_lim).step_by(step_y).collect();
    if ys.is_empty() || xs_c.is_empty() {
        return None;
    }
    let xs: Vec<usize> = xs_c.iter().map(|&c| c * sx).collect();

    // Build coarse dark mask
    let mut dark_c = vec![0u8; scan_h * sw_c];
    for ry in 0..scan_h {
        let fy = y_min + ry;
        let row_dst = &mut dark_c[ry * sw_c..(ry + 1) * sw_c];
        for (cx, cell) in row_dst.iter_mut().enumerate() {
            let fx = x_min + cx * sx;
            let idx = (fy * w + fx) * 3;
            if frame.data[idx] < 42 && frame.data[idx + 1] < 42 && frame.data[idx + 2] < 42 {
                *cell = 1;
            }
        }
    }

    let clear_rect = |mask: &mut [u8], r0: usize, r1: usize, c0: usize, c1: usize| {
        for ry in r0..r1.min(scan_h) {
            let base = ry * sw_c;
            for cx in c0..c1.min(sw_c) {
                mask[base + cx] = 0;
            }
        }
    };

    // Exclude top-center countdown & PASS box
    let pc_y = ((h as f64 * 0.28) as usize).saturating_sub(y_min).min(scan_h);
    let pc_x1 = ((w as f64 * 0.44) as usize).saturating_sub(x_min) / sx;
    let pc_x2 = (((w as f64 * 0.56) as usize)
        .saturating_sub(x_min)
        .saturating_add(sx - 1)
        / sx)
        .min(sw_c);
    if pc_y > 0 && pc_x2 > pc_x1 {
        clear_rect(&mut dark_c, 0, pc_y, pc_x1, pc_x2);
    }

    if !minimap_hidden {
        let mm_y = ((h as f64 * 0.42) as usize).saturating_sub(y_min).min(scan_h);
        let mm_x = (((w as f64 * 0.24) as usize)
            .saturating_sub(x_min)
            .saturating_add(sx - 1)
            / sx)
            .min(sw_c);
        if mm_y > 0 && mm_x > 0 {
            clear_rect(&mut dark_c, 0, mm_y, 0, mm_x);
        }
    }

    if !battle_info_hidden {
        let bi_rows = detect_battle_info_rows(frame);
        let bi_bottom_ry = if let Some(max_ry) = bi_rows.iter().map(|r| r.ry).reduce(f64::max) {
            (max_ry + 0.032).min(0.46)
        } else {
            0.115
        };
        let bi_y = ((h as f64 * bi_bottom_ry) as usize)
            .saturating_sub(y_min)
            .min(scan_h);
        let bi_x = ((w as f64 * 0.79) as usize).saturating_sub(x_min) / sx;
        if bi_y > 0 && bi_x < sw_c {
            clear_rect(&mut dark_c, 0, bi_y, bi_x, sw_c);
        }
    }

    let se_y1 = ((h as f64 * 0.635) as usize).saturating_sub(y_min);
    let se_y2 = ((h as f64 * 0.725) as usize).saturating_sub(y_min).min(scan_h);
    let se_x1 = ((w as f64 * 0.242) as usize).saturating_sub(x_min) / sx;
    let se_x2 = (((w as f64 * 0.296) as usize)
        .saturating_sub(x_min)
        .saturating_add(sx - 1)
        / sx)
        .min(sw_c);
    if se_y2 > se_y1 && se_x2 > se_x1 {
        clear_rect(&mut dark_c, se_y1, se_y2, se_x1, se_x2);
    }

    // Separable prefix sums
    let nx = xs_c.len();
    let mut win_row = vec![0i32; (scan_h + 1) * nx];
    let mut row_ps = vec![0i32; sw_c + 1];
    for ry in 0..scan_h {
        let mut acc = 0i32;
        row_ps[0] = 0;
        let src = &dark_c[ry * sw_c..(ry + 1) * sw_c];
        for cx in 0..sw_c {
            acc += src[cx] as i32;
            row_ps[cx + 1] = acc;
        }
        let prev_base = ry * nx;
        let cur_base = (ry + 1) * nx;
        for (xi, &x0) in xs_c.iter().enumerate() {
            let s = row_ps[x0 + win_w_c] - row_ps[x0];
            win_row[cur_base + xi] = win_row[prev_base + xi] + s;
        }
    }

    let denom_c = (win_w_c * b_band) as f64;
    let in_h = border_gap.saturating_sub(b_band).max(1);
    let in_denom_c = (win_w_c * in_h) as f64;

    let mut cands = Vec::new();
    for (yi, &y) in ys.iter().enumerate() {
        let r_y0 = y * nx;
        let r_y1 = (y + b_band) * nx;
        let r_yb0 = (y + border_gap) * nx;
        let r_yb1 = (y + border_gap + b_band) * nx;
        for xi in 0..nx {
            let top_sum = win_row[r_y1 + xi] - win_row[r_y0 + xi];
            let bot_sum = win_row[r_yb1 + xi] - win_row[r_yb0 + xi];
            let in_sum = win_row[r_yb0 + xi] - win_row[r_y1 + xi];
            let keep = if sx == 1 {
                let td = top_sum as f64 / denom_c;
                let bd = bot_sum as f64 / denom_c;
                let ind = in_sum as f64 / in_denom_c;
                td >= 0.65 && bd >= 0.65 && (0.15..=0.78).contains(&ind)
            } else {
                let min_b = (denom_c * 0.61) as i32;
                let min_in = (in_denom_c * 0.08) as i32;
                let max_in = (in_denom_c * 0.85) as i32;
                top_sum >= min_b && bot_sum >= min_b && in_sum >= min_in && in_sum <= max_in
            };
            if keep {
                cands.push((yi, xi));
            }
        }
    }

    // Fast dense-candidate edge + team color pre-filter when >500 candidates
    let mut blue_cands = cands.clone();
    let mut red_cands = cands;
    if red_cands.len() > 500 {
        let mut filtered = Vec::with_capacity(red_cands.len());
        let min_edges = if sx == 1 {
            ((in_h as f64 * 2.0) as usize).max(4)
        } else {
            ((in_h as f64 * 1.1) as usize).max(3)
        };
        for &(yi, xi) in &red_cands {
            let y = ys[yi];
            let cx = xs_c[xi];
            let mut edges = 0usize;
            for ry in (y + b_band)..(y + border_gap) {
                let row = &dark_c[ry * sw_c..(ry + 1) * sw_c];
                for x in (cx + 1)..(cx + win_w_c) {
                    if row[x] != row[x - 1] {
                        edges += 1;
                    }
                }
            }
            if edges >= min_edges {
                filtered.push((yi, xi));
            }
        }
        if filtered.len() > 160 {
            let min_team_cnt = (in_denom_c * if sx == 1 { 0.055 } else { 0.042 }) as usize;
            let mut rc = Vec::new();
            let mut bc = Vec::new();
            for &(yi, xi) in &filtered {
                let y = ys[yi];
                let cx = xs_c[xi];
                let mut r_cnt = 0usize;
                let mut b_cnt = 0usize;
                for ry in (y + b_band)..(y + border_gap) {
                    let fy = y_min + ry;
                    for dx in 0..win_w_c {
                        let fx = x_min + (cx + dx) * sx;
                        let idx = (fy * w + fx) * 3;
                        let r = frame.data[idx] as i16;
                        let g = frame.data[idx + 1] as i16;
                        let b = frame.data[idx + 2] as i16;
                        if r > 78 && g < 85 && b < 85 && r > g + 38 && r > b + 38 {
                            r_cnt += 1;
                        }
                        if b > 95 && g > 60 && r < 215 && b > r + 40 {
                            b_cnt += 1;
                        }
                    }
                }
                if r_cnt >= min_team_cnt {
                    rc.push((yi, xi));
                }
                if b_cnt >= min_team_cnt {
                    bc.push((yi, xi));
                }
            }
            red_cands = rc;
            blue_cands = bc;
        } else {
            blue_cands = filtered.clone();
            red_cands = filtered;
        }
    }

    Some(HpBarGrid {
        h,
        w,
        y_min,
        x_min,
        sw,
        scan_h,
        win_w,
        full_w,
        border_gap,
        b_band,
        st_off,
        st_band,
        ys,
        xs,
        blue_cands,
        red_cands,
    })
}

fn scan_hp_bar_candidates(
    frame: &RgbFrame,
    grid: &HpBarGrid,
    cands: &[(usize, usize)],
    team: &str,
    minimap_hint: Option<(f64, f64)>,
) -> Option<InWorldHpBar> {
    if cands.is_empty() {
        return None;
    }
    let is_red = team == "red";
    let in_h_full = grid.border_gap.saturating_sub(grid.b_band).max(1);
    let min_t_px = ((grid.win_w * in_h_full) as f64 * 0.055 - 1e-9).ceil() as usize;
    let col_thresh = (in_h_full as f64 * 0.45) as usize;
    let min_b_px = ((grid.win_w * grid.b_band) as f64 * 0.65 - 1e-9).ceil() as usize;
    let min_in_px = ((grid.win_w * in_h_full) as f64 * 0.15 - 1e-9).ceil() as usize;
    let max_in_px = ((grid.win_w * in_h_full) as f64 * 0.78 + 1e-9) as usize;
    let inv_in_area = 1.0 / (grid.win_w * in_h_full) as f64;
    let inv_b_area = 1.0 / (grid.win_w * grid.b_band) as f64;

    let mut best_score = 0.0f64;
    let mut best_cand: Option<(usize, usize)> = None;
    let mut col_t_sum = vec![0usize; grid.win_w];
    let mut col_d_sum = vec![0usize; grid.win_w];

    for &(yi_k, xi_k) in cands {
        let y = grid.ys[yi_k];
        let x = grid.xs[xi_k];
        let yb = y + grid.border_gap;
        let yi1 = y + grid.b_band;
        let yi2 = yb;
        if yi2 <= yi1 || x + grid.win_w > grid.sw || yb + grid.b_band > grid.scan_h {
            continue;
        }

        // 1. Team-color check inside bar interior
        col_t_sum.fill(0);
        let mut t_cnt = 0usize;
        for ry in yi1..yi2 {
            let fy = grid.y_min + ry;
            for (dx, slot) in col_t_sum.iter_mut().enumerate().take(grid.win_w) {
                let fx = grid.x_min + x + dx;
                let i = (fy * grid.w + fx) * 3;
                let r = frame.data[i] as i16;
                let g = frame.data[i + 1] as i16;
                let b = frame.data[i + 2] as i16;
                let is_t = if is_red {
                    r > 78 && g < 85 && b < 85 && r > g + 38 && r > b + 38
                } else {
                    b > 95 && g > 60 && r < 215 && b > r + 40
                };
                if is_t {
                    t_cnt += 1;
                    *slot += 1;
                }
            }
        }
        if t_cnt < min_t_px {
            continue;
        }
        let t_frac = t_cnt as f64 * inv_in_area;

        // 2. Exact full-res top/bottom/interior dark border check
        let mut top_cnt = 0usize;
        for ry in y..(y + grid.b_band) {
            let fy = grid.y_min + ry;
            for dx in 0..grid.win_w {
                let fx = grid.x_min + x + dx;
                let i = (fy * grid.w + fx) * 3;
                if frame.data[i] < 42 && frame.data[i + 1] < 42 && frame.data[i + 2] < 42 {
                    top_cnt += 1;
                }
            }
        }
        if top_cnt < min_b_px {
            continue;
        }
        let mut bot_cnt = 0usize;
        for ry in yb..(yb + grid.b_band) {
            let fy = grid.y_min + ry;
            for dx in 0..grid.win_w {
                let fx = grid.x_min + x + dx;
                let i = (fy * grid.w + fx) * 3;
                if frame.data[i] < 42 && frame.data[i + 1] < 42 && frame.data[i + 2] < 42 {
                    bot_cnt += 1;
                }
            }
        }
        if bot_cnt < min_b_px {
            continue;
        }

        col_d_sum.fill(0);
        let mut d_in_cnt = 0usize;
        for ry in yi1..yi2 {
            let fy = grid.y_min + ry;
            for (dx, slot) in col_d_sum.iter_mut().enumerate().take(grid.win_w) {
                let fx = grid.x_min + x + dx;
                let i = (fy * grid.w + fx) * 3;
                if frame.data[i] < 42 && frame.data[i + 1] < 42 && frame.data[i + 2] < 42 {
                    d_in_cnt += 1;
                    *slot += 1;
                }
            }
        }
        if d_in_cnt < min_in_px || d_in_cnt > max_in_px {
            continue;
        }
        let top_d = top_cnt as f64 * inv_b_area;
        let bot_d = bot_cnt as f64 * inv_b_area;

        let mut trans_t = 0usize;
        let mut trans_d = 0usize;
        for dx in 1..grid.win_w {
            if (col_t_sum[dx] > col_thresh) != (col_t_sum[dx - 1] > col_thresh) {
                trans_t += 1;
            }
            if (col_d_sum[dx] > col_thresh) != (col_d_sum[dx - 1] > col_thresh) {
                trans_d += 1;
            }
        }
        if trans_t < 2 || trans_d < 4 {
            continue;
        }

        let ys1 = y + grid.st_off;
        let ys2 = (y + grid.st_off + grid.st_band).min(grid.scan_h);
        let g_frac = if ys2 > ys1 {
            let mut g_cnt = 0usize;
            for ry in ys1..ys2 {
                let fy = grid.y_min + ry;
                for dx in 0..grid.win_w {
                    let fx = grid.x_min + x + dx;
                    let i = (fy * grid.w + fx) * 3;
                    let r = frame.data[i] as i16;
                    let g = frame.data[i + 1] as i16;
                    let b = frame.data[i + 2] as i16;
                    if g > 72 && r < 230 && b < 233 && g > r + 25 && g > b + 22 {
                        g_cnt += 1;
                    }
                }
            }
            g_cnt as f64 / ((ys2 - ys1) * grid.win_w) as f64
        } else {
            0.0
        };

        let hint_dist = if let Some((hx, hy)) = minimap_hint {
            let est_bx = (grid.x_min as f64 + x as f64 + grid.full_w as f64 * 0.4) / grid.w as f64;
            let est_by = ((grid.y_min + y) as f64 / grid.h as f64) - 0.095;
            (est_bx - hx).hypot(est_by - hy)
        } else {
            999.0
        };

        let full_hp_ok = t_frac >= 0.14 && trans_t >= 6 && trans_d >= 4;
        let low_hp_ok =
            t_frac >= 0.055 && trans_t >= 2 && trans_d >= 7 && (g_frac >= 0.06 || hint_dist <= 0.14);
        if !(full_hp_ok || low_hp_ok) {
            continue;
        }
        let mut sc = (top_d + bot_d)
            + (t_frac * 2.2).min(0.8)
            + (((trans_t + trans_d) as f64) * 0.04).min(1.2)
            + (g_frac * 2.0).min(0.6);
        if hint_dist <= 0.18 {
            sc *= 1.45;
        }
        if sc > best_score {
            best_score = sc;
            best_cand = Some((x, y));
        }
    }

    let (bx, by) = best_cand?;
    if best_score < 2.6 {
        return None;
    }

    let search_l = bx.saturating_sub(grid.full_w);
    let search_r = (bx + grid.win_w + grid.full_w).min(grid.sw);
    let strip_w = search_r - search_l;
    let mut top_row_d = vec![false; strip_w];
    for (k, cell) in top_row_d.iter_mut().enumerate() {
        let fx = grid.x_min + search_l + k;
        let mut cnt = 0usize;
        for ry in by..(by + grid.b_band) {
            let fy = grid.y_min + ry;
            let i = (fy * grid.w + fx) * 3;
            if frame.data[i] < 42 && frame.data[i + 1] < 42 && frame.data[i + 2] < 42 {
                cnt += 1;
            }
        }
        *cell = (cnt as f64 / grid.b_band as f64) > 0.45;
    }

    let rel_c = bx + grid.win_w / 2 - search_l;
    let mut l_idx = rel_c;
    let mut gap = 0usize;
    while l_idx > 0 {
        if top_row_d[l_idx - 1] {
            l_idx -= 1;
            gap = 0;
        } else {
            gap += 1;
            if gap > 3 {
                break;
            }
            l_idx -= 1;
        }
    }
    l_idx += gap;

    let mut r_idx = rel_c;
    let mut gap = 0usize;
    while r_idx + 1 < strip_w {
        if top_row_d[r_idx + 1] {
            r_idx += 1;
            gap = 0;
        } else {
            gap += 1;
            if gap > 3 {
                break;
            }
            r_idx += 1;
        }
    }
    r_idx = r_idx.saturating_sub(gap);

    let x_left = (grid.x_min + search_l + l_idx) as f64;
    let x_right = (grid.x_min + search_l + r_idx) as f64;
    let span = x_right - x_left;
    let full_wf = grid.full_w as f64;
    let span_ratio = span / full_wf.max(1.0);
    let bar_cx = if span < full_wf * 0.72 {
        x_left + full_wf * 0.5
    } else if span > full_wf * 1.25 {
        grid.x_min as f64 + bx as f64 + grid.win_w as f64 * 0.5
    } else {
        (x_left + x_right) * 0.5
    };
    let bar_cy = grid.y_min as f64 + by as f64 + grid.border_gap as f64 * 0.5;
    let bar_rx = bar_cx / grid.w as f64;
    let bar_ry = bar_cy / grid.h as f64;
    let body_rx = (bar_rx - 0.014).clamp(0.0, 1.0);
    let body_ry = (bar_ry - 0.098).clamp(0.0, 1.0);

    Some(InWorldHpBar {
        team: team.to_string(),
        body_rx: round_n(body_rx, 4),
        body_ry: round_n(body_ry, 4),
        bar_rx: round_n(bar_rx, 4),
        bar_ry: round_n(bar_ry, 4),
        span_ratio: round_n(span_ratio, 3),
        score: round_n(best_score, 3),
    })
}

/// Detect BOTH blue and red in-world character HP bars in a single pass.
pub fn detect_inworld_hp_bars_both(
    frame: &RgbFrame,
    blue_hint: Option<(f64, f64)>,
    red_hint: Option<(f64, f64)>,
    minimap_hidden: bool,
    battle_info_hidden: bool,
) -> (Option<InWorldHpBar>, Option<InWorldHpBar>) {
    if frame.height < 360 || frame.width < 640 {
        return (None, None);
    }
    let Some(grid) = prepare_hp_bar_grid(frame, minimap_hidden, battle_info_hidden) else {
        return (None, None);
    };
    let mut blue_bar = scan_hp_bar_candidates(frame, &grid, &grid.blue_cands, "blue", blue_hint);
    let mut red_bar = scan_hp_bar_candidates(frame, &grid, &grid.red_cands, "red", red_hint);
    if let (Some(ref b), Some(ref r)) = (&blue_bar, &red_bar) {
        if (b.body_rx - r.body_rx).hypot(b.body_ry - r.body_ry) < 0.055 {
            if b.score >= r.score {
                red_bar = None;
            } else {
                blue_bar = None;
            }
        }
    }
    (blue_bar, red_bar)
}

/// Locate one team's in-world segmented HP bar (unclamped normalized coords).
pub fn detect_inworld_character_hp_bar_raw(
    frame: &RgbFrame,
    team: &str,
    minimap_hint: Option<(f64, f64)>,
    minimap_hidden: bool,
    battle_info_hidden: bool,
) -> Option<InWorldHpBar> {
    if frame.height < 360 || frame.width < 640 || (team != "red" && team != "blue") {
        return None;
    }
    let grid = prepare_hp_bar_grid(frame, minimap_hidden, battle_info_hidden)?;
    let cands = if team == "red" {
        &grid.red_cands
    } else {
        &grid.blue_cands
    };
    scan_hp_bar_candidates(frame, &grid, cands, team, minimap_hint)
}

/// Locate an in-world enemy character returning HUD-safe clamped `(body_rx, body_ry, score)`.
pub fn detect_inworld_character_hp_bar(
    frame: &RgbFrame,
    team: &str,
    minimap_hint: Option<(f64, f64)>,
    minimap_hidden: bool,
    battle_info_hidden: bool,
) -> Option<(f64, f64, f64)> {
    let bar = detect_inworld_character_hp_bar_raw(
        frame,
        team,
        minimap_hint,
        minimap_hidden,
        battle_info_hidden,
    )?;
    let (rx, ry) = clamp_safe_target_xy(bar.body_rx, bar.body_ry);
    Some((rx, ry, bar.score))
}

/// Detect the centered cyan-bordered dark disconnect banner ('无法连接到服务器').
pub fn detect_server_disconnected_banner(frame: &RgbFrame) -> bool {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return false;
    }
    let y1 = (h as f64 * 0.425) as usize;
    let y2 = (h as f64 * 0.518) as usize;
    let x1 = (w as f64 * 0.38) as usize;
    let x2 = (w as f64 * 0.62) as usize;
    let bh = y2.saturating_sub(y1);
    let bw = x2.saturating_sub(x1);
    if bh < 10 || bw < 24 {
        return false;
    }
    let mut cyan_row = Vec::with_capacity(bh);
    for ry in 0..bh {
        let mut cnt = 0usize;
        for rx in 0..bw {
            let i = ((y1 + ry) * w + (x1 + rx)) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            if b > 130 && g > 120 && r < 55 && (b - r) > 85 {
                cnt += 1;
            }
        }
        cyan_row.push(cnt as f64 / bw as f64);
    }
    let third = (bh / 3).max(2);
    let top_cyan = cyan_row[..third].iter().copied().fold(0.0f64, f64::max);
    let bot_cyan = cyan_row[bh - third..]
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    if top_cyan < 0.36 || bot_cyan < 0.36 {
        return false;
    }
    let my1 = y1 + bh / 4;
    let my2 = y2 - bh / 4;
    let mx1 = x1 + (bw as f64 * 0.12) as usize;
    let mx2 = x1 + (bw as f64 * 0.88) as usize;
    let total = my2.saturating_sub(my1) * mx2.saturating_sub(mx1);
    if total == 0 {
        return false;
    }
    let mut dark_cnt = 0usize;
    let mut white_cnt = 0usize;
    for y in my1..my2 {
        for x in mx1..mx2 {
            let i = (y * w + x) * 3;
            let r = frame.data[i];
            let g = frame.data[i + 1];
            let b = frame.data[i + 2];
            if r < 42 && g < 68 && b < 78 {
                dark_cnt += 1;
            }
            if r > 210 && g > 215 && b > 215 {
                white_cnt += 1;
            }
        }
    }
    let dark_bg = dark_cnt as f64 / total as f64;
    let white_txt = white_cnt as f64 / total as f64;
    dark_bg >= 0.48 && (0.030..=0.28).contains(&white_txt)
}

/// Classify non-battle post-match / loading / popup states safely.
/// Returns `(kind, optional_tap_xy)` where `kind` is `"score_table" | "card_flip" | "vs_loading" | "modal_confirm" | "none"`.
pub fn detect_settlement_or_popup(frame: &RgbFrame, scene: &str) -> (&'static str, Option<(f64, f64)>) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 {
        return ("none", None);
    }

    let mean_pred = |fy1: f64, fy2: f64, fx1: f64, fx2: f64, pred: fn(i16, i16, i16) -> bool| -> f64 {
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

    // 1. Score table
    if scene != "battle" {
        let exp_gold = mean_pred(0.835, 0.895, 0.70, 0.89, |r, g, b| {
            r > 210 && g > 135 && b < 45
        });
        if exp_gold >= 0.085 {
            let blue_badges = mean_pred(0.24, 0.78, 0.64, 0.68, |r, _, b| b > 135 && (b - r) > 55);
            let red_badges = mean_pred(0.24, 0.78, 0.64, 0.68, |r, _, b| r > 135 && (r - b) > 55);
            if blue_badges >= 0.04 && red_badges >= 0.04 {
                return ("score_table", None);
            }
        }
    }

    // 2. Reward card flip
    if scene != "room" && scene != "battle" {
        let card_tan = mean_pred(0.29, 0.72, 0.22, 0.78, |r, g, b| {
            r > 80 && r < 165 && g > 60 && g < 135 && b > 40 && b < 105 && (r - b) > 25
        });
        if card_tan >= 0.115 {
            let dark_in = mean_pred(0.29, 0.72, 0.22, 0.78, |r, g, b| r < 75 && g < 75 && b < 88);
            let mid_dark = mean_pred(0.485, 0.525, 0.22, 0.78, |r, g, b| r < 78 && g < 78 && b < 90);
            let hdr_dark = mean_pred(0.235, 0.290, 0.22, 0.78, |r, g, b| r < 78 && g < 78 && b < 90);
            if dark_in >= 0.36 && mid_dark >= 0.80 && hdr_dark >= 0.78 {
                return ("card_flip", Some(CARD_REWARD_TAP));
            }
        }
    }

    // 2b. Pre-battle 'VS' loading screen
    let vs_orange = mean_pred(0.22, 0.52, 0.43, 0.57, |r, g, b| {
        r > 180 && g > 75 && g < 210 && b < 80 && (r - b) > 120
    });
    if vs_orange >= 0.12 {
        let cd_cyan = mean_pred(0.58, 0.66, 0.465, 0.535, |r, g, b| r < 70 && g > 140 && b > 190);
        let tip_green = mean_pred(0.76, 0.97, 0.75, 0.96, |r, g, b| {
            g > 135 && (g - r) > 55 && (g - b) > 35
        });
        let tip_dark = mean_pred(0.76, 0.97, 0.75, 0.96, |r, g, b| r < 45 && g < 65 && b < 80);
        if cd_cyan >= 0.04 && tip_green >= 0.015 && tip_dark >= 0.45 {
            return ("vs_loading", None);
        }
    }

    // 3. Skip popup scan on clear waiting room screens
    if scene == "room" && detect_start_game_button(frame).0 {
        return ("none", None);
    }

    // 4. Safe centered modal Confirm/Claim/OK pill button scan
    let step = if h >= 480 { 4 } else { 2 };
    let sh = h.div_ceil(step);
    let sw = w.div_ceil(step);
    let top_rows = ((sh as f64 * 0.10) as usize).max(2);
    let bot_start = (sh as f64 * 0.90) as usize;
    let mut b_sum = 0u64;
    let mut b_cnt = 0u64;
    for sy in (0..top_rows).chain(bot_start..sh) {
        let fy = sy * step;
        for sx in 0..sw {
            let fx = sx * step;
            let i = (fy * w + fx) * 3;
            b_sum += frame.data[i] as u64 + frame.data[i + 1] as u64 + frame.data[i + 2] as u64;
            b_cnt += 3;
        }
    }
    if b_cnt == 0 || (b_sum as f64 / b_cnt as f64) > 115.0 {
        return ("none", None);
    }

    let zx1 = (sw as f64 * 0.30) as usize;
    let zx2 = (sw as f64 * 0.70) as usize;
    let zy1 = (sh as f64 * 0.52) as usize;
    let zy2 = (sh as f64 * 0.80) as usize;
    let mh = zy2.saturating_sub(zy1);
    let mw = zx2.saturating_sub(zx1);
    if mh == 0 || mw == 0 {
        return ("none", None);
    }

    let min_w = ((sw as f64 * 0.065) as usize).max(14);
    let max_w = (sw as f64 * 0.28) as usize;
    let min_h = ((sh as f64 * 0.036) as usize).max(6);
    let max_h = (sh as f64 * 0.125) as usize;

    let mut masks = [vec![false; mh * mw], vec![false; mh * mw], vec![false; mh * mw]];
    let mut counts = [0usize; 3];
    for ry in 0..mh {
        let fy = (zy1 + ry) * step;
        for rx in 0..mw {
            let fx = (zx1 + rx) * step;
            let i = (fy * w + fx) * 3;
            let r = frame.data[i] as i16;
            let g = frame.data[i + 1] as i16;
            let b = frame.data[i + 2] as i16;
            let pos = ry * mw + rx;
            if r > 185 && g > 95 && g < 190 && b < 65 && (r - b) > 120 {
                masks[0][pos] = true;
                counts[0] += 1;
            }
            if b > 165 && g > 115 && r < 75 && (b - r) > 95 {
                masks[1][pos] = true;
                counts[1] += 1;
            }
            if g > 160 && r < 95 && b < 95 && (g - r) > 65 {
                masks[2][pos] = true;
                counts[2] += 1;
            }
        }
    }

    let mut best_btn: Option<(f64, f64, f64)> = None;
    let min_area = (min_w * min_h) as f64 * 0.45;
    for m_idx in 0..3 {
        if (counts[m_idx] as f64) < min_area {
            continue;
        }
        let mask = &masks[m_idx];
        let mut visited = vec![false; mh * mw];
        let mut stack = Vec::with_capacity(64);
        for py in 0..mh {
            for px in 0..mw {
                let p = py * mw + px;
                if !mask[p] || visited[p] {
                    continue;
                }
                visited[p] = true;
                stack.clear();
                stack.push((py, px));
                let mut x_min = px;
                let mut x_max = px;
                let mut y_min = py;
                let mut y_max = py;
                let mut cnt = 0usize;
                while let Some((cy, cx)) = stack.pop() {
                    cnt += 1;
                    x_min = x_min.min(cx);
                    x_max = x_max.max(cx);
                    y_min = y_min.min(cy);
                    y_max = y_max.max(cy);
                    let nbs = [
                        (cy.wrapping_sub(1), cx),
                        (cy + 1, cx),
                        (cy, cx.wrapping_sub(1)),
                        (cy, cx + 1),
                    ];
                    for (ny, nx) in nbs {
                        if ny < mh && nx < mw {
                            let np = ny * mw + nx;
                            if mask[np] && !visited[np] {
                                visited[np] = true;
                                stack.push((ny, nx));
                            }
                        }
                    }
                }
                let bw = x_max - x_min + 1;
                let bh = y_max - y_min + 1;
                if !(min_w <= bw && bw <= max_w && min_h <= bh && bh <= max_h) {
                    continue;
                }
                let aspect = bw as f64 / (bh.max(1) as f64);
                let fill = cnt as f64 / ((bw * bh).max(1) as f64);
                if (1.6..=6.2).contains(&aspect) && fill >= 0.45 {
                    let rx = (zx1 as f64 + (x_min + x_max) as f64 * 0.5) / sw as f64;
                    let ry = (zy1 as f64 + (y_min + y_max) as f64 * 0.5) / sh as f64;
                    let score = fill * cnt as f64;
                    if best_btn.is_none_or(|b| score > b.2) {
                        best_btn = Some((round_n(rx, 4), round_n(ry, 4), score));
                    }
                }
            }
        }
    }

    if let Some((rx, ry, _)) = best_btn {
        return ("modal_confirm", Some((rx, ry)));
    }
    ("none", None)
}
