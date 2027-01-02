//! Visual detectors and white-digit counter OCR for non-battle Main City utilities:
//! - Super Lucky Star (`超级幸运星`) wheel, remaining star OCR, spin readiness, & reward/rebate modals
//! - Backpack Treasure Packs (`随机宝物礼包` & `精品宝物礼包`) cell search, tooltip verification,
//!   rolling opener modal, remaining pack OCR, & reward confirmation modal.

use serde::{Deserialize, Serialize};
use tnt_platform::frame::RgbFrame;

use crate::loadout::{is_cell_occupied, BAG_GRID_COLS, BAG_GRID_ROWS};
use crate::templates::{load_template_arc, match_template_ncc};

// ---- Template asset paths (1920x1080 calibrated) ----

pub const TPL_CITY_LUCKY_STAR_BTN: &str = "assets/templates/common/city_lucky_star_btn.png";
pub const TPL_HDR_LUCKY_STAR: &str = "assets/templates/common/hdr_lucky_star.png";
pub const TPL_BTN_LUCKY_START: &str = "assets/templates/common/btn_lucky_start.png";
pub const TPL_HDR_LUCKY_CONGRATS: &str = "assets/templates/common/hdr_lucky_congrats.png";
pub const TPL_BTN_LUCKY_RETRY: &str = "assets/templates/common/btn_lucky_retry.png";
pub const TPL_LBL_LUCKY_STAR_COUNT: &str = "assets/templates/common/lbl_lucky_star_count.png";

pub const TPL_SLOT_PACK_RANDOM: &str = "assets/templates/common/slot_pack_random_inner.png";
pub const TPL_SLOT_PACK_PREMIUM: &str = "assets/templates/common/slot_pack_premium_inner.png";
pub const TPL_TITLE_PACK_RANDOM: &str = "assets/templates/common/title_pack_random.png";
pub const TPL_TITLE_PACK_SUFFIX: &str = "assets/templates/common/title_pack_suffix.png";
pub const TPL_BTN_TOOLTIP_USE: &str = "assets/templates/common/btn_tooltip_use.png";
pub const TPL_BTN_PACK_OPEN: &str = "assets/templates/common/btn_pack_open.png";
pub const TPL_HDR_PACK_MODAL_SUFFIX: &str = "assets/templates/common/hdr_pack_modal_suffix.png";
pub const TPL_HDR_PACK_REWARD: &str = "assets/templates/common/hdr_pack_reward.png";
pub const TPL_BTN_DARK_CONFIRM: &str = "assets/templates/common/btn_dark_confirm.png";

// ---- Normalized fallback coordinates (1920x1080) ----

pub const CITY_LUCKY_STAR_BTN_FALLBACK_XY: (f64, f64) = (0.6422, 0.0611);
pub const LUCKY_STAR_CLOSE_X_XY: (f64, f64) = (0.8422, 0.0972);
pub const LUCKY_STAR_START_FALLBACK_XY: (f64, f64) = (0.3422, 0.3778);
pub const LUCKY_CONGRATS_CLOSE_X_XY: (f64, f64) = (0.6760, 0.3352);
pub const LUCKY_CONGRATS_RETRY_FALLBACK_XY: (f64, f64) = (0.5000, 0.6426);
pub const LUCKY_STAR_COUNT_ROI_DEFAULT: [f64; 4] = [0.706, 0.142, 0.772, 0.172];

pub const PACK_MODAL_CLOSE_X_XY: (f64, f64) = (0.5906, 0.2889);
pub const PACK_MODAL_OPEN_FALLBACK_XY: (f64, f64) = (0.5000, 0.6056);
pub const PACK_MODAL_COUNT_ROI: [f64; 4] = [0.468, 0.676, 0.529, 0.708];
pub const PACK_REWARD_CONFIRM_FALLBACK_XY: (f64, f64) = (0.5000, 0.6537);
pub const PACK_REWARD_CLOSE_X_XY: (f64, f64) = (0.6354, 0.3241);

/// Canonical 10×16 binary bitmasks for Q7 crisp white sans-serif UI counters (`0`..`9`),
/// calibrated across 19 live 1080p counter captures (Lucky Star count, Wealth Rank, Pack count, Gold).
/// Each u16 encodes 10 columns (MSB bit 9 = leftmost pixel, LSB bit 0 = rightmost pixel).
const Q7_WHITE_DIGIT_MASKS: [[u16; 16]; 10] = [
    /* 0 */ [
        0x030, 0x0FC, 0x1EE, 0x186, 0x387, 0x383, 0x303, 0x303, 0x303, 0x303, 0x383, 0x387, 0x186,
        0x1CE, 0x0FE, 0x07C,
    ],
    /* 1 */ [
        0x000, 0x07F, 0x3FF, 0x3FF, 0x007, 0x007, 0x007, 0x007, 0x007, 0x007, 0x007, 0x007, 0x007,
        0x007, 0x007, 0x007,
    ],
    /* 2 */ [
        0x070, 0x0FC, 0x1DE, 0x38E, 0x106, 0x006, 0x00E, 0x00C, 0x01C, 0x038, 0x030, 0x060, 0x0E0,
        0x1C0, 0x3FF, 0x3FF,
    ],
    /* 3 */ [
        0x000, 0x3FE, 0x3FE, 0x00C, 0x018, 0x030, 0x070, 0x0FE, 0x0FE, 0x007, 0x003, 0x003, 0x303,
        0x387, 0x1FE, 0x0FC,
    ],
    /* 4 */ [
        0x000, 0x01C, 0x03C, 0x03C, 0x074, 0x064, 0x0E4, 0x0C4, 0x084, 0x184, 0x3FF, 0x3FF, 0x00E,
        0x00C, 0x004, 0x004,
    ],
    /* 5 */ [
        0x000, 0x1FE, 0x3FE, 0x380, 0x380, 0x300, 0x300, 0x3FE, 0x3FE, 0x007, 0x003, 0x003, 0x307,
        0x386, 0x1FE, 0x0FC,
    ],
    /* 6 */ [
        0x000, 0x030, 0x070, 0x060, 0x0E0, 0x0C0, 0x1C0, 0x1FE, 0x1FE, 0x387, 0x387, 0x387, 0x387,
        0x186, 0x1FE, 0x0FC,
    ],
    /* 7 */ [
        0x000, 0x3FF, 0x3FF, 0x006, 0x006, 0x00E, 0x00C, 0x01C, 0x038, 0x038, 0x030, 0x070, 0x060,
        0x0E0, 0x0C0, 0x1C0,
    ],
    /* 8 */ [
        0x070, 0x0FC, 0x1CE, 0x186, 0x386, 0x186, 0x1CE, 0x0FC, 0x1FE, 0x386, 0x307, 0x303, 0x307,
        0x386, 0x1FE, 0x0FC,
    ],
    /* 9 */ [
        0x030, 0x0FC, 0x1CE, 0x387, 0x387, 0x303, 0x303, 0x387, 0x1FF, 0x0FE, 0x00E, 0x00C, 0x01C,
        0x038, 0x038, 0x030,
    ],
];

/// Read a non-negative integer rendered in crisp white UI font on a dark bar (e.g., `幸运星星: 104`
/// or the remaining count inside the Treasure Pack rolling modal).
pub fn read_hud_white_integer(frame: &RgbFrame, roi_norm: [f64; 4]) -> Option<u32> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 120 || h < 80 || frame.data.len() < w * h * 3 {
        return None;
    }

    let x1 = ((roi_norm[0].clamp(0.0, 1.0) * w as f64).floor() as usize).min(w);
    let y1 = ((roi_norm[1].clamp(0.0, 1.0) * h as f64).floor() as usize).min(h);
    let x2 = ((roi_norm[2].clamp(0.0, 1.0) * w as f64).ceil() as usize).min(w);
    let y2 = ((roi_norm[3].clamp(0.0, 1.0) * h as f64).ceil() as usize).min(h);
    let rw = x2.saturating_sub(x1);
    let rh = y2.saturating_sub(y1);
    if rw < 6 || rh < 8 {
        return None;
    }

    let mut gray = vec![0.0f32; rh * rw];
    for ry in 0..rh {
        let fy = y1 + ry;
        for rx in 0..rw {
            let fx = x1 + rx;
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as f32;
            let g = frame.data[idx + 1] as f32;
            let b = frame.data[idx + 2] as f32;
            // Require near-white (low chroma) so colored decorative borders aren't misread as digits.
            let ptp = r.max(g).max(b) - r.min(g).min(b);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            gray[ry * rw + rx] = if ptp <= 68.0 { lum } else { 0.0 };
        }
    }

    let scale = (h as f64 / 1080.0).max(0.35);
    for &thr in &[165.0f32, 145.0f32] {
        if let Some(val) = decode_white_digits_from_gray(&gray, rw, rh, thr, scale) {
            return Some(val);
        }
    }
    None
}

fn decode_white_digits_from_gray(
    gray: &[f32],
    rw: usize,
    rh: usize,
    thr: f32,
    scale: f64,
) -> Option<u32> {
    let mut y_top = rh;
    let mut y_bot = 0usize;
    for ry in 0..rh {
        let mut any = false;
        for rx in 0..rw {
            if gray[ry * rw + rx] > thr {
                any = true;
                break;
            }
        }
        if any {
            y_top = y_top.min(ry);
            y_bot = y_bot.max(ry + 1);
        }
    }
    if y_bot <= y_top {
        return None;
    }
    let bh = y_bot - y_top;
    let min_bh = (8.0 * scale).round().max(5.0) as usize;
    let max_bh = (26.0 * scale).round().max(18.0) as usize;
    if bh < min_bh || bh > max_bh {
        return None;
    }

    let mut raw_spans: Vec<(usize, usize)> = Vec::new();
    let mut in_span = false;
    let mut s0 = 0usize;
    for rx in 0..rw {
        let mut any = false;
        for ry in y_top..y_bot {
            if gray[ry * rw + rx] > thr {
                any = true;
                break;
            }
        }
        if any && !in_span {
            in_span = true;
            s0 = rx;
        } else if !any && in_span {
            in_span = false;
            raw_spans.push((s0, rx));
        }
    }
    if in_span {
        raw_spans.push((s0, rw));
    }
    if raw_spans.is_empty() {
        return None;
    }

    // Split wide touching digit runs (e.g. `47`) at lowest column mean luminance.
    let split_thr = (17.0 * scale).round().max(10.0) as usize;
    let char_nom = (11.0 * scale).max(6.0);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (a, b) in raw_spans {
        let sw = b - a;
        if sw >= split_thr {
            let k = ((sw as f64 / char_nom).round() as usize).max(2);
            let step = sw as f64 / k as f64;
            let mut cur = a;
            let pad = (3.0 * scale).round().max(2.0) as usize;
            for i in 1..k {
                let mid = (a as f64 + i as f64 * step).round() as usize;
                let lo = (cur + pad + 1).max(mid.saturating_sub(pad));
                let hi = (b.saturating_sub(pad + 1)).min(mid + pad + 1);
                let cut = if hi > lo {
                    let mut best_c = lo;
                    let mut best_sum = f32::INFINITY;
                    for cx in lo..hi {
                        let mut s = 0.0f32;
                        for ry in y_top..y_bot {
                            s += gray[ry * rw + cx];
                        }
                        if s < best_sum {
                            best_sum = s;
                            best_c = cx;
                        }
                    }
                    best_c
                } else {
                    mid.clamp(cur + 1, b.saturating_sub(1))
                };
                if cut > cur {
                    spans.push((cur, cut));
                    cur = cut;
                }
            }
            if b > cur {
                spans.push((cur, b));
            }
        } else {
            spans.push((a, b));
        }
    }

    let mut value: u64 = 0;
    let mut digit_count = 0usize;
    let min_fg = (7.0 * scale * scale).round().max(4.0) as usize;

    for (a, b) in spans {
        // Trim blank left/right columns within this slice.
        let mut c0 = b;
        let mut c1 = a;
        let mut fg = 0usize;
        for rx in a..b {
            for ry in y_top..y_bot {
                if gray[ry * rw + rx] > thr {
                    c0 = c0.min(rx);
                    c1 = c1.max(rx + 1);
                    fg += 1;
                }
            }
        }
        if fg < min_fg || c1 <= c0 {
            continue;
        }
        let gw = c1 - c0;
        // Resample binary glyph patch (gw x bh) into 10x16 bitmask.
        let mut bits = [0u16; 16];
        for (r, bit_row) in bits.iter_mut().enumerate() {
            let fy = (r as f64 + 0.5) * (bh as f64) / 16.0 - 0.5;
            let y0 = (fy.floor().max(0.0) as usize).min(bh - 1);
            let y1 = (y0 + 1).min(bh - 1);
            let wy = (fy - y0 as f64).clamp(0.0, 1.0);
            let mut row_mask = 0u16;
            for c in 0..10usize {
                let fx = (c as f64 + 0.5) * (gw as f64) / 10.0 - 0.5;
                let x0 = (fx.floor().max(0.0) as usize).min(gw - 1);
                let x1 = (x0 + 1).min(gw - 1);
                let wx = (fx - x0 as f64).clamp(0.0, 1.0);

                let v00 = if gray[(y_top + y0) * rw + (c0 + x0)] > thr {
                    1.0
                } else {
                    0.0
                };
                let v01 = if gray[(y_top + y0) * rw + (c0 + x1)] > thr {
                    1.0
                } else {
                    0.0
                };
                let v10 = if gray[(y_top + y1) * rw + (c0 + x0)] > thr {
                    1.0
                } else {
                    0.0
                };
                let v11 = if gray[(y_top + y1) * rw + (c0 + x1)] > thr {
                    1.0
                } else {
                    0.0
                };
                let interp = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                    + wy * ((1.0 - wx) * v10 + wx * v11);
                if interp > 0.43 {
                    row_mask |= 1u16 << (9 - c);
                }
            }
            *bit_row = row_mask;
        }

        let mut best_d = 0u64;
        let mut best_iou = -1.0f64;
        for (d, tmpl) in Q7_WHITE_DIGIT_MASKS.iter().enumerate() {
            let mut inter = 0u32;
            let mut uni = 0u32;
            for r in 0..16 {
                inter += (bits[r] & tmpl[r]).count_ones();
                uni += (bits[r] | tmpl[r]).count_ones();
            }
            let iou = inter as f64 / uni.max(1) as f64;
            if iou > best_iou {
                best_iou = iou;
                best_d = d as u64;
            }
        }
        if best_iou < 0.42 {
            return None;
        }
        value = value.saturating_mul(10).saturating_add(best_d);
        digit_count += 1;
        if digit_count > 8 {
            return None;
        }
    }

    if digit_count == 0 || value > u32::MAX as u64 {
        None
    } else {
        Some(value as u32)
    }
}

// =========================================================================
// 1. Super Lucky Star (`超级幸运星`) Visual Detectors
// =========================================================================

/// Locate the top-right Main City `幸运星` icon dynamically.
pub fn find_city_lucky_star_button(frame: &RgbFrame) -> (f64, f64, f64) {
    let Some(tpl) = load_template_arc(TPL_CITY_LUCKY_STAR_BTN) else {
        return (
            CITY_LUCKY_STAR_BTN_FALLBACK_XY.0,
            CITY_LUCKY_STAR_BTN_FALLBACK_XY.1,
            0.0,
        );
    };
    if let Some((rx, ry, sc)) =
        match_template_ncc(frame, &tpl, Some([0.45, 0.01, 0.85, 0.16]), 1080)
    {
        if sc >= 0.72 {
            return (rx, ry, sc);
        }
        return (
            CITY_LUCKY_STAR_BTN_FALLBACK_XY.0,
            CITY_LUCKY_STAR_BTN_FALLBACK_XY.1,
            sc,
        );
    }
    (
        CITY_LUCKY_STAR_BTN_FALLBACK_XY.0,
        CITY_LUCKY_STAR_BTN_FALLBACK_XY.1,
        0.0,
    )
}

/// Return `true` if the `超级幸运星` modal window is currently open on screen.
pub fn detect_lucky_star_open(frame: &RgbFrame) -> bool {
    if let Some(tpl) = load_template_arc(TPL_HDR_LUCKY_STAR) {
        if match_template_ncc(frame, &tpl, Some([0.13, 0.06, 0.30, 0.15]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.74)
        {
            return true;
        }
    }
    if let Some(tpl) = load_template_arc(TPL_LBL_LUCKY_STAR_COUNT) {
        if match_template_ncc(frame, &tpl, Some([0.62, 0.12, 0.76, 0.20]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.76)
        {
            return true;
        }
    }
    false
}

/// Read the remaining `幸运星星: N` integer in the top-right header of `超级幸运星`.
/// Remains completely unobstructed even when the `恭喜你！` result popup is visible.
pub fn read_lucky_star_remaining(frame: &RgbFrame) -> Option<u32> {
    let roi = if let Some(tpl) = load_template_arc(TPL_LBL_LUCKY_STAR_COUNT) {
        if let Some((rx, ry, sc)) =
            match_template_ncc(frame, &tpl, Some([0.62, 0.12, 0.76, 0.20]), 1080)
        {
            if sc >= 0.72 {
                // Template is 104×32 at 1920×1080 -> right edge is `rx + 0.0271`.
                let x1 = (rx + 0.025).clamp(0.66, 0.75);
                let x2 = (x1 + 0.064).min(0.780);
                let y1 = (ry - 0.014).max(0.130);
                let y2 = (ry + 0.015).min(0.185);
                [x1, y1, x2, y2]
            } else {
                LUCKY_STAR_COUNT_ROI_DEFAULT
            }
        } else {
            LUCKY_STAR_COUNT_ROI_DEFAULT
        }
    } else {
        LUCKY_STAR_COUNT_ROI_DEFAULT
    };
    read_hud_white_integer(frame, roi)
}

/// Detect the center `开始 START` button inside `超级幸运星`.
/// Returns `Some((cx, cy, is_idle_ready))` where `is_idle_ready` is `true` when the bright
/// golden outer glow is present (wheel stopped and ready to click) vs `false` while spinning.
pub fn detect_lucky_start_button(frame: &RgbFrame) -> Option<(f64, f64, bool)> {
    let tpl = load_template_arc(TPL_BTN_LUCKY_START)?;
    let (rx, ry, sc) = match_template_ncc(frame, &tpl, Some([0.28, 0.29, 0.41, 0.47]), 1080)?;
    if sc < 0.72 {
        return None;
    }

    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 120 || h < 80 || frame.data.len() < w * h * 3 {
        return Some((rx, ry, true));
    }

    // Measure golden glow fraction in the ring surrounding the START interior:
    // outer box around (rx, ry): ±0.043 in x, ±0.065 in y; inner exclusion: ±0.031 in x, ±0.046 in y.
    let ox1 = (((rx - 0.043).max(0.0)) * w as f64) as usize;
    let ox2 = (((rx + 0.043).min(1.0)) * w as f64) as usize;
    let oy1 = (((ry - 0.065).max(0.0)) * h as f64) as usize;
    let oy2 = (((ry + 0.065).min(1.0)) * h as f64) as usize;
    let ix1 = (((rx - 0.031).max(0.0)) * w as f64) as usize;
    let ix2 = (((rx + 0.031).min(1.0)) * w as f64) as usize;
    let iy1 = (((ry - 0.046).max(0.0)) * h as f64) as usize;
    let iy2 = (((ry + 0.046).min(1.0)) * h as f64) as usize;

    let mut tot = 0usize;
    let mut gold = 0usize;
    for y in oy1..oy2 {
        for x in ox1..ox2 {
            if x >= ix1 && x < ix2 && y >= iy1 && y < iy2 {
                continue;
            }
            let idx = (y * w + x) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            tot += 1;
            if r > 185 && g > 140 && b < 100 && (r - b) > 95 {
                gold += 1;
            }
        }
    }
    let gold_frac = gold as f64 / tot.max(1) as f64;
    Some((rx, ry, gold_frac >= 0.045))
}

/// Detected reward or special rebate popup hovering over `超级幸运星`.
#[derive(Debug, Clone, PartialEq)]
pub struct LuckyPopupState {
    /// `true` for standard `恭喜你！` + `再试一次` modal; `false` for special/rebate/unknown confirm modal.
    pub is_standard_congrats: bool,
    pub retry_xy: Option<(f64, f64)>,
    pub confirm_xy: Option<(f64, f64)>,
    pub close_x_xy: (f64, f64),
}

/// Detect either the standard `恭喜你！` Lucky Star reward popup OR a special/rebate confirm popup
/// (e.g. `点券返利` jackpot modal with `确定` / close `×`) centered over the wheel.
pub fn detect_lucky_popup(frame: &RgbFrame) -> Option<LuckyPopupState> {
    detect_lucky_popup_with_open_hint(frame, None)
}

/// Variant of [`detect_lucky_popup`] accepting an already-computed `detect_lucky_star_open` result
/// so callers like `detect_lifecycle_screen` never run duplicate template checks on the same frame.
pub fn detect_lucky_popup_with_open_hint(
    frame: &RgbFrame,
    lucky_open_hint: Option<bool>,
) -> Option<LuckyPopupState> {
    let hdr_congrats = load_template_arc(TPL_HDR_LUCKY_CONGRATS).is_some_and(|tpl| {
        match_template_ncc(frame, &tpl, Some([0.29, 0.28, 0.42, 0.40]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.74)
    });
    let retry_btn = load_template_arc(TPL_BTN_LUCKY_RETRY).and_then(|tpl| {
        match_template_ncc(frame, &tpl, Some([0.42, 0.58, 0.58, 0.72]), 1080)
            .filter(|(_, _, sc)| *sc >= 0.74)
            .map(|(rx, ry, _)| (rx, ry))
    });
    if hdr_congrats || retry_btn.is_some() {
        let confirm_btn = if retry_btn.is_none() {
            load_template_arc(TPL_BTN_DARK_CONFIRM).and_then(|tpl| {
                match_template_ncc(frame, &tpl, Some([0.38, 0.52, 0.62, 0.76]), 1080)
                    .filter(|(_, _, sc)| *sc >= 0.76)
                    .map(|(rx, ry, _)| (rx, ry))
            })
        } else {
            None
        };
        let close_x = detect_center_modal_close_x(frame).unwrap_or(LUCKY_CONGRATS_CLOSE_X_XY);
        return Some(LuckyPopupState {
            is_standard_congrats: retry_btn.is_some(),
            retry_xy: retry_btn,
            confirm_xy: confirm_btn,
            close_x_xy: close_x,
        });
    }

    // Fallback for special/rebate jackpot modals (`点券返利` etc.) that use a centered `确 定` button
    // over an open `超级幸运星` window while covering `开始 START`.
    let lucky_open = lucky_open_hint.unwrap_or_else(|| detect_lucky_star_open(frame));
    if lucky_open && detect_lucky_start_button(frame).is_none() {
        let confirm_btn = load_template_arc(TPL_BTN_DARK_CONFIRM).and_then(|tpl| {
            match_template_ncc(frame, &tpl, Some([0.36, 0.50, 0.64, 0.78]), 1080)
                .filter(|(_, _, sc)| *sc >= 0.78)
                .map(|(rx, ry, _)| (rx, ry))
        });
        let close_x = detect_center_modal_close_x(frame);
        if confirm_btn.is_some() || close_x.is_some() {
            return Some(LuckyPopupState {
                is_standard_congrats: false,
                retry_xy: None,
                confirm_xy: confirm_btn,
                close_x_xy: close_x.unwrap_or(LUCKY_CONGRATS_CLOSE_X_XY),
            });
        }
    }

    None
}

/// Detect the distinctive red/gold `×` close button of a centered popup modal (`x in 0.56..0.76, y in 0.24..0.44`).
pub fn detect_center_modal_close_x(frame: &RgbFrame) -> Option<(f64, f64)> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 240 || h < 160 || frame.data.len() < w * h * 3 {
        return None;
    }
    let x1 = (w as f64 * 0.56) as usize;
    let x2 = (w as f64 * 0.76) as usize;
    let y1 = (h as f64 * 0.24) as usize;
    let y2 = (h as f64 * 0.44) as usize;

    // Look for compact bright gold cross pixels surrounded by dark red-brown bevel.
    let win_r = ((h as f64 * 0.015).round() as usize).max(8);
    let step = 4usize;
    let mut best: Option<(f64, f64, f64)> = None;
    let mut cy = y1 + win_r;
    while cy + win_r < y2 {
        let mut cx = x1 + win_r;
        while cx + win_r < x2 {
            let mut gold = 0usize;
            let mut red_bg = 0usize;
            let mut tot = 0usize;
            for y in (cy - win_r)..=(cy + win_r) {
                for x in (cx - win_r)..=(cx + win_r) {
                    let idx = (y * w + x) * 3;
                    let r = frame.data[idx] as i16;
                    let g = frame.data[idx + 1] as i16;
                    let b = frame.data[idx + 2] as i16;
                    tot += 1;
                    if r > 195 && g > 165 && b < 95 && (r - b) > 105 {
                        gold += 1;
                    } else if r > 75 && r < 185 && g < 65 && b < 55 && (r - g) > 35 {
                        red_bg += 1;
                    }
                }
            }
            let gf = gold as f64 / tot.max(1) as f64;
            let rf = red_bg as f64 / tot.max(1) as f64;
            if (0.08..=0.45).contains(&gf) && rf >= 0.18 {
                let score = gf * rf;
                if best.is_none_or(|b| score > b.2) {
                    best = Some((cx as f64 / w as f64, cy as f64 / h as f64, score));
                }
            }
            cx += step;
        }
        cy += step;
    }
    best.map(|(rx, ry, _)| (rx, ry))
}

// =========================================================================
// 2. Treasure Pack (`随机宝物礼包` & `精品宝物礼包`) Visual Detectors
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreasurePackKind {
    Random,
    Premium,
}

impl TreasurePackKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Random => "随机宝物礼包",
            Self::Premium => "精品宝物礼包",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Premium => "premium",
        }
    }
}

/// User selection for which treasure pack types to open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreasurePackTarget {
    Both,
    RandomOnly,
    PremiumOnly,
}

impl TreasurePackTarget {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "random" | "random_only" => Self::RandomOnly,
            "premium" | "premium_only" => Self::PremiumOnly,
            _ => Self::Both,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::RandomOnly => "random_only",
            Self::PremiumOnly => "premium_only",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Both => "全部宝物礼包（随机 + 精品）",
            Self::RandomOnly => "仅随机宝物礼包",
            Self::PremiumOnly => "仅精品宝物礼包",
        }
    }

    pub fn kinds(self) -> &'static [TreasurePackKind] {
        match self {
            Self::Both => &[TreasurePackKind::Random, TreasurePackKind::Premium],
            Self::RandomOnly => &[TreasurePackKind::Random],
            Self::PremiumOnly => &[TreasurePackKind::Premium],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TreasurePackCellMatch {
    pub kind: TreasurePackKind,
    pub row: usize,
    pub col: usize,
    pub cell_xy: (f64, f64),
    pub score: f64,
}

/// Scan the 6×6 grid of an open `我的背包 -> 其他` tab for `随机宝物礼包` and/or `精品宝物礼包`.
/// Matches strictly inside each occupied cell excluding the bottom-right quantity number.
pub fn find_treasure_pack_cells(
    frame: &RgbFrame,
    target: TreasurePackTarget,
) -> Vec<TreasurePackCellMatch> {
    let want_random = matches!(target, TreasurePackTarget::Both | TreasurePackTarget::RandomOnly);
    let want_premium = matches!(
        target,
        TreasurePackTarget::Both | TreasurePackTarget::PremiumOnly
    );

    let tpl_random = if want_random {
        load_template_arc(TPL_SLOT_PACK_RANDOM)
    } else {
        None
    };
    let tpl_premium = if want_premium {
        load_template_arc(TPL_SLOT_PACK_PREMIUM)
    } else {
        None
    };

    let mut matches = Vec::new();
    for (row, &ry) in BAG_GRID_ROWS.iter().enumerate() {
        for (col, &rx) in BAG_GRID_COLS.iter().enumerate() {
            if !is_cell_occupied(frame, rx, ry) {
                continue;
            }
            let cell_roi = [
                (rx - 0.030).max(0.0),
                (ry - 0.048).max(0.0),
                (rx + 0.030).min(1.0),
                (ry + 0.038).min(1.0),
            ];

            let mut best: Option<(TreasurePackKind, f64)> = None;
            if let Some(ref tpl) = tpl_random {
                if let Some((_, _, sc)) = match_template_ncc(frame, tpl, Some(cell_roi), 1080) {
                    if sc >= 0.76 && cell_has_warm_red_gold_jar(frame, rx, ry) {
                        best = Some((TreasurePackKind::Random, sc));
                    }
                }
            }
            if let Some(ref tpl) = tpl_premium {
                if let Some((_, _, sc)) = match_template_ncc(frame, tpl, Some(cell_roi), 1080) {
                    if sc >= 0.70
                        && cell_has_blue_gold_jar(frame, rx, ry)
                        && best.is_none_or(|(_, bs)| sc > bs)
                    {
                        best = Some((TreasurePackKind::Premium, sc));
                    }
                }
            }

            if let Some((kind, score)) = best {
                matches.push(TreasurePackCellMatch {
                    kind,
                    row,
                    col,
                    cell_xy: (rx, ry),
                    score,
                });
            }
        }
    }

    matches.sort_by(|a, b| b.score.total_cmp(&a.score));
    matches
}

fn cell_has_warm_red_gold_jar(frame: &RgbFrame, rx: f64, ry: f64) -> bool {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 120 || h < 80 || frame.data.len() < w * h * 3 {
        return true;
    }
    let x1 = (((rx - 0.020).max(0.0)) * w as f64) as usize;
    let x2 = (((rx + 0.020).min(1.0)) * w as f64) as usize;
    let y1 = (((ry - 0.032).max(0.0)) * h as f64) as usize;
    let y2 = (((ry + 0.020).min(1.0)) * h as f64) as usize;
    let mut red_gold = 0usize;
    let mut tot = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let idx = (y * w + x) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            tot += 1;
            if r > 165 && (r - b) > 95 && g < 220 {
                red_gold += 1;
            }
        }
    }
    (red_gold as f64 / tot.max(1) as f64) >= 0.22
}

fn cell_has_blue_gold_jar(frame: &RgbFrame, rx: f64, ry: f64) -> bool {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 120 || h < 80 || frame.data.len() < w * h * 3 {
        return true;
    }
    let x1 = (((rx - 0.020).max(0.0)) * w as f64) as usize;
    let x2 = (((rx + 0.020).min(1.0)) * w as f64) as usize;
    let y1 = (((ry - 0.032).max(0.0)) * h as f64) as usize;
    let y2 = (((ry + 0.020).min(1.0)) * h as f64) as usize;
    let mut blue_cyan = 0usize;
    let mut gold = 0usize;
    let mut tot = 0usize;
    for y in y1..y2 {
        for x in x1..x2 {
            let idx = (y * w + x) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            tot += 1;
            if b > 165 && g > 95 && (b - r) > 45 {
                blue_cyan += 1;
            } else if r > 185 && g > 140 && b < 95 && (r - b) > 90 {
                gold += 1;
            }
        }
    }
    let bf = blue_cyan as f64 / tot.max(1) as f64;
    let gf = gold as f64 / tot.max(1) as f64;
    bf >= 0.14 && gf >= 0.08
}

/// Verify that the currently open backpack item tooltip belongs to the expected treasure pack kind
/// (`随机宝物礼包` or `精品宝物礼包`) AND locate its `使用` action button (strictly rejecting `购买`).
pub fn verify_pack_tooltip_and_use_button(
    frame: &RgbFrame,
    expected: TreasurePackKind,
) -> Option<(f64, f64)> {
    let tpl_suffix = load_template_arc(TPL_TITLE_PACK_SUFFIX)?;
    let suffix_match =
        match_template_ncc(frame, &tpl_suffix, Some([0.16, 0.15, 0.90, 0.80]), 1080)?;
    if suffix_match.2 < 0.72 {
        return None;
    }

    // `随机宝物礼包` shares the exact same title row as `宝物礼包` (`suffix_match`), so anchor
    // the full-title check tightly around `suffix_match` (~50x smaller ROI than rescanning the screen).
    let rand_roi = [
        (suffix_match.0 - 0.14).max(0.05),
        (suffix_match.1 - 0.045).max(0.05),
        (suffix_match.0 + 0.08).min(0.98),
        (suffix_match.1 + 0.045).min(0.95),
    ];
    let rand_score = load_template_arc(TPL_TITLE_PACK_RANDOM)
        .and_then(|tpl| match_template_ncc(frame, &tpl, Some(rand_roi), 1080))
        .map(|(_, _, sc)| sc)
        .unwrap_or(0.0);

    match expected {
        TreasurePackKind::Random => {
            if rand_score < 0.74 {
                return None;
            }
        }
        TreasurePackKind::Premium => {
            if rand_score >= 0.70 {
                return None;
            }
        }
    }

    // Locate `使用` strictly below the verified title row (`btn_tooltip_use` scores ~0.53 on `购买`, ~1.00 on `使用`).
    let tpl_use = load_template_arc(TPL_BTN_TOOLTIP_USE)?;
    let y_lo = (suffix_match.1 + 0.10).min(0.88);
    let y_hi = (suffix_match.1 + 0.45).min(0.98);
    let x_lo = (suffix_match.0 - 0.14).max(0.04);
    let x_hi = (suffix_match.0 + 0.14).min(0.98);
    let (ux, uy, sc) = match_template_ncc(frame, &tpl_use, Some([x_lo, y_lo, x_hi, y_hi]), 1080)?;
    if sc >= 0.76 {
        Some((ux, uy))
    } else {
        None
    }
}

/// Detected state of the centered Treasure Pack rolling opener modal (`随机宝物礼包` / `精品宝物礼包`).
#[derive(Debug, Clone, PartialEq)]
pub struct PackOpenModalState {
    pub open_btn_xy: (f64, f64),
    pub remaining: Option<u32>,
    pub close_x_xy: (f64, f64),
}

/// Detect the centered Treasure Pack opener modal (`开启` + `宝物礼包` title + bottom count bar).
pub fn detect_pack_open_modal(frame: &RgbFrame) -> Option<PackOpenModalState> {
    let tpl_open = load_template_arc(TPL_BTN_PACK_OPEN)?;
    let (ox, oy, sc_open) =
        match_template_ncc(frame, &tpl_open, Some([0.42, 0.54, 0.58, 0.68]), 1080)?;
    if sc_open < 0.76 {
        return None;
    }

    let hdr_ok = load_template_arc(TPL_HDR_PACK_MODAL_SUFFIX).is_some_and(|tpl| {
        match_template_ncc(frame, &tpl, Some([0.38, 0.25, 0.56, 0.33]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.72)
    });
    if !hdr_ok {
        return None;
    }

    let remaining = read_hud_white_integer(frame, PACK_MODAL_COUNT_ROI);
    Some(PackOpenModalState {
        open_btn_xy: (ox, oy),
        remaining,
        close_x_xy: PACK_MODAL_CLOSE_X_XY,
    })
}

/// Detect the `礼包奖励` confirmation popup after clicking `开启`, returning the `确 定` button `(rx, ry)`.
pub fn detect_pack_reward_popup(frame: &RgbFrame) -> Option<(f64, f64)> {
    let hdr_ok = load_template_arc(TPL_HDR_PACK_REWARD).is_some_and(|tpl| {
        match_template_ncc(frame, &tpl, Some([0.33, 0.29, 0.48, 0.37]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.74)
    });
    if !hdr_ok {
        return None;
    }
    if let Some(tpl_ok) = load_template_arc(TPL_BTN_DARK_CONFIRM) {
        if let Some((rx, ry, sc)) =
            match_template_ncc(frame, &tpl_ok, Some([0.42, 0.58, 0.58, 0.73]), 1080)
        {
            if sc >= 0.74 {
                return Some((rx, ry));
            }
        }
    }
    Some(PACK_REWARD_CONFIRM_FALLBACK_XY)
}
