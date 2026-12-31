//! Battle HUD visual detectors: Ultimate Rage glow, 6-slot skill bar classifier
//! (including upgraded `46%+` crimson-arrow detection and slots 3–5 pickup isolation),
//! TNT Flight Skill readiness, and in-world stamina bar ratio.

use serde::{Deserialize, Serialize};
use tnt_platform::frame::RgbFrame;
use tnt_vision::{percentile_f32, InWorldHpBar};

use crate::{BTN_FLIGHT_SKILL, SKILL_SLOT_XYS};

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Visual classification of one of the 6 bottom battle item slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillSlotState {
    pub index: usize,
    pub xy: (f64, f64),
    /// `"damage_boost" | "extra_shots" | "trident" | "other" | "empty"`
    pub kind: String,
    pub available: bool,
    pub brightness: f64,
}

/// Detect whether the Ultimate (`必杀技`) button at `(0.785, 0.785)` is glowing with full-Rage fire.
pub fn detect_ultimate_ready(frame: &RgbFrame) -> (bool, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 160 || w < 240 || frame.data.len() < h * w * 3 {
        return (false, 0.0);
    }
    let y1 = (0.732 * h as f64) as usize;
    let y2 = ((0.838 * h as f64) as usize).min(h);
    let x1 = (0.750 * w as f64) as usize;
    let x2 = ((0.820 * w as f64) as usize).min(w);
    if y2 <= y1 || x2 <= x1 {
        return (false, 0.0);
    }
    let mut glow_cnt = 0usize;
    let tot = (y2 - y1) * (x2 - x1);
    for fy in y1..y2 {
        for fx in x1..x2 {
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            if r > 210 && g > 125 && (r - b) > 95 {
                glow_cnt += 1;
            }
        }
    }
    let fire_glow = glow_cnt as f64 / tot as f64;
    (fire_glow >= 0.14, round_n(fire_glow, 4))
}

/// Classify the 6 bottom prop slots into core stamina attack props (`damage_boost`, `extra_shots`, `trident`),
/// battlefield pickup/consumable props (`other`), or `empty`.
pub fn classify_skill_bar_slots(frame: &RgbFrame) -> Vec<SkillSlotState> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    let mut out = Vec::with_capacity(6);
    if h < 40 || w < 60 || frame.data.len() < h * w * 3 {
        for (i, &xy) in SKILL_SLOT_XYS.iter().enumerate() {
            out.push(SkillSlotState {
                index: i,
                xy,
                kind: "empty".to_string(),
                available: false,
                brightness: 0.0,
            });
        }
        return out;
    }

    for (idx, &(sx, sy)) in SKILL_SLOT_XYS.iter().enumerate() {
        let x1 = (((sx - 0.020) * w as f64).round().max(0.0) as usize).min(w);
        let x2 = (((sx + 0.020) * w as f64).round().max(0.0) as usize).min(w);
        let y1 = (((sy - 0.028) * h as f64).round().max(0.0) as usize).min(h);
        let y2 = (((sy + 0.028) * h as f64).round().max(0.0) as usize).min(h);
        let ph = y2.saturating_sub(y1);
        let pw = x2.saturating_sub(x1);
        if ph == 0 || pw == 0 {
            out.push(SkillSlotState {
                index: idx,
                xy: (sx, sy),
                kind: "empty".to_string(),
                available: false,
                brightness: 0.0,
            });
            continue;
        }

        let n_px = ph * pw;
        let mut max_cs = Vec::with_capacity(n_px);
        let mut chromas = Vec::with_capacity(n_px);
        let mut rgb_sum = 0.0f64;
        let mut rgb_sq = 0.0f64;

        let mut true_crim_cnt = 0usize;
        let mut up_crim_cnt = 0usize;
        let mut dim_rc_cnt = 0usize;
        let mut up_dim_rc_cnt = 0usize;
        let mut gold_cnt = 0usize;
        let mut blue_cnt = 0usize;

        let half_ph = (ph / 2).max(1);
        let up_px = half_ph * pw;

        for row in 0..ph {
            let fy = y1 + row;
            for col in 0..pw {
                let fx = x1 + col;
                let p = (fy * w + fx) * 3;
                let r = frame.data[p] as i16;
                let g = frame.data[p + 1] as i16;
                let b = frame.data[p + 2] as i16;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                max_cs.push(mx as f32);
                chromas.push((mx - mn) as f32);

                let rf = r as f64;
                let gf = g as f64;
                let bf = b as f64;
                rgb_sum += rf + gf + bf;
                rgb_sq += rf * rf + gf * gf + bf * bf;

                let is_tc = r > g + 85 && g < 80 && r > b + 40 && r > 110;
                let is_drc = r * 10 > g * 16 && r > g + 30 && r > b + 15 && r > 65;
                if is_tc {
                    true_crim_cnt += 1;
                    if row < half_ph {
                        up_crim_cnt += 1;
                    }
                }
                if is_drc {
                    dim_rc_cnt += 1;
                    if row < half_ph {
                        up_dim_rc_cnt += 1;
                    }
                }
                if r > b + 50 && g > b + 30 && g >= 75 && r > 100 {
                    gold_cnt += 1;
                }
                if b > r + 55 && g > r + 25 && b > 105 {
                    blue_cnt += 1;
                }
            }
        }

        // Edge energy: mean(|diff_x|) + mean(|diff_y|) across RGB channels
        let mut diff_x_sum = 0.0f64;
        let diff_x_n = ph * pw.saturating_sub(1) * 3;
        if diff_x_n > 0 {
            for row in 0..ph {
                let fy = y1 + row;
                for col in 0..(pw - 1) {
                    let fx = x1 + col;
                    let p0 = (fy * w + fx) * 3;
                    let p1 = p0 + 3;
                    for c in 0..3 {
                        diff_x_sum += (frame.data[p1 + c] as f64 - frame.data[p0 + c] as f64).abs();
                    }
                }
            }
        }
        let mut diff_y_sum = 0.0f64;
        let diff_y_n = ph.saturating_sub(1) * pw * 3;
        if diff_y_n > 0 {
            for row in 0..(ph - 1) {
                let fy0 = y1 + row;
                let fy1 = fy0 + 1;
                for col in 0..pw {
                    let fx = x1 + col;
                    let p0 = (fy0 * w + fx) * 3;
                    let p1 = (fy1 * w + fx) * 3;
                    for c in 0..3 {
                        diff_y_sum += (frame.data[p1 + c] as f64 - frame.data[p0 + c] as f64).abs();
                    }
                }
            }
        }
        let edge_energy = if diff_x_n > 0 {
            diff_x_sum / diff_x_n as f64
        } else {
            0.0
        } + if diff_y_n > 0 {
            diff_y_sum / diff_y_n as f64
        } else {
            0.0
        };

        let n_vals = (n_px * 3) as f64;
        let mean_v = rgb_sum / n_vals;
        let std_val = ((rgb_sq / n_vals) - mean_v * mean_v).max(0.0).sqrt();

        let p90_max = percentile_f32(&max_cs, 90.0) as f64;
        let p85_chroma = percentile_f32(&chromas, 85.0) as f64;
        let p90_chroma = percentile_f32(&chromas, 90.0) as f64;

        if edge_energy < 11.5 || std_val < 16.0 {
            out.push(SkillSlotState {
                index: idx,
                xy: (sx, sy),
                kind: "empty".to_string(),
                available: false,
                brightness: p90_max,
            });
            continue;
        }

        let available = p90_max >= 218.0 && p90_chroma >= 160.0;

        // Slots 3..5 strictly hold battlefield pickup/consumable items (never core stamina attack combos)
        if idx >= 3 {
            out.push(SkillSlotState {
                index: idx,
                xy: (sx, sy),
                kind: "other".to_string(),
                available,
                brightness: round_n(p90_max, 1),
            });
            continue;
        }

        let true_crimson = true_crim_cnt as f64 / n_px as f64;
        let up_crimson = up_crim_cnt as f64 / up_px as f64;
        let dim_rc = dim_rc_cnt as f64 / n_px as f64;
        let up_dim_rc = up_dim_rc_cnt as f64 / up_px as f64;
        let gold_amber = gold_cnt as f64 / n_px as f64;
        let blue_trident = blue_cnt as f64 / n_px as f64;

        let kind = if true_crimson >= 0.13
            || up_crimson >= 0.20
            || (!available && dim_rc >= 0.095 && up_dim_rc >= 0.14)
        {
            "damage_boost"
        } else if (blue_trident >= 0.45 || (blue_trident >= 0.14 && idx == 2))
            && true_crimson < 0.05
            && gold_amber < 0.08
        {
            "trident"
        } else if gold_amber >= 0.12 && true_crimson < 0.12 && up_crimson < 0.18 {
            "extra_shots"
        } else if true_crimson >= 0.06 && true_crimson >= gold_amber {
            "damage_boost"
        } else if gold_amber >= 0.08 {
            "extra_shots"
        } else if idx == 0 && p85_chroma >= 35.0 {
            "damage_boost"
        } else if idx == 1 && p85_chroma >= 35.0 {
            "extra_shots"
        } else if idx == 2 && p85_chroma >= 35.0 {
            "trident"
        } else if std_val >= 28.0 && p85_chroma >= 55.0 {
            "other"
        } else {
            out.push(SkillSlotState {
                index: idx,
                xy: (sx, sy),
                kind: "empty".to_string(),
                available: false,
                brightness: p90_max,
            });
            continue;
        };

        out.push(SkillSlotState {
            index: idx,
            xy: (sx, sy),
            kind: kind.to_string(),
            available,
            brightness: round_n(p90_max, 1),
        });
    }

    out
}

/// Detect whether the bottom-right TNT Flight Skill button `(0.785, 0.905)` is lit & usable.
pub fn detect_flight_skill_ready(frame: &RgbFrame) -> (bool, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 160 || frame.data.len() < h * w * 3 {
        return (false, 0.0);
    }
    let cx = (BTN_FLIGHT_SKILL.0 * w as f64).round() as isize;
    let cy = (BTN_FLIGHT_SKILL.1 * h as f64).round() as isize;
    let r = ((0.022 * w as f64).round() as isize).max(10);
    let y1 = (cy - r).max(0) as usize;
    let y2 = (cy + r + 1).min(h as isize) as usize;
    let x1 = (cx - r).max(0) as usize;
    let x2 = (cx + r + 1).min(w as isize) as usize;
    if y2 <= y1 || x2 <= x1 {
        return (false, 0.0);
    }
    let tot = (y2 - y1) * (x2 - x1);
    let mut vp = Vec::with_capacity(tot);
    let mut cyan_cnt = 0usize;
    for fy in y1..y2 {
        for fx in x1..x2 {
            let p = (fy * w + fx) * 3;
            let rv = frame.data[p] as f32;
            let gv = frame.data[p + 1] as f32;
            let bv = frame.data[p + 2] as f32;
            vp.push(rv.max(gv).max(bv));
            if bv > 175.0 && gv > 155.0 {
                cyan_cnt += 1;
            }
        }
    }
    let v_p90 = percentile_f32(&vp, 90.0) as f64;
    let cyan_hi = cyan_cnt as f64 / tot as f64;
    let ready = cyan_hi >= 0.085 && v_p90 >= 188.0;
    (ready, round_n(cyan_hi, 3))
}

/// Read our character's thin green Stamina Bar (`体力条`, `0.0..1.0`) right beneath their in-world HP bar.
pub fn read_inworld_stamina_ratio(frame: &RgbFrame, iw_self: Option<&InWorldHpBar>) -> Option<f64> {
    let iw = iw_self?;
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 160 || w < 240 || frame.data.len() < h * w * 3 {
        return None;
    }
    let x1 = (((iw.bar_rx - 0.048) * w as f64).round().max(0.0) as usize).min(w);
    let x2 = (((iw.bar_rx + 0.048) * w as f64).round().max(0.0) as usize).min(w);
    let y1 = (((iw.bar_ry + 0.009) * h as f64).round().max(0.0) as usize).min(h);
    let y2 = (((iw.bar_ry + 0.024) * h as f64).round().max(0.0) as usize).min(h);
    let bw = x2.saturating_sub(x1);
    let bh = y2.saturating_sub(y1);
    if bw < 20 || bh < 3 {
        return None;
    }

    let mut valid_cols = 0usize;
    let mut grn_cols = 0usize;
    for col in 0..bw {
        let fx = x1 + col;
        let mut any_grn = false;
        let mut any_dark = false;
        for row in 0..bh {
            let fy = y1 + row;
            let p = (fy * w + fx) * 3;
            let r = frame.data[p] as i16;
            let g = frame.data[p + 1] as i16;
            let b = frame.data[p + 2] as i16;
            if g > 82 && (g - r) > 25 && (g - b) > 20 {
                any_grn = true;
            }
            if r < 52 && g < 58 && b < 52 {
                any_dark = true;
            }
        }
        if any_grn || any_dark {
            valid_cols += 1;
        }
        if any_grn {
            grn_cols += 1;
        }
    }

    if (valid_cols as f64 / bw as f64) < 0.45 {
        return None;
    }
    if grn_cols == 0 {
        return Some(0.0);
    }
    Some(round_n(
        (grn_cols as f64 / valid_cols.max(1) as f64).clamp(0.0, 1.0),
        3,
    ))
}
