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

/// Detected active self DEBUFF status fused from the crimson-bordered status strip (`S1..S7`),
/// the bottom power-bar cap barrier, and bottom-right skill/flight HUD dimming states.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SelfDebuffState {
    pub active_red_count: usize,
    /// Active power bar ceiling (e.g. `Some(50.0)` under `力度制约50` — exceeding bounces back!).
    pub power_cap: Option<f64>,
    /// Power bar bar speed randomized/uncontrolled (`力度失控`, e.g. `质子加速炮` ult).
    pub power_uncontrolled: bool,
    /// Rooted / cannot walk or fly (`根须缠绕`, e.g. `神圣树精/丛林魔藤`).
    pub rooted: bool,
    /// Flight skill disabled or on cooldown (`飞行冷却` / `禁飞`).
    pub flight_blocked: bool,
    /// Normal combat skill slots (`46% / +2 / ×3`) sealed or weakened (`封印技能` / `虚弱`).
    pub skills_sealed: bool,
    /// Pickup battle props sealed (`封道具`).
    pub props_sealed: bool,
    /// Accuracy/aim scatter debuff (`致盲/偏靶`).
    pub accuracy_debuff: bool,
    /// Attack power debuff (`降攻/破攻`, e.g. `爱丽丝守护`).
    pub atk_down: bool,
    /// Ultimate/rage sealed (`封怒`).
    pub ult_sealed: bool,
    /// Damage-over-time active (`灼烧` / `中毒`).
    pub burn_or_poison: bool,
    /// Human-readable Chinese tag list for logs & telemetry.
    pub tags: Vec<String>,
}

impl SelfDebuffState {
    pub fn has_tactical_debuff(&self) -> bool {
        self.power_cap.is_some()
            || self.power_uncontrolled
            || self.rooted
            || self.skills_sealed
            || self.props_sealed
            || self.accuracy_debuff
            || self.atk_down
            || self.ult_sealed
            || self.burn_or_poison
            || self.active_red_count > 0
    }

    pub fn summary(&self) -> String {
        if self.tags.is_empty() {
            String::new()
        } else {
            self.tags.join(" / ")
        }
    }

    fn push_tag(&mut self, tag: &str) {
        if !self.tags.iter().any(|t| t == tag) {
            self.tags.push(tag.to_string());
        }
    }
}

/// Scan the active self DEBUFF status strip (`S1..S7`, right-to-left next to Pet/Treasure),
/// the bottom power-bar `50`-cap barrier, and skill/flight dimming states.
pub fn detect_self_debuffs(frame: &RgbFrame) -> SelfDebuffState {
    let mut st = SelfDebuffState::default();
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 420 || frame.data.len() < h * w * 3 {
        return st;
    }

    // 1. Direct power-bar 50-cap detection (highest precision & recall)
    if let Some(cap) = crate::power_bar::detect_power_bar_cap(frame) {
        st.power_cap = Some(cap);
        st.push_tag("力度制约50");
    }

    // 2. Scan status strip S1..S7 (extending right-to-left left of Pet slot x≈0.855..0.901)
    let y1 = (h as f64 * 0.625).round() as usize;
    let y2 = ((h as f64 * 0.699).round() as usize).min(h);
    let bh = y2.saturating_sub(y1);
    if bh >= 16 {
        let rim_t = ((bh as f64 * 0.065).round() as usize).clamp(2, 4);
        let mut empty_streak = 0usize;
        for idx in 0..7usize {
            let fx1 = 0.8110 - idx as f64 * 0.0452;
            let fx2 = 0.8505 - idx as f64 * 0.0452;
            if fx1 < 0.48 {
                break;
            }
            let x1 = (w as f64 * fx1).round() as usize;
            let x2 = ((w as f64 * fx2).round() as usize).min(w);
            let bw = x2.saturating_sub(x1);
            if bw < 16 {
                break;
            }

            let edge_red_frac = |ry0: usize, ry1: usize, rx0: usize, rx1: usize| -> (f64, f64) {
                let mut r_cnt = 0usize;
                let mut bdr_cnt = 0usize;
                let mut tot = 0usize;
                for fy in ry0..ry1 {
                    for fx in rx0..rx1 {
                        let p = (fy * w + fx) * 3;
                        let r = frame.data[p] as i16;
                        let g = frame.data[p + 1] as i16;
                        let b = frame.data[p + 2] as i16;
                        tot += 1;
                        if r > 125 && (r - g) > 35 && (r - b) > 25 && g < 138 {
                            r_cnt += 1;
                            bdr_cnt += 1;
                        } else if (r > 160 && g > 120 && b < 95)
                            || (b > 135 && g > 105 && r < 95)
                            || (g > 130 && r < 105 && b < 105)
                        {
                            // Gold / blue / green BUFF icon border
                            bdr_cnt += 1;
                        }
                    }
                }
                let denom = tot.max(1) as f64;
                (r_cnt as f64 / denom, bdr_cnt as f64 / denom)
            };

            let (tr, tb) = edge_red_frac(y1, y1 + rim_t, x1, x2);
            let (br, bb) = edge_red_frac(y2 - rim_t, y2, x1, x2);
            let (lr, lb) = edge_red_frac(y1, y2, x1, x1 + rim_t);
            let (rr, rb) = edge_red_frac(y1, y2, x2 - rim_t, x2);

            let min_red_edge = tr.min(br).min(lr).min(rr);
            let mean_red_edge = 0.25 * (tr + br + lr + rr);
            let min_any_bdr = tb.min(bb).min(lb).min(rb);
            let is_red_box = min_red_edge >= 0.24 && mean_red_edge >= 0.34;
            let is_any_box = is_red_box || min_any_bdr >= 0.28;

            if !is_any_box {
                empty_streak += 1;
                if empty_streak >= 2 {
                    break;
                }
                continue;
            }
            empty_streak = 0;
            if !is_red_box {
                continue;
            }

            st.active_red_count += 1;

            // Extract color distribution from interior patch (skipping border)
            let pad_y = ((bh as f64 * 0.14).round() as usize).max(3);
            let pad_x = ((bw as f64 * 0.14).round() as usize).max(3);
            let iy1 = y1 + pad_y;
            let iy2 = y2.saturating_sub(pad_y);
            let ix1 = x1 + pad_x;
            let ix2 = x2.saturating_sub(pad_x);
            if iy2 <= iy1 + 4 || ix2 <= ix1 + 4 {
                continue;
            }

            let mut grn = 0usize;
            let mut cyn = 0usize;
            let mut blu = 0usize;
            let mut prp = 0usize;
            let mut pnk = 0usize;
            let mut gld = 0usize;
            let mut org = 0usize;
            let mut red = 0usize;
            let mut wht = 0usize;
            let mut drk = 0usize;
            let mut tot = 0usize;

            for fy in iy1..iy2 {
                for fx in ix1..ix2 {
                    let p = (fy * w + fx) * 3;
                    let r = frame.data[p] as i16;
                    let g = frame.data[p + 1] as i16;
                    let b = frame.data[p + 2] as i16;
                    tot += 1;
                    if g > 105 && (g - r) > 22 && (g - b) > 18 {
                        grn += 1;
                    }
                    if b > 135 && g > 130 && (b - r) > 35 {
                        cyn += 1;
                    }
                    if b > 130 && (b - r) > 40 && g < 145 {
                        blu += 1;
                    }
                    if r > 100 && b > 135 && (b - g) > 45 && r < 215 {
                        prp += 1;
                    }
                    if r > 195 && b > 160 && (r - g) > 40 && (b - g) > 25 {
                        pnk += 1;
                    }
                    if r > 165 && g > 115 && b < 85 && (r - b) > 80 {
                        gld += 1;
                    }
                    if r > 185 && g > 65 && g < 150 && b < 75 && (r - b) > 115 {
                        org += 1;
                    }
                    if r > 145 && g < 70 && b < 70 && (r - g) > 80 {
                        red += 1;
                    }
                    if r > 195 && g > 195 && b > 195 {
                        wht += 1;
                    }
                    if r < 65 && g < 65 && b < 65 {
                        drk += 1;
                    }
                }
            }
            let d = tot.max(1) as f64;
            let f_grn = grn as f64 / d;
            let f_cyn = cyn as f64 / d;
            let f_blu = blu as f64 / d;
            let f_prp = prp as f64 / d;
            let f_pnk = pnk as f64 / d;
            let f_gld = gld as f64 / d;
            let f_org = org as f64 / d;
            let f_red = red as f64 / d;
            let f_wht = wht as f64 / d;
            let f_drk = drk as f64 / d;

            if (0.05..0.16).contains(&f_grn) && f_drk >= 0.068 {
                st.rooted = true;
                st.flight_blocked = true;
                st.push_tag("根须缠绕");
            } else if f_grn >= 0.15 && f_drk < 0.068 {
                st.burn_or_poison = true;
                st.push_tag("中毒");
            } else if f_cyn >= 0.11 && (f_gld + f_org + f_red) >= 0.055 && f_drk >= 0.028 {
                if st.power_cap.is_none() {
                    st.power_cap = Some(50.0);
                    st.push_tag("力度制约50");
                }
            } else if f_pnk >= 0.10 && (f_org + f_gld) >= 0.08 && f_cyn < 0.03 {
                st.power_uncontrolled = true;
                st.push_tag("力度失控");
            } else if f_cyn >= 0.14 && f_pnk >= 0.09 && f_wht >= 0.09 {
                st.flight_blocked = true;
                st.push_tag("禁飞/封宠");
            } else if f_prp >= 0.12 && f_pnk >= 0.09 && f_cyn < 0.03 && f_org < 0.03 {
                st.skills_sealed = true;
                st.push_tag("封印技能");
            } else if f_prp >= 0.12 && f_org >= 0.09 && f_cyn < 0.03 {
                st.skills_sealed = true;
                st.push_tag("虚弱");
            } else if f_cyn >= 0.25 && f_blu >= 0.10 && f_pnk < 0.04 {
                st.ult_sealed = true;
                st.push_tag("封怒");
            } else if f_cyn >= 0.07
                && f_prp < 0.03
                && f_pnk < 0.03
                && f_org < 0.02
                && f_gld < 0.02
                && f_wht >= 0.02
            {
                st.flight_blocked = true;
                st.push_tag("飞行冷却");
            } else if f_red >= 0.17 && f_org >= 0.035 && f_drk < 0.03 && f_prp < 0.03 && f_cyn < 0.03
            {
                st.burn_or_poison = true;
                st.push_tag("灼烧");
            } else if f_red >= 0.08
                && f_org >= 0.03
                && f_gld >= 0.02
                && f_drk >= 0.03
                && f_prp < 0.03
                && f_cyn < 0.03
                && f_grn < 0.02
            {
                st.accuracy_debuff = true;
                st.push_tag("致盲偏靶");
            } else if f_gld >= 0.028
                && f_drk >= 0.038
                && f_grn < 0.02
                && f_cyn < 0.02
                && f_prp < 0.02
                && f_pnk < 0.02
                && f_org < 0.02
            {
                st.props_sealed = true;
                st.push_tag("封道具");
            } else if f_grn < 0.02
                && f_cyn < 0.02
                && f_blu < 0.02
                && f_prp < 0.02
                && f_pnk < 0.02
                && f_red < 0.05
                && f_drk < 0.03
            {
                st.atk_down = true;
                st.push_tag("降攻");
            }
        }
    }

    // 3. Direct HUD slot dimming cross-check when red DEBUFFs are active
    if st.active_red_count > 0 {
        if !detect_flight_skill_ready(frame).0 {
            st.flight_blocked = true;
        }
        let slots = classify_skill_bar_slots(frame);
        let combat_slots: Vec<_> = slots
            .iter()
            .filter(|s| s.index < 3 && s.kind != "empty")
            .collect();
        if combat_slots.len() >= 2 && combat_slots.iter().all(|s| !s.available) {
            st.skills_sealed = true;
            st.push_tag("技能栏封禁");
        }
    }

    st
}

/// Search pickup battle-prop slots (`3..6`) for an available Tracking Prop (`跟踪弹`)
/// to counter an invisible enemy (official TNT mechanic: Tracking Prop directly locks onto stealthed foes).
pub fn find_tracking_prop_slot(
    frame: &RgbFrame,
    slots: &[SkillSlotState],
) -> Option<SkillSlotState> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 420 || frame.data.len() < h * w * 3 {
        return None;
    }
    let rx = ((0.019 * w as f64).round() as isize).max(8);
    let ry = ((0.032 * h as f64).round() as isize).max(8);

    let mut best: Option<(f64, SkillSlotState)> = None;
    for sl in slots.iter().filter(|s| s.index >= 3 && s.available && s.kind != "empty") {
        let cx = (sl.xy.0 * w as f64).round() as isize;
        let cy = (sl.xy.1 * h as f64).round() as isize;
        let y1 = (cy - ry).max(0) as usize;
        let y2 = (cy + ry + 1).min(h as isize) as usize;
        let x1 = (cx - rx).max(0) as usize;
        let x2 = (cx + rx + 1).min(w as isize) as usize;
        if y2 <= y1 || x2 <= x1 {
            continue;
        }
        let tot = ((y2 - y1) * (x2 - x1)) as f64;
        let mut target_red = 0usize;
        let mut radar_cyan = 0usize;
        let mut heal_green = 0usize;
        for fy in y1..y2 {
            for fx in x1..x2 {
                let p = (fy * w + fx) * 3;
                let r = frame.data[p] as i16;
                let g = frame.data[p + 1] as i16;
                let b = frame.data[p + 2] as i16;
                if r > 180 && g < 105 && b < 95 && (r - b) > 95 {
                    target_red += 1;
                }
                if b > 140 && g > 140 && r < 110 && (b - r) > 45 {
                    radar_cyan += 1;
                }
                if g > 135 && (g - r) > 35 && (g - b) > 30 {
                    heal_green += 1;
                }
            }
        }
        let red_f = target_red as f64 / tot;
        let cyan_f = radar_cyan as f64 / tot;
        let grn_f = heal_green as f64 / tot;
        // Tracking missile icon combines red/orange warhead/crosshair with cyan/metallic body,
        // distinct from green healing kits or pure-blue ice/stealth bubbles.
        if red_f >= 0.08 && cyan_f >= 0.04 && grn_f < 0.06 {
            let sc = red_f * 2.0 + cyan_f;
            if best.as_ref().is_none_or(|b| sc > b.0) {
                best = Some((sc, sl.clone()));
            }
        }
    }
    best.map(|(_, s)| s)
}
