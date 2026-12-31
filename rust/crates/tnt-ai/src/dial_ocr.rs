//! Bottom-left Angle Dial reader: 12×8 area-pooled center-digit OCR (`-45..150`)
//! and ray-first + >90° disambiguation + continuous 360° red reachable-angle sector extraction.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use tnt_platform::frame::RgbFrame;
use tnt_vision::{connected_components, dilate_sep, median_f64, Mask2D};

use crate::DIAL_CENTER_XY;

/// Live reading from the bottom-left circular Angle Dial.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AngleDialState {
    pub facing: Option<String>,
    pub angle_deg: Option<f64>,
    pub sector_min_deg: Option<f64>,
    pub sector_max_deg: Option<f64>,
    pub confidence: f64,
}

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

const DIAL_DIGIT_TEMPLATES: [(char, f64, [&str; 12]); 10] = [
    (
        '0',
        0.70,
        [
            "########", "##....##", "##....##", "##....##", "##....##", "##....##", "##....##",
            "##....##", "##....##", "##....##", "##....##", "########",
        ],
    ),
    (
        '1',
        0.32,
        [
            "########", "...#####", "...#####", "...#####", "...#####", "...#####", "...#####",
            "...#####", "...#####", "...#####", "...#####", "....####",
        ],
    ),
    (
        '2',
        0.79,
        [
            "########", "##....##", "......##", "......##", "......##", "########", "##......",
            "##......", "##......", "##......", "##....##", "########",
        ],
    ),
    (
        '3',
        0.87,
        [
            "########", "##....##", "......##", "......##", "......##", "..######", "......##",
            "......##", "......##", "......##", "##....##", "########",
        ],
    ),
    (
        '4',
        0.78,
        [
            "##....##", "##....##", "##....##", "##....##", "##....##", "########", "########",
            "......##", "......##", "......##", "......##", "......##",
        ],
    ),
    (
        '5',
        0.79,
        [
            "######..", "##......", "##......", "##......", "##......", "########", ".....###",
            "......##", "......##", "......##", "##....##", "########",
        ],
    ),
    (
        '6',
        0.79,
        [
            "######..", "##......", "##......", "##......", "##......", "########", "##....##",
            "##....##", "##....##", "##....##", "##....##", "########",
        ],
    ),
    (
        '7',
        0.81,
        [
            "########", ".....###", ".....###", "....###.", "....###.", "....##..", "...##...",
            "...##...", "..###...", "..##....", ".###....", ".##.....",
        ],
    ),
    (
        '8',
        0.80,
        [
            ".######.", ".##..##.", ".##...#.", ".##..##.", ".##..##.", "########", "##....##",
            "##....##", "##....##", "##....##", "##....##", "########",
        ],
    ),
    (
        '9',
        0.79,
        [
            "########", "##....##", "##....##", "##....##", "##....##", "########", ".....###",
            "......##", "......##", "......##", "##....##", "########",
        ],
    ),
];

fn pool_digit_crop_12x8(
    mask: &Mask2D,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
) -> [[bool; 8]; 12] {
    let ch = (y2 - y1 + 1) as f64;
    let cw = (x2 - x1 + 1) as f64;
    let mut out = [[false; 8]; 12];
    for (r_i, out_row) in out.iter_mut().enumerate() {
        let ry0 = ((r_i as f64 * ch) / 12.0).round() as usize;
        let ry1 = (((r_i + 1) as f64 * ch) / 12.0)
            .round()
            .max((ry0 + 1) as f64) as usize;
        let ry1 = ry1.min(y2 - y1 + 1);
        for (c_i, out_cell) in out_row.iter_mut().enumerate() {
            let rx0 = ((c_i as f64 * cw) / 8.0).round() as usize;
            let rx1 = (((c_i + 1) as f64 * cw) / 8.0)
                .round()
                .max((rx0 + 1) as f64) as usize;
            let rx1 = rx1.min(x2 - x1 + 1);
            let mut on = 0usize;
            let mut tot = 0usize;
            for dy in ry0..ry1 {
                for dx in rx0..rx1 {
                    tot += 1;
                    if mask.get(y1 + dy, x1 + dx) {
                        on += 1;
                    }
                }
            }
            *out_cell = tot > 0 && (on as f64 / tot as f64) >= 0.36;
        }
    }
    out
}

/// OCR the crisp white-with-black-outline integer printed at the center of the Angle Dial (`-45..150`).
pub fn read_dial_center_number(frame: &RgbFrame) -> Option<i32> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 360 || frame.data.len() < h * w * 3 {
        return None;
    }

    let cx = (DIAL_CENTER_XY.0 * w as f64).round() as isize;
    let cy = (DIAL_CENTER_XY.1 * h as f64).round() as isize;
    let rx = ((0.036 * h as f64).round() as isize).max(14);
    let ry = ((0.019 * h as f64).round() as isize).max(10);
    let y0 = (cy - ry).max(0) as usize;
    let y1 = ((cy + ry).min(h as isize)) as usize;
    let x0 = (cx - rx).max(0) as usize;
    let x1 = ((cx + rx).min(w as isize)) as usize;
    let sh = y1.saturating_sub(y0);
    let sw = x1.saturating_sub(x0);
    if sh < 12 || sw < 20 {
        return None;
    }

    let mut bright = Mask2D::zeros(sh, sw);
    let mut dark = Mask2D::zeros(sh, sw);
    for y in 0..sh {
        let fy = y0 + y;
        for x in 0..sw {
            let fx = x0 + x;
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            if r > 180 && g > 180 && b > 180 && (mx - mn) < 50 {
                bright.set(y, x, true);
            }
            if r < 85 && g < 85 && b < 85 {
                dark.set(y, x, true);
            }
        }
    }

    let rad_d = ((0.005 * h as f64).round() as usize).max(3);
    let dark_dil = dilate_sep(&dark, rad_d);
    let mut glyph_px = Mask2D::zeros(sh, sw);
    for i in 0..glyph_px.data.len() {
        glyph_px.data[i] = u8::from(bright.data[i] != 0 && dark_dil.data[i] != 0);
    }

    let min_h = ((0.013 * h as f64).round() as usize).max(8);
    let max_h = ((0.028 * h as f64).round() as usize).max(16);
    let min_w = ((0.003 * h as f64).round() as usize).max(2);
    let min_area = ((0.000015 * (h * w) as f64).round() as usize).max(10);

    let min_mh = ((0.0015 * h as f64).round() as usize).max(1);
    let max_mh = ((0.006 * h as f64).round() as usize).max(5);
    let min_mw = ((0.008 * h as f64).round() as usize).max(5);
    let min_marea = ((0.000005 * (h * w) as f64).round() as usize).max(6);

    let mut digit_comps: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut minus_comps: Vec<(usize, usize, usize, usize)> = Vec::new();
    for comp in connected_components(&glyph_px) {
        let ch = comp.y2 - comp.y1 + 1;
        let cw = comp.x2 - comp.x1 + 1;
        let area = comp.xs.len();
        if ch >= min_h && ch <= max_h && cw >= min_w && area >= min_area {
            digit_comps.push((comp.x1, comp.y1, comp.x2, comp.y2));
        } else if ch >= min_mh
            && ch <= max_mh
            && cw >= min_mw
            && cw >= ch * 2
            && area >= min_marea
        {
            minus_comps.push((comp.x1, comp.y1, comp.x2, comp.y2));
        }
    }

    if digit_comps.is_empty() {
        return None;
    }
    if digit_comps.len() > 3 {
        let sub_cx = 0.5 * sw as f64;
        let sub_cy = 0.5 * sh as f64;
        digit_comps.sort_by(|a, b| {
            let da = ((a.0 + a.2) as f64 * 0.5 - sub_cx).abs()
                + 1.5 * ((a.1 + a.3) as f64 * 0.5 - sub_cy).abs();
            let db = ((b.0 + b.2) as f64 * 0.5 - sub_cx).abs()
                + 1.5 * ((b.1 + b.3) as f64 * 0.5 - sub_cy).abs();
            da.total_cmp(&db)
        });
        digit_comps.truncate(3);
    }
    digit_comps.sort_by_key(|c| c.0);

    let ycs: Vec<f64> = digit_comps
        .iter()
        .map(|c| (c.1 + c.3) as f64 * 0.5)
        .collect();
    let med_yc = median_f64(&ycs);
    let y_tol = (0.005 * h as f64).max(3.5);
    digit_comps.retain(|c| (((c.1 + c.3) as f64 * 0.5) - med_yc).abs() <= y_tol);
    if digit_comps.is_empty() || digit_comps.len() > 3 {
        return None;
    }

    let neg_tol = (0.007 * h as f64).max(5.0);
    let is_neg = minus_comps.iter().any(|mc| {
        mc.2 < digit_comps[0].0 && (((mc.1 + mc.3) as f64 * 0.5) - med_yc).abs() <= neg_tol
    });

    let mut chars = String::with_capacity(3);
    for &(cx1, cy1, cx2, cy2) in &digit_comps {
        let ch = (cy2 - cy1 + 1) as f64;
        let cw = (cx2 - cx1 + 1) as f64;
        let ar = cw / ch.max(1.0);
        let b_bin = pool_digit_crop_12x8(&glyph_px, cx1, cy1, cx2, cy2);

        let mut best_ch: Option<char> = None;
        let mut best_sc = f64::NEG_INFINITY;
        for &(d_ch, tar, ref rows) in &DIAL_DIGIT_TEMPLATES {
            let mut inter = 0usize;
            let mut union = 0usize;
            for (r_i, row_str) in rows.iter().enumerate() {
                for (c_i, ch_b) in row_str.bytes().enumerate() {
                    let t_on = ch_b == b'#';
                    let b_on = b_bin[r_i][c_i];
                    if t_on && b_on {
                        inter += 1;
                    }
                    if t_on || b_on {
                        union += 1;
                    }
                }
            }
            let sc = (inter as f64 / (union.max(1) as f64)) - 0.65 * (ar - tar).abs();
            if sc > best_sc {
                best_sc = sc;
                best_ch = Some(d_ch);
            }
        }
        let ch_ok = best_ch?;
        if best_sc < 0.22 {
            return None;
        }
        chars.push(ch_ok);
    }

    let mut val = chars.parse::<i32>().ok()?;
    if is_neg {
        val = -val;
    }
    if !(-55..=165).contains(&val) {
        return None;
    }
    Some(val)
}

/// Read live `(facing, angle_deg, sector_min_deg, sector_max_deg)` from the bottom-left Angle Dial.
pub fn read_angle_dial_state(frame: &RgbFrame) -> AngleDialState {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 200 || w < 320 || frame.data.len() < h * w * 3 {
        return AngleDialState::default();
    }

    let hf = h as f64;
    let wf = w as f64;
    let cx = DIAL_CENTER_XY.0 * wf;
    let cy = DIAL_CENTER_XY.1 * hf;
    let rad_max = (0.174 * hf).ceil();
    let x0 = (cx - rad_max).floor().max(0.0) as usize;
    let x1 = (cx + rad_max).ceil().min(wf) as usize;
    let y0 = (cy - rad_max).floor().max(0.0) as usize;
    let y1 = (cy + rad_max).ceil().min(hf) as usize;
    let sw = x1.saturating_sub(x0);
    let sh = y1.saturating_sub(y0);
    if sw < 30 || sh < 30 {
        return AngleDialState::default();
    }

    let mut white_r: Vec<(f64, f64)> = Vec::new(); // (rad/H, ang_deg)
    let mut white_l: Vec<(f64, f64)> = Vec::new();

    // Per-pixel flags for red sector scan
    let n_px = sh * sw;
    let mut dx_arr = vec![0.0f64; n_px];
    let mut dy_arr = vec![0.0f64; n_px];
    let mut outer_arr = vec![false; n_px];
    let mut red_bright_arr = vec![false; n_px];
    let mut red_crimson_arr = vec![false; n_px];
    let mut red_dim_arr = vec![false; n_px];

    let mut r_cnt_left = 0usize;
    let mut r_cnt_right = 0usize;
    let mut d_cnt_left = 0usize;
    let mut d_cnt_right = 0usize;

    let r_min_ray = 0.036 * hf;
    let r_max_ray = 0.154 * hf;
    let r_sec_min = 0.080 * hf;
    let r_sec_max = 0.167 * hf;
    let r_out_min = 0.118 * hf;
    let r_out_max = 0.166 * hf;

    for yy in 0..sh {
        let fy = y0 + yy;
        let dy = cy - fy as f64; // positive upward
        let abs_dy = dy.abs();
        for xx in 0..sw {
            let fx = x0 + xx;
            let dx = fx as f64 - cx;
            let abs_dx = dx.abs();
            let rad = dx.hypot(dy);
            let p_idx = yy * sw + xx;
            dx_arr[p_idx] = dx;
            dy_arr[p_idx] = dy;

            let f_idx = (fy * w + fx) * 3;
            let r = frame.data[f_idx] as i16;
            let g = frame.data[f_idx + 1] as i16;
            let b = frame.data[f_idx + 2] as i16;

            let in_up = dy >= 0.120 * hf && dy <= 0.153 * hf && abs_dx <= 0.022 * hf;
            let in_dn = dy <= -0.120 * hf && dy >= -0.153 * hf && abs_dx <= 0.022 * hf;
            let in_lt = dx <= -0.120 * hf && dx >= -0.153 * hf && abs_dy <= 0.022 * hf;
            let in_rt = dx >= 0.120 * hf && dx <= 0.153 * hf && abs_dy <= 0.022 * hf;
            let in_cardinal_btn = in_up || in_dn || in_lt || in_rt;

            // 1. White dotted aiming ray
            if rad >= r_min_ray && rad <= r_max_ray {
                let in_ctr = abs_dx <= 0.035 * hf && abs_dy <= 0.024 * hf;
                if !in_cardinal_btn && !in_ctr {
                    let mx = r.max(g).max(b);
                    let mn = r.min(g).min(b);
                    if r > 202 && g > 202 && b > 202 && (mx - mn) < 38 {
                        let ang = dy.atan2(abs_dx.max(1e-3)).to_degrees();
                        if dx > 2.0 {
                            white_r.push((rad / hf, ang));
                        } else if dx < -2.0 {
                            white_l.push((rad / hf, ang));
                        } else if dy > 0.0 {
                            white_r.push((rad / hf, 90.0));
                            white_l.push((rad / hf, 90.0));
                        }
                    }
                }
            }

            // 2. Red sector flags (excluding white cardinal arrow button pixels from outer ring denom)
            if rad >= r_sec_min && rad <= r_sec_max {
                let rb = r > 142 && (r - g) > 52 && (r - b) > 42;
                let rc = r > 160 && (r - g) > 78 && (r - b) > 65;
                let rd = r > 96 && (r - g) > 32 && (r - b) > 28;
                let is_arrow_white =
                    in_cardinal_btn && r > 175 && g > 165 && b > 160 && (r - b) < 55;
                red_bright_arr[p_idx] = rb;
                red_crimson_arr[p_idx] = rc;
                red_dim_arr[p_idx] = rd;
                if rad >= r_out_min && rad <= r_out_max && !is_arrow_white {
                    outer_arr[p_idx] = true;
                }
                if dx < -2.0 {
                    if rb {
                        r_cnt_left += 1;
                    }
                    if rd {
                        d_cnt_left += 1;
                    }
                } else if dx > 2.0 {
                    if rb {
                        r_cnt_right += 1;
                    }
                    if rd {
                        d_cnt_right += 1;
                    }
                }
            }
        }
    }

    let find_ray = |pts: &[(f64, f64)]| -> (f64, Option<f64>) {
        if pts.len() < 5 {
            return (0.0, None);
        }
        let mut best_sc = 0.0f64;
        let mut best_deg: Option<f64> = None;
        let mut inl_angs: Vec<f64> = Vec::new();
        let mut rbins_set: HashSet<i32> = HashSet::new();
        for deg in -50..=90 {
            let df = deg as f64;
            inl_angs.clear();
            rbins_set.clear();
            let mut r_min = f64::INFINITY;
            let mut r_max = f64::NEG_INFINITY;
            let mut flank_cnt = 0usize;
            for &(rn, a) in pts {
                let da = (a - df).abs();
                if da <= 2.4 {
                    inl_angs.push(a);
                    r_min = r_min.min(rn);
                    r_max = r_max.max(rn);
                    rbins_set.insert((rn / 0.012) as i32);
                } else if da > 3.5 && da <= 10.0 {
                    flank_cnt += 1;
                }
            }
            let n_in = inl_angs.len();
            if n_in < 5 {
                continue;
            }
            let r_span = r_max - r_min;
            if r_span < 0.034 {
                continue;
            }
            let rbins = rbins_set.len();
            if rbins < 3 {
                continue;
            }
            let purity = n_in as f64 / (n_in as f64 + 0.5 * flank_cnt as f64).max(1.0);
            let sc = rbins as f64
                * (0.4 + 0.6 * purity)
                * (n_in as f64 / 8.0).min(3.0)
                * (0.6 + 4.0 * r_span);
            if sc > best_sc {
                best_sc = sc;
                best_deg = Some(median_f64(&inl_angs));
            }
        }
        (best_sc, best_deg.map(|v| round_n(v, 1)))
    };

    let (sc_r, ang_r) = find_ray(&white_r);
    let (sc_l, ang_l) = find_ray(&white_l);

    let mut phi_ray: Option<f64> = None;
    let mut facing: Option<String> = None;
    let mut angle_deg: Option<f64> = None;

    if sc_r >= 2.2 && sc_r >= sc_l * 1.35 {
        if let Some(ar) = ang_r {
            phi_ray = Some(ar);
            facing = Some("right".to_string());
            angle_deg = Some(ar);
        }
    } else if sc_l >= 2.2 && sc_l >= sc_r * 1.35 {
        if let Some(al) = ang_l {
            phi_ray = Some(180.0 - al);
            facing = Some("left".to_string());
            angle_deg = Some(al);
        }
    }

    // 1b. Cross-check white ray polar angle against exact center-digit OCR
    let dial_num = read_dial_center_number(frame);
    let min_wedge_px = ((0.0004 * hf * wf) as usize).max(40);
    let wedge_facing = || -> Option<String> {
        if r_cnt_right >= min_wedge_px && (r_cnt_right as f64) > (r_cnt_left as f64) * 1.4 {
            Some("right".to_string())
        } else if r_cnt_left >= min_wedge_px && (r_cnt_left as f64) > (r_cnt_right as f64) * 1.4 {
            Some("left".to_string())
        } else if d_cnt_right >= min_wedge_px && (d_cnt_right as f64) > (d_cnt_left as f64) * 1.4 {
            Some("right".to_string())
        } else if d_cnt_left >= min_wedge_px && (d_cnt_left as f64) > (d_cnt_right as f64) * 1.4 {
            Some("left".to_string())
        } else {
            None
        }
    };

    if let (Some(dn), Some(pr)) = (dial_num, phi_ray) {
        let dnf = dn as f64;
        let err_r = (pr - dnf).abs();
        let err_l = ((180.0 - pr) - dnf).abs();
        let quad_left = (dn > 90 && pr < 89.6) || (dn < 90 && pr > 90.4);
        let quad_right = (dn > 90 && pr > 90.4) || (dn < 90 && pr < 89.6);
        if err_r <= 4.5 && (err_r + 1.2 < err_l || (quad_right && err_r <= err_l + 0.4)) {
            facing = Some("right".to_string());
            angle_deg = Some(round_n(pr, 1));
        } else if err_l <= 4.5 && (err_l + 1.2 < err_r || (quad_left && err_l <= err_r + 0.4)) {
            facing = Some("left".to_string());
            angle_deg = Some(round_n(180.0 - pr, 1));
        } else if err_r > 6.5 && err_l > 6.5 {
            // White ray latched onto bright background clutter (e.g. bear fur at 31° when center digit reads 89):
            // trust the crisp black-outlined center integer and infer facing from red sector.
            let wf_fac = wedge_facing();
            facing = wf_fac.or(facing);
            angle_deg = Some(dnf);
            phi_ray = Some(match facing.as_deref() {
                Some("right") => dnf,
                Some("left") => 180.0 - dnf,
                _ => dnf,
            });
        }
    } else if let Some(dn) = dial_num {
        if phi_ray.is_none() {
            let dnf = dn as f64;
            let wf_fac = wedge_facing();
            if wf_fac.is_some() || (dn - 90).abs() <= 6 {
                facing = wf_fac.or(facing);
                angle_deg = Some(dnf);
                phi_ray = Some(match facing.as_deref() {
                    Some("right") => dnf,
                    Some("left") => 180.0 - dnf,
                    _ => 90.0,
                });
            }
        }
    }

    // Fallback facing from red wedge
    if facing.is_none() {
        facing = wedge_facing();
    }

    let mut sector_min: Option<f64> = None;
    let mut sector_max: Option<f64> = None;

    if let Some(ref fac) = facing {
        let near_top = phi_ray.is_some_and(|p| (58.0..=122.0).contains(&p))
            || angle_deg.is_some_and(|a| a >= 72.0)
            || dial_num.is_some_and(|d| d >= 72);

        let (p_start, p_end): (i32, i32) = if near_top {
            (-55, 235)
        } else if fac == "right" {
            (-55, 89)
        } else {
            (91, 235)
        };
        let n_d = (p_end - p_start + 1) as usize;
        let seed_phi = phi_ray.or_else(|| {
            angle_deg.map(|a| if fac == "right" { a } else { 180.0 - a })
        });

        let mut tot_cnt = vec![0usize; n_d];
        let mut bright_cnt = vec![0usize; n_d];
        let mut dim_cnt = vec![0usize; n_d];
        let mut crimson_cnt = vec![0usize; n_d];
        let mut total_bright_in_scan = 0usize;

        for p_idx in 0..n_px {
            if !outer_arr[p_idx] {
                continue;
            }
            let dx = dx_arr[p_idx];
            if !near_top {
                if fac == "right" && dx < 0.0 {
                    continue;
                }
                if fac == "left" && dx > 0.0 {
                    continue;
                }
            }
            let dy = dy_arr[p_idx];
            let mut phi = dy.atan2(dx).to_degrees();
            if phi < -90.0 {
                phi += 360.0;
            }
            let pi = phi.round() as i32;
            if pi < p_start || pi > p_end {
                continue;
            }
            let b_idx = (pi - p_start) as usize;
            tot_cnt[b_idx] += 1;
            if red_bright_arr[p_idx] {
                bright_cnt[b_idx] += 1;
                total_bright_in_scan += 1;
            }
            if red_dim_arr[p_idx] {
                dim_cnt[b_idx] += 1;
            }
            if red_crimson_arr[p_idx] {
                crimson_cnt[b_idx] += 1;
            }
        }

        let using_bright = total_bright_in_scan >= ((0.00022 * hf * wf) as usize).max(24);
        let build_profile = |counts: &[usize], thr: f64| -> Vec<bool> {
            (0..n_d)
                .map(|i| tot_cnt[i] > 0 && (counts[i] as f64 / tot_cnt[i] as f64) >= thr)
                .collect()
        };

        let expand_phi_run = |mask_1d: &[bool], seed_p: Option<f64>, max_gap: usize| -> Option<(f64, f64)> {
            if let Some(sp) = seed_p {
                let seed_i = ((sp.round() as i32) - p_start).clamp(0, (n_d - 1) as i32) as usize;
                let near_cardinal = (sp - 90.0).abs() <= 16.0
                    || sp.abs() <= 16.0
                    || (sp - 180.0).abs() <= 16.0;
                let seed_rad = if near_cardinal { 18 } else { 5 };
                let s_lo = seed_i.saturating_sub(seed_rad);
                let s_hi = (seed_i + seed_rad + 1).min(n_d);
                let near: Vec<usize> = (s_lo..s_hi).filter(|&k| mask_1d[k]).collect();
                if near.is_empty() {
                    return None;
                }
                let mut lo_i = *near.first().unwrap();
                let mut hi_i = *near.last().unwrap();

                let gap_limit = |idx_val: usize| -> usize {
                    let pv = p_start + idx_val as i32;
                    if (82..=98).contains(&pv)
                        || (-8..=8).contains(&pv)
                        || (172..=188).contains(&pv)
                    {
                        15
                    } else {
                        max_gap
                    }
                };

                while lo_i > 0 {
                    let gl = gap_limit(lo_i - 1);
                    let mut found_k: Option<usize> = None;
                    let max_step = (gl + 1).min(lo_i);
                    for step in 1..=max_step {
                        if mask_1d[lo_i - step] {
                            found_k = Some(lo_i - step);
                            break;
                        }
                    }
                    if let Some(fk) = found_k {
                        lo_i = fk;
                    } else {
                        break;
                    }
                }
                while hi_i + 1 < n_d {
                    let gl = gap_limit(hi_i + 1);
                    let mut found_k: Option<usize> = None;
                    let max_step = (gl + 1).min((n_d - 1) - hi_i);
                    for step in 1..=max_step {
                        if mask_1d[hi_i + step] {
                            found_k = Some(hi_i + step);
                            break;
                        }
                    }
                    if let Some(fk) = found_k {
                        hi_i = fk;
                    } else {
                        break;
                    }
                }
                if hi_i >= lo_i + 8 {
                    return Some(((p_start + lo_i as i32) as f64, (p_start + hi_i as i32) as f64));
                }
                return None;
            }

            let mut best_run: Option<(usize, usize)> = None;
            let mut i = 0usize;
            while i < n_d {
                if !mask_1d[i] {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j + 1 < n_d && (mask_1d[j + 1] || (j + 2 < n_d && mask_1d[j + 2])) {
                    j += 1;
                }
                let span_run = j - i;
                if (8..=56).contains(&span_run)
                    && best_run.is_none_or(|b| span_run > (b.1 - b.0))
                {
                    best_run = Some((i, j));
                }
                i = j + 1;
            }
            best_run.map(|(a, b)| ((p_start + a as i32) as f64, (p_start + b as i32) as f64))
        };

        let is_wedge = if using_bright {
            build_profile(&bright_cnt, 0.48)
        } else {
            build_profile(&dim_cnt, 0.28)
        };
        let mut run = expand_phi_run(&is_wedge, seed_phi, if using_bright { 1 } else { 2 });
        if let Some((a, b)) = run {
            if (b - a) > 52.0 {
                let is_strict = build_profile(&crimson_cnt, 0.68);
                let run2 = expand_phi_run(&is_strict, seed_phi, 1);
                run = run2.filter(|&(x, y)| {
                    let sp = y - x;
                    (8.0..=52.0).contains(&sp)
                });
            }
        }
        if let Some((phi_lo, phi_hi)) = run {
            let (mut s_min, mut s_max) = if fac == "right" {
                (phi_lo, phi_hi)
            } else {
                (180.0 - phi_hi, 180.0 - phi_lo)
            };
            if let Some(ang) = angle_deg {
                if ang < s_min && (s_min - ang) <= 16.0 {
                    s_min = round_n(ang, 1);
                } else if ang > s_max && (ang - s_max) <= 16.0 {
                    s_max = round_n(ang, 1);
                }
            }
            sector_min = Some(s_min);
            sector_max = Some(s_max);
        }
    }

    let mut conf = 0.0f64;
    if facing.is_some() {
        conf += 0.35;
    }
    if angle_deg.is_some() {
        conf += 0.40;
    }
    if sector_min.is_some() && sector_max.is_some() {
        conf += 0.25;
    }

    AngleDialState {
        facing,
        angle_deg,
        sector_min_deg: sector_min,
        sector_max_deg: sector_max,
        confidence: round_n(conf, 2),
    }
}
