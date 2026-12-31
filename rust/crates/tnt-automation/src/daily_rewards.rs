//! Two-stage daily Sign-in Book (`签到本`) visual detector and claimer.
//!
//! Calibrated on live 1920×1080 TNT clients:
//! 1. Stage 1 (Login sign-in): 1 direct claim upon entering Main City.
//! 2. Stage 2 (8-battle sign-in): unlocks a 2nd claim after completing 8 battles (`8/8`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tnt_ai::BattleDevice;
use tnt_core::server_registry::ServerManifest;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    detect_settlement_or_popup, load_template_rgb, match_template_ncc, percentile_f32,
};

pub const TPL_CITY_SIGNIN_BTN: &str = "assets/templates/common/city_signin_book_btn.png";
pub const TPL_SIGNIN_BOOK_HDR: &str = "assets/templates/common/hdr_signin_book.png";
pub const TPL_SIGNIN_CLAIM_BTN: &str = "assets/templates/common/btn_signin_claim_gray.png";
pub const TPL_SIGNIN_REWARD_HDR: &str = "assets/templates/common/hdr_signin_reward.png";
pub const TPL_DARK_CONFIRM_BTN: &str = "assets/templates/common/btn_dark_confirm.png";

pub const CITY_SIGNIN_BTN_FALLBACK_XY: (f64, f64) = (0.5807, 0.0731);
pub const SIGNIN_CLOSE_X_XY: (f64, f64) = (0.6594, 0.1700);
pub const SIGNIN_CLAIM_BTN_XY: (f64, f64) = (0.5013, 0.8208);
pub const SIGNIN_CLAIM_INTERIOR_ROI: [f64; 4] = [0.465, 0.803, 0.538, 0.839];

#[inline]
fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10.0f64.powi(decimals);
    (v * f).round() / f
}

/// Result summary of opening `签到本`, claiming available rewards, and closing the dialog.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignInCheckReport {
    pub opened: bool,
    pub claims_clicked: u32,
    pub already_claimed: bool,
    pub closed_cleanly: bool,
}

/// Locate the top-right `签到本` calendar button dynamically.
pub fn find_city_signin_button(
    frame: &RgbFrame,
    fallback_xy: (f64, f64),
) -> (f64, f64, f64) {
    let Some(tpl) = load_template_rgb(TPL_CITY_SIGNIN_BTN) else {
        return (fallback_xy.0, fallback_xy.1, 0.0);
    };
    if let Some((rx, ry, sc)) =
        match_template_ncc(frame, &tpl, Some([0.32, 0.01, 0.96, 0.17]), 1080)
    {
        if sc >= 0.72 {
            return (rx, ry, sc);
        }
        return (fallback_xy.0, fallback_xy.1, sc);
    }
    (fallback_xy.0, fallback_xy.1, 0.0)
}

/// Return `true` if the `签到本` modal dialog is currently open on screen.
pub fn detect_signin_book_open(frame: &RgbFrame) -> bool {
    let Some(tpl) = load_template_rgb(TPL_SIGNIN_BOOK_HDR) else {
        return false;
    };
    match_template_ncc(frame, &tpl, Some([0.24, 0.10, 0.52, 0.25]), 1080)
        .is_some_and(|(_, _, sc)| sc >= 0.78)
}

/// Detect a centered `确 定` button on a reward/notice modal over Main City or `签到本`.
pub fn detect_reward_confirm_button(frame: &RgbFrame) -> Option<(f64, f64)> {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 240 || w < 360 || frame.data.len() < h * w * 3 {
        return None;
    }

    if let Some(tpl_ok) = load_template_rgb(TPL_DARK_CONFIRM_BTN) {
        if let Some((rx, ry, sc)) =
            match_template_ncc(frame, &tpl_ok, Some([0.35, 0.44, 0.65, 0.84]), 1080)
        {
            if sc >= 0.78 {
                return Some((rx, ry));
            }
        }
    }

    if let Some(tpl_hdr) = load_template_rgb(TPL_SIGNIN_REWARD_HDR) {
        if let Some((_, _, sc)) =
            match_template_ncc(frame, &tpl_hdr, Some([0.28, 0.25, 0.55, 0.44]), 1080)
        {
            if sc >= 0.78 {
                return Some((0.500, 0.655));
            }
        }
    }

    let step = if h >= 720 { 2usize } else { 1usize };
    let sh = h.div_ceil(step);
    let sw = w.div_ceil(step);
    let zx1 = (sw as f64 * 0.36) as usize;
    let zx2 = ((sw as f64 * 0.64) as usize).min(sw);
    let zy1 = (sh as f64 * 0.52) as usize;
    let zy2 = ((sh as f64 * 0.73) as usize).min(sh);
    let mw = zx2.saturating_sub(zx1);
    let mh = zy2.saturating_sub(zy1);
    if mw < 14 || mh < 6 {
        return None;
    }

    let mut orange = vec![false; mh * mw];
    let mut orange_pts: Vec<(usize, usize)> = Vec::new();
    for py in 0..mh {
        let fy = (zy1 + py) * step;
        for px in 0..mw {
            let fx = (zx1 + px) * step;
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx] as i16;
            let g = frame.data[idx + 1] as i16;
            let b = frame.data[idx + 2] as i16;
            if r > 185 && g > 90 && g < 195 && b < 70 && (r - b) > 120 {
                orange[py * mw + px] = true;
                orange_pts.push((py, px));
            }
        }
    }

    let min_w = ((sw as f64 * 0.055) as usize).max(14);
    let max_w = (sw as f64 * 0.22) as usize;
    let min_h = ((sh as f64 * 0.030) as usize).max(6);
    let max_h = (sh as f64 * 0.095) as usize;
    if (orange_pts.len() as f64) < (min_w * min_h) as f64 * 0.45 {
        return None;
    }

    let mut visited = vec![false; mh * mw];
    let mut best: Option<(f64, f64, f64)> = None;
    for &(sy, sx) in orange_pts.iter().step_by(3) {
        if visited[sy * mw + sx] {
            continue;
        }
        let mut stack = vec![(sy, sx)];
        visited[sy * mw + sx] = true;
        let (mut x0, mut x1, mut y0, mut y1) = (sx, sx, sy, sy);
        let mut cnt = 0usize;
        while let Some((cy, cx)) = stack.pop() {
            cnt += 1;
            x0 = x0.min(cx);
            x1 = x1.max(cx);
            y0 = y0.min(cy);
            y1 = y1.max(cy);
            if cy > 0 && orange[(cy - 1) * mw + cx] && !visited[(cy - 1) * mw + cx] {
                visited[(cy - 1) * mw + cx] = true;
                stack.push((cy - 1, cx));
            }
            if cy + 1 < mh && orange[(cy + 1) * mw + cx] && !visited[(cy + 1) * mw + cx] {
                visited[(cy + 1) * mw + cx] = true;
                stack.push((cy + 1, cx));
            }
            if cx > 0 && orange[cy * mw + (cx - 1)] && !visited[cy * mw + (cx - 1)] {
                visited[cy * mw + (cx - 1)] = true;
                stack.push((cy, cx - 1));
            }
            if cx + 1 < mw && orange[cy * mw + (cx + 1)] && !visited[cy * mw + (cx + 1)] {
                visited[cy * mw + (cx + 1)] = true;
                stack.push((cy, cx + 1));
            }
        }
        let bw = x1 - x0 + 1;
        let bh = y1 - y0 + 1;
        if !(min_w <= bw && bw <= max_w && min_h <= bh && bh <= max_h) {
            continue;
        }
        let aspect = bw as f64 / (bh as f64).max(1.0);
        let fill = cnt as f64 / ((bw * bh) as f64).max(1.0);
        if !((1.7..=5.8).contains(&aspect) && fill >= 0.50) {
            continue;
        }
        let above_y0 = (zy1 + y0).saturating_sub((sh as f64 * 0.08) as usize);
        let above_y1 = (zy1 + y0).saturating_sub(2).max(above_y0 + 2).min(sh);
        let mut abv_sum = 0.0f64;
        let mut abv_n = 0usize;
        for sy_a in above_y0..above_y1 {
            let fy = sy_a * step;
            for sx_a in (zx1 + x0)..=(zx1 + x1).min(sw - 1) {
                let fx = sx_a * step;
                let idx = (fy * w + fx) * 3;
                abv_sum += frame.data[idx] as f64
                    + frame.data[idx + 1] as f64
                    + frame.data[idx + 2] as f64;
                abv_n += 3;
            }
        }
        if abv_n == 0 || (abv_sum / abv_n as f64) > 95.0 {
            continue;
        }
        let rx = (zx1 as f64 + (x0 + x1) as f64 * 0.5) / sw as f64;
        let ry = (zy1 as f64 + (y0 + y1) as f64 * 0.5) / sh as f64;
        let score = fill * cnt as f64;
        if best.is_none_or(|b| score > b.2) {
            best = Some((round_n(rx, 4), round_n(ry, 4), score));
        }
    }

    best.map(|(rx, ry, _)| (rx, ry))
}

/// Inspect whether `领取签到奖励` inside an open `签到本` dialog is active/claimable vs disabled gray.
pub fn inspect_signin_claim_button(frame: &RgbFrame) -> (bool, f64) {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 40 || w < 60 || frame.data.len() < h * w * 3 {
        return (false, 0.0);
    }
    let x1 = ((SIGNIN_CLAIM_INTERIOR_ROI[0] * w as f64).round() as usize).min(w);
    let y1 = ((SIGNIN_CLAIM_INTERIOR_ROI[1] * h as f64).round() as usize).min(h);
    let x2 = ((SIGNIN_CLAIM_INTERIOR_ROI[2] * w as f64).round() as usize).min(w);
    let y2 = ((SIGNIN_CLAIM_INTERIOR_ROI[3] * h as f64).round() as usize).min(h);
    if y2 <= y1 || x2 <= x1 {
        return (false, 0.0);
    }
    let tot = (y2 - y1) * (x2 - x1);
    let mut ptps = Vec::with_capacity(tot);
    let mut colored = 0usize;
    for fy in y1..y2 {
        for fx in x1..x2 {
            let idx = (fy * w + fx) * 3;
            let r = frame.data[idx];
            let g = frame.data[idx + 1];
            let b = frame.data[idx + 2];
            let ptp = (r.max(g).max(b) - r.min(g).min(b)) as f32;
            ptps.push(ptp);
            if ptp >= 16.0 {
                colored += 1;
            }
        }
    }
    let p90 = percentile_f32(&ptps, 90.0) as f64;
    let colored_frac = colored as f64 / tot as f64;
    let claimable = p90 >= 14.0 || colored_frac >= 0.12;
    (claimable, round_n(p90, 2))
}

type LogHook<'a> = Box<dyn FnMut(&str) + 'a>;
type FrameHook<'a> = Box<dyn FnMut(&RgbFrame) + 'a>;

/// Automates opening `签到本` in Main City, claiming 1..2 active rewards, and closing `签到本`.
pub struct SignInBookInspector<'a, D: BattleDevice> {
    pub driver: &'a mut D,
    pub manifest: &'a ServerManifest,
    stop_flag: Option<Arc<AtomicBool>>,
    on_log: Option<LogHook<'a>>,
    on_frame: Option<FrameHook<'a>>,
    delay_s: f64,
}

impl<'a, D: BattleDevice> SignInBookInspector<'a, D> {
    pub fn new(driver: &'a mut D, manifest: &'a ServerManifest, step_delay_s: f64) -> Self {
        Self {
            driver,
            manifest,
            stop_flag: None,
            on_log: None,
            on_frame: None,
            delay_s: step_delay_s.max(0.01),
        }
    }

    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_on_log<F: FnMut(&str) + 'a>(mut self, f: F) -> Self {
        self.on_log = Some(Box::new(f));
        self
    }

    pub fn with_on_frame<F: FnMut(&RgbFrame) + 'a>(mut self, f: F) -> Self {
        self.on_frame = Some(Box::new(f));
        self
    }

    fn log(&mut self, msg: &str) {
        if let Some(ref mut cb) = self.on_log {
            cb(&format!("[签到] {msg}"));
        }
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self
                .stop_flag
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(20)));
        }
        !self
            .stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn grab(&mut self) -> Option<RgbFrame> {
        let f = self.driver.capture_frame();
        if let (Some(ref fr), Some(ref mut cb)) = (&f, &mut self.on_frame) {
            cb(fr);
        }
        f
    }

    pub fn run_signin_check(&mut self, stage_label: &str, max_claims: u32) -> SignInCheckReport {
        let mut rep = SignInCheckReport::default();
        let nav = &self.manifest.nav_layout;
        let fallback_btn_xy = (nav.city_signin_book_xy[0], nav.city_signin_book_xy[1]);
        let claim_xy = (nav.signin_claim_btn_xy[0], nav.signin_claim_btn_xy[1]);
        let close_xy = (nav.signin_close_x_xy[0], nav.signin_close_x_xy[1]);

        let Some(mut frame) = self.grab() else {
            self.log(&format!("⚠ {stage_label}：无法获取画面"));
            return rep;
        };

        // 1. Open `签到本` if not already open
        if !detect_signin_book_open(&frame) {
            for _ in 0..3 {
                let (kind, pop_xy) = detect_settlement_or_popup(&frame, "lobby");
                if kind == "modal_confirm" {
                    if let Some((px, py)) = pop_xy {
                        self.driver.tap_norm(px, py);
                        if !self.sleep_check(self.delay_s * 0.8) {
                            return rep;
                        }
                        if let Some(f_pop) = self.grab() {
                            frame = f_pop;
                        }
                    }
                }
                let (bx, by, bscore) = find_city_signin_button(&frame, fallback_btn_xy);
                self.log(&format!(
                    "点击主城右上【签到本】({bx:.3}, {by:.3}, score={bscore:.2}) · {stage_label}"
                ));
                self.driver.tap_norm(bx, by);
                if !self.sleep_check(self.delay_s) {
                    return rep;
                }
                if let Some(f_next) = self.grab() {
                    frame = f_next;
                    if detect_signin_book_open(&frame) {
                        break;
                    }
                }
            }
        }

        if !detect_signin_book_open(&frame) {
            self.log(&format!("⚠ {stage_label}：未能打开【签到本】界面"));
            return rep;
        }
        rep.opened = true;

        // 2. Claim active `领取签到奖励`
        for _ in 0..max_claims.max(1) {
            let (claimable, chroma) = inspect_signin_claim_button(&frame);
            if !claimable {
                if rep.claims_clicked == 0 {
                    rep.already_claimed = true;
                    self.log(&format!(
                        "【签到本】按钮呈灰态 (chroma={chroma:.1})，{stage_label}当前已领取完毕"
                    ));
                }
                break;
            }
            self.log(&format!(
                "✓ 检测到【领取签到奖励】亮起可领 (chroma={chroma:.1})，点击领取！"
            ));
            self.driver.tap_norm(claim_xy.0, claim_xy.1);
            rep.claims_clicked += 1;
            if !self.sleep_check(self.delay_s * 1.15) {
                return rep;
            }
            let Some(f_after) = self.grab() else {
                break;
            };
            frame = f_after;

            for _ in 0..2 {
                let mut pop_xy = detect_reward_confirm_button(&frame);
                if pop_xy.is_none() {
                    let (kind, k_xy) = detect_settlement_or_popup(&frame, "lobby");
                    if kind == "modal_confirm" {
                        pop_xy = k_xy;
                    }
                }
                let Some((px, py)) = pop_xy else {
                    break;
                };
                self.log(&format!("关闭【签到奖励】确定弹窗 ({px:.3}, {py:.3})"));
                self.driver.tap_norm(px, py);
                if !self.sleep_check(self.delay_s * 0.85) {
                    return rep;
                }
                if let Some(f2) = self.grab() {
                    frame = f2;
                }
            }

            if !detect_signin_book_open(&frame) {
                rep.closed_cleanly = true;
                return rep;
            }
        }

        // 3. Close `签到本` cleanly
        for _ in 0..4 {
            if let Some((px, py)) = detect_reward_confirm_button(&frame) {
                self.log(&format!("关闭延迟弹出的奖励确认框 ({px:.3}, {py:.3})"));
                self.driver.tap_norm(px, py);
                if !self.sleep_check(self.delay_s * 0.85) {
                    return rep;
                }
                if let Some(f_un) = self.grab() {
                    frame = f_un;
                }
            }
            if !detect_signin_book_open(&frame) {
                rep.closed_cleanly = true;
                break;
            }
            self.driver.tap_norm(close_xy.0, close_xy.1);
            if !self.sleep_check(self.delay_s * 0.85) {
                return rep;
            }
            if let Some(f_cls) = self.grab() {
                frame = f_cls;
                if !detect_signin_book_open(&frame) && detect_reward_confirm_button(&frame).is_none()
                {
                    rep.closed_cleanly = true;
                    break;
                }
            }
        }

        rep
    }
}
