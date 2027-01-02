//! Non-battle Main City automation runners:
//! 1. [`LuckyStarRunner`] — Automated `超级幸运星` drawing with live star-counter OCR,
//!    fast `再试一次` chaining, special/rebate (`点券返利`) popup handling & screenshot archival,
//!    and strict purchase-button avoidance.
//! 2. [`TreasurePackRunner`] — Automated opening of `随机宝物礼包` and/or `精品宝物礼包` inside
//!    `我的背包 -> 其他` with icon + title + `使用` triple verification (never hitting `购买`),
//!    fast in-modal `开启 -> 确 定` looping, and live remaining-pack OCR guard.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tnt_ai::BattleDevice;
use tnt_platform::frame::RgbFrame;
use tnt_vision::loadout::{
    BAG_CLOSE_X_XY, BAG_HEADER_DISMISS_XY, BAG_PAGE_NEXT_XY, BAG_TAB_OTHER_XY,
};
use tnt_vision::{
    bag_grid_unchanged, detect_login_or_splash_screen, detect_lucky_popup,
    detect_lucky_start_button, detect_lucky_star_open, detect_pack_open_modal,
    detect_pack_reward_popup, detect_server_disconnected_banner, find_city_lucky_star_button,
    find_dock_bag_button, find_treasure_pack_cells, is_bag_content_ready, is_bag_open,
    read_lucky_star_remaining, verify_pack_tooltip_and_use_button, TreasurePackKind,
    TreasurePackTarget, LUCKY_STAR_CLOSE_X_XY, PACK_MODAL_CLOSE_X_XY,
};

use crate::daily_rewards::detect_reward_confirm_button;
use crate::recorder::record_prebattle_event;

type LogHook<'a> = Box<dyn FnMut(&str) + 'a>;
type FrameHook<'a> = Box<dyn FnMut(&RgbFrame, Option<(f64, f64)>) + 'a>;
type ProgressHook<'a> = Box<dyn FnMut(u32, Option<u32>, u32, &str) + 'a>;

// =========================================================================
// 1. Super Lucky Star Runner (`超级幸运星`)
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuckyStarConfig {
    /// Maximum draws to execute (`0` = draw until remaining <= `reserve_stars`).
    pub max_draws: u32,
    /// Minimum stars to keep untouched (`0` = allow drawing down to 0).
    pub reserve_stars: u32,
    /// Close the `超级幸运星` window when finished to return cleanly to Main City.
    pub close_on_finish: bool,
}

impl Default for LuckyStarConfig {
    fn default() -> Self {
        Self {
            max_draws: 0,
            reserve_stars: 0,
            close_on_finish: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuckyStarReport {
    pub opened: bool,
    pub disconnected_or_login: bool,
    pub draws_completed: u32,
    pub special_popups_handled: u32,
    pub remaining_stars: Option<u32>,
    pub stop_reason: String,
    pub closed_cleanly: bool,
}

pub struct LuckyStarRunner<'a, D: BattleDevice> {
    pub driver: &'a mut D,
    pub cfg: LuckyStarConfig,
    debug_dir: Option<PathBuf>,
    stop_flag: Option<Arc<AtomicBool>>,
    on_log: Option<LogHook<'a>>,
    on_frame: Option<FrameHook<'a>>,
    on_progress: Option<ProgressHook<'a>>,
    step_delay_s: f64,
}

impl<'a, D: BattleDevice> LuckyStarRunner<'a, D> {
    pub fn new(driver: &'a mut D, cfg: LuckyStarConfig, step_delay_s: f64) -> Self {
        Self {
            driver,
            cfg,
            debug_dir: None,
            stop_flag: None,
            on_log: None,
            on_frame: None,
            on_progress: None,
            step_delay_s: step_delay_s.max(0.01),
        }
    }

    pub fn with_debug_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.debug_dir = dir;
        self
    }

    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_on_log<F: FnMut(&str) + 'a>(mut self, f: F) -> Self {
        self.on_log = Some(Box::new(f));
        self
    }

    pub fn with_on_frame<F: FnMut(&RgbFrame, Option<(f64, f64)>) + 'a>(mut self, f: F) -> Self {
        self.on_frame = Some(Box::new(f));
        self
    }

    pub fn with_on_progress<F: FnMut(u32, Option<u32>, u32, &str) + 'a>(mut self, f: F) -> Self {
        self.on_progress = Some(Box::new(f));
        self
    }

    fn cancelled(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self.cancelled() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(25)));
        }
        !self.cancelled()
    }

    fn log(&mut self, msg: &str) {
        if let Some(ref mut cb) = self.on_log {
            cb(&format!("[幸运星] {msg}"));
        }
    }

    fn emit_progress(&mut self, done: u32, rem: Option<u32>, special: u32, detail: &str) {
        if let Some(ref mut cb) = self.on_progress {
            cb(done, rem, special, detail);
        }
    }

    fn grab(&mut self, target: Option<(f64, f64)>) -> Option<RgbFrame> {
        let f = self.driver.capture_frame();
        if let (Some(ref fr), Some(ref mut cb)) = (&f, &mut self.on_frame) {
            cb(fr, target);
        }
        f
    }

    fn tap_norm(&mut self, frame: Option<&RgbFrame>, rx: f64, ry: f64) {
        if let (Some(fr), Some(ref mut cb)) = (frame, &mut self.on_frame) {
            cb(fr, Some((rx, ry)));
        }
        self.driver.tap_norm(rx, ry);
    }

    fn ensure_open(&mut self, report: &mut LuckyStarReport) -> Option<RgbFrame> {
        let mut frame = self.grab(None)?;
        if detect_server_disconnected_banner(&frame)
            || detect_login_or_splash_screen(&frame) != "none"
        {
            report.disconnected_or_login = true;
            report.stop_reason = "检测到断线或登录页".to_string();
            return None;
        }
        if detect_lucky_star_open(&frame) || detect_lucky_popup(&frame).is_some() {
            report.opened = true;
            return Some(frame);
        }

        for attempt in 1..=2 {
            if self.cancelled() {
                return None;
            }
            if let Some((cx, cy)) = detect_reward_confirm_button(&frame) {
                self.log("检测到主城提示弹窗，先点【确定】关闭...");
                self.tap_norm(Some(&frame), cx, cy);
                if !self.sleep_check((self.step_delay_s * 1.4).clamp(0.02, 0.8)) {
                    return None;
                }
                if let Some(f2) = self.grab(None) {
                    frame = f2;
                }
            }
            let (bx, by, sc) = find_city_lucky_star_button(&frame);
            self.log(&format!(
                "点击主城【幸运星】图标 ({bx:.3}, {by:.3}, NCC={sc:.2}, 第{attempt}次)..."
            ));
            self.tap_norm(Some(&frame), bx, by);

            for _ in 0..8 {
                if !self.sleep_check((self.step_delay_s * 0.8).clamp(0.02, 0.45)) {
                    return None;
                }
                let Some(f_now) = self.grab(None) else {
                    continue;
                };
                if detect_server_disconnected_banner(&f_now)
                    || detect_login_or_splash_screen(&f_now) != "none"
                {
                    report.disconnected_or_login = true;
                    report.stop_reason = "检测到断线或登录页".to_string();
                    return None;
                }
                if detect_lucky_star_open(&f_now) || detect_lucky_popup(&f_now).is_some() {
                    report.opened = true;
                    self.log("✓ 已进入【超级幸运星】界面");
                    return Some(f_now);
                }
                frame = f_now;
            }
        }
        report.stop_reason = "未能打开【超级幸运星】界面".to_string();
        self.log("⚠ 未能打开【超级幸运星】界面，请确认处于游戏主城");
        None
    }

    pub fn run(&mut self) -> LuckyStarReport {
        let mut report = LuckyStarReport::default();
        let Some(mut frame) = self.ensure_open(&mut report) else {
            return report;
        };

        let init_rem = read_lucky_star_remaining(&frame);
        report.remaining_stars = init_rem;
        if let Some(rem) = init_rem {
            self.log(&format!(
                "当前剩余幸运星星：{rem} 颗（上限={}，保留底线={}）",
                if self.cfg.max_draws == 0 {
                    "抽光".to_string()
                } else {
                    format!("{}次", self.cfg.max_draws)
                },
                self.cfg.reserve_stars
            ));
            self.emit_progress(
                0,
                Some(rem),
                0,
                &format!("已进入幸运星 · 余 {rem} 颗"),
            );
            if rem <= self.cfg.reserve_stars && detect_lucky_popup(&frame).is_none() {
                report.stop_reason = format!(
                    "幸运星星余量 ({rem}) 已达保留底线 ({})",
                    self.cfg.reserve_stars
                );
                self.log(&format!("✓ {}", report.stop_reason));
                self.finish_and_close(&mut report);
                return report;
            }
        } else {
            self.log("已进入【超级幸运星】，准备检测转盘状态...");
        }

        let mut in_flight = false;
        let mut spin_started = Instant::now();
        let mut pre_spin_rem: Option<u32> = init_rem;
        let mut stale_idle_clicks: u32 = 0;
        let mut unknown_since: Option<Instant> = None;
        let poll_s = (self.step_delay_s * 0.65).clamp(0.01, 0.35);

        loop {
            if self.cancelled() {
                report.stop_reason = "用户手动停止".to_string();
                break;
            }

            if detect_server_disconnected_banner(&frame)
                || detect_login_or_splash_screen(&frame) != "none"
            {
                report.disconnected_or_login = true;
                report.stop_reason = "检测到断线或退回登录页".to_string();
                self.log(&format!("⚠ {}", report.stop_reason));
                break;
            }

            let rem_now = read_lucky_star_remaining(&frame);
            if rem_now.is_some() {
                report.remaining_stars = rem_now;
            }

            // 1. Check reward / rebate popup first!
            if let Some(popup) = detect_lucky_popup(&frame) {
                unknown_since = None;
                stale_idle_clicks = 0;
                if in_flight {
                    in_flight = false;
                    report.draws_completed += 1;
                }

                let eff_rem = rem_now.or(report.remaining_stars);
                let hit_limit =
                    self.cfg.max_draws > 0 && report.draws_completed >= self.cfg.max_draws;
                let hit_floor = eff_rem.is_some_and(|r| r <= self.cfg.reserve_stars);

                self.emit_progress(
                    report.draws_completed,
                    eff_rem,
                    report.special_popups_handled,
                    &format!(
                        "已抽 {} 次 · 余 {} 颗",
                        report.draws_completed,
                        eff_rem.map_or("--".to_string(), |v| v.to_string())
                    ),
                );

                if !popup.is_standard_congrats {
                    report.special_popups_handled += 1;
                    self.log("🎉 检测到【点券返利】或特殊奖励弹窗，已截图留档并安全收下！");
                    record_prebattle_event(
                        self.debug_dir.as_deref(),
                        "lucky_star_special_popup",
                        &format!(
                            "幸运星第 {} 抽触发特殊/返利弹窗 (余={:?})",
                            report.draws_completed, eff_rem
                        ),
                        Some(&frame),
                        None,
                    );
                    let (tx, ty) = popup.confirm_xy.unwrap_or(popup.close_x_xy);
                    self.tap_norm(Some(&frame), tx, ty);
                    if !self.sleep_check((self.step_delay_s * 1.1).clamp(0.02, 0.70)) {
                        report.stop_reason = "用户手动停止".to_string();
                        break;
                    }
                    if hit_limit || hit_floor {
                        report.stop_reason = if hit_limit {
                            format!("已完成设定的 {} 次抽取", self.cfg.max_draws)
                        } else {
                            format!(
                                "幸运星星余量 ({}) 已达保留底线 ({})",
                                eff_rem.unwrap_or(0),
                                self.cfg.reserve_stars
                            )
                        };
                        self.log(&format!("✓ {}", report.stop_reason));
                        break;
                    }
                } else if !hit_limit && !hit_floor {
                    if let Some((rx, ry)) = popup.retry_xy {
                        let next_n = report.draws_completed + 1;
                        self.log(&format!(
                            "⚡ 第 {} 抽完成（余 {} 颗），点击【再试一次】发起第 {next_n} 抽...",
                            report.draws_completed,
                            eff_rem.map_or("--".to_string(), |v| v.to_string())
                        ));
                        pre_spin_rem = eff_rem;
                        self.tap_norm(Some(&frame), rx, ry);
                        in_flight = true;
                        spin_started = Instant::now();
                        if !self.sleep_check((self.step_delay_s * 1.0).clamp(0.02, 0.60)) {
                            report.stop_reason = "用户手动停止".to_string();
                            break;
                        }
                    } else {
                        self.tap_norm(Some(&frame), popup.close_x_xy.0, popup.close_x_xy.1);
                        if !self.sleep_check((self.step_delay_s * 0.9).clamp(0.02, 0.50)) {
                            report.stop_reason = "用户手动停止".to_string();
                            break;
                        }
                    }
                } else {
                    report.stop_reason = if hit_limit {
                        format!("已完成设定的 {} 次抽取", self.cfg.max_draws)
                    } else {
                        format!(
                            "幸运星星余量 ({}) 已达保留底线 ({})",
                            eff_rem.unwrap_or(0),
                            self.cfg.reserve_stars
                        )
                    };
                    self.log(&format!(
                        "✓ {}，点击结果窗【×】安全收尾（绝不误点再试一次）",
                        report.stop_reason
                    ));
                    self.tap_norm(Some(&frame), popup.close_x_xy.0, popup.close_x_xy.1);
                    let _ = self.sleep_check((self.step_delay_s * 0.9).clamp(0.02, 0.55));
                    break;
                }
            } else if let Some((sx, sy, is_idle_ready)) = detect_lucky_start_button(&frame) {
                unknown_since = None;
                if !is_idle_ready {
                    // Wheel is currently spinning! Wait patiently until popup appears or spin times out.
                    if spin_started.elapsed() > Duration::from_secs(14) {
                        self.log("⚠ 转盘动画等待超过 14 秒，重新评估状态");
                        in_flight = false;
                    }
                    if !self.sleep_check(poll_s) {
                        report.stop_reason = "用户手动停止".to_string();
                        break;
                    }
                } else {
                    // Wheel is idle & golden glow is active!
                    let eff_rem = rem_now.or(report.remaining_stars);
                    if in_flight && spin_started.elapsed() > Duration::from_secs_f64(1.2) {
                        let dropped = matches!((pre_spin_rem, rem_now), (Some(a), Some(b)) if b < a);
                        if dropped {
                            report.draws_completed += 1;
                            stale_idle_clicks = 0;
                            self.emit_progress(
                                report.draws_completed,
                                eff_rem,
                                report.special_popups_handled,
                                &format!(
                                    "已抽 {} 次 · 余 {} 颗",
                                    report.draws_completed,
                                    eff_rem.map_or("--".to_string(), |v| v.to_string())
                                ),
                            );
                        } else {
                            stale_idle_clicks += 1;
                            if stale_idle_clicks >= 2 {
                                report.stop_reason =
                                    "点击【开始】无响应或幸运星星已耗尽，已安全停机".to_string();
                                self.log(&format!("⚠ {}", report.stop_reason));
                                break;
                            }
                        }
                    }

                    let hit_limit =
                        self.cfg.max_draws > 0 && report.draws_completed >= self.cfg.max_draws;
                    let hit_floor = eff_rem.is_some_and(|r| r <= self.cfg.reserve_stars);
                    if hit_limit || hit_floor {
                        report.stop_reason = if hit_limit {
                            format!("已完成设定的 {} 次抽取", self.cfg.max_draws)
                        } else {
                            format!(
                                "幸运星星余量 ({}) 已达保留底线 ({})",
                                eff_rem.unwrap_or(0),
                                self.cfg.reserve_stars
                            )
                        };
                        self.log(&format!("✓ {}", report.stop_reason));
                        break;
                    }

                    let next_n = report.draws_completed + 1;
                    self.log(&format!(
                        "★ 点击【开始 START】发起第 {next_n} 抽（当前余 {} 颗）...",
                        eff_rem.map_or("--".to_string(), |v| v.to_string())
                    ));
                    pre_spin_rem = eff_rem;
                    self.tap_norm(Some(&frame), sx, sy);
                    in_flight = true;
                    spin_started = Instant::now();
                    if !self.sleep_check((self.step_delay_s * 1.0).clamp(0.02, 0.55)) {
                        report.stop_reason = "用户手动停止".to_string();
                        break;
                    }
                }
            } else if !detect_lucky_star_open(&frame) {
                report.stop_reason = "【超级幸运星】界面已关闭".to_string();
                self.log(&format!("⚠ {}", report.stop_reason));
                break;
            } else {
                // Lucky Star header visible, neither START nor known popup detected (transition or unexpected modal).
                let start = *unknown_since.get_or_insert_with(Instant::now);
                if start.elapsed() > Duration::from_secs(7) {
                    record_prebattle_event(
                        self.debug_dir.as_deref(),
                        "lucky_star_unknown_modal",
                        "幸运星检测到未知弹窗（为防误触购买已安全停机）",
                        Some(&frame),
                        None,
                    );
                    report.stop_reason = "检测到未知弹窗（防误触购买），已安全停机".to_string();
                    self.log(&format!("⚠ {}", report.stop_reason));
                    break;
                }
                if !self.sleep_check(poll_s) {
                    report.stop_reason = "用户手动停止".to_string();
                    break;
                }
            }

            let Some(next_f) = self.grab(None) else {
                report.stop_reason = "ADB 抓屏失败".to_string();
                break;
            };
            frame = next_f;
        }

        self.finish_and_close(&mut report);
        report
    }

    fn finish_and_close(&mut self, report: &mut LuckyStarReport) {
        if self.cancelled() {
            return;
        }
        let Some(mut frame) = self.grab(None) else {
            return;
        };
        if let Some(popup) = detect_lucky_popup(&frame) {
            self.tap_norm(Some(&frame), popup.close_x_xy.0, popup.close_x_xy.1);
            let _ = self.sleep_check((self.step_delay_s * 0.8).clamp(0.02, 0.45));
            if let Some(f2) = self.grab(None) {
                frame = f2;
            }
        }
        if !self.cfg.close_on_finish {
            report.closed_cleanly = true;
            return;
        }
        for _ in 0..2 {
            if !detect_lucky_star_open(&frame) {
                report.closed_cleanly = true;
                self.log("✓ 已关闭【超级幸运星】并返回主城");
                return;
            }
            self.tap_norm(
                Some(&frame),
                LUCKY_STAR_CLOSE_X_XY.0,
                LUCKY_STAR_CLOSE_X_XY.1,
            );
            if !self.sleep_check((self.step_delay_s * 0.9).clamp(0.02, 0.50)) {
                return;
            }
            if let Some(f2) = self.grab(None) {
                frame = f2;
            }
        }
        report.closed_cleanly = !detect_lucky_star_open(&frame);
    }
}

// =========================================================================
// 2. Treasure Pack Runner (`随机宝物礼包` & `精品宝物礼包`)
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreasurePackConfig {
    pub target: TreasurePackTarget,
    /// Maximum packs to open in total (`0` = open until exhausted / reserve floor).
    pub max_opens: u32,
    /// Minimum packs to keep untouched per pack kind (`0` = open down to 0).
    pub reserve_packs: u32,
    /// Close `我的背包` when finished to return cleanly to Main City.
    pub close_bag_on_finish: bool,
}

impl Default for TreasurePackConfig {
    fn default() -> Self {
        Self {
            target: TreasurePackTarget::Both,
            max_opens: 0,
            reserve_packs: 0,
            close_bag_on_finish: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreasurePackReport {
    pub bag_opened: bool,
    pub disconnected_or_login: bool,
    pub random_opened: u32,
    pub premium_opened: u32,
    pub total_opened: u32,
    pub remaining_last: Option<u32>,
    pub stop_reason: String,
    pub closed_cleanly: bool,
}

pub struct TreasurePackRunner<'a, D: BattleDevice> {
    pub driver: &'a mut D,
    pub cfg: TreasurePackConfig,
    debug_dir: Option<PathBuf>,
    stop_flag: Option<Arc<AtomicBool>>,
    on_log: Option<LogHook<'a>>,
    on_frame: Option<FrameHook<'a>>,
    on_progress: Option<ProgressHook<'a>>,
    step_delay_s: f64,
}

impl<'a, D: BattleDevice> TreasurePackRunner<'a, D> {
    pub fn new(driver: &'a mut D, cfg: TreasurePackConfig, step_delay_s: f64) -> Self {
        Self {
            driver,
            cfg,
            debug_dir: None,
            stop_flag: None,
            on_log: None,
            on_frame: None,
            on_progress: None,
            step_delay_s: step_delay_s.max(0.01),
        }
    }

    pub fn with_debug_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.debug_dir = dir;
        self
    }

    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_on_log<F: FnMut(&str) + 'a>(mut self, f: F) -> Self {
        self.on_log = Some(Box::new(f));
        self
    }

    pub fn with_on_frame<F: FnMut(&RgbFrame, Option<(f64, f64)>) + 'a>(mut self, f: F) -> Self {
        self.on_frame = Some(Box::new(f));
        self
    }

    pub fn with_on_progress<F: FnMut(u32, Option<u32>, u32, &str) + 'a>(mut self, f: F) -> Self {
        self.on_progress = Some(Box::new(f));
        self
    }

    fn cancelled(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self.cancelled() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(25)));
        }
        !self.cancelled()
    }

    fn log(&mut self, msg: &str) {
        if let Some(ref mut cb) = self.on_log {
            cb(&format!("[宝物礼包] {msg}"));
        }
    }

    fn emit_progress(&mut self, done: u32, rem: Option<u32>, detail: &str) {
        if let Some(ref mut cb) = self.on_progress {
            cb(done, rem, 0, detail);
        }
    }

    fn grab(&mut self, target: Option<(f64, f64)>) -> Option<RgbFrame> {
        let f = self.driver.capture_frame();
        if let (Some(ref fr), Some(ref mut cb)) = (&f, &mut self.on_frame) {
            cb(fr, target);
        }
        f
    }

    fn tap_norm(&mut self, frame: Option<&RgbFrame>, rx: f64, ry: f64) {
        if let (Some(fr), Some(ref mut cb)) = (frame, &mut self.on_frame) {
            cb(fr, Some((rx, ry)));
        }
        self.driver.tap_norm(rx, ry);
    }

    fn wait_bag_ready(&mut self, mut cur: RgbFrame) -> RgbFrame {
        let poll_s = (self.step_delay_s * 0.65).clamp(0.01, 0.35);
        for _ in 0..10 {
            if is_bag_content_ready(&cur) || self.cancelled() {
                return cur;
            }
            if !self.sleep_check(poll_s) {
                return cur;
            }
            if let Some(f2) = self.grab(None) {
                cur = f2;
            }
        }
        cur
    }

    fn ensure_bag_open(&mut self, report: &mut TreasurePackReport) -> Option<RgbFrame> {
        let mut frame = self.grab(None)?;
        if detect_server_disconnected_banner(&frame)
            || detect_login_or_splash_screen(&frame) != "none"
        {
            report.disconnected_or_login = true;
            report.stop_reason = "检测到断线或登录页".to_string();
            return None;
        }
        if is_bag_open(&frame)
            || detect_pack_open_modal(&frame).is_some()
            || detect_pack_reward_popup(&frame).is_some()
        {
            report.bag_opened = true;
            return Some(frame);
        }

        for attempt in 1..=2 {
            if self.cancelled() {
                return None;
            }
            let Some((bx, by)) = find_dock_bag_button(&frame) else {
                self.log(&format!("⚠ 未找到底栏【背包】图标 (第{attempt}次)"));
                if !self.sleep_check((self.step_delay_s * 1.1).clamp(0.02, 0.65)) {
                    return None;
                }
                if let Some(f2) = self.grab(None) {
                    frame = f2;
                }
                continue;
            };
            self.log(&format!(
                "点击底栏【背包】图标 ({bx:.3}, {by:.3}, 第{attempt}次)..."
            ));
            self.tap_norm(Some(&frame), bx, by);
            for _ in 0..8 {
                if !self.sleep_check((self.step_delay_s * 0.8).clamp(0.02, 0.45)) {
                    return None;
                }
                let Some(f_now) = self.grab(None) else {
                    continue;
                };
                if is_bag_open(&f_now) {
                    report.bag_opened = true;
                    self.log("✓ 已打开【我的背包】");
                    return Some(self.wait_bag_ready(f_now));
                }
                frame = f_now;
            }
        }
        report.stop_reason = "未能打开【我的背包】界面".to_string();
        self.log(&format!("⚠ {}", report.stop_reason));
        None
    }

    fn switch_to_other_tab(&mut self, frame: &RgbFrame) -> Option<RgbFrame> {
        self.log("切换至背包【其他】分页...");
        self.tap_norm(Some(frame), BAG_TAB_OTHER_XY.0, BAG_TAB_OTHER_XY.1);
        if !self.sleep_check((self.step_delay_s * 1.1).clamp(0.02, 0.65)) {
            return None;
        }
        let f2 = self.grab(None)?;
        Some(self.wait_bag_ready(f2))
    }

    fn open_pack_modal_for_kind(
        &mut self,
        mut frame: RgbFrame,
        kind: TreasurePackKind,
    ) -> Option<RgbFrame> {
        let single_target = match kind {
            TreasurePackKind::Random => TreasurePackTarget::RandomOnly,
            TreasurePackKind::Premium => TreasurePackTarget::PremiumOnly,
        };

        for page in 1..=6 {
            if self.cancelled() {
                return None;
            }
            let candidates = find_treasure_pack_cells(&frame, single_target);
            for cand in candidates {
                if self.cancelled() {
                    return None;
                }
                self.log(&format!(
                    "第{page}页发现候选【{}】(格 r{}c{}, NCC={:.2})，点击核验悬浮框...",
                    kind.label(),
                    cand.row + 1,
                    cand.col + 1,
                    cand.score
                ));
                self.tap_norm(Some(&frame), cand.cell_xy.0, cand.cell_xy.1);
                if !self.sleep_check((self.step_delay_s * 1.0).clamp(0.02, 0.55)) {
                    return None;
                }
                let f_tip = self.grab(None)?;
                if let Some((ux, uy)) = verify_pack_tooltip_and_use_button(&f_tip, kind) {
                    self.log(&format!(
                        "✓ 标题与【使用】三重校验通过，点击【使用】({ux:.3}, {uy:.3})..."
                    ));
                    self.tap_norm(Some(&f_tip), ux, uy);
                    for _ in 0..6 {
                        if !self.sleep_check((self.step_delay_s * 0.7).clamp(0.02, 0.40)) {
                            return None;
                        }
                        if let Some(f_modal) = self.grab(None) {
                            if detect_pack_open_modal(&f_modal).is_some()
                                || detect_pack_reward_popup(&f_modal).is_some()
                            {
                                return Some(f_modal);
                            }
                        }
                    }
                    self.log(&format!(
                        "⚠ 点击【使用】后未检测到【{}】开启弹窗，跳过此格",
                        kind.label()
                    ));
                } else {
                    self.log(&format!(
                        "ℹ 该格未通过【{}】标题/使用校验，已关闭悬浮框",
                        kind.label()
                    ));
                    self.tap_norm(
                        Some(&f_tip),
                        BAG_HEADER_DISMISS_XY.0,
                        BAG_HEADER_DISMISS_XY.1,
                    );
                    let _ = self.sleep_check((self.step_delay_s * 0.6).clamp(0.01, 0.35));
                    if let Some(f_clean) = self.grab(None) {
                        frame = f_clean;
                    }
                }
            }

            // Advance to next page and check if grid actually changed.
            let prev = frame.clone();
            self.tap_norm(Some(&frame), BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1);
            if !self.sleep_check((self.step_delay_s * 1.0).clamp(0.02, 0.55)) {
                return None;
            }
            let next_f = self.grab(None)?;
            if bag_grid_unchanged(&prev, &next_f) {
                break;
            }
            frame = next_f;
        }
        None
    }

    fn drain_open_pack_modal(
        &mut self,
        mut frame: RgbFrame,
        kind: Option<TreasurePackKind>,
        report: &mut TreasurePackReport,
    ) {
        let label = kind.map_or("当前宝物礼包", TreasurePackKind::label);
        let mut stale_clicks = 0u32;

        loop {
            if self.cancelled() {
                report.stop_reason = "用户手动停止".to_string();
                return;
            }
            if detect_server_disconnected_banner(&frame)
                || detect_login_or_splash_screen(&frame) != "none"
            {
                report.disconnected_or_login = true;
                report.stop_reason = "检测到断线或登录页".to_string();
                return;
            }

            // Handle any open `礼包奖励` confirmation popup first!
            if let Some((cx, cy)) = detect_pack_reward_popup(&frame) {
                self.tap_norm(Some(&frame), cx, cy);
                if !self.sleep_check((self.step_delay_s * 0.85).clamp(0.02, 0.45)) {
                    report.stop_reason = "用户手动停止".to_string();
                    return;
                }
                if let Some(f2) = self.grab(None) {
                    frame = f2;
                    continue;
                }
                return;
            }

            let Some(modal) = detect_pack_open_modal(&frame) else {
                self.log(&format!("ℹ 【{label}】开启窗口已关闭"));
                return;
            };

            report.remaining_last = modal.remaining;
            let hit_limit = self.cfg.max_opens > 0 && report.total_opened >= self.cfg.max_opens;
            let hit_floor = modal.remaining.is_some_and(|r| r <= self.cfg.reserve_packs);

            self.emit_progress(
                report.total_opened,
                modal.remaining,
                &format!(
                    "{label} · 已开 {} 个 · 余 {} 个",
                    report.total_opened,
                    modal.remaining.map_or("--".to_string(), |v| v.to_string())
                ),
            );

            if hit_limit {
                report.stop_reason = format!("已达到设定开启上限 ({} 个)", self.cfg.max_opens);
                self.log(&format!("✓ {}", report.stop_reason));
                break;
            }
            if hit_floor {
                self.log(&format!(
                    "✓ 【{label}】剩余 {} 个已触及保留底线 ({})，关闭当前礼包窗",
                    modal.remaining.unwrap_or(0),
                    self.cfg.reserve_packs
                ));
                break;
            }

            let next_idx = report.total_opened + 1;
            self.log(&format!(
                "🎁 【{label}】点击【开启】第 {next_idx} 个（当前余 {} 个）...",
                modal.remaining.map_or("--".to_string(), |v| v.to_string())
            ));
            self.tap_norm(Some(&frame), modal.open_btn_xy.0, modal.open_btn_xy.1);

            // Wait up to 6s for `礼包奖励` modal to appear, then click `确 定`.
            let wait_deadline = Instant::now() + Duration::from_secs(6);
            let mut got_reward = false;
            while Instant::now() < wait_deadline && !self.cancelled() {
                if !self.sleep_check((self.step_delay_s * 0.45).clamp(0.01, 0.25)) {
                    report.stop_reason = "用户手动停止".to_string();
                    return;
                }
                let Some(f_poll) = self.grab(None) else {
                    continue;
                };
                if let Some((cx, cy)) = detect_pack_reward_popup(&f_poll) {
                    report.total_opened += 1;
                    match kind {
                        Some(TreasurePackKind::Premium) => report.premium_opened += 1,
                        _ => report.random_opened += 1,
                    }
                    let exp_rem = modal.remaining.map(|r| r.saturating_sub(1));
                    report.remaining_last = exp_rem;
                    self.emit_progress(
                        report.total_opened,
                        exp_rem,
                        &format!(
                            "{label} · 已开 {} 个 · 余 {} 个",
                            report.total_opened,
                            exp_rem.map_or("--".to_string(), |v| v.to_string())
                        ),
                    );
                    self.tap_norm(Some(&f_poll), cx, cy);
                    got_reward = true;
                    stale_clicks = 0;
                    let _ = self.sleep_check((self.step_delay_s * 0.80).clamp(0.02, 0.45));
                    break;
                }
                frame = f_poll;
            }

            if !got_reward {
                stale_clicks += 1;
                record_prebattle_event(
                    self.debug_dir.as_deref(),
                    "treasure_pack_no_reward_popup",
                    &format!("【{label}】点击开启后未检测到礼包奖励弹窗 (剩余={:?})", modal.remaining),
                    Some(&frame),
                    None,
                );
                if stale_clicks >= 2 || modal.remaining == Some(0) {
                    self.log(&format!(
                        "⚠ 【{label}】点击开启未弹出奖励窗（可能已耗尽），安全退出当前礼包窗"
                    ));
                    break;
                }
            }

            let Some(f_next) = self.grab(None) else {
                return;
            };
            frame = f_next;
        }

        // Close the pack rolling modal cleanly (`×`).
        if !self.cancelled() {
            if let Some(f_end) = self.grab(None) {
                if detect_pack_open_modal(&f_end).is_some() {
                    self.tap_norm(
                        Some(&f_end),
                        PACK_MODAL_CLOSE_X_XY.0,
                        PACK_MODAL_CLOSE_X_XY.1,
                    );
                    let _ = self.sleep_check((self.step_delay_s * 0.85).clamp(0.02, 0.45));
                }
            }
        }
    }

    pub fn run(&mut self) -> TreasurePackReport {
        let mut report = TreasurePackReport::default();
        self.log(&format!(
            "开始执行：目标=【{}】，上限={}，保留底线={}",
            self.cfg.target.label(),
            if self.cfg.max_opens == 0 {
                "全部开完".to_string()
            } else {
                format!("{}个", self.cfg.max_opens)
            },
            self.cfg.reserve_packs
        ));

        let Some(frame) = self.ensure_bag_open(&mut report) else {
            return report;
        };

        // If user already had a pack modal or reward popup open when clicking Start, drain it first!
        if detect_pack_open_modal(&frame).is_some() || detect_pack_reward_popup(&frame).is_some() {
            self.log("检测到当前已打开宝物礼包开启窗口，直接接管连开...");
            self.drain_open_pack_modal(frame, None, &mut report);
            if self.cancelled()
                || report.disconnected_or_login
                || (self.cfg.max_opens > 0 && report.total_opened >= self.cfg.max_opens)
            {
                self.finish_and_close_bag(&mut report);
                return report;
            }
        }

        for &kind in self.cfg.target.kinds() {
            if self.cancelled() || report.disconnected_or_login {
                break;
            }
            if self.cfg.max_opens > 0 && report.total_opened >= self.cfg.max_opens {
                report.stop_reason = format!("已达到设定开启上限 ({} 个)", self.cfg.max_opens);
                break;
            }
            let Some(cur_bag) = self.grab(None) else {
                break;
            };
            if !is_bag_open(&cur_bag) {
                break;
            }
            // Re-tap `其他` tab for each kind so page resets cleanly back to page 1.
            let Some(f_other) = self.switch_to_other_tab(&cur_bag) else {
                break;
            };
            if let Some(f_modal) = self.open_pack_modal_for_kind(f_other, kind) {
                self.drain_open_pack_modal(f_modal, Some(kind), &mut report);
            } else {
                self.log(&format!("ℹ 背包【其他】中未发现【{}】，已跳过", kind.label()));
            }
        }

        if report.stop_reason.is_empty() {
            report.stop_reason = if report.total_opened > 0 {
                format!(
                    "完成：共开启 {} 个（随机 {} / 精品 {}）",
                    report.total_opened, report.random_opened, report.premium_opened
                )
            } else {
                format!("背包中暂无可开启的【{}】", self.cfg.target.label())
            };
            self.log(&format!("✓ {}", report.stop_reason));
        }

        self.finish_and_close_bag(&mut report);
        report
    }

    fn finish_and_close_bag(&mut self, report: &mut TreasurePackReport) {
        if self.cancelled() || !self.cfg.close_bag_on_finish {
            report.closed_cleanly = !self.cfg.close_bag_on_finish;
            return;
        }
        let Some(mut frame) = self.grab(None) else {
            return;
        };
        if let Some((cx, cy)) = detect_pack_reward_popup(&frame) {
            self.tap_norm(Some(&frame), cx, cy);
            let _ = self.sleep_check((self.step_delay_s * 0.7).clamp(0.02, 0.40));
            if let Some(f2) = self.grab(None) {
                frame = f2;
            }
        }
        if detect_pack_open_modal(&frame).is_some() {
            self.tap_norm(
                Some(&frame),
                PACK_MODAL_CLOSE_X_XY.0,
                PACK_MODAL_CLOSE_X_XY.1,
            );
            let _ = self.sleep_check((self.step_delay_s * 0.7).clamp(0.02, 0.40));
            if let Some(f2) = self.grab(None) {
                frame = f2;
            }
        }
        for _ in 0..2 {
            if !is_bag_open(&frame) {
                report.closed_cleanly = true;
                self.log("✓ 已关闭【我的背包】并返回主城");
                return;
            }
            self.tap_norm(Some(&frame), BAG_CLOSE_X_XY.0, BAG_CLOSE_X_XY.1);
            if !self.sleep_check((self.step_delay_s * 0.85).clamp(0.02, 0.45)) {
                return;
            }
            if let Some(f2) = self.grab(None) {
                frame = f2;
            }
        }
        report.closed_cleanly = !is_bag_open(&frame);
    }
}
