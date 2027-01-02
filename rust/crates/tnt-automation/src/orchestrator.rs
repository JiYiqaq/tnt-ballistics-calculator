//! Full-lifecycle multi-instance / multi-account automation orchestrator and self-healing watchdog.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Local;
use serde::{Deserialize, Serialize};
use tnt_core::physics::PhysicsParams;
use tnt_core::server_registry::{ServerManifest, ServerRegistry};
use tnt_platform::account_vault::{AccountVault, ServerAccount};
use tnt_platform::adb_driver::AdbDriver;
use tnt_platform::emulator_manager::EmulatorManager;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    classify_game_scene, configure_onnx_concurrency, detect_login_or_splash_screen,
    detect_lucky_popup, detect_lucky_popup_with_open_hint, detect_lucky_star_open,
    detect_pack_open_modal, detect_pack_reward_popup, detect_room_matching_countdown,
    detect_server_disconnected_banner, detect_settlement_or_popup, detect_start_game_button,
    detect_startup_crash_report_screen, find_dock_bag_button, get_onnx_concurrency_config,
    is_bag_open, load_template_arc, match_template_ncc, RgbF32, TreasurePackTarget,
    LUCKY_STAR_CLOSE_X_XY, MINIMAP_ROI, PACK_MODAL_CLOSE_X_XY, SCENE_BATTLE, SCENE_ROOM, WIND_ROI,
};

use crate::auto_farm::{AutoFarmConfig, AutoFarmStats, SniperAutoFarmer};
use crate::city_tools_flow::{
    LuckyStarConfig, LuckyStarRunner, TreasurePackConfig, TreasurePackRunner,
};
use crate::daily_rewards::{
    detect_reward_confirm_button, detect_signin_book_open, SignInBookInspector,
};
use crate::loadout_flow::LoadoutInspector;
use crate::recorder::record_prebattle_event;

/// User-selectable feature switches for the full-lifecycle automation agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutomationPipelineConfig {
    pub auto_boot_emulator: bool,
    pub auto_launch_and_login: bool,
    pub auto_daily_signin: bool,
    pub verify_and_equip_loadout: bool,
    pub stop_if_loadout_missing: bool,
    pub auto_enter_hall_create_room: bool,
    pub run_sniper_farm: bool,
    pub watchdog_auto_heal: bool,
    pub max_watchdog_retries: u32,
    pub respect_daily_quota: bool,
    /// `"none" | "continue_farming" | "close_app" | "quit_emulator"`
    pub post_finish_action: String,
    pub concurrent_multi_instance: bool,

    pub adb_path: String,
    pub combat_mode: String,
    pub use_sniper_skill: bool,
    pub afk_turn_action: String,
    pub ballistic_tactic: String,
    pub ballistic_allow_slope_walk: bool,
    pub ballistic_allow_flight_escape: bool,
    pub ballistic_all_in_props: bool,
    pub ballistic_use_ultimate: bool,
    pub ballistic_ult_pierces_terrain: bool,
    pub ballistic_weapon_crater_mode: String,
    pub auto_start_in_room: bool,
    pub power_ms_per_force: f64,
    pub power_offset_ms: f64,
    pub physics_params: Option<PhysicsParams>,
    pub self_buff_taps: u32,
    pub self_move_hold_ms: i32,
    pub self_fire_hold_ms: i32,
    pub manual_max_matches: u32,
    pub auto_dismiss_popups: bool,
    pub quick_flip_card: bool,
    pub save_debug_screens: bool,
    pub fallback_team: String,

    /// Optional standalone Main City utility mode: `"none" | "lucky_star" | "treasure_pack"`.
    pub utility_task: String,
    pub lucky_max_draws: u32,
    pub lucky_reserve_stars: u32,
    pub lucky_close_on_finish: bool,
    /// `"both" | "random_only" | "premium_only"`
    pub pack_target: String,
    pub pack_max_opens: u32,
    pub pack_reserve_packs: u32,
    pub pack_close_on_finish: bool,
}

impl Default for AutomationPipelineConfig {
    fn default() -> Self {
        Self {
            auto_boot_emulator: true,
            auto_launch_and_login: true,
            auto_daily_signin: true,
            verify_and_equip_loadout: true,
            stop_if_loadout_missing: false,
            auto_enter_hall_create_room: true,
            run_sniper_farm: true,
            watchdog_auto_heal: true,
            max_watchdog_retries: 4,
            respect_daily_quota: true,
            post_finish_action: "none".to_string(),
            concurrent_multi_instance: false,
            adb_path: String::new(),
            combat_mode: "sniper_farm".to_string(),
            use_sniper_skill: true,
            afk_turn_action: "self_damage".to_string(),
            ballistic_tactic: "smart_siege".to_string(),
            ballistic_allow_slope_walk: true,
            ballistic_allow_flight_escape: true,
            ballistic_all_in_props: true,
            ballistic_use_ultimate: true,
            ballistic_ult_pierces_terrain: false,
            ballistic_weapon_crater_mode: "auto".to_string(),
            auto_start_in_room: true,
            power_ms_per_force: 50.95,
            power_offset_ms: 152.0,
            physics_params: None,
            self_buff_taps: 2,
            self_move_hold_ms: 240,
            self_fire_hold_ms: 65,
            manual_max_matches: 0,
            auto_dismiss_popups: true,
            quick_flip_card: true,
            save_debug_screens: true,
            fallback_team: "red".to_string(),
            utility_task: "none".to_string(),
            lucky_max_draws: 0,
            lucky_reserve_stars: 0,
            lucky_close_on_finish: true,
            pack_target: "both".to_string(),
            pack_max_opens: 0,
            pack_reserve_packs: 0,
            pack_close_on_finish: true,
        }
    }
}

/// One queued automation assignment (Emulator Instance + Target Server + Account).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutomationJob {
    pub emulator_index: u32,
    pub server_id: String,
    #[serde(default)]
    pub account_id: String,
}

/// Unified high-level screen classifier covering login, city, bag, game hall, room, and battle.
pub fn detect_lifecycle_screen(frame: &RgbFrame) -> &'static str {
    let h = frame.height as usize;
    let w = frame.width as usize;
    if h < 120 || w < 200 || frame.data.len() < h * w * 3 {
        return "unknown";
    }
    if detect_server_disconnected_banner(frame) {
        return "disconnected";
    }
    let ls = detect_login_or_splash_screen(frame);
    if ls != "none" {
        return ls;
    }
    let bag_open = is_bag_open(frame);
    if bag_open {
        // Pack reward/open modals sit on top of `我的背包`, so only probe them when bag is open!
        if detect_pack_reward_popup(frame).is_some() {
            return "pack_reward_open";
        }
        if detect_pack_open_modal(frame).is_some() {
            return "pack_modal_open";
        }
        return "bag_open";
    }
    if detect_start_game_button(frame).0 || detect_room_matching_countdown(frame).0 {
        return "room";
    }
    let lucky_open = detect_lucky_star_open(frame);
    if lucky_open || detect_lucky_popup_with_open_hint(frame, Some(false)).is_some() {
        return "lucky_star_open";
    }
    if detect_signin_book_open(frame) {
        return "signin_open";
    }
    if let Some(tpl) = load_template_arc("assets/templates/common/hdr_create_room_dlg.png") {
        if match_template_ncc(frame, &tpl, Some([0.31, 0.28, 0.46, 0.39]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.72)
        {
            return "create_room_dialog";
        }
    }
    if let Some(tpl) = load_template_arc("assets/templates/common/btn_create_room.png") {
        if match_template_ncc(frame, &tpl, Some([0.55, 0.75, 0.66, 0.82]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.83)
        {
            return "room_list";
        }
    }
    if let Some(tpl) = load_template_arc("assets/templates/common/hall_arena_mode_hdr.png") {
        if match_template_ncc(frame, &tpl, Some([0.20, 0.22, 0.40, 0.35]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.70)
        {
            return "game_hall";
        }
    }
    if let Some(tpl) = load_template_arc("assets/templates/common/city_game_hall_label.png") {
        if match_template_ncc(frame, &tpl, Some([0.50, 0.50, 0.68, 0.65]), 1080)
            .is_some_and(|(_, _, sc)| sc >= 0.68)
        {
            return "main_city";
        }
    }
    let bag_xy = find_dock_bag_button(frame);
    if bag_xy.is_some_and(|(bx, _)| (0.56..=0.67).contains(&bx)) {
        return "main_city";
    }

    let step = ((h as f64 / 225.0).round() as usize).max(1);
    let sh = h.div_ceil(step);
    let sw = w.div_ceil(step);
    let mut s_data = vec![0.0f32; sh * sw * 3];
    for r in 0..sh {
        let fy = r * step;
        for c in 0..sw {
            let fx = c * step;
            let sp = (fy * w + fx) * 3;
            let dp = (r * sw + c) * 3;
            s_data[dp] = frame.data[sp] as f32 / 255.0;
            s_data[dp + 1] = frame.data[sp + 1] as f32 / 255.0;
            s_data[dp + 2] = frame.data[sp + 2] as f32 / 255.0;
        }
    }
    let small = RgbF32 {
        height: sh,
        width: sw,
        data: s_data,
    };
    let crop = |roi: [f64; 4]| -> RgbF32 {
        let x1 = (w as f64 * roi[0]) as usize;
        let y1 = (h as f64 * roi[1]) as usize;
        let x2 = ((w as f64 * roi[2]) as usize).min(w).max(x1 + 1);
        let y2 = ((h as f64 * roi[3]) as usize).min(h).max(y1 + 1);
        let cw = x2 - x1;
        let ch = y2 - y1;
        let mut d = vec![0.0f32; ch * cw * 3];
        for r in 0..ch {
            for c in 0..cw {
                let sp = ((y1 + r) * w + (x1 + c)) * 3;
                let dp = (r * cw + c) * 3;
                d[dp] = frame.data[sp] as f32 / 255.0;
                d[dp + 1] = frame.data[sp + 1] as f32 / 255.0;
                d[dp + 2] = frame.data[sp + 2] as f32 / 255.0;
            }
        }
        RgbF32 {
            height: ch,
            width: cw,
            data: d,
        }
    };
    let mm_rgb = crop(MINIMAP_ROI);
    let wind_rgb = crop(WIND_ROI);
    let sc = classify_game_scene(
        &small,
        Some(&mm_rgb),
        Some(&wind_rgb),
        None,
        None,
        None,
        None,
        0.0,
    );
    if sc.scene == SCENE_BATTLE {
        return "battle";
    }
    if sc.scene == SCENE_ROOM {
        let has_room_structure = sc.cues.get("rm_slot").copied().unwrap_or(0.0) > 0.0
            || sc.cues.get("rm_wi").copied().unwrap_or(0.0) > 0.0
            || bag_xy.is_some_and(|(bx, _)| bx >= 0.68);
        if has_room_structure {
            return "room";
        }
    }
    "unknown"
}

/// Optional deterministic hooks for offline integration testing of `TaskOrchestrator`.
pub trait OrchestratorHooks: Send + Sync {
    fn ensure_emulator(&self, emulator_index: u32) -> bool;
    fn login_account(&self, srv: &ServerManifest, acc: &ServerAccount, pwd: &str) -> bool;
    fn run_signin(&self, srv: &ServerManifest, stage_label: &str) -> bool;
    fn check_loadout(&self, srv: &ServerManifest) -> bool;
    fn enter_arena_room(&self, srv: &ServerManifest) -> bool;
    fn return_to_city(&self, srv: &ServerManifest) -> bool;
    /// Return `(outcome, completed_count)` where `outcome` is `"DONE" | "CRASHED" | "DISCONNECTED" | "STOPPED"`.
    fn farm_matches(
        &self,
        srv: &ServerManifest,
        target_matches: u32,
        on_match: &mut dyn FnMut(),
    ) -> (String, u32);
    fn finish_cleanup(&self, emulator_index: u32, package_name: &str, action: &str);
}

type LogCb = Arc<dyn Fn(&str) + Send + Sync>;
type StatsCb = Arc<dyn Fn(&AutoFarmStats) + Send + Sync>;
type FrameCb = Arc<dyn Fn(&RgbFrame, Option<(f64, f64)>) + Send + Sync>;
type LedgerCb = Arc<dyn Fn() + Send + Sync>;
type StoppedCb = Arc<dyn Fn(&str) + Send + Sync>;
type MatchDoneCb = Arc<dyn Fn(u32) + Send + Sync>;

/// RAII scope guard adjusting ONNX concurrency slots for multi-instance execution.
struct OnnxConcurrencyGuard {
    prev_instances: usize,
}

impl OnnxConcurrencyGuard {
    fn enter(active_instances: usize) -> Self {
        let (prev_instances, _, _) = get_onnx_concurrency_config();
        configure_onnx_concurrency(active_instances.clamp(1, 2));
        Self { prev_instances }
    }
}

impl Drop for OnnxConcurrencyGuard {
    fn drop(&mut self) {
        configure_onnx_concurrency(self.prev_instances);
    }
}

/// Thread-safe full-lifecycle automation runner supporting single-instance queues & multi-instance concurrency.
pub struct TaskOrchestrator {
    pub registry: Arc<Mutex<ServerRegistry>>,
    pub vault: Arc<Mutex<AccountVault>>,
    pub cfg: AutomationPipelineConfig,
    debug_dir: Option<PathBuf>,
    shared_stats: Arc<Mutex<AutoFarmStats>>,
    stop_flag: Arc<AtomicBool>,
    running_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    on_log: Option<LogCb>,
    on_stats: Option<StatsCb>,
    on_frame: Option<FrameCb>,
    on_ledger_updated: Option<LedgerCb>,
    on_stopped: Option<StoppedCb>,
    test_hooks: Option<Arc<dyn OrchestratorHooks>>,
}

impl TaskOrchestrator {
    pub fn new(
        registry: Arc<Mutex<ServerRegistry>>,
        vault: Arc<Mutex<AccountVault>>,
        cfg: AutomationPipelineConfig,
        debug_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            registry,
            vault,
            cfg,
            debug_dir,
            shared_stats: Arc::new(Mutex::new(AutoFarmStats::default())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            running_flag: Arc::new(AtomicBool::new(false)),
            handle: None,
            on_log: None,
            on_stats: None,
            on_frame: None,
            on_ledger_updated: None,
            on_stopped: None,
            test_hooks: None,
        }
    }

    pub fn with_on_log(mut self, cb: LogCb) -> Self {
        self.on_log = Some(cb);
        self
    }

    pub fn with_on_stats(mut self, cb: StatsCb) -> Self {
        self.on_stats = Some(cb);
        self
    }

    pub fn with_on_frame(mut self, cb: FrameCb) -> Self {
        self.on_frame = Some(cb);
        self
    }

    pub fn with_on_ledger_updated(mut self, cb: LedgerCb) -> Self {
        self.on_ledger_updated = Some(cb);
        self
    }

    pub fn with_on_stopped(mut self, cb: StoppedCb) -> Self {
        self.on_stopped = Some(cb);
        self
    }

    pub fn with_test_hooks(mut self, hooks: Arc<dyn OrchestratorHooks>) -> Self {
        self.test_hooks = Some(hooks);
        self
    }

    pub fn is_running(&self) -> bool {
        self.running_flag.load(Ordering::Acquire)
    }

    pub fn stats_snapshot(&self) -> AutoFarmStats {
        self.shared_stats.lock().unwrap().clone()
    }

    pub fn stop(&self, reason: &str) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(ref cb) = self.on_log {
            cb(&format!(
                "[{}] 收到停止指令：{reason}",
                Local::now().format("%H:%M:%S")
            ));
        }
    }

    pub fn join(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    fn make_runner(&self) -> OrchestratorRunner {
        OrchestratorRunner {
            registry: Arc::clone(&self.registry),
            vault: Arc::clone(&self.vault),
            cfg: self.cfg.clone(),
            debug_dir: self.debug_dir.clone(),
            shared_stats: Arc::clone(&self.shared_stats),
            stop_flag: Arc::clone(&self.stop_flag),
            started_at: Instant::now(),
            on_log: self.on_log.clone(),
            on_stats: self.on_stats.clone(),
            on_frame: self.on_frame.clone(),
            on_ledger_updated: self.on_ledger_updated.clone(),
            test_hooks: self.test_hooks.clone(),
        }
    }

    /// Execute `jobs` synchronously (used both by background thread and offline tests).
    pub fn run_jobs_sync(&self, jobs: &[AutomationJob]) -> bool {
        let runner = self.make_runner();
        runner.run_jobs_sync(jobs)
    }

    pub fn start(&mut self, jobs: Vec<AutomationJob>) -> bool {
        if self.is_running() || jobs.is_empty() {
            return false;
        }
        self.stop_flag.store(false, Ordering::Release);
        self.running_flag.store(true, Ordering::Release);
        let runner = self.make_runner();
        let on_stopped = self.on_stopped.clone();
        let running_flag = Arc::clone(&self.running_flag);

        let builder = thread::Builder::new().name("tnt-full-orchestrator".to_string());
        match builder.spawn(move || {
            runner.set_state("BOOTING", "全自动编排启动中...", "");
            let ok = runner.run_jobs_sync(&jobs);
            let stop_reason = if runner.is_stopped() {
                "用户已停止".to_string()
            } else if !ok {
                let st = runner.shared_stats.lock().unwrap().clone();
                if st.state == "ERROR" || st.state == "PAUSED" {
                    st.detail
                } else {
                    "执行中断".to_string()
                }
            } else {
                runner.set_state("DONE", "全自动任务已完成", "全自动队列执行完毕");
                "全自动队列执行完毕".to_string()
            };
            if let Some(ref cb) = on_stopped {
                cb(&stop_reason);
            }
            running_flag.store(false, Ordering::Release);
        }) {
            Ok(h) => {
                self.handle = Some(h);
                true
            }
            Err(_) => {
                self.running_flag.store(false, Ordering::Release);
                false
            }
        }
    }
}

#[derive(Clone)]
struct OrchestratorRunner {
    registry: Arc<Mutex<ServerRegistry>>,
    vault: Arc<Mutex<AccountVault>>,
    cfg: AutomationPipelineConfig,
    debug_dir: Option<PathBuf>,
    shared_stats: Arc<Mutex<AutoFarmStats>>,
    stop_flag: Arc<AtomicBool>,
    started_at: Instant,
    on_log: Option<LogCb>,
    on_stats: Option<StatsCb>,
    on_frame: Option<FrameCb>,
    on_ledger_updated: Option<LedgerCb>,
    test_hooks: Option<Arc<dyn OrchestratorHooks>>,
}

impl OrchestratorRunner {
    fn is_stopped(&self) -> bool {
        self.stop_flag.load(Ordering::Relaxed)
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self.is_stopped() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(25)));
        }
        !self.is_stopped()
    }

    fn log(&self, msg: &str, prefix: &str) {
        if let Some(ref cb) = self.on_log {
            let ts = Local::now().format("%H:%M:%S");
            if prefix.is_empty() {
                cb(&format!("[{ts}] {msg}"));
            } else {
                cb(&format!("[{ts}] [{prefix}] {msg}"));
            }
        }
    }

    fn set_state(&self, state: &str, label: &str, detail: &str) {
        let snap = {
            let mut g = self.shared_stats.lock().unwrap();
            g.state = state.to_string();
            g.state_label = label.to_string();
            g.detail = detail.to_string();
            g.elapsed_secs = self.started_at.elapsed().as_secs_f64();
            g.clone()
        };
        if let Some(ref cb) = self.on_stats {
            cb(&snap);
        }
    }

    fn emit_frame(&self, frame: &RgbFrame, target: Option<(f64, f64)>) {
        if let Some(ref cb) = self.on_frame {
            cb(frame, target);
        }
    }

    fn run_jobs_sync(&self, jobs: &[AutomationJob]) -> bool {
        let mut by_emu: BTreeMap<u32, Vec<AutomationJob>> = BTreeMap::new();
        for j in jobs {
            by_emu.entry(j.emulator_index).or_default().push(j.clone());
        }

        if self.cfg.concurrent_multi_instance && by_emu.len() > 1 {
            let _guard = OnnxConcurrencyGuard::enter(by_emu.len());
            let mut handles = Vec::new();
            for (emu_idx, emu_jobs) in by_emu {
                let cloned = self.clone();
                handles.push(thread::spawn(move || {
                    cloned.run_instance_queue(emu_idx, &emu_jobs)
                }));
            }
            let mut all_ok = true;
            for h in handles {
                if !h.join().unwrap_or(false) {
                    all_ok = false;
                }
            }
            return all_ok;
        }

        let mut all_ok = true;
        for (emu_idx, emu_jobs) in by_emu {
            if self.is_stopped() {
                break;
            }
            if !self.run_instance_queue(emu_idx, &emu_jobs) {
                all_ok = false;
            }
        }
        all_ok
    }

    fn run_instance_queue(&self, emulator_index: u32, jobs: &[AutomationJob]) -> bool {
        let tag = format!("实例{emulator_index}");
        let mut emu_mgr = EmulatorManager::new(&self.cfg.adb_path, "");
        let mut last_pkg = String::new();
        let mut all_ok = true;

        for (job_idx, job) in jobs.iter().enumerate() {
            if self.is_stopped() {
                return false;
            }
            let srv = {
                let g = self.registry.lock().unwrap();
                g.get_server(&job.server_id).cloned()
            };
            let Some(srv) = srv else {
                self.log(&format!("✗ 未找到私服配置：{}", job.server_id), &tag);
                all_ok = false;
                continue;
            };

            let (acc, pwd): (Option<ServerAccount>, String) = if !job.account_id.is_empty() {
                let g = self.vault.lock().unwrap();
                let a = g.get_account(&job.account_id).cloned();
                let p = a
                    .as_ref()
                    .map(|ac| g.get_password(&ac.account_id()))
                    .unwrap_or_default();
                (a, p)
            } else {
                (None, String::new())
            };
            last_pkg = srv.package_name.clone();

            if self.cfg.respect_daily_quota {
                if let Some(ref ac) = acc {
                    let (rem0, done0, sign0) = {
                        let g = self.vault.lock().unwrap();
                        (
                            g.remaining_matches(
                                &srv.server_id,
                                &ac.username,
                                srv.daily_match_quota,
                                None,
                            ),
                            g.completed_today(&srv.server_id, &ac.username, None),
                            g.signin_stage_today(&srv.server_id, &ac.username, None),
                        )
                    };
                    let need_pending_signin =
                        self.cfg.auto_daily_signin && (sign0 < 1 || (done0 >= 8 && sign0 < 2));
                    let want_extra = self.cfg.post_finish_action == "continue_farming";
                    if rem0 == 0 && !need_pending_signin && !want_extra {
                        self.log(
                            &format!(
                                "🎉 账号 {} 在【{}】今日配额与签到均已完成 ({} 局)，自动跳过",
                                ac.display_label(),
                                srv.name,
                                srv.daily_match_quota
                            ),
                            &tag,
                        );
                        continue;
                    }
                }
            }

            let mut retries = 0u32;
            let anon_done = Arc::new(Mutex::new(0u32));
            let extra_farmed = Arc::new(Mutex::new(0u32));
            let mut pre_signin_done = false;
            let mut post_signin_done = false;
            let mut returned_city_after_quota = false;
            let mut farmed_in_room_since_city = false;
            let mut loadout_verified = false;
            let mut need_fresh_switch = job_idx > 0 && self.cfg.auto_launch_and_login;

            let completed_count = || -> u32 {
                if let Some(ref ac) = acc {
                    self.vault
                        .lock()
                        .unwrap()
                        .completed_today(&srv.server_id, &ac.username, None)
                } else {
                    *anon_done.lock().unwrap()
                }
            };
            let remaining_quota = || -> u32 {
                if let Some(ref ac) = acc {
                    self.vault.lock().unwrap().remaining_matches(
                        &srv.server_id,
                        &ac.username,
                        srv.daily_match_quota,
                        None,
                    )
                } else {
                    srv.daily_match_quota
                        .max(1)
                        .saturating_sub(*anon_done.lock().unwrap())
                }
            };
            let signin_stage = |pre_d: bool, post_d: bool| -> u8 {
                if let Some(ref ac) = acc {
                    self.vault
                        .lock()
                        .unwrap()
                        .signin_stage_today(&srv.server_id, &ac.username, None)
                } else if post_d {
                    2
                } else if pre_d {
                    1
                } else {
                    0
                }
            };
            let record_signin = |stage: u8, pre_d: &mut bool, post_d: &mut bool| {
                if stage >= 1 {
                    *pre_d = true;
                }
                if stage >= 2 {
                    *post_d = true;
                }
                if let Some(ref ac) = acc {
                    {
                        let mut g = self.vault.lock().unwrap();
                        g.record_signin_stage(&srv.server_id, &ac.username, stage, None);
                        let _ = g.save();
                    }
                    if let Some(ref cb) = self.on_ledger_updated {
                        cb();
                    }
                }
            };

            while !self.is_stopped() {
                let want_continue = self.cfg.respect_daily_quota
                    && self.cfg.post_finish_action == "continue_farming";
                let rem_quota = if self.cfg.respect_daily_quota {
                    remaining_quota()
                } else {
                    0
                };
                let will_farm = self.cfg.run_sniper_farm
                    && (!self.cfg.respect_daily_quota || rem_quota > 0 || want_continue);

                // ---- Deterministic Test Hooks Path ----
                if let Some(ref hooks) = self.test_hooks {
                    if self.cfg.auto_boot_emulator && !hooks.ensure_emulator(emulator_index) {
                        return false;
                    }
                    if self.cfg.auto_launch_and_login {
                        if let Some(ref ac) = acc {
                            if !hooks.login_account(&srv, ac, &pwd) {
                                return false;
                            }
                            farmed_in_room_since_city = false;
                        }
                    }
                    let daily_rem = remaining_quota();
                    let cur_st = signin_stage(pre_signin_done, post_signin_done);
                    let need_city_sign = self.cfg.auto_daily_signin
                        && ((!pre_signin_done && cur_st < 1)
                            || (!post_signin_done
                                && cur_st < 2
                                && daily_rem == 0
                                && completed_count() >= 8));
                    if need_city_sign {
                        let s_lbl = if cur_st < 1 {
                            "登录首次签到"
                        } else {
                            "满8局二次签到"
                        };
                        if !hooks.run_signin(&srv, s_lbl) {
                            return false;
                        }
                        let st_val = if daily_rem == 0 && completed_count() >= 8 {
                            2
                        } else {
                            1
                        };
                        record_signin(st_val, &mut pre_signin_done, &mut post_signin_done);
                    }
                    if will_farm
                        && self.cfg.verify_and_equip_loadout
                        && self.cfg.combat_mode != "ballistic_ai"
                        && !loadout_verified
                    {
                        if !hooks.check_loadout(&srv) {
                            return false;
                        }
                        loadout_verified = true;
                    }

                    let mut on_one_quota = || {
                        if let Some(ref ac) = acc {
                            {
                                let mut g = self.vault.lock().unwrap();
                                g.record_match_completed(&srv.server_id, &ac.username, 1, None);
                                let _ = g.save();
                            }
                            if let Some(ref cb) = self.on_ledger_updated {
                                cb();
                            }
                        } else {
                            *anon_done.lock().unwrap() += 1;
                        }
                    };

                    if self.cfg.respect_daily_quota {
                        let rem_now = remaining_quota();
                        if rem_now > 0 && self.cfg.run_sniper_farm {
                            if self.cfg.auto_enter_hall_create_room && !hooks.enter_arena_room(&srv)
                            {
                                return false;
                            }
                            farmed_in_room_since_city = true;
                            let (outcome, _) = hooks.farm_matches(&srv, rem_now, &mut on_one_quota);
                            if (outcome == "CRASHED" || outcome == "DISCONNECTED")
                                && self.cfg.watchdog_auto_heal
                            {
                                retries += 1;
                                if retries <= self.cfg.max_watchdog_retries {
                                    continue;
                                }
                                return false;
                            }
                        }
                        let need_sign2 = self.cfg.auto_daily_signin
                            && completed_count() >= 8
                            && signin_stage(pre_signin_done, post_signin_done) < 2;
                        let want_ret = farmed_in_room_since_city
                            && (need_sign2
                                || matches!(
                                    self.cfg.post_finish_action.as_str(),
                                    "none" | "continue_farming"
                                ));
                        if want_ret && !returned_city_after_quota {
                            if !hooks.return_to_city(&srv) {
                                return false;
                            }
                            returned_city_after_quota = true;
                            farmed_in_room_since_city = false;
                        }
                        if need_sign2 {
                            if !hooks.run_signin(&srv, "满8局二次签到") {
                                return false;
                            }
                            record_signin(2, &mut pre_signin_done, &mut post_signin_done);
                        }
                        if want_continue && self.cfg.run_sniper_farm {
                            let manual_max = self.cfg.manual_max_matches;
                            let cont_target = if manual_max == 0 {
                                0
                            } else {
                                manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                            };
                            if manual_max == 0 || cont_target > 0 {
                                if self.cfg.auto_enter_hall_create_room
                                    && !hooks.enter_arena_room(&srv)
                                {
                                    return false;
                                }
                                let ef_c = Arc::clone(&extra_farmed);
                                let mut on_extra = || {
                                    *ef_c.lock().unwrap() += 1;
                                    on_one_quota();
                                };
                                let (out2, _) =
                                    hooks.farm_matches(&srv, cont_target, &mut on_extra);
                                if (out2 == "CRASHED" || out2 == "DISCONNECTED")
                                    && self.cfg.watchdog_auto_heal
                                {
                                    retries += 1;
                                    if retries <= self.cfg.max_watchdog_retries {
                                        continue;
                                    }
                                    return false;
                                }
                            }
                        }
                    } else {
                        let manual_max = self.cfg.manual_max_matches;
                        let run_target = if manual_max == 0 {
                            0
                        } else {
                            manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                        };
                        let sign2_milestone = 8u32.max(srv.daily_match_quota);
                        let rem_to_sign2 = if self.cfg.auto_daily_signin
                            && signin_stage(pre_signin_done, post_signin_done) < 2
                        {
                            sign2_milestone.saturating_sub(completed_count())
                        } else {
                            0
                        };
                        let split_for_sign2 = self.cfg.run_sniper_farm
                            && rem_to_sign2 > 0
                            && (manual_max == 0 || run_target > rem_to_sign2);
                        let first_target = if split_for_sign2 {
                            rem_to_sign2
                        } else {
                            run_target
                        };

                        if self.cfg.auto_enter_hall_create_room && !hooks.enter_arena_room(&srv) {
                            return false;
                        }
                        if self.cfg.run_sniper_farm && (manual_max == 0 || first_target > 0) {
                            let ef_c = Arc::clone(&extra_farmed);
                            let mut on_man = || {
                                *ef_c.lock().unwrap() += 1;
                                on_one_quota();
                            };
                            farmed_in_room_since_city = true;
                            let (out, _) = hooks.farm_matches(&srv, first_target, &mut on_man);
                            if (out == "CRASHED" || out == "DISCONNECTED")
                                && self.cfg.watchdog_auto_heal
                            {
                                retries += 1;
                                if retries <= self.cfg.max_watchdog_retries {
                                    continue;
                                }
                                return false;
                            }
                        }

                        if self.cfg.auto_daily_signin
                            && completed_count() >= 8
                            && signin_stage(pre_signin_done, post_signin_done) < 2
                        {
                            if farmed_in_room_since_city {
                                if !hooks.return_to_city(&srv) {
                                    return false;
                                }
                                farmed_in_room_since_city = false;
                            }
                            if !hooks.run_signin(&srv, "满8局二次签到") {
                                return false;
                            }
                            record_signin(2, &mut pre_signin_done, &mut post_signin_done);

                            if split_for_sign2 {
                                let rem_after = if manual_max == 0 {
                                    0
                                } else {
                                    manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                                };
                                if manual_max == 0 || rem_after > 0 {
                                    if self.cfg.auto_enter_hall_create_room
                                        && !hooks.enter_arena_room(&srv)
                                    {
                                        return false;
                                    }
                                    let ef_c2 = Arc::clone(&extra_farmed);
                                    let mut on_man2 = || {
                                        *ef_c2.lock().unwrap() += 1;
                                        on_one_quota();
                                    };
                                    let (out_cont, _) =
                                        hooks.farm_matches(&srv, rem_after, &mut on_man2);
                                    if (out_cont == "CRASHED" || out_cont == "DISCONNECTED")
                                        && self.cfg.watchdog_auto_heal
                                    {
                                        retries += 1;
                                        if retries <= self.cfg.max_watchdog_retries {
                                            continue;
                                        }
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }

                // ---- Production Execution Path ----
                self.set_state("BOOTING", &format!("准备模拟器 [{emulator_index}]"), &srv.name);
                let mut driver_opt = if self.cfg.auto_boot_emulator {
                    emu_mgr.ensure_instance_ready(
                        emulator_index,
                        90.0,
                        Some(&self.stop_flag),
                        Some(|m: &str| self.log(m, &tag)),
                    )
                } else {
                    let inst = emu_mgr.get_instance(emulator_index);
                    let mut d = inst
                        .as_ref()
                        .and_then(|i| emu_mgr.bind_driver_for_instance(i));
                    if d.is_none() {
                        let mut fb = AdbDriver::new(&self.cfg.adb_path, "");
                        if fb.connect_first_available("").is_some() {
                            d = Some(fb);
                        }
                    }
                    d
                };

                let Some(ref mut driver) = driver_opt else {
                    let err = if emu_mgr.last_error.is_empty() {
                        "无法连接模拟器 ADB".to_string()
                    } else {
                        emu_mgr.last_error.clone()
                    };
                    self.log(&format!("✗ {err}"), &tag);
                    self.set_state("ERROR", "模拟器连接失败", &err);
                    return false;
                };

                let pkgs = driver.list_third_party_packages();
                if !pkgs.is_empty() {
                    let mut rg = self.registry.lock().unwrap();
                    rg.record_scanned_packages(&format!("ldplayer:{emulator_index}"), &pkgs);
                    for s in &mut rg.servers {
                        if pkgs.iter().any(|p| p == &s.package_name)
                            && s.launcher_component.trim().is_empty()
                        {
                            let comp = driver.resolve_launcher_component(&s.package_name);
                            if !comp.is_empty() {
                                s.launcher_component = comp;
                            }
                        }
                    }
                    let _ = rg.save();
                }

                // Step B: Launch app & login
                if self.cfg.auto_launch_and_login || retries > 0 {
                    let mut already_at_login = false;
                    if retries > 0
                        && !need_fresh_switch
                        && driver.get_top_package() == srv.package_name
                    {
                        if let Some(pf) = driver.capture_frame() {
                            if detect_login_or_splash_screen(&pf) != "none" {
                                already_at_login = true;
                            }
                        }
                    }
                    let force_restart = need_fresh_switch || (retries > 0 && !already_at_login);
                    let ok_login = self.launch_and_login(
                        driver,
                        &srv,
                        acc.as_ref(),
                        &pwd,
                        force_restart,
                        &tag,
                    );
                    need_fresh_switch = false;
                    if !ok_login {
                        retries += 1;
                        if self.cfg.watchdog_auto_heal && retries <= self.cfg.max_watchdog_retries {
                            self.log(
                                &format!(
                                    "⚠ 登录进主城未成功，触发看门狗第 {retries}/{} 次重试...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }
                        self.set_state(
                            "ERROR",
                            "登录流程失败",
                            &format!("{} 未能进入主城", srv.name),
                        );
                        all_ok = false;
                        break;
                    }
                    farmed_in_room_since_city = false;
                }

                // Step B1.5: Standalone Main City Utility Task (`lucky_star` / `treasure_pack`)
                if matches!(self.cfg.utility_task.as_str(), "lucky_star" | "treasure_pack") {
                    let task_name = self.cfg.utility_task.clone();
                    let acc_label = acc
                        .as_ref()
                        .map_or_else(|| srv.name.clone(), |a| a.display_label());
                    let prev_done = self.shared_stats.lock().unwrap().utility_done;
                    let prev_special = self.shared_stats.lock().unwrap().utility_special_hits;

                    if task_name == "lucky_star" {
                        self.set_state(
                            "LUCKY_STAR",
                            "正在执行【自动抽幸运星】",
                            &acc_label,
                        );
                        let already_in_lucky = driver.capture_frame().is_some_and(|f| {
                            detect_lucky_star_open(&f) || detect_lucky_popup(&f).is_some()
                        });
                        if !already_in_lucky && !self.return_to_main_city(driver, &srv, &tag) {
                            let on_login = driver.capture_frame().is_some_and(|f| {
                                detect_login_or_splash_screen(&f) != "none"
                                    || detect_server_disconnected_banner(&f)
                            });
                            if on_login
                                && self.cfg.auto_launch_and_login
                                && self.cfg.watchdog_auto_heal
                                && retries < self.cfg.max_watchdog_retries
                            {
                                retries += 1;
                                self.log(
                                    &format!(
                                        "⚠ 幸运星前检测到登录/断线界面，触发第 {retries}/{} 次自动重连...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                        }

                        let rep = {
                            let lcfg = LuckyStarConfig {
                                max_draws: self.cfg.lucky_max_draws,
                                reserve_stars: self.cfg.lucky_reserve_stars,
                                close_on_finish: self.cfg.lucky_close_on_finish || jobs.len() > 1,
                            };
                            let mut runner = LuckyStarRunner::new(driver, lcfg, 0.55)
                                .with_debug_dir(if self.cfg.save_debug_screens {
                                    self.debug_dir.clone()
                                } else {
                                    None
                                })
                                .with_stop_flag(Arc::clone(&self.stop_flag))
                                .with_on_log(|m| self.log(m, &tag))
                                .with_on_frame(|f, pt| self.emit_frame(f, pt))
                                .with_on_progress(|done, rem, spec, detail| {
                                    let snap = {
                                        let mut g = self.shared_stats.lock().unwrap();
                                        g.state = "LUCKY_STAR".to_string();
                                        g.state_label = "正在自动抽幸运星".to_string();
                                        g.detail = format!("{acc_label} · {detail}");
                                        g.utility_task = "lucky_star".to_string();
                                        g.utility_done = prev_done + done;
                                        g.utility_remaining = rem;
                                        g.utility_special_hits = prev_special + spec;
                                        g.elapsed_secs =
                                            (self.started_at.elapsed().as_secs_f64() * 10.0)
                                                .round()
                                                / 10.0;
                                        g.clone()
                                    };
                                    if let Some(ref cb) = self.on_stats {
                                        cb(&snap);
                                    }
                                });
                            runner.run()
                        };

                        if rep.disconnected_or_login
                            && self.cfg.watchdog_auto_heal
                            && retries < self.cfg.max_watchdog_retries
                        {
                            retries += 1;
                            self.log(
                                &format!(
                                    "🛡 幸运星过程中检测到断线/掉登，第 {retries}/{} 次自动重拉续抽...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }

                        let snap = {
                            let mut g = self.shared_stats.lock().unwrap();
                            g.utility_task = "lucky_star".to_string();
                            g.utility_done = prev_done + rep.draws_completed;
                            g.utility_remaining = rep.remaining_stars;
                            g.utility_special_hits = prev_special + rep.special_popups_handled;
                            if rep.opened {
                                g.utility_accounts_done += 1;
                            }
                            g.detail = format!("{acc_label} · {}", rep.stop_reason);
                            g.elapsed_secs =
                                (self.started_at.elapsed().as_secs_f64() * 10.0).round() / 10.0;
                            g.clone()
                        };
                        if let Some(ref cb) = self.on_stats {
                            cb(&snap);
                        }
                        if !rep.opened {
                            all_ok = false;
                        }
                        break;
                    } else {
                        self.set_state(
                            "TREASURE_PACK",
                            "正在执行【自动开宝物礼包】",
                            &acc_label,
                        );
                        let already_in_bag = driver.capture_frame().is_some_and(|f| {
                            is_bag_open(&f)
                                || detect_pack_open_modal(&f).is_some()
                                || detect_pack_reward_popup(&f).is_some()
                        });
                        if !already_in_bag && !self.return_to_main_city(driver, &srv, &tag) {
                            let on_login = driver.capture_frame().is_some_and(|f| {
                                detect_login_or_splash_screen(&f) != "none"
                                    || detect_server_disconnected_banner(&f)
                            });
                            if on_login
                                && self.cfg.auto_launch_and_login
                                && self.cfg.watchdog_auto_heal
                                && retries < self.cfg.max_watchdog_retries
                            {
                                retries += 1;
                                self.log(
                                    &format!(
                                        "⚠ 开礼包前检测到登录/断线界面，触发第 {retries}/{} 次自动重连...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                        }

                        let rep = {
                            let pcfg = TreasurePackConfig {
                                target: TreasurePackTarget::from_str_lossy(&self.cfg.pack_target),
                                max_opens: self.cfg.pack_max_opens,
                                reserve_packs: self.cfg.pack_reserve_packs,
                                close_bag_on_finish: self.cfg.pack_close_on_finish
                                    || jobs.len() > 1,
                            };
                            let mut runner = TreasurePackRunner::new(driver, pcfg, 0.50)
                                .with_debug_dir(if self.cfg.save_debug_screens {
                                    self.debug_dir.clone()
                                } else {
                                    None
                                })
                                .with_stop_flag(Arc::clone(&self.stop_flag))
                                .with_on_log(|m| self.log(m, &tag))
                                .with_on_frame(|f, pt| self.emit_frame(f, pt))
                                .with_on_progress(|done, rem, _, detail| {
                                    let snap = {
                                        let mut g = self.shared_stats.lock().unwrap();
                                        g.state = "TREASURE_PACK".to_string();
                                        g.state_label = "正在自动开宝物礼包".to_string();
                                        g.detail = format!("{acc_label} · {detail}");
                                        g.utility_task = "treasure_pack".to_string();
                                        g.utility_done = prev_done + done;
                                        g.utility_remaining = rem;
                                        g.elapsed_secs =
                                            (self.started_at.elapsed().as_secs_f64() * 10.0)
                                                .round()
                                                / 10.0;
                                        g.clone()
                                    };
                                    if let Some(ref cb) = self.on_stats {
                                        cb(&snap);
                                    }
                                });
                            runner.run()
                        };

                        if rep.disconnected_or_login
                            && self.cfg.watchdog_auto_heal
                            && retries < self.cfg.max_watchdog_retries
                        {
                            retries += 1;
                            self.log(
                                &format!(
                                    "🛡 开礼包过程中检测到断线/掉登，第 {retries}/{} 次自动重拉续开...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }

                        let snap = {
                            let mut g = self.shared_stats.lock().unwrap();
                            g.utility_task = "treasure_pack".to_string();
                            g.utility_done = prev_done + rep.total_opened;
                            g.utility_remaining = rep.remaining_last;
                            if rep.bag_opened {
                                g.utility_accounts_done += 1;
                            }
                            g.detail = format!("{acc_label} · {}", rep.stop_reason);
                            g.elapsed_secs =
                                (self.started_at.elapsed().as_secs_f64() * 10.0).round() / 10.0;
                            g.clone()
                        };
                        if let Some(ref cb) = self.on_stats {
                            cb(&snap);
                        }
                        if !rep.bag_opened {
                            all_ok = false;
                        }
                        break;
                    }
                }

                // Step B2: Stage 1 Sign-in
                let daily_rem_prod = remaining_quota();
                let st_now = signin_stage(pre_signin_done, post_signin_done);
                let need_city_signin = self.cfg.auto_daily_signin
                    && ((!pre_signin_done && st_now < 1)
                        || (!post_signin_done
                            && st_now < 2
                            && daily_rem_prod == 0
                            && completed_count() >= 8));
                if need_city_signin {
                    let is_s2 = st_now >= 1 && completed_count() >= 8;
                    let s_label = if is_s2 { "满8局二次签到" } else { "登录首次签到" };
                    self.set_state(
                        if is_s2 { "DAILY_SIGNIN_2" } else { "DAILY_SIGNIN_1" },
                        if is_s2 {
                            "主城补领第 2 次【签到本】奖励"
                        } else {
                            "主城打开【签到本】首次签到"
                        },
                        &srv.name,
                    );
                    if self.return_to_main_city(driver, &srv, &tag) {
                        let s_rep = {
                            let mut insp = SignInBookInspector::new(driver, &srv, 0.90)
                                .with_stop_flag(Arc::clone(&self.stop_flag))
                                .with_on_log(|m| self.log(m, &tag))
                                .with_on_frame(|f| self.emit_frame(f, None));
                            insp.run_signin_check(s_label, 2)
                        };
                        if s_rep.opened {
                            let claimed_both = is_s2
                                || s_rep.claims_clicked >= 2
                                || (daily_rem_prod == 0 && completed_count() >= 8);
                            record_signin(
                                if claimed_both { 2 } else { 1 },
                                &mut pre_signin_done,
                                &mut post_signin_done,
                            );
                        } else if self.cfg.save_debug_screens {
                            let f_fail = driver.capture_frame();
                            record_prebattle_event(
                                self.debug_dir.as_deref(),
                                "signin_open_failed",
                                &format!("{} {s_label} 未能打开签到本", srv.name),
                                f_fail.as_ref(),
                                None,
                            );
                        }
                    } else {
                        let on_login = driver
                            .capture_frame()
                            .is_some_and(|f| detect_login_or_splash_screen(&f) != "none");
                        if on_login {
                            if self.cfg.auto_launch_and_login
                                && retries < self.cfg.max_watchdog_retries
                            {
                                retries += 1;
                                self.log(
                                    &format!(
                                        "⚠ 检测到游戏仍在开屏/登录界面，先返回执行自动登录 (第 {retries}/{} 次)...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                            let msg = "当前停留在开屏/登录界面且未完成登录，已安全暂停";
                            self.log(&format!("⚠ {msg}"), &tag);
                            self.set_state("PAUSED", "等待登录", msg);
                            return false;
                        }
                        self.log("⚠ 当前界面无法退回主城打开签到本，先继续后续流程", &tag);
                    }
                }

                // Step C: Pre-battle Loadout Check (skipped in ballistic_ai!)
                if will_farm
                    && self.cfg.verify_and_equip_loadout
                    && self.cfg.combat_mode != "ballistic_ai"
                    && !loadout_verified
                {
                    let mut cur_probe = driver.capture_frame();
                    let mut cur_scr = cur_probe
                        .as_ref()
                        .map_or("unknown", detect_lifecycle_screen);
                    if cur_scr == "exit_report" && !self.cfg.auto_launch_and_login {
                        let tap_xy = cur_probe
                            .as_ref()
                            .and_then(detect_startup_crash_report_screen)
                            .unwrap_or((
                                srv.login_layout.exit_report_continue_xy[0],
                                srv.login_layout.exit_report_continue_xy[1],
                            ));
                        self.log(
                            &format!(
                                "检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({:.3}, {:.3})...",
                                tap_xy.0, tap_xy.1
                            ),
                            &tag,
                        );
                        if let Some(ref f) = cur_probe {
                            self.emit_frame(f, Some(tap_xy));
                        }
                        driver.tap_norm(tap_xy.0, tap_xy.1);
                        if !self.sleep_check(2.2) {
                            return false;
                        }
                        cur_probe = driver.capture_frame();
                        cur_scr = cur_probe
                            .as_ref()
                            .map_or("unknown", detect_lifecycle_screen);
                    }
                    if matches!(cur_scr, "exit_report" | "splash_gate" | "login_form") {
                        if self.cfg.auto_launch_and_login
                            && retries < self.cfg.max_watchdog_retries
                        {
                            retries += 1;
                            self.log(
                                &format!(
                                    "⚠ 战前核对前检测到停留在启动检查/开屏/登录界面 ({cur_scr})，先返回自动登录 (第 {retries}/{} 次)...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }
                        let msg = "当前停留在开屏/登录界面，无法进行战前核对，请先登录";
                        self.log(&format!("⚠ {msg}"), &tag);
                        self.set_state("PAUSED", "等待登录", msg);
                        return false;
                    }
                    if cur_scr == "battle" {
                        self.log("ℹ 当前已在对局战斗中，跳过战前开包核对，直接接管当前战局", &tag);
                        loadout_verified = true;
                    } else {
                        self.set_state("LOADOUT_CHECK", "战前核对挂机/掉落装备", &srv.name);
                        let rep = {
                            let mut insp = LoadoutInspector::new(
                                driver,
                                &srv,
                                &self.cfg.combat_mode,
                                self.cfg.use_sniper_skill,
                                &self.cfg.afk_turn_action,
                                0.55,
                            )
                            .with_debug_dir(if self.cfg.save_debug_screens {
                                self.debug_dir.clone()
                            } else {
                                None
                            })
                            .with_stop_flag(Arc::clone(&self.stop_flag))
                            .with_on_log(|m| self.log(m, &tag))
                            .with_on_frame(|f| self.emit_frame(f, None));
                            insp.inspect_and_equip_all()
                        };
                        if rep.blocked_on_login {
                            if self.cfg.auto_launch_and_login
                                && retries < self.cfg.max_watchdog_retries
                            {
                                retries += 1;
                                self.log(
                                    &format!(
                                        "⚠ 开包核对时检测到游戏仍在开屏/登录界面，返回自动登录 (第 {retries}/{} 次)...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                            let msg = "当前停留在开屏/登录界面，无法打开背包，请先登录";
                            self.log(&format!("⚠ {msg}"), &tag);
                            self.set_state("PAUSED", "等待登录", msg);
                            return false;
                        }
                        if !rep.bag_opened {
                            if self.cfg.stop_if_loadout_missing {
                                let msg = "未能打开【我的背包】界面，无法核对装备，按设置已安全暂停";
                                self.log(&format!("⚠ {msg}"), &tag);
                                self.set_state("PAUSED", "打开背包失败", msg);
                                return false;
                            }
                            self.log(
                                "⚠ 未能打开【我的背包】界面，本次跳过战前装备核对，继续执行后续挂机流程",
                                &tag,
                            );
                            loadout_verified = true;
                        } else if rep.all_satisfied() {
                            loadout_verified = true;
                            self.log(
                                &format!("✓ 【{}】战前装备与宝物全部核对就绪！", srv.name),
                                &tag,
                            );
                        } else {
                            let missing = rep.missing_labels().join("、");
                            if self.cfg.stop_if_loadout_missing {
                                let msg = format!("战前装备缺失（{missing}），按设置已安全暂停");
                                self.log(&format!("⚠ {msg}"), &tag);
                                self.set_state("PAUSED", "战前装备缺失", &msg);
                                return false;
                            }
                            self.log(
                                &format!("⚠ 部分装备未找齐（{missing}），继续执行后续挂机流程"),
                                &tag,
                            );
                            loadout_verified = true;
                        }
                    }
                }

                let resolved_adb = if self.cfg.adb_path.trim().is_empty() {
                    emu_mgr.adb_path.clone()
                } else {
                    self.cfg.adb_path.clone()
                };

                // Step D & E (Mode 1: Daily Quota Farming -> Return to Main City -> 2nd Sign-in -> Optional Continue)
                if self.cfg.respect_daily_quota {
                    let rem_now = remaining_quota();
                    if rem_now > 0 && self.cfg.run_sniper_farm {
                        if self.cfg.auto_enter_hall_create_room {
                            self.set_state("ENTER_ROOM", "自动进大厅创建 1v1 房间", &srv.name);
                            if !self.navigate_to_arena_room(driver, &srv, &tag) {
                                retries += 1;
                                if self.cfg.watchdog_auto_heal
                                    && retries <= self.cfg.max_watchdog_retries
                                {
                                    self.log(
                                        &format!(
                                            "⚠ 进厅建房超时，触发看门狗第 {retries}/{} 次重启恢复...",
                                            self.cfg.max_watchdog_retries
                                        ),
                                        &tag,
                                    );
                                    continue;
                                }
                                self.set_state("ERROR", "自动建房失败", "未能进入竞技等待房间");
                                all_ok = false;
                                break;
                            }
                        }
                        farmed_in_room_since_city = true;
                        let outcome = self.run_sniper_session(
                            &resolved_adb,
                            driver.serial.clone(),
                            &srv,
                            acc.as_ref(),
                            rem_now,
                            &tag,
                            Arc::clone(&anon_done),
                            None,
                        );
                        if self.is_stopped() {
                            return false;
                        }
                        if matches!(outcome.as_str(), "CRASHED" | "DISCONNECTED" | "PAUSED")
                            && self.cfg.watchdog_auto_heal
                        {
                            retries += 1;
                            if retries <= self.cfg.max_watchdog_retries {
                                self.log(
                                    &format!(
                                        "🛡 看门狗捕获异常 ({outcome})，正在第 {retries}/{} 次自动重拉续刷...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                            self.log(
                                &format!(
                                    "✗ 连续自愈 {} 次仍异常，已安全熔断",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            all_ok = false;
                            break;
                        }
                    }

                    self.log(&format!("🎉 【{}】今日每日配额目标已完成！", srv.name), &tag);

                    // Step F: Return to Main City after quota & execute 2nd Sign-in (`满8局二次签到`)
                    let need_sign2 = self.cfg.auto_daily_signin
                        && completed_count() >= 8
                        && signin_stage(pre_signin_done, post_signin_done) < 2;
                    let want_return_home = farmed_in_room_since_city
                        && (need_sign2
                            || matches!(
                                self.cfg.post_finish_action.as_str(),
                                "none" | "continue_farming"
                            ));
                    if want_return_home && !returned_city_after_quota {
                        self.set_state("RETURN_CITY", "配额完成 · 正在退回游戏主城", &srv.name);
                        if !self.return_to_main_city(driver, &srv, &tag) {
                            retries += 1;
                            if self.cfg.watchdog_auto_heal
                                && retries <= self.cfg.max_watchdog_retries
                            {
                                self.log(
                                    &format!(
                                        "⚠ 退回主城超时，触发看门狗第 {retries}/{} 次重启回主城...",
                                        self.cfg.max_watchdog_retries
                                    ),
                                    &tag,
                                );
                                continue;
                            }
                            self.log("⚠ 未能自动退回主城界面", &tag);
                        } else {
                            returned_city_after_quota = true;
                            farmed_in_room_since_city = false;
                        }
                    }

                    if need_sign2 {
                        self.set_state(
                            "DAILY_SIGNIN_2",
                            "满 8 局达标 · 领取第 2 次签到奖励",
                            &srv.name,
                        );
                        if self.return_to_main_city(driver, &srv, &tag) {
                            let s_rep2 = {
                                let mut insp = SignInBookInspector::new(driver, &srv, 0.90)
                                    .with_stop_flag(Arc::clone(&self.stop_flag))
                                    .with_on_log(|m| self.log(m, &tag))
                                    .with_on_frame(|f| self.emit_frame(f, None));
                                insp.run_signin_check("满8局二次签到", 2)
                            };
                            if s_rep2.opened {
                                record_signin(2, &mut pre_signin_done, &mut post_signin_done);
                            }
                        }
                    }

                    // Step G: Optional post-quota continuation farming (`post_finish_action == "continue_farming"`)
                    if want_continue && self.cfg.run_sniper_farm {
                        let manual_max = self.cfg.manual_max_matches;
                        let cont_target = if manual_max == 0 {
                            0
                        } else {
                            manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                        };
                        if manual_max == 0 || cont_target > 0 {
                            let desc = if manual_max == 0 {
                                "无限循环".to_string()
                            } else {
                                format!("续刷 {cont_target} 局")
                            };
                            self.log(
                                &format!("🔄 二次签到完成，按设置重新进房继续挂机（{desc}）..."),
                                &tag,
                            );
                            if self.cfg.auto_enter_hall_create_room {
                                self.set_state(
                                    "ENTER_ROOM",
                                    "二次签到完成 · 重新进厅建房续刷",
                                    &srv.name,
                                );
                                if !self.navigate_to_arena_room(driver, &srv, &tag) {
                                    retries += 1;
                                    if self.cfg.watchdog_auto_heal
                                        && retries <= self.cfg.max_watchdog_retries
                                    {
                                        continue;
                                    }
                                    self.set_state(
                                        "ERROR",
                                        "续刷建房失败",
                                        "未能重新进入竞技等待房间",
                                    );
                                    all_ok = false;
                                    break;
                                }
                            }
                            let outcome2 = self.run_sniper_session(
                                &resolved_adb,
                                driver.serial.clone(),
                                &srv,
                                acc.as_ref(),
                                cont_target,
                                &tag,
                                Arc::clone(&anon_done),
                                Some(Arc::clone(&extra_farmed)),
                            );
                            if self.is_stopped() {
                                return false;
                            }
                            if matches!(outcome2.as_str(), "CRASHED" | "DISCONNECTED" | "PAUSED")
                                && self.cfg.watchdog_auto_heal
                            {
                                retries += 1;
                                if retries <= self.cfg.max_watchdog_retries {
                                    self.log(
                                        &format!(
                                            "🛡 续刷阶段捕获异常 ({outcome2})，第 {retries}/{} 次自动重拉...",
                                            self.cfg.max_watchdog_retries
                                        ),
                                        &tag,
                                    );
                                    continue;
                                }
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    break;
                }

                // Step D & E (Mode 2: Manual / Unlimited Match Count when `respect_daily_quota` is unchecked)
                let manual_max = self.cfg.manual_max_matches;
                let run_target = if manual_max == 0 {
                    0
                } else {
                    manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                };
                let sign2_milestone = 8u32.max(srv.daily_match_quota);
                let rem_to_sign2 = if self.cfg.auto_daily_signin
                    && signin_stage(pre_signin_done, post_signin_done) < 2
                {
                    sign2_milestone.saturating_sub(completed_count())
                } else {
                    0
                };
                let split_for_sign2 = self.cfg.run_sniper_farm
                    && rem_to_sign2 > 0
                    && (manual_max == 0 || run_target > rem_to_sign2);
                let first_target = if split_for_sign2 {
                    rem_to_sign2
                } else {
                    run_target
                };

                if self.cfg.auto_enter_hall_create_room {
                    self.set_state("ENTER_ROOM", "自动进大厅创建 1v1 房间", &srv.name);
                    if !self.navigate_to_arena_room(driver, &srv, &tag) {
                        retries += 1;
                        if self.cfg.watchdog_auto_heal
                            && retries <= self.cfg.max_watchdog_retries
                        {
                            self.log(
                                &format!(
                                    "⚠ 进厅建房超时，触发看门狗第 {retries}/{} 次重启恢复...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }
                        self.set_state("ERROR", "自动建房失败", "未能进入竞技等待房间");
                        all_ok = false;
                        break;
                    }
                }

                if self.cfg.run_sniper_farm && (manual_max == 0 || first_target > 0) {
                    if split_for_sign2 {
                        self.log(
                            &format!(
                                "📌 已启用【签到本自动双签】：先刷满 {first_target} 局达标后自动回主城二签，再继续后续挂机..."
                            ),
                            &tag,
                        );
                    }
                    farmed_in_room_since_city = true;
                    let outcome = self.run_sniper_session(
                        &resolved_adb,
                        driver.serial.clone(),
                        &srv,
                        acc.as_ref(),
                        first_target,
                        &tag,
                        Arc::clone(&anon_done),
                        Some(Arc::clone(&extra_farmed)),
                    );
                    if self.is_stopped() {
                        return false;
                    }
                    if matches!(outcome.as_str(), "CRASHED" | "DISCONNECTED" | "PAUSED")
                        && self.cfg.watchdog_auto_heal
                    {
                        retries += 1;
                        if retries <= self.cfg.max_watchdog_retries {
                            self.log(
                                &format!(
                                    "🛡 看门狗捕获异常 ({outcome})，正在第 {retries}/{} 次自动重拉续刷...",
                                    self.cfg.max_watchdog_retries
                                ),
                                &tag,
                            );
                            continue;
                        }
                        self.log(
                            &format!(
                                "✗ 连续自愈 {} 次仍异常，已安全熔断",
                                self.cfg.max_watchdog_retries
                            ),
                            &tag,
                        );
                        all_ok = false;
                        break;
                    }
                }

                if self.cfg.auto_daily_signin
                    && completed_count() >= 8
                    && signin_stage(pre_signin_done, post_signin_done) < 2
                {
                    self.set_state(
                        "DAILY_SIGNIN_2",
                        "满 8 局达标 · 退回主城领取第 2 次签到奖励",
                        &srv.name,
                    );
                    if self.return_to_main_city(driver, &srv, &tag) {
                        farmed_in_room_since_city = false;
                        let s_rep_m2 = {
                            let mut insp = SignInBookInspector::new(driver, &srv, 0.90)
                                .with_stop_flag(Arc::clone(&self.stop_flag))
                                .with_on_log(|m| self.log(m, &tag))
                                .with_on_frame(|f| self.emit_frame(f, None));
                            insp.run_signin_check("满8局二次签到", 2)
                        };
                        if s_rep_m2.opened {
                            record_signin(2, &mut pre_signin_done, &mut post_signin_done);
                        }
                    }

                    if split_for_sign2 {
                        let rem_after = if manual_max == 0 {
                            0
                        } else {
                            manual_max.saturating_sub(*extra_farmed.lock().unwrap())
                        };
                        if manual_max == 0 || rem_after > 0 {
                            let desc_m2 = if manual_max == 0 {
                                "无限循环".to_string()
                            } else {
                                format!("剩余 {rem_after} 局")
                            };
                            self.log(
                                &format!("🔄 二次签到完成，自动重返 1v1 房间继续挂机（{desc_m2}）..."),
                                &tag,
                            );
                            if self.cfg.auto_enter_hall_create_room {
                                self.set_state(
                                    "ENTER_ROOM",
                                    "二次签到完成 · 重新进厅建房续刷",
                                    &srv.name,
                                );
                                if !self.navigate_to_arena_room(driver, &srv, &tag) {
                                    retries += 1;
                                    if self.cfg.watchdog_auto_heal
                                        && retries <= self.cfg.max_watchdog_retries
                                    {
                                        continue;
                                    }
                                    self.set_state(
                                        "ERROR",
                                        "续刷建房失败",
                                        "未能重新进入竞技等待房间",
                                    );
                                    all_ok = false;
                                    break;
                                }
                            }
                            let outcome_m2 = self.run_sniper_session(
                                &resolved_adb,
                                driver.serial.clone(),
                                &srv,
                                acc.as_ref(),
                                rem_after,
                                &tag,
                                Arc::clone(&anon_done),
                                Some(Arc::clone(&extra_farmed)),
                            );
                            if self.is_stopped() {
                                return false;
                            }
                            if matches!(
                                outcome_m2.as_str(),
                                "CRASHED" | "DISCONNECTED" | "PAUSED"
                            ) && self.cfg.watchdog_auto_heal
                            {
                                retries += 1;
                                if retries <= self.cfg.max_watchdog_retries {
                                    self.log(
                                        &format!(
                                            "🛡 续刷阶段捕获异常 ({outcome_m2})，正在第 {retries}/{} 次自动重拉...",
                                            self.cfg.max_watchdog_retries
                                        ),
                                        &tag,
                                    );
                                    continue;
                                }
                                all_ok = false;
                                break;
                            }
                        }
                    }
                }
                break;
            }
        }

        // Post-queue cleanup
        if !self.is_stopped()
            && matches!(
                self.cfg.post_finish_action.as_str(),
                "close_app" | "quit_emulator"
            )
        {
            if let Some(ref hooks) = self.test_hooks {
                hooks.finish_cleanup(emulator_index, &last_pkg, &self.cfg.post_finish_action);
            } else if self.cfg.post_finish_action == "quit_emulator" {
                self.log(
                    &format!("任务全部完成，正在自动关闭模拟器实例 [{emulator_index}]..."),
                    &tag,
                );
                let _ = emu_mgr.quit_instance(emulator_index);
            } else if self.cfg.post_finish_action == "close_app" && !last_pkg.is_empty() {
                if let Some(inst) = emu_mgr.get_instance(emulator_index) {
                    if let Some(mut drv) = emu_mgr.bind_driver_for_instance(&inst) {
                        self.log(&format!("任务全部完成，正在关闭游戏进程 {last_pkg}..."), &tag);
                        let _ = drv.force_stop_package(&last_pkg);
                    }
                }
            }
        }

        all_ok
    }

    fn launch_and_login(
        &self,
        driver: &mut AdbDriver,
        srv: &ServerManifest,
        acc: Option<&ServerAccount>,
        password: &str,
        force_restart: bool,
        tag: &str,
    ) -> bool {
        let top_pkg = driver.get_top_package();
        let mut launched_fresh = false;
        if force_restart || top_pkg != srv.package_name {
            if force_restart && top_pkg == srv.package_name {
                self.log(&format!("正在重启客户端 {} 以执行干净登录...", srv.name), tag);
                driver.force_stop_package(&srv.package_name);
                if !self.sleep_check(1.2) {
                    return false;
                }
            }
            self.set_state(
                "LAUNCH_APP",
                &format!("正在启动 {}", srv.name),
                &srv.package_name,
            );
            if !driver.start_package(&srv.package_name, &srv.launcher_component) {
                self.log(&format!("✗ 启动包失败：{}", driver.last_error), tag);
                return false;
            }
            launched_fresh = true;
            if !self.sleep_check(2.5) {
                return false;
            }
        }

        let mut credentials_submitted = false;
        let mut last_exit_tap = Instant::now() - Duration::from_secs(10);
        let mut last_splash_tap = Instant::now() - Duration::from_secs(10);
        let mut last_login_tap = Instant::now() - Duration::from_secs(10);
        let mut ingame_confirm_scr = "";
        let mut ingame_confirm_hits = 0usize;
        let deadline = Instant::now() + Duration::from_secs(75);

        while Instant::now() < deadline && !self.is_stopped() {
            let Some(frame) = driver.capture_frame() else {
                if !self.sleep_check(1.0) {
                    return false;
                }
                continue;
            };
            self.emit_frame(&frame, None);
            let scr = detect_lifecycle_screen(&frame);
            let is_ingame_scr = matches!(
                scr,
                "main_city"
                    | "game_hall"
                    | "room_list"
                    | "room"
                    | "battle"
                    | "bag_open"
                    | "signin_open"
            );
            let valid_ingame = if credentials_submitted {
                is_ingame_scr
            } else if launched_fresh {
                (acc.is_none() || !force_restart) && scr == "main_city"
            } else {
                (acc.is_none() || !force_restart) && is_ingame_scr
            };

            if valid_ingame {
                let need_hits = if credentials_submitted { 1 } else { 2 };
                if scr == ingame_confirm_scr {
                    ingame_confirm_hits += 1;
                } else {
                    ingame_confirm_scr = scr;
                    ingame_confirm_hits = 1;
                }
                if ingame_confirm_hits >= need_hits {
                    self.log(&format!("✓ 已进入【{}】游戏界面 ({scr})", srv.name), tag);
                    return true;
                }
                if !self.sleep_check(0.45) {
                    return false;
                }
                continue;
            }
            ingame_confirm_scr = "";
            ingame_confirm_hits = 0;

            if scr == "exit_report" && last_exit_tap.elapsed() >= Duration::from_millis(2500) {
                let tap_xy = detect_startup_crash_report_screen(&frame).unwrap_or((
                    srv.login_layout.exit_report_continue_xy[0],
                    srv.login_layout.exit_report_continue_xy[1],
                ));
                self.set_state("LOGIN_GATE", "跳过闪退【启动检查】", &srv.name);
                driver.tap_norm(tap_xy.0, tap_xy.1);
                last_exit_tap = Instant::now();
                if !self.sleep_check(2.2) {
                    return false;
                }
                continue;
            }

            if scr == "splash_gate" && last_splash_tap.elapsed() >= Duration::from_millis(2800) {
                self.set_state("LOGIN_GATE", "点击开屏【开始游戏】", &srv.name);
                driver.tap_norm(
                    srv.login_layout.splash_start_xy[0],
                    srv.login_layout.splash_start_xy[1],
                );
                last_splash_tap = Instant::now();
                if !self.sleep_check(2.0) {
                    return false;
                }
                continue;
            }

            if scr == "login_form" && last_login_tap.elapsed() >= Duration::from_secs(5) {
                let Some(ac) = acc.filter(|_| !password.is_empty()) else {
                    self.log("⚠ 当前停在登录页，但未配置该私服的账号密码！", tag);
                    return false;
                };
                self.set_state(
                    "LOGIN_INPUT",
                    &format!("自动登录账号 {}", ac.username),
                    &srv.name,
                );
                if !driver.clear_and_input_text_norm(
                    srv.login_layout.username_box_xy[0],
                    srv.login_layout.username_box_xy[1],
                    &ac.username,
                    20,
                    0.35,
                ) {
                    return false;
                }
                if !self.sleep_check(0.35) {
                    return false;
                }
                if !driver.clear_and_input_text_norm(
                    srv.login_layout.password_box_xy[0],
                    srv.login_layout.password_box_xy[1],
                    password,
                    20,
                    0.35,
                ) {
                    return false;
                }
                if !self.sleep_check(0.45) {
                    return false;
                }
                driver.tap_norm(
                    srv.login_layout.login_btn_xy[0],
                    srv.login_layout.login_btn_xy[1],
                );
                credentials_submitted = true;
                last_login_tap = Instant::now();
                if !self.sleep_check(3.0) {
                    return false;
                }
                continue;
            }

            if credentials_submitted {
                let (kind, tap_xy) = detect_settlement_or_popup(&frame, "lobby");
                if kind == "modal_confirm" {
                    if let Some((px, py)) = tap_xy {
                        driver.tap_norm(px, py);
                        if !self.sleep_check(1.2) {
                            return false;
                        }
                        continue;
                    }
                }
            }

            if !self.sleep_check(1.2) {
                return false;
            }
        }
        false
    }

    fn navigate_to_arena_room(
        &self,
        driver: &mut AdbDriver,
        srv: &ServerManifest,
        tag: &str,
    ) -> bool {
        let nav = &srv.nav_layout;
        let deadline = Instant::now() + Duration::from_secs(45);
        while Instant::now() < deadline && !self.is_stopped() {
            let Some(frame) = driver.capture_frame() else {
                if !self.sleep_check(0.9) {
                    return false;
                }
                continue;
            };
            self.emit_frame(&frame, None);
            let scr = detect_lifecycle_screen(&frame);
            match scr {
                "room" | "battle" => {
                    self.log("✓ 已就位 1v1 竞技房间", tag);
                    return true;
                }
                "disconnected" | "splash_gate" | "login_form" => return false,
                "exit_report" => {
                    let xy = detect_startup_crash_report_screen(&frame).unwrap_or((
                        srv.login_layout.exit_report_continue_xy[0],
                        srv.login_layout.exit_report_continue_xy[1],
                    ));
                    driver.tap_norm(xy.0, xy.1);
                    if !self.sleep_check(2.2) {
                        return false;
                    }
                }
                "pack_reward_open" => {
                    if let Some((px, py)) = detect_pack_reward_popup(&frame) {
                        driver.tap_norm(px, py);
                    }
                    if !self.sleep_check(0.75) {
                        return false;
                    }
                }
                "pack_modal_open" => {
                    driver.tap_norm(PACK_MODAL_CLOSE_X_XY.0, PACK_MODAL_CLOSE_X_XY.1);
                    if !self.sleep_check(0.75) {
                        return false;
                    }
                }
                "lucky_star_open" => {
                    if let Some(popup) = detect_lucky_popup(&frame) {
                        driver.tap_norm(popup.close_x_xy.0, popup.close_x_xy.1);
                    } else {
                        driver.tap_norm(LUCKY_STAR_CLOSE_X_XY.0, LUCKY_STAR_CLOSE_X_XY.1);
                    }
                    if !self.sleep_check(0.8) {
                        return false;
                    }
                }
                "bag_open" => {
                    driver.tap_norm(0.816, 0.071);
                    if !self.sleep_check(0.8) {
                        return false;
                    }
                }
                "signin_open" => {
                    if let Some((px, py)) = detect_reward_confirm_button(&frame) {
                        driver.tap_norm(px, py);
                    } else {
                        driver.tap_norm(nav.signin_close_x_xy[0], nav.signin_close_x_xy[1]);
                    }
                    if !self.sleep_check(0.8) {
                        return false;
                    }
                }
                "main_city" => {
                    driver.tap_norm(nav.city_arena_hall_xy[0], nav.city_arena_hall_xy[1]);
                    if !self.sleep_check(1.5) {
                        return false;
                    }
                }
                "game_hall" => {
                    driver.tap_norm(nav.hall_arena_card_xy[0], nav.hall_arena_card_xy[1]);
                    if !self.sleep_check(1.3) {
                        return false;
                    }
                }
                "room_list" => {
                    driver.tap_norm(nav.hall_create_room_xy[0], nav.hall_create_room_xy[1]);
                    if !self.sleep_check(1.1) {
                        return false;
                    }
                }
                "create_room_dialog" => {
                    driver.tap_norm(nav.create_room_1v1_xy[0], nav.create_room_1v1_xy[1]);
                    if !self.sleep_check(0.35) {
                        return false;
                    }
                    driver.tap_norm(nav.create_room_random_xy[0], nav.create_room_random_xy[1]);
                    if !self.sleep_check(0.35) {
                        return false;
                    }
                    driver.tap_norm(nav.hall_confirm_create_xy[0], nav.hall_confirm_create_xy[1]);
                    if !self.sleep_check(1.5) {
                        return false;
                    }
                }
                _ => {
                    let (kind, tap_xy) = detect_settlement_or_popup(&frame, "lobby");
                    if kind == "modal_confirm" {
                        if let Some((px, py)) = tap_xy {
                            driver.tap_norm(px, py);
                        }
                    }
                    if !self.sleep_check(1.0) {
                        return false;
                    }
                }
            }
        }
        false
    }

    fn return_to_main_city(
        &self,
        driver: &mut AdbDriver,
        srv: &ServerManifest,
        tag: &str,
    ) -> bool {
        let nav = &srv.nav_layout;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline && !self.is_stopped() {
            let Some(frame) = driver.capture_frame() else {
                if !self.sleep_check(0.8) {
                    return false;
                }
                continue;
            };
            self.emit_frame(&frame, None);
            let scr = detect_lifecycle_screen(&frame);
            match scr {
                "main_city" => {
                    self.log("✓ 已回到游戏主城界面", tag);
                    return true;
                }
                "disconnected" | "splash_gate" | "login_form" => return false,
                "exit_report" => {
                    let xy = detect_startup_crash_report_screen(&frame).unwrap_or((
                        srv.login_layout.exit_report_continue_xy[0],
                        srv.login_layout.exit_report_continue_xy[1],
                    ));
                    driver.tap_norm(xy.0, xy.1);
                    if !self.sleep_check(2.2) {
                        return false;
                    }
                }
                "signin_open" => {
                    if let Some((px, py)) = detect_reward_confirm_button(&frame) {
                        driver.tap_norm(px, py);
                    } else {
                        driver.tap_norm(nav.signin_close_x_xy[0], nav.signin_close_x_xy[1]);
                    }
                    if !self.sleep_check(0.85) {
                        return false;
                    }
                }
                "pack_reward_open" => {
                    if let Some((px, py)) = detect_pack_reward_popup(&frame) {
                        driver.tap_norm(px, py);
                    }
                    if !self.sleep_check(0.75) {
                        return false;
                    }
                }
                "pack_modal_open" => {
                    driver.tap_norm(PACK_MODAL_CLOSE_X_XY.0, PACK_MODAL_CLOSE_X_XY.1);
                    if !self.sleep_check(0.75) {
                        return false;
                    }
                }
                "lucky_star_open" => {
                    if let Some(popup) = detect_lucky_popup(&frame) {
                        driver.tap_norm(popup.close_x_xy.0, popup.close_x_xy.1);
                    } else {
                        driver.tap_norm(LUCKY_STAR_CLOSE_X_XY.0, LUCKY_STAR_CLOSE_X_XY.1);
                    }
                    if !self.sleep_check(0.85) {
                        return false;
                    }
                }
                "bag_open" => {
                    driver.tap_norm(0.816, 0.071);
                    if !self.sleep_check(0.85) {
                        return false;
                    }
                }
                "create_room_dialog" => {
                    driver.tap_norm(0.608, 0.338);
                    if !self.sleep_check(0.85) {
                        return false;
                    }
                    driver.tap_norm(nav.dock_return_city_xy[0], nav.dock_return_city_xy[1]);
                    if !self.sleep_check(1.1) {
                        return false;
                    }
                }
                "room" | "room_list" | "game_hall" => {
                    if scr == "room" && detect_room_matching_countdown(&frame).0 {
                        driver.tap_norm(0.889, 0.665);
                        if !self.sleep_check(0.9) {
                            return false;
                        }
                    }
                    driver.tap_norm(nav.dock_return_city_xy[0], nav.dock_return_city_xy[1]);
                    if !self.sleep_check(1.25) {
                        return false;
                    }
                }
                _ => {
                    let (kind, tap_xy) = detect_settlement_or_popup(&frame, "lobby");
                    if matches!(kind, "modal_confirm" | "card_flip") {
                        if let Some((px, py)) = tap_xy {
                            driver.tap_norm(px, py);
                            if !self.sleep_check(1.0) {
                                return false;
                            }
                            continue;
                        }
                    }
                    driver.tap_norm(nav.dock_return_city_xy[0], nav.dock_return_city_xy[1]);
                    if !self.sleep_check(1.1) {
                        return false;
                    }
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sniper_session(
        &self,
        adb_path: &str,
        serial: String,
        srv: &ServerManifest,
        acc: Option<&ServerAccount>,
        target_matches: u32,
        tag: &str,
        anon_done: Arc<Mutex<u32>>,
        extra_counter: Option<Arc<Mutex<u32>>>,
    ) -> String {
        let farm_cfg = AutoFarmConfig {
            adb_path: adb_path.to_string(),
            device_serial: serial.clone(),
            combat_mode: self.cfg.combat_mode.clone(),
            use_sniper_skill: self.cfg.use_sniper_skill,
            afk_turn_action: self.cfg.afk_turn_action.clone(),
            ballistic_tactic: self.cfg.ballistic_tactic.clone(),
            ballistic_allow_slope_walk: self.cfg.ballistic_allow_slope_walk,
            ballistic_allow_flight_escape: self.cfg.ballistic_allow_flight_escape,
            ballistic_all_in_props: self.cfg.ballistic_all_in_props,
            ballistic_use_ultimate: self.cfg.ballistic_use_ultimate,
            ballistic_ult_pierces_terrain: self.cfg.ballistic_ult_pierces_terrain,
            ballistic_weapon_crater_mode: self.cfg.ballistic_weapon_crater_mode.clone(),
            auto_start_in_room: self.cfg.auto_start_in_room,
            power_ms_per_force: self.cfg.power_ms_per_force,
            power_offset_ms: self.cfg.power_offset_ms,
            physics_params: self.cfg.physics_params,
            self_buff_taps: self.cfg.self_buff_taps,
            self_move_hold_ms: self.cfg.self_move_hold_ms,
            self_fire_hold_ms: self.cfg.self_fire_hold_ms,
            max_matches: target_matches,
            auto_dismiss_popups: self.cfg.auto_dismiss_popups,
            quick_flip_card: self.cfg.quick_flip_card,
            save_debug_screens: self.cfg.save_debug_screens,
            fallback_team: self.cfg.fallback_team.clone(),
            units_per_screen: self
                .cfg
                .physics_params
                .map_or(12.0, |p| p.units_per_screen),
            ..Default::default()
        };

        let vault_c = Arc::clone(&self.vault);
        let shared_stats_c = Arc::clone(&self.shared_stats);
        let on_ledger_c = self.on_ledger_updated.clone();
        let on_log_match = self.on_log.clone();
        let srv_id = srv.server_id.clone();
        let srv_quota = srv.daily_match_quota;
        let srv_drop = srv.drop_summary.clone();
        let combat_mode_c = self.cfg.combat_mode.clone();
        let tag_c = tag.to_string();
        let acc_c = acc.cloned();

        let on_match_done: MatchDoneCb = Arc::new(move |_| {
            let sess_done = {
                let mut g = shared_stats_c.lock().unwrap();
                g.matches_completed += 1;
                g.matches_completed
            };
            if let Some(ref ec) = extra_counter {
                *ec.lock().unwrap() += 1;
            }
            let log_line = if let Some(ref ac) = acc_c {
                let today_done = {
                    let mut vg = vault_c.lock().unwrap();
                    let d = vg.record_match_completed(&srv_id, &ac.username, 1, None);
                    let _ = vg.save();
                    d
                };
                if combat_mode_c == "ballistic_ai" {
                    format!(
                        "⚔ AI 对战已完成第 {sess_done} 局（{} 今日累计 {today_done} 局）",
                        ac.display_label()
                    )
                } else {
                    format!(
                        "📒 账本已记录：{} 今日已完成 {today_done}/{srv_quota} 局 ({srv_drop})",
                        ac.display_label()
                    )
                }
            } else {
                *anon_done.lock().unwrap() += 1;
                if combat_mode_c == "ballistic_ai" {
                    format!("⚔ AI 对战已完成第 {sess_done} 局")
                } else {
                    format!("📒 本轮已完成 {sess_done}/{srv_quota} 局 ({srv_drop})")
                }
            };
            if let Some(ref cb) = on_log_match {
                let ts = Local::now().format("%H:%M:%S");
                if tag_c.is_empty() {
                    cb(&format!("[{ts}] {log_line}"));
                } else {
                    cb(&format!("[{ts}] [{tag_c}] {log_line}"));
                }
            }
            if let Some(ref cb) = on_ledger_c {
                cb();
            }
        });

        let srv_name = srv.name.clone();
        let shared_stats_s = Arc::clone(&self.shared_stats);
        let on_stats_c = self.on_stats.clone();
        let on_stats_fwd: StatsCb = Arc::new(move |st| {
            let snap = {
                let mut g = shared_stats_s.lock().unwrap();
                g.state = st.state.clone();
                g.state_label = format!("[{srv_name}] {}", st.state_label);
                g.detail = st.detail.clone();
                g.device_label = st.device_label.clone();
                g.sniper_shots = st.sniper_shots;
                g.self_shots = st.self_shots;
                g.pass_turns = st.pass_turns;
                g.ballistic_shots = st.ballistic_shots;
                g.ballistic_hits = st.ballistic_hits;
                g.ballistic_evaluated = st.ballistic_evaluated;
                g.flight_escapes = st.flight_escapes;
                g.popups_dismissed = st.popups_dismissed;
                g.last_power_mark = st.last_power_mark;
                g.last_target_norm = st.last_target_norm;
                g.clone()
            };
            if let Some(ref cb) = on_stats_c {
                cb(&snap);
            }
        });

        let mut farmer = SniperAutoFarmer::new(farm_cfg, self.debug_dir.clone())
            .with_driver(AdbDriver::new(adb_path, &serial))
            .with_watchdog(
                if self.cfg.watchdog_auto_heal {
                    srv.package_name.clone()
                } else {
                    String::new()
                },
                self.cfg.watchdog_auto_heal,
            )
            .with_on_match_completed(on_match_done)
            .with_on_stats(on_stats_fwd);
        if let Some(ref cb) = self.on_log {
            farmer = farmer.with_on_log(Arc::clone(cb));
        }
        if let Some(ref cb) = self.on_frame {
            farmer = farmer.with_on_frame(Arc::clone(cb));
        }

        farmer.start();
        while farmer.is_running() {
            if self.is_stopped() {
                farmer.stop("编排器停止");
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
        farmer.join();
        farmer.stats_snapshot().state
    }
}
