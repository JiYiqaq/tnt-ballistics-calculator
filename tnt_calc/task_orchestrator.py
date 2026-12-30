# -*- coding: utf-8 -*-
"""Full-lifecycle automation orchestrator, multi-instance/multi-account scheduler, and self-healing watchdog.

Coordinates:
1. Emulator cold boot & ADB framebuffer binding (`EmulatorManager`)
2. Private server launch & automatic account/password login (`ServerRegistry` + `AccountVault`)
3. Main City popup dismissal & pre-battle bag/talisman/weapon/drop-gear inspection (`LoadoutInspector`)
4. Arena Hall navigation -> 1v1 Random Matchmaking room creation
5. Handover to battle-hardened `SniperAutoFarmer` with real-time per-match quota ledger updates
6. Crash / server-disconnect / freeze self-healing watchdog (auto force-stop -> relogin -> recreate room -> resume)
7. Post-completion app stop or emulator shutdown (`quit_emulator`)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .account_vault import AccountVault, ServerAccount
from .adb_driver import AdbDriver
from .auto_farm import AutoFarmConfig, AutoFarmStats, SniperAutoFarmer
from .auto_match_recorder import record_prebattle_event
from .daily_rewards import (
    SIGNIN_CLOSE_X_XY,
    SignInBookInspector,
    detect_reward_confirm_button,
    detect_signin_book_open,
)
from .emulator_manager import EmulatorManager
from .hud_detectors import (
    detect_room_matching_countdown,
    detect_server_disconnected_banner,
    detect_settlement_or_popup,
    detect_start_game_button,
)
from .loadout_inspector import (
    LoadoutInspector,
    detect_login_or_splash_screen,
    detect_startup_crash_report_screen,
    find_dock_bag_button,
    is_bag_open,
    load_template_rgb,
    match_template_ncc,
)
from .minimap_seg import onnx_concurrency_scope
from .physics import PhysicsParams
from .server_registry import ServerManifest, ServerRegistry
from .vision import MINIMAP_ROI, SCENE_BATTLE, SCENE_ROOM, WIND_ROI, classify_game_scene


@dataclass
class AutomationPipelineConfig:
    """User-selectable feature switches for the full-lifecycle automation agent."""

    auto_boot_emulator: bool = True
    auto_launch_and_login: bool = True
    auto_daily_signin: bool = True         # Login sign-in + post-quota (8+ matches) return-to-city 2nd sign-in
    verify_and_equip_loadout: bool = True
    stop_if_loadout_missing: bool = False  # False = log warning & continue farming remaining rewards; True = pause
    auto_enter_hall_create_room: bool = True
    run_sniper_farm: bool = True
    watchdog_auto_heal: bool = True
    max_watchdog_retries: int = 4
    respect_daily_quota: bool = True
    post_finish_action: str = "none"       # "none" | "continue_farming" | "close_app" | "quit_emulator"
    concurrent_multi_instance: bool = False

    # Inherited Sniper / True Ballistic AI combat parameters
    adb_path: str = ""
    combat_mode: str = "sniper_farm"       # "sniper_farm" | "ballistic_ai"
    use_sniper_skill: bool = True          # False = skip Sniper skill (no handheld weapon / no Sniper)
    afk_turn_action: str = "self_damage"   # "self_damage" (增伤自杀) | "dig_bury" (2+3挖坑自埋) | "pass_turn" (直接PASS)
    ballistic_tactic: str = "smart_siege"  # "smart_siege" | "high_lob"
    ballistic_allow_slope_walk: bool = True
    ballistic_allow_flight_escape: bool = True
    ballistic_all_in_props: bool = True
    ballistic_use_ultimate: bool = True
    ballistic_ult_pierces_terrain: bool = False
    auto_start_in_room: bool = True
    power_ms_per_force: float = 51.25
    power_offset_ms: float = 160.0
    physics_params: Optional[PhysicsParams] = None
    self_buff_taps: int = 2
    self_move_hold_ms: int = 240
    self_fire_hold_ms: int = 65
    manual_max_matches: int = 0            # Used when respect_daily_quota is False (0 = unlimited)
    auto_dismiss_popups: bool = True
    quick_flip_card: bool = True
    save_debug_screens: bool = True
    fallback_team: str = "red"


@dataclass
class AutomationJob:
    """One queued automation assignment (Emulator Instance + Target Server + Account)."""

    emulator_index: int
    server_id: str
    account_id: str = ""  # Optional when `auto_launch_and_login` is unchecked (use current logged-in state)


def detect_lifecycle_screen(frame_u8: np.ndarray) -> str:
    """Unified high-level screen classifier covering login, city, bag, game hall, room creation, room, and battle."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return "unknown"
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return "unknown"

    if detect_server_disconnected_banner(frame_u8):
        return "disconnected"

    # 1. Login / Splash Gate
    ls = detect_login_or_splash_screen(frame_u8)
    if ls != "none":
        return ls

    # 2. Modal overlays in Main City / Hall
    if is_bag_open(frame_u8):
        return "bag_open"

    if detect_signin_book_open(frame_u8):
        return "signin_open"

    tpl_cdlg = load_template_rgb("assets/templates/common/hdr_create_room_dlg.png")
    hit_cdlg = match_template_ncc(frame_u8, tpl_cdlg, roi_norm=(0.31, 0.28, 0.46, 0.39))
    if hit_cdlg is not None and hit_cdlg[2] >= 0.72:
        return "create_room_dialog"

    tpl_rlist = load_template_rgb("assets/templates/common/btn_create_room.png")
    hit_rlist = match_template_ncc(frame_u8, tpl_rlist, roi_norm=(0.55, 0.75, 0.66, 0.82))
    if hit_rlist is not None and hit_rlist[2] >= 0.83:
        return "room_list"

    tpl_hall = load_template_rgb("assets/templates/common/hall_arena_mode_hdr.png")
    hit_hall = match_template_ncc(frame_u8, tpl_hall, roi_norm=(0.20, 0.22, 0.40, 0.35))
    if hit_hall is not None and hit_hall[2] >= 0.70:
        return "game_hall"

    # 3. Main City ('游戏大厅' castle label or city 10-icon dock bag button near x≈0.615;
    #    checked BEFORE room cues so War Academy's warm wooden book roof at bottom-right never aliases as Start Game!)
    tpl_city_hall = load_template_rgb("assets/templates/common/city_game_hall_label.png")
    hit_city = match_template_ncc(frame_u8, tpl_city_hall, roi_norm=(0.50, 0.50, 0.68, 0.65))
    if hit_city is not None and hit_city[2] >= 0.68:
        return "main_city"

    bag_xy = find_dock_bag_button(frame_u8)
    if bag_xy is not None and 0.56 <= bag_xy[0] <= 0.67:
        return "main_city"

    # 4. Explicit Waiting Room cues (orange '开始游戏' circle or active '倒计时' matchmaking box)
    if detect_start_game_button(frame_u8)[0] or detect_room_matching_countdown(frame_u8)[0]:
        return "room"

    # 5. Live Battle or fallback Room scene classification
    step = max(1, int(round(H / 225.0)))
    small = frame_u8[::step, ::step, :].astype(np.float32) / 255.0
    mm_rgb = frame_u8[
        int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
        int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
    ].astype(np.float32) / 255.0
    wind_rgb = frame_u8[
        int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
        int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
    ].astype(np.float32) / 255.0
    sc = classify_game_scene(small, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
    if sc.scene == SCENE_BATTLE:
        return "battle"
    if sc.scene == SCENE_ROOM:
        # Require at least one structural waiting-room slot cue (`rm_slot` or `rm_wi`) or room-dock bag icon
        # (`x >= 0.68`) so dark-blue sky/castle splash & login backdrops (`rm_blue + rm_fs` with zero room slots)
        # NEVER false-positive as `"room"`.
        has_room_structure = (
            sc.cues.get("rm_slot", 0.0) > 0.0
            or sc.cues.get("rm_wi", 0.0) > 0.0
            or (bag_xy is not None and bag_xy[0] >= 0.68)
        )
        if has_room_structure:
            return "room"

    return "unknown"


class TaskOrchestrator:
    """Thread-safe full-lifecycle automation runner supporting single-instance queues & multi-instance concurrency."""

    def __init__(
        self,
        registry: ServerRegistry,
        vault: AccountVault,
        pipeline_config: AutomationPipelineConfig,
        *,
        debug_dir: Optional[Path] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_stats: Optional[Callable[[AutoFarmStats], None]] = None,
        on_frame: Optional[Callable[[np.ndarray, Optional[Tuple[float, float]]], None]] = None,
        on_ledger_updated: Optional[Callable[[], None]] = None,
        on_stopped: Optional[Callable[[str], None]] = None,
        test_hooks: Optional[Any] = None,
    ) -> None:
        self.registry = registry
        self.vault = vault
        self.cfg = pipeline_config
        self.debug_dir = debug_dir
        self._on_log = on_log
        self._on_stats = on_stats
        self._on_frame = on_frame
        self._on_ledger_updated = on_ledger_updated
        self._on_stopped = on_stopped
        self._test_hooks = test_hooks

        self.stats = AutoFarmStats()
        self._vault_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_farmers: List[SniperAutoFarmer] = []

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, jobs: List[AutomationJob]) -> bool:
        if self.is_running or not jobs:
            return False
        self._stop_event.clear()
        self.stats = AutoFarmStats(
            state="BOOTING",
            state_label="全自动编排启动中...",
            started_ts=time.monotonic(),
        )
        self._thread = threading.Thread(
            target=self._thread_entry,
            args=(list(jobs),),
            name="tnt-full-orchestrator",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self, reason: str = "用户停止") -> None:
        self._stop_event.set()
        for f in list(self._active_farmers):
            if f.is_running:
                f.stop(reason)
        self._log(f"收到停止指令：{reason}")

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _log(self, msg: str, prefix: str = "") -> None:
        ts = time.strftime("%H:%M:%S")
        tag = f"[{prefix}] " if prefix else ""
        line = f"[{ts}] {tag}{msg}"
        if self._on_log is not None:
            try:
                self._on_log(line)
            except Exception:
                pass

    def _set_state(self, state: str, label: str, detail: str = "") -> None:
        self.stats.state = state
        self.stats.state_label = label
        self.stats.detail = detail
        if self._on_stats is not None:
            try:
                self._on_stats(self.stats)
            except Exception:
                pass

    def _emit_frame(self, frame_u8: np.ndarray, target: Optional[Tuple[float, float]] = None) -> None:
        if self._on_frame is not None:
            try:
                self._on_frame(frame_u8, target)
            except Exception:
                pass

    def _sleep(self, sec: float) -> bool:
        return not self._stop_event.wait(max(0.0, sec))

    def _thread_entry(self, jobs: List[AutomationJob]) -> None:
        stop_reason = "全自动队列执行完毕"
        try:
            ok = self.run_jobs_sync(jobs)
            if self._stop_event.is_set():
                stop_reason = "用户已停止"
            elif not ok and self.stats.state in ("ERROR", "PAUSED"):
                stop_reason = self.stats.detail or "执行中断"
            else:
                self._set_state("DONE", "全自动任务已完成", stop_reason)
        except Exception as exc:
            stop_reason = f"编排异常: {exc}"
            self._log(f"✗ {stop_reason}")
            self._set_state("ERROR", "编排异常", stop_reason)
        finally:
            if self._on_stopped is not None:
                try:
                    self._on_stopped(stop_reason)
                except Exception:
                    pass

    def run_jobs_sync(self, jobs: List[AutomationJob]) -> bool:
        """Execute `jobs` either grouped in parallel across distinct emulator instances or sequentially."""
        by_emu: Dict[int, List[AutomationJob]] = {}
        for j in jobs:
            by_emu.setdefault(int(j.emulator_index), []).append(j)

        if self.cfg.concurrent_multi_instance and len(by_emu) > 1:
            results: Dict[int, bool] = {}
            threads: List[threading.Thread] = []
            with onnx_concurrency_scope(len(by_emu)):
                for emu_idx, emu_jobs in by_emu.items():
                    t = threading.Thread(
                        target=lambda idx=emu_idx, jb=emu_jobs: results.__setitem__(
                            idx, self._run_instance_queue(idx, jb)
                        ),
                        name=f"tnt-inst-{emu_idx}",
                        daemon=True,
                    )
                    threads.append(t)
                    t.start()
                for t in threads:
                    t.join()
            return all(results.values())

        all_ok = True
        for emu_idx, emu_jobs in by_emu.items():
            if self._stop_event.is_set():
                break
            if not self._run_instance_queue(emu_idx, emu_jobs):
                all_ok = False
        return all_ok

    def _run_instance_queue(self, emulator_index: int, jobs: List[AutomationJob]) -> bool:
        tag = f"实例{emulator_index}"
        emu_mgr = EmulatorManager(adb_path=self.cfg.adb_path)
        last_pkg = ""
        all_ok = True

        for job_idx, job in enumerate(jobs):
            if self._stop_event.is_set():
                return False
            srv = self.registry.get_server(job.server_id)
            if srv is None:
                self._log(f"✗ 未找到私服配置：{job.server_id}", tag)
                all_ok = False
                continue

            acc: Optional[ServerAccount] = self.vault.get_account(job.account_id) if job.account_id else None
            pwd: str = self.vault.get_password(acc.account_id) if acc is not None else ""
            last_pkg = srv.package_name

            # Check remaining daily quota & sign-in stage before launching if quota tracking is enabled
            if self.cfg.respect_daily_quota and acc is not None:
                with self._vault_lock:
                    rem0 = self.vault.remaining_matches(
                        srv.server_id,
                        acc.username,
                        default_quota=srv.daily_match_quota,
                    )
                    done0 = self.vault.completed_today(srv.server_id, acc.username)
                    sign0 = self.vault.signin_stage_today(srv.server_id, acc.username)
                need_pending_signin = self.cfg.auto_daily_signin and (
                    (sign0 < 1) or (done0 >= 8 and sign0 < 2)
                )
                want_extra = self.cfg.post_finish_action == "continue_farming"
                if rem0 <= 0 and not need_pending_signin and not want_extra:
                    self._log(
                        f"🎉 账号 {acc.display_label} 在【{srv.name}】今日配额与签到均已完成 ({srv.daily_match_quota} 局)，自动跳过",
                        tag,
                    )
                    continue

            retries = 0
            anon_done_this_job = 0
            extra_farmed_this_job = 0
            pre_signin_done_this_job = False
            post_signin_done_this_job = False
            returned_city_after_quota = False
            farmed_in_room_since_city = False
            loadout_verified_this_job = False
            need_fresh_account_switch = job_idx > 0 and self.cfg.auto_launch_and_login

            def _completed_count() -> int:
                if acc is not None:
                    with self._vault_lock:
                        return self.vault.completed_today(srv.server_id, acc.username)
                return anon_done_this_job

            def _remaining_quota() -> int:
                if acc is not None:
                    with self._vault_lock:
                        return self.vault.remaining_matches(
                            srv.server_id,
                            acc.username,
                            default_quota=srv.daily_match_quota,
                        )
                quota = max(1, int(srv.daily_match_quota))
                return max(0, quota - anon_done_this_job)

            def _signin_stage() -> int:
                if acc is not None:
                    with self._vault_lock:
                        return self.vault.signin_stage_today(srv.server_id, acc.username)
                if post_signin_done_this_job:
                    return 2
                if pre_signin_done_this_job:
                    return 1
                return 0

            def _record_signin(stage: int) -> None:
                nonlocal pre_signin_done_this_job, post_signin_done_this_job
                if stage >= 1:
                    pre_signin_done_this_job = True
                if stage >= 2:
                    post_signin_done_this_job = True
                if acc is not None:
                    with self._vault_lock:
                        self.vault.record_signin_stage(srv.server_id, acc.username, stage=stage)
                        self.vault.save()
                    if self._on_ledger_updated:
                        try:
                            self._on_ledger_updated()
                        except Exception:
                            pass

            while not self._stop_event.is_set():
                want_continue = self.cfg.respect_daily_quota and (self.cfg.post_finish_action == "continue_farming")
                rem_quota = _remaining_quota() if self.cfg.respect_daily_quota else 0
                will_farm_matches = self.cfg.run_sniper_farm and (
                    (not self.cfg.respect_daily_quota) or (rem_quota > 0) or want_continue
                )

                # ---- Test hook shortcut for deterministic offline unit tests ----
                if self._test_hooks is not None:
                    if self.cfg.auto_boot_emulator and not self._test_hooks.ensure_emulator(emulator_index):
                        return False
                    if self.cfg.auto_launch_and_login and acc is not None:
                        if not self._test_hooks.login_account(srv, acc, pwd):
                            return False
                        farmed_in_room_since_city = False

                    # Stage 1 (or pending Stage 2 catch-up when resuming at >= quota matches): Main City sign-in before battle
                    daily_rem_all = _remaining_quota()
                    need_city_signin = self.cfg.auto_daily_signin and (
                        (not pre_signin_done_this_job and _signin_stage() < 1)
                        or (not post_signin_done_this_job and _signin_stage() < 2 and daily_rem_all == 0 and _completed_count() >= 8)
                    )
                    if need_city_signin:
                        s_label = "登录首次签到" if _signin_stage() < 1 else "满8局二次签到"
                        fn_sign = getattr(self._test_hooks, "run_signin", None)
                        if fn_sign is not None and not fn_sign(srv, s_label):
                            return False
                        _record_signin(2 if (daily_rem_all == 0 and _completed_count() >= 8) else 1)

                    if will_farm_matches and self.cfg.verify_and_equip_loadout and self.cfg.combat_mode != "ballistic_ai" and not loadout_verified_this_job:
                        if not self._test_hooks.check_loadout(srv):
                            return False
                        loadout_verified_this_job = True

                    def _on_one_quota() -> None:
                        nonlocal anon_done_this_job
                        if acc is not None:
                            with self._vault_lock:
                                self.vault.record_match_completed(srv.server_id, acc.username, count=1)
                                self.vault.save()
                            if self._on_ledger_updated:
                                self._on_ledger_updated()
                        else:
                            anon_done_this_job += 1

                    if self.cfg.respect_daily_quota:
                        rem_now = _remaining_quota()
                        if rem_now > 0 and self.cfg.run_sniper_farm:
                            if self.cfg.auto_enter_hall_create_room:
                                if not self._test_hooks.enter_arena_room(srv):
                                    return False
                            farmed_in_room_since_city = True
                            outcome, _ = self._test_hooks.farm_matches(srv, rem_now, _on_one_quota)
                            if outcome in ("CRASHED", "DISCONNECTED") and self.cfg.watchdog_auto_heal:
                                retries += 1
                                if retries <= self.cfg.max_watchdog_retries:
                                    continue
                                return False

                        need_sign2 = self.cfg.auto_daily_signin and (_completed_count() >= 8) and (_signin_stage() < 2)
                        want_return_home = farmed_in_room_since_city and (
                            need_sign2 or self.cfg.post_finish_action in ("none", "continue_farming")
                        )
                        if want_return_home and not returned_city_after_quota:
                            fn_ret = getattr(self._test_hooks, "return_to_city", None)
                            if fn_ret is not None and not fn_ret(srv):
                                return False
                            returned_city_after_quota = True
                            farmed_in_room_since_city = False

                        if need_sign2:
                            fn_sign = getattr(self._test_hooks, "run_signin", None)
                            if fn_sign is not None and not fn_sign(srv, "满8局二次签到"):
                                return False
                            _record_signin(2)

                        if want_continue and self.cfg.run_sniper_farm:
                            manual_max = max(0, int(self.cfg.manual_max_matches))
                            cont_target = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                            if manual_max == 0 or cont_target > 0:
                                if self.cfg.auto_enter_hall_create_room:
                                    if not self._test_hooks.enter_arena_room(srv):
                                        return False

                                def _on_one_extra() -> None:
                                    nonlocal extra_farmed_this_job
                                    extra_farmed_this_job += 1
                                    _on_one_quota()

                                outcome2, _ = self._test_hooks.farm_matches(srv, cont_target, _on_one_extra)
                                if outcome2 in ("CRASHED", "DISCONNECTED") and self.cfg.watchdog_auto_heal:
                                    retries += 1
                                    if retries <= self.cfg.max_watchdog_retries:
                                        continue
                                    return False
                    else:
                        manual_max = max(0, int(self.cfg.manual_max_matches))
                        run_target = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                        sign2_milestone = max(8, int(srv.daily_match_quota))
                        rem_to_sign2 = (
                            max(0, sign2_milestone - _completed_count())
                            if (self.cfg.auto_daily_signin and _signin_stage() < 2)
                            else 0
                        )
                        split_for_sign2 = (
                            self.cfg.run_sniper_farm
                            and rem_to_sign2 > 0
                            and (manual_max == 0 or run_target > rem_to_sign2)
                        )
                        first_target = rem_to_sign2 if split_for_sign2 else run_target

                        if self.cfg.auto_enter_hall_create_room:
                            if not self._test_hooks.enter_arena_room(srv):
                                return False
                        if self.cfg.run_sniper_farm and (manual_max == 0 or first_target > 0):
                            def _on_one_manual() -> None:
                                nonlocal extra_farmed_this_job
                                extra_farmed_this_job += 1
                                _on_one_quota()

                            farmed_in_room_since_city = True
                            outcome, _ = self._test_hooks.farm_matches(srv, first_target, _on_one_manual)
                            if outcome in ("CRASHED", "DISCONNECTED") and self.cfg.watchdog_auto_heal:
                                retries += 1
                                if retries <= self.cfg.max_watchdog_retries:
                                    continue
                                return False

                        if self.cfg.auto_daily_signin and _completed_count() >= 8 and _signin_stage() < 2:
                            if farmed_in_room_since_city:
                                fn_ret = getattr(self._test_hooks, "return_to_city", None)
                                if fn_ret is not None and not fn_ret(srv):
                                    return False
                                farmed_in_room_since_city = False
                            fn_sign = getattr(self._test_hooks, "run_signin", None)
                            if fn_sign is not None and not fn_sign(srv, "满8局二次签到"):
                                return False
                            _record_signin(2)

                            if split_for_sign2:
                                rem_after = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                                if manual_max == 0 or rem_after > 0:
                                    if self.cfg.auto_enter_hall_create_room:
                                        if not self._test_hooks.enter_arena_room(srv):
                                            return False
                                    outcome_cont, _ = self._test_hooks.farm_matches(srv, rem_after, _on_one_manual)
                                    if outcome_cont in ("CRASHED", "DISCONNECTED") and self.cfg.watchdog_auto_heal:
                                        retries += 1
                                        if retries <= self.cfg.max_watchdog_retries:
                                            continue
                                        return False
                    break

                # ---- Production Execution Path ----
                # Step A: Cold-boot or bind emulator instance
                self._set_state("BOOTING", f"准备模拟器 [{emulator_index}]", srv.name)
                if self.cfg.auto_boot_emulator:
                    driver = emu_mgr.ensure_instance_ready(
                        emulator_index,
                        stop_event=self._stop_event,
                        on_progress=lambda m: self._log(m, tag),
                    )
                else:
                    inst = emu_mgr.get_instance(emulator_index)
                    driver = emu_mgr.bind_driver_for_instance(inst) if inst is not None else None
                    if driver is None:
                        drv_fb = AdbDriver(adb_path=self.cfg.adb_path)
                        if drv_fb.connect_first_available() is not None:
                            driver = drv_fb

                if driver is None:
                    err = emu_mgr.last_error or "无法连接模拟器 ADB"
                    self._log(f"✗ {err}", tag)
                    self._set_state("ERROR", "模拟器连接失败", err)
                    return False

                # Cache installed packages passively on connection
                self.registry.scan_emulator_instance(driver, f"ldplayer:{emulator_index}")

                # Step B: Launch app & auto-login (if enabled or recovering from crash/disconnect/account switch)
                if self.cfg.auto_launch_and_login or retries > 0:
                    already_at_login = False
                    if retries > 0 and not need_fresh_account_switch and driver.get_top_package() == srv.package_name:
                        probe_login_f = driver.capture_frame()
                        if probe_login_f is not None and detect_login_or_splash_screen(probe_login_f) != "none":
                            already_at_login = True
                    ok_login = self._launch_and_login(
                        driver,
                        srv,
                        acc,
                        pwd,
                        force_restart=(need_fresh_account_switch or (retries > 0 and not already_at_login)),
                        tag=tag,
                    )
                    need_fresh_account_switch = False
                    if not ok_login:
                        retries += 1
                        if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                            self._log(f"⚠ 登录进主城未成功，触发看门狗第 {retries}/{self.cfg.max_watchdog_retries} 次重试...", tag)
                            continue
                        self._set_state("ERROR", "登录流程失败", f"{srv.name} 未能进入主城")
                        all_ok = False
                        break
                    farmed_in_room_since_city = False

                # Step B2: Stage 1 Login Sign-in (or pending Stage 2 catch-up if already >= quota matches today!)
                daily_rem_prod = _remaining_quota()
                need_city_signin_prod = self.cfg.auto_daily_signin and (
                    (not pre_signin_done_this_job and _signin_stage() < 1)
                    or (
                        not post_signin_done_this_job
                        and _signin_stage() < 2
                        and daily_rem_prod == 0
                        and _completed_count() >= 8
                    )
                )
                if need_city_signin_prod:
                    is_stage2_catchup = _signin_stage() >= 1 and _completed_count() >= 8
                    s_code = "DAILY_SIGNIN_2" if is_stage2_catchup else "DAILY_SIGNIN_1"
                    s_banner = "主城补领第 2 次【签到本】奖励" if is_stage2_catchup else "主城打开【签到本】首次签到"
                    s_label_prod = "满8局二次签到" if is_stage2_catchup else "登录首次签到"
                    self._set_state(s_code, s_banner, srv.name)
                    if self._return_to_main_city(driver, srv, tag=tag):
                        s_insp = SignInBookInspector(
                            driver=driver,
                            manifest=srv,
                            stop_event=self._stop_event,
                            on_log=lambda m: self._log(m, tag),
                            on_frame=lambda f: self._emit_frame(f, None),
                        )
                        s_rep = s_insp.run_signin_check(stage_label=s_label_prod)
                        if s_rep.opened:
                            claimed_both = (
                                is_stage2_catchup
                                or (s_rep.claims_clicked >= 2)
                                or (daily_rem_prod == 0 and _completed_count() >= 8)
                            )
                            _record_signin(2 if claimed_both else 1)
                        elif self.cfg.save_debug_screens:
                            record_prebattle_event(
                                self.debug_dir,
                                tag="signin_open_failed",
                                detail=f"{srv.name} {s_label_prod} 未能打开签到本",
                                frame=driver.capture_frame(),
                            )
                    else:
                        probe_b2 = driver.capture_frame()
                        if probe_b2 is not None and detect_login_or_splash_screen(probe_b2) != "none":
                            if self.cfg.auto_launch_and_login and retries < self.cfg.max_watchdog_retries:
                                retries += 1
                                self._log(
                                    f"⚠ 检测到游戏仍在开屏/登录界面，先返回执行自动登录 (第 {retries}/{self.cfg.max_watchdog_retries} 次)...",
                                    tag,
                                )
                                continue
                            msg = "当前停留在开屏/登录界面且未完成登录，已安全暂停"
                            self._log(f"⚠ {msg}", tag)
                            self._set_state("PAUSED", "等待登录", msg)
                            return False
                        self._log("⚠ 当前界面无法退回主城打开签到本，先继续后续流程", tag)

                # Step C: Pre-battle Bag / Talisman / Handheld Weapon / Drop-Gear Inspection
                # Active PvP (`ballistic_ai`) ALWAYS skips bag swaps to preserve the player's strongest gear!
                if will_farm_matches and self.cfg.verify_and_equip_loadout and self.cfg.combat_mode != "ballistic_ai" and not loadout_verified_this_job:
                    cur_probe = driver.capture_frame()
                    cur_scr = detect_lifecycle_screen(cur_probe) if cur_probe is not None else "unknown"
                    if cur_scr == "exit_report" and not self.cfg.auto_launch_and_login:
                        tap_xy = (
                            detect_startup_crash_report_screen(cur_probe)
                            if cur_probe is not None
                            else None
                        ) or srv.login_layout.exit_report_continue_xy
                        self._log(
                            f"检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({tap_xy[0]:.3f}, {tap_xy[1]:.3f})...",
                            tag,
                        )
                        if cur_probe is not None:
                            self._emit_frame(cur_probe, tap_xy)
                        driver.tap_norm(*tap_xy)
                        if not self._sleep(2.2):
                            return False
                        cur_probe = driver.capture_frame()
                        cur_scr = detect_lifecycle_screen(cur_probe) if cur_probe is not None else "unknown"
                    if cur_scr in ("exit_report", "splash_gate", "login_form"):
                        if self.cfg.auto_launch_and_login and retries < self.cfg.max_watchdog_retries:
                            retries += 1
                            self._log(
                                f"⚠ 战前核对前检测到停留在启动检查/开屏/登录界面 ({cur_scr})，先返回自动登录 (第 {retries}/{self.cfg.max_watchdog_retries} 次)...",
                                tag,
                            )
                            continue
                        msg = "当前停留在开屏/登录界面，无法进行战前核对，请先登录"
                        self._log(f"⚠ {msg}", tag)
                        self._set_state("PAUSED", "等待登录", msg)
                        return False
                    if cur_scr == "battle":
                        self._log("ℹ 当前已在对局战斗中，跳过战前开包核对，直接接管当前战局", tag)
                        loadout_verified_this_job = True
                    else:
                        self._set_state("LOADOUT_CHECK", "战前核对挂机/掉落装备", srv.name)
                        inspector = LoadoutInspector(
                            driver=driver,
                            manifest=srv,
                            combat_mode=self.cfg.combat_mode,
                            use_sniper_skill=self.cfg.use_sniper_skill,
                            afk_turn_action=self.cfg.afk_turn_action,
                            debug_dir=(self.debug_dir if self.cfg.save_debug_screens else None),
                            stop_event=self._stop_event,
                            on_log=lambda m: self._log(m, tag),
                            on_frame=lambda f: self._emit_frame(f, None),
                        )
                        rep = inspector.inspect_and_equip_all()
                        if rep.blocked_on_login:
                            if self.cfg.auto_launch_and_login and retries < self.cfg.max_watchdog_retries:
                                retries += 1
                                self._log(
                                    f"⚠ 开包核对时检测到游戏仍在开屏/登录界面，返回自动登录 (第 {retries}/{self.cfg.max_watchdog_retries} 次)...",
                                    tag,
                                )
                                continue
                            msg = "当前停留在开屏/登录界面，无法打开背包，请先登录"
                            self._log(f"⚠ {msg}", tag)
                            self._set_state("PAUSED", "等待登录", msg)
                            return False
                        if not rep.bag_opened:
                            if self.cfg.stop_if_loadout_missing:
                                msg = "未能打开【我的背包】界面，无法核对装备，按设置已安全暂停"
                                self._log(f"⚠ {msg}", tag)
                                self._set_state("PAUSED", "打开背包失败", msg)
                                return False
                            self._log("⚠ 未能打开【我的背包】界面，本次跳过战前装备核对，继续执行后续挂机流程", tag)
                            loadout_verified_this_job = True
                        elif rep.all_satisfied:
                            loadout_verified_this_job = True
                            self._log(f"✓ 【{srv.name}】战前装备与宝物全部核对就绪！", tag)
                        else:
                            missing_s = "、".join(rep.missing_labels)
                            if self.cfg.stop_if_loadout_missing:
                                msg = f"战前装备缺失（{missing_s}），按设置已安全暂停"
                                self._log(f"⚠ {msg}", tag)
                                self._set_state("PAUSED", "战前装备缺失", msg)
                                return False
                            self._log(f"⚠ 部分装备未找齐（{missing_s}），继续执行后续挂机流程", tag)
                            loadout_verified_this_job = True

                # Step D & E (Mode 1: Daily Quota Farming -> Return to Main City -> 2nd Sign-in -> Optional Continue)
                if self.cfg.respect_daily_quota:
                    rem_now = _remaining_quota()
                    if rem_now > 0 and self.cfg.run_sniper_farm:
                        if self.cfg.auto_enter_hall_create_room:
                            self._set_state("ENTER_ROOM", "自动进大厅创建 1v1 房间", srv.name)
                            if not self._navigate_to_arena_room(driver, srv, tag=tag):
                                retries += 1
                                if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                                    self._log(
                                        f"⚠ 进厅建房超时，触发看门狗第 {retries}/{self.cfg.max_watchdog_retries} 次重启恢复...",
                                        tag,
                                    )
                                    continue
                                self._set_state("ERROR", "自动建房失败", "未能进入竞技等待房间")
                                all_ok = False
                                break

                        farmed_in_room_since_city = True

                        def _inc_anon_q() -> None:
                            nonlocal anon_done_this_job
                            anon_done_this_job += 1

                        outcome = self._run_sniper_session(
                            driver,
                            srv,
                            acc,
                            rem_now,
                            tag=tag,
                            on_anon_match=_inc_anon_q,
                        )
                        if self._stop_event.is_set():
                            return False
                        if outcome in ("CRASHED", "DISCONNECTED", "PAUSED") and self.cfg.watchdog_auto_heal:
                            retries += 1
                            if retries <= self.cfg.max_watchdog_retries:
                                self._log(
                                    f"🛡 看门狗捕获异常 ({outcome})，正在第 {retries}/{self.cfg.max_watchdog_retries} 次自动重拉续刷...",
                                    tag,
                                )
                                continue
                            self._log(f"✗ 连续自愈 {self.cfg.max_watchdog_retries} 次仍异常，已安全熔断", tag)
                            all_ok = False
                            break

                    self._log(f"🎉 【{srv.name}】今日每日配额目标已完成！", tag)

                    # Step F: Return to Main City after quota & execute 2nd Sign-in (`满8局二次签到`)
                    need_sign2 = self.cfg.auto_daily_signin and (_completed_count() >= 8) and (_signin_stage() < 2)
                    want_return_home = farmed_in_room_since_city and (
                        need_sign2 or self.cfg.post_finish_action in ("none", "continue_farming")
                    )
                    if want_return_home and not returned_city_after_quota:
                        self._set_state("RETURN_CITY", "配额完成 · 正在退回游戏主城", srv.name)
                        if not self._return_to_main_city(driver, srv, tag=tag):
                            retries += 1
                            if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                                self._log(
                                    f"⚠ 退回主城超时，触发看门狗第 {retries}/{self.cfg.max_watchdog_retries} 次重启回主城...",
                                    tag,
                                )
                                continue
                            self._log("⚠ 未能自动退回主城界面", tag)
                        else:
                            returned_city_after_quota = True
                            farmed_in_room_since_city = False

                    if need_sign2:
                        self._set_state("DAILY_SIGNIN_2", "满 8 局达标 · 领取第 2 次签到奖励", srv.name)
                        if self._return_to_main_city(driver, srv, tag=tag):
                            s_insp2 = SignInBookInspector(
                                driver=driver,
                                manifest=srv,
                                stop_event=self._stop_event,
                                on_log=lambda m: self._log(m, tag),
                                on_frame=lambda f: self._emit_frame(f, None),
                            )
                            s_rep2 = s_insp2.run_signin_check(stage_label="满8局二次签到")
                            if s_rep2.opened:
                                _record_signin(2)

                    # Step G: Optional post-quota continuation farming (`post_finish_action == "continue_farming"`)
                    if want_continue and self.cfg.run_sniper_farm:
                        manual_max = max(0, int(self.cfg.manual_max_matches))
                        cont_target = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                        if manual_max == 0 or cont_target > 0:
                            desc = "无限循环" if manual_max == 0 else f"续刷 {cont_target} 局"
                            self._log(f"🔄 二次签到完成，按设置重新进房继续挂机（{desc}）...", tag)
                            if self.cfg.auto_enter_hall_create_room:
                                self._set_state("ENTER_ROOM", "二次签到完成 · 重新进厅建房续刷", srv.name)
                                if not self._navigate_to_arena_room(driver, srv, tag=tag):
                                    retries += 1
                                    if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                                        continue
                                    self._set_state("ERROR", "续刷建房失败", "未能重新进入竞技等待房间")
                                    all_ok = False
                                    break

                            def _inc_extra() -> None:
                                nonlocal anon_done_this_job, extra_farmed_this_job
                                extra_farmed_this_job += 1
                                anon_done_this_job += 1

                            outcome2 = self._run_sniper_session(
                                driver,
                                srv,
                                acc,
                                cont_target,
                                tag=tag,
                                on_anon_match=_inc_extra,
                            )
                            if self._stop_event.is_set():
                                return False
                            if outcome2 in ("CRASHED", "DISCONNECTED", "PAUSED") and self.cfg.watchdog_auto_heal:
                                retries += 1
                                if retries <= self.cfg.max_watchdog_retries:
                                    self._log(
                                        f"🛡 续刷阶段捕获异常 ({outcome2})，第 {retries}/{self.cfg.max_watchdog_retries} 次自动重拉...",
                                        tag,
                                    )
                                    continue
                                all_ok = False
                                break
                    break

                # Step D & E (Mode 2: Manual / Unlimited Match Count when `respect_daily_quota` is unchecked)
                manual_max = max(0, int(self.cfg.manual_max_matches))
                run_target = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                sign2_milestone = max(8, int(srv.daily_match_quota))
                rem_to_sign2 = (
                    max(0, sign2_milestone - _completed_count())
                    if (self.cfg.auto_daily_signin and _signin_stage() < 2)
                    else 0
                )
                split_for_sign2 = (
                    self.cfg.run_sniper_farm
                    and rem_to_sign2 > 0
                    and (manual_max == 0 or run_target > rem_to_sign2)
                )
                first_target = rem_to_sign2 if split_for_sign2 else run_target

                if self.cfg.auto_enter_hall_create_room:
                    self._set_state("ENTER_ROOM", "自动进大厅创建 1v1 房间", srv.name)
                    if not self._navigate_to_arena_room(driver, srv, tag=tag):
                        retries += 1
                        if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                            self._log(f"⚠ 进厅建房超时，触发看门狗第 {retries}/{self.cfg.max_watchdog_retries} 次重启恢复...", tag)
                            continue
                        self._set_state("ERROR", "自动建房失败", "未能进入竞技等待房间")
                        all_ok = False
                        break

                def _inc_manual() -> None:
                    nonlocal anon_done_this_job, extra_farmed_this_job
                    extra_farmed_this_job += 1
                    anon_done_this_job += 1

                if self.cfg.run_sniper_farm and (manual_max == 0 or first_target > 0):
                    if split_for_sign2:
                        self._log(
                            f"📌 已启用【签到本自动双签】：先刷满 {first_target} 局达标后自动回主城二签，再继续后续挂机...",
                            tag,
                        )
                    farmed_in_room_since_city = True
                    outcome = self._run_sniper_session(
                        driver,
                        srv,
                        acc,
                        first_target,
                        tag=tag,
                        on_anon_match=_inc_manual,
                    )
                    if self._stop_event.is_set():
                        return False
                    if outcome in ("CRASHED", "DISCONNECTED", "PAUSED") and self.cfg.watchdog_auto_heal:
                        retries += 1
                        if retries <= self.cfg.max_watchdog_retries:
                            self._log(
                                f"🛡 看门狗捕获异常 ({outcome})，正在第 {retries}/{self.cfg.max_watchdog_retries} 次自动重拉续刷...",
                                tag,
                            )
                            continue
                        self._log(f"✗ 连续自愈 {self.cfg.max_watchdog_retries} 次仍异常，已安全熔断", tag)
                        all_ok = False
                        break

                if self.cfg.auto_daily_signin and _completed_count() >= 8 and _signin_stage() < 2:
                    self._set_state("DAILY_SIGNIN_2", "满 8 局达标 · 退回主城领取第 2 次签到奖励", srv.name)
                    if self._return_to_main_city(driver, srv, tag=tag):
                        farmed_in_room_since_city = False
                        s_insp_m2 = SignInBookInspector(
                            driver=driver,
                            manifest=srv,
                            stop_event=self._stop_event,
                            on_log=lambda m: self._log(m, tag),
                            on_frame=lambda f: self._emit_frame(f, None),
                        )
                        s_rep_m2 = s_insp_m2.run_signin_check(stage_label="满8局二次签到")
                        if s_rep_m2.opened:
                            _record_signin(2)

                    if split_for_sign2:
                        rem_after = 0 if manual_max == 0 else max(0, manual_max - extra_farmed_this_job)
                        if manual_max == 0 or rem_after > 0:
                            desc_m2 = "无限循环" if manual_max == 0 else f"剩余 {rem_after} 局"
                            self._log(f"🔄 二次签到完成，自动重返 1v1 房间继续挂机（{desc_m2}）...", tag)
                            if self.cfg.auto_enter_hall_create_room:
                                self._set_state("ENTER_ROOM", "二次签到完成 · 重新进厅建房续刷", srv.name)
                                if not self._navigate_to_arena_room(driver, srv, tag=tag):
                                    retries += 1
                                    if self.cfg.watchdog_auto_heal and retries <= self.cfg.max_watchdog_retries:
                                        continue
                                    self._set_state("ERROR", "续刷建房失败", "未能重新进入竞技等待房间")
                                    all_ok = False
                                    break
                            outcome_m2 = self._run_sniper_session(
                                driver,
                                srv,
                                acc,
                                rem_after,
                                tag=tag,
                                on_anon_match=_inc_manual,
                            )
                            if self._stop_event.is_set():
                                return False
                            if outcome_m2 in ("CRASHED", "DISCONNECTED", "PAUSED") and self.cfg.watchdog_auto_heal:
                                retries += 1
                                if retries <= self.cfg.max_watchdog_retries:
                                    self._log(
                                        f"🛡 续刷阶段捕获异常 ({outcome_m2})，正在第 {retries}/{self.cfg.max_watchdog_retries} 次自动重拉...",
                                        tag,
                                    )
                                    continue
                                all_ok = False
                                break
                break

        # Post-queue cleanup (close game or shut down emulator instance to free RAM/GPU)
        if not self._stop_event.is_set() and self.cfg.post_finish_action in ("close_app", "quit_emulator"):
            if self._test_hooks is not None:
                self._test_hooks.finish_cleanup(emulator_index, last_pkg, self.cfg.post_finish_action)
            elif self.cfg.post_finish_action == "quit_emulator":
                self._log(f"任务全部完成，正在自动关闭模拟器实例 [{emulator_index}] 释放内存与显卡...", tag)
                emu_mgr.quit_instance(emulator_index)
            elif self.cfg.post_finish_action == "close_app" and last_pkg:
                inst = emu_mgr.get_instance(emulator_index)
                drv = emu_mgr.bind_driver_for_instance(inst) if inst is not None else None
                if drv is not None:
                    self._log(f"任务全部完成，正在关闭游戏进程 {last_pkg}...", tag)
                    drv.force_stop_package(last_pkg)

        return all_ok

    def _launch_and_login(
        self,
        driver: AdbDriver,
        srv: ServerManifest,
        acc: Optional[ServerAccount],
        password: str,
        *,
        force_restart: bool = False,
        tag: str = "",
    ) -> bool:
        """Ensure `srv.package_name` is foregrounded, pass Splash Gate, enter credentials, and reach Main City."""
        top_pkg = driver.get_top_package()
        launched_fresh = False
        if force_restart or top_pkg != srv.package_name:
            if force_restart and top_pkg == srv.package_name:
                self._log(f"正在重启客户端 {srv.name} 以执行干净登录/切号...", tag)
                driver.force_stop_package(srv.package_name)
                if not self._sleep(1.2):
                    return False
            self._set_state("LAUNCH_APP", f"正在启动 {srv.name}", srv.package_name)
            self._log(f"正在通过 ADB 拉起【{srv.name}】({srv.package_name})...", tag)
            if not driver.start_package(srv.package_name, srv.launcher_component):
                self._log(f"✗ 启动包失败：{driver.last_error}", tag)
                return False
            launched_fresh = True
            if not self._sleep(2.5):
                return False

        credentials_submitted = False
        last_exit_report_tap = 0.0
        last_splash_tap = 0.0
        last_login_tap = 0.0
        ingame_confirm_scr = ""
        ingame_confirm_hits = 0
        deadline = time.monotonic() + 75.0

        while time.monotonic() < deadline and not self._stop_event.is_set():
            frame = driver.capture_frame()
            if frame is None:
                if not self._sleep(1.0):
                    return False
                continue
            self._emit_frame(frame, None)

            scr = detect_lifecycle_screen(frame)
            if credentials_submitted:
                valid_ingame = scr in (
                    "main_city",
                    "game_hall",
                    "room_list",
                    "room",
                    "battle",
                    "bag_open",
                    "signin_open",
                )
            elif launched_fresh:
                # A freshly cold-launched game can NEVER start inside a room/hall/battle/bag;
                # before submitting credentials, only stable Main City (e.g. auto-login servers) is accepted.
                valid_ingame = (acc is None or not force_restart) and (scr == "main_city")
            else:
                valid_ingame = (acc is None or not force_restart) and scr in (
                    "main_city",
                    "game_hall",
                    "room_list",
                    "room",
                    "battle",
                    "bag_open",
                    "signin_open",
                )

            if valid_ingame:
                need_hits = 1 if credentials_submitted else 2
                if scr == ingame_confirm_scr:
                    ingame_confirm_hits += 1
                else:
                    ingame_confirm_scr = scr
                    ingame_confirm_hits = 1
                if ingame_confirm_hits >= need_hits:
                    self._log(f"✓ 已进入【{srv.name}】游戏界面 ({scr})", tag)
                    return True
                if not self._sleep(0.45):
                    return False
                continue

            ingame_confirm_scr = ""
            ingame_confirm_hits = 0

            if scr == "exit_report" and (time.monotonic() - last_exit_report_tap) >= 2.5:
                tap_xy = detect_startup_crash_report_screen(frame) or srv.login_layout.exit_report_continue_xy
                self._set_state("LOGIN_GATE", "跳过闪退【启动检查】", srv.name)
                self._log(
                    f"检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({tap_xy[0]:.3f}, {tap_xy[1]:.3f})...",
                    tag,
                )
                self._emit_frame(frame, tap_xy)
                driver.tap_norm(*tap_xy)
                last_exit_report_tap = time.monotonic()
                if not self._sleep(2.2):
                    return False
                continue

            if scr == "splash_gate" and (time.monotonic() - last_splash_tap) >= 2.8:
                self._set_state("LOGIN_GATE", "点击开屏【开始游戏】", srv.name)
                self._log("检测到开屏【开始游戏】按钮，点击进入登录页...", tag)
                driver.tap_norm(*srv.login_layout.splash_start_xy)
                last_splash_tap = time.monotonic()
                if not self._sleep(2.0):
                    return False
                continue

            if scr == "login_form" and (time.monotonic() - last_login_tap) >= 5.0:
                if acc is None or not password:
                    self._log("⚠ 当前停在账号密码登录页，但未配置该私服的账号密码！请在【账号库】中添加", tag)
                    return False
                self._set_state("LOGIN_INPUT", f"自动登录账号 {acc.username}", srv.name)
                self._log(f"检测到【账号密码登录】面板，正在自动填入账号 {acc.username} 与加密密码...", tag)
                if not driver.clear_and_input_text_norm(*srv.login_layout.username_box_xy, acc.username, clear_count=20):
                    return False
                if not self._sleep(0.35):
                    return False
                if not driver.clear_and_input_text_norm(*srv.login_layout.password_box_xy, password, clear_count=20):
                    return False
                if not self._sleep(0.45):
                    return False
                driver.tap_norm(*srv.login_layout.login_btn_xy)
                credentials_submitted = True
                last_login_tap = time.monotonic()
                if not self._sleep(3.0):
                    return False
                continue

            # Dismiss startup announcement / daily popups blocking Main City detection
            if credentials_submitted:
                kind, tap_xy = detect_settlement_or_popup(frame, "lobby")
                if kind == "modal_confirm" and tap_xy is not None:
                    self._log(f"关闭进服弹窗 ({tap_xy[0]:.3f}, {tap_xy[1]:.3f})", tag)
                    driver.tap_norm(tap_xy[0], tap_xy[1])
                    if not self._sleep(1.2):
                        return False
                    continue

            if not self._sleep(1.2):
                return False

        return False

    def _navigate_to_arena_room(self, driver: AdbDriver, srv: ServerManifest, *, tag: str = "") -> bool:
        """Navigate cleanly from Main City / Bag / Hall into a 1v1 Random Matchmaking room."""
        nav = srv.nav_layout
        deadline = time.monotonic() + 45.0

        while time.monotonic() < deadline and not self._stop_event.is_set():
            frame = driver.capture_frame()
            if frame is None:
                if not self._sleep(0.9):
                    return False
                continue
            self._emit_frame(frame, None)

            scr = detect_lifecycle_screen(frame)
            if scr in ("room", "battle"):
                loop_name = "AI 真弹道对战循环" if self.cfg.combat_mode == "ballistic_ai" else "神枪手循环"
                self._log(f"✓ 已就位 1v1 竞技房间，准备启动{loop_name}", tag)
                return True

            if scr == "disconnected":
                self._log("⚠ 建房途中检测到【无法连接到服务器】", tag)
                return False

            if scr == "exit_report":
                tap_xy = detect_startup_crash_report_screen(frame) or srv.login_layout.exit_report_continue_xy
                self._log(
                    f"检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({tap_xy[0]:.3f}, {tap_xy[1]:.3f})...",
                    tag,
                )
                self._emit_frame(frame, tap_xy)
                driver.tap_norm(*tap_xy)
                if not self._sleep(2.2):
                    return False
                continue

            if scr in ("splash_gate", "login_form"):
                self._log(f"⚠ 建房途中检测到游戏停留在开屏/登录界面 ({scr})，转回登录流程", tag)
                return False

            if scr == "bag_open":
                driver.tap_norm(0.816, 0.071)
                if not self._sleep(0.8):
                    return False
                continue

            if scr == "signin_open":
                pop_xy = detect_reward_confirm_button(frame)
                if pop_xy is not None:
                    driver.tap_norm(pop_xy[0], pop_xy[1])
                    if not self._sleep(0.8):
                        return False
                    continue
                close_xy = getattr(nav, "signin_close_x_xy", SIGNIN_CLOSE_X_XY)
                driver.tap_norm(*close_xy)
                if not self._sleep(0.8):
                    return False
                continue

            if scr == "main_city":
                self._log("在主城点击【游戏大厅】建筑进入大厅...", tag)
                driver.tap_norm(*nav.city_arena_hall_xy)
                if not self._sleep(1.5):
                    return False
                continue

            if scr == "game_hall":
                self._log("在游戏大厅选择【竞技模式】打开房间列表...", tag)
                driver.tap_norm(*nav.hall_arena_card_xy)
                if not self._sleep(1.3):
                    return False
                continue

            if scr == "room_list":
                self._log("点击【创建房间】...", tag)
                driver.tap_norm(*nav.hall_create_room_xy)
                if not self._sleep(1.1):
                    return False
                continue

            if scr == "create_room_dialog":
                self._log("勾选【1v1】+【随机匹配】并确认建房...", tag)
                driver.tap_norm(*nav.create_room_1v1_xy)
                if not self._sleep(0.35):
                    return False
                driver.tap_norm(*nav.create_room_random_xy)
                if not self._sleep(0.35):
                    return False
                driver.tap_norm(*nav.hall_confirm_create_xy)
                if not self._sleep(1.5):
                    return False
                continue

            # Dismiss any stray announcement modal blocking Main City
            kind, tap_xy = detect_settlement_or_popup(frame, "lobby")
            if kind == "modal_confirm" and tap_xy is not None:
                driver.tap_norm(tap_xy[0], tap_xy[1])
                if not self._sleep(1.0):
                    return False
                continue

            if not self._sleep(1.0):
                return False

        return False

    def _return_to_main_city(self, driver: AdbDriver, srv: ServerManifest, *, tag: str = "") -> bool:
        """Navigate cleanly from Waiting Room / Room List / Game Hall / Bag / Sign-in back to `main_city`.

        Live-verified on 1920x1080: tapping bottom-right `回主城` `(0.941, 0.940)` steps cleanly
        `room -> game_hall -> main_city` in 2 taps with zero confirmation dialogs.
        """
        nav = srv.nav_layout
        back_xy = nav.dock_return_city_xy
        signin_close_xy = getattr(nav, "signin_close_x_xy", SIGNIN_CLOSE_X_XY)
        deadline = time.monotonic() + 30.0

        while time.monotonic() < deadline and not self._stop_event.is_set():
            frame = driver.capture_frame()
            if frame is None:
                if not self._sleep(0.8):
                    return False
                continue
            self._emit_frame(frame, None)

            scr = detect_lifecycle_screen(frame)
            if scr == "main_city":
                self._log("✓ 已回到游戏主城界面", tag)
                return True

            if scr == "disconnected":
                self._log("⚠ 退回主城途中检测到【无法连接到服务器】", tag)
                return False

            if scr == "exit_report":
                tap_xy = detect_startup_crash_report_screen(frame) or srv.login_layout.exit_report_continue_xy
                self._log(
                    f"检测到【TNT · 启动检查】闪退报告界面，点击【继续进入游戏】({tap_xy[0]:.3f}, {tap_xy[1]:.3f})...",
                    tag,
                )
                self._emit_frame(frame, tap_xy)
                driver.tap_norm(*tap_xy)
                if not self._sleep(2.2):
                    return False
                continue

            if scr in ("splash_gate", "login_form"):
                return False

            if scr == "signin_open":
                pop_xy = detect_reward_confirm_button(frame)
                if pop_xy is not None:
                    driver.tap_norm(pop_xy[0], pop_xy[1])
                    if not self._sleep(0.8):
                        return False
                    continue
                driver.tap_norm(*signin_close_xy)
                if not self._sleep(0.85):
                    return False
                continue

            if scr == "bag_open":
                driver.tap_norm(0.816, 0.071)
                if not self._sleep(0.85):
                    return False
                continue

            if scr == "create_room_dialog":
                driver.tap_norm(0.608, 0.338)  # Close / cancel dialog or tap back
                if not self._sleep(0.85):
                    return False
                driver.tap_norm(*back_xy)
                if not self._sleep(1.1):
                    return False
                continue

            if scr in ("room", "room_list", "game_hall"):
                # If room is somehow actively matchmaking, cancel matchmaking first before tapping 回主城
                if scr == "room" and detect_room_matching_countdown(frame)[0]:
                    self._log("退出房间前先取消匹配倒计时...", tag)
                    driver.tap_norm(0.889, 0.665)
                    if not self._sleep(0.9):
                        return False
                self._log(f"点击右下角【回主城】({back_xy[0]:.3f}, {back_xy[1]:.3f}) 从 {scr} 退回主页...", tag)
                driver.tap_norm(*back_xy)
                if not self._sleep(1.25):
                    return False
                continue

            # Dismiss any stray settlement / reward / confirmation popup blocking return
            kind, tap_xy = detect_settlement_or_popup(frame, "lobby")
            if kind in ("modal_confirm", "card_flip") and tap_xy is not None:
                driver.tap_norm(tap_xy[0], tap_xy[1])
                if not self._sleep(1.0):
                    return False
                continue

            # Fallback tap on bottom-right 回主城 if transitioning
            driver.tap_norm(*back_xy)
            if not self._sleep(1.1):
                return False

        return False

    def _run_sniper_session(
        self,
        driver: AdbDriver,
        srv: ServerManifest,
        acc: Optional[ServerAccount],
        target_matches: int,
        *,
        tag: str = "",
        on_anon_match: Optional[Callable[[], None]] = None,
    ) -> str:
        """Run `SniperAutoFarmer` synchronously on the current worker thread and return exit state."""
        farm_cfg = AutoFarmConfig(
            adb_path=self.cfg.adb_path,
            device_serial=driver.serial,
            combat_mode=self.cfg.combat_mode,
            use_sniper_skill=self.cfg.use_sniper_skill,
            afk_turn_action=self.cfg.afk_turn_action,
            ballistic_tactic=self.cfg.ballistic_tactic,
            ballistic_allow_slope_walk=self.cfg.ballistic_allow_slope_walk,
            ballistic_allow_flight_escape=self.cfg.ballistic_allow_flight_escape,
            ballistic_all_in_props=self.cfg.ballistic_all_in_props,
            ballistic_use_ultimate=self.cfg.ballistic_use_ultimate,
            ballistic_ult_pierces_terrain=self.cfg.ballistic_ult_pierces_terrain,
            auto_start_in_room=self.cfg.auto_start_in_room,
            power_ms_per_force=self.cfg.power_ms_per_force,
            power_offset_ms=self.cfg.power_offset_ms,
            physics_params=self.cfg.physics_params,
            self_buff_taps=self.cfg.self_buff_taps,
            self_move_hold_ms=self.cfg.self_move_hold_ms,
            self_fire_hold_ms=self.cfg.self_fire_hold_ms,
            max_matches=max(0, int(target_matches)),
            auto_dismiss_popups=self.cfg.auto_dismiss_popups,
            quick_flip_card=self.cfg.quick_flip_card,
            save_debug_screens=self.cfg.save_debug_screens,
            fallback_team=self.cfg.fallback_team,
            units_per_screen=(
                self.cfg.physics_params.units_per_screen
                if self.cfg.physics_params is not None
                else 12.0
            ),
        )

        def _on_one_match_done(_session_total: int) -> None:
            self.stats.matches_completed += 1
            if acc is not None:
                with self._vault_lock:
                    today_done = self.vault.record_match_completed(srv.server_id, acc.username, count=1)
                    self.vault.save()
                if self.cfg.combat_mode == "ballistic_ai":
                    self._log(
                        f"⚔ AI 对战已完成第 {self.stats.matches_completed} 局（{acc.display_label} 今日累计 {today_done} 局）",
                        tag,
                    )
                else:
                    self._log(
                        f"📒 账本已记录：{acc.display_label} 今日已完成 {today_done}/{srv.daily_match_quota} 局 ({srv.drop_summary})",
                        tag,
                    )
            elif on_anon_match is not None:
                on_anon_match()
                if self.cfg.combat_mode == "ballistic_ai":
                    self._log(f"⚔ AI 对战已完成第 {self.stats.matches_completed} 局", tag)
                else:
                    self._log(
                        f"📒 本轮已完成 {self.stats.matches_completed}/{srv.daily_match_quota} 局 ({srv.drop_summary})",
                        tag,
                    )
            if self._on_ledger_updated is not None:
                try:
                    self._on_ledger_updated()
                except Exception:
                    pass

        def _forward_stats(st: AutoFarmStats) -> None:
            self.stats.state = st.state
            self.stats.state_label = f"[{srv.name}] {st.state_label}"
            self.stats.detail = st.detail
            self.stats.device_label = st.device_label
            self.stats.sniper_shots = st.sniper_shots
            self.stats.self_shots = st.self_shots
            self.stats.pass_turns = st.pass_turns
            self.stats.ballistic_shots = st.ballistic_shots
            self.stats.popups_dismissed = st.popups_dismissed
            self.stats.last_power_mark = st.last_power_mark
            self.stats.last_target_norm = st.last_target_norm
            if self._on_stats is not None:
                try:
                    self._on_stats(self.stats)
                except Exception:
                    pass

        farmer = SniperAutoFarmer(
            farm_cfg,
            driver=driver,
            debug_dir=self.debug_dir,
            expected_package=srv.package_name if self.cfg.watchdog_auto_heal else "",
            fast_watchdog_abort=self.cfg.watchdog_auto_heal,
            on_match_completed=_on_one_match_done,
            on_log=lambda line: self._on_log(line) if self._on_log else None,
            on_stats=_forward_stats,
            on_frame=self._on_frame,
        )
        self._active_farmers.append(farmer)
        try:
            farmer.start()
            while farmer.is_running:
                if self._stop_event.wait(0.4):
                    farmer.stop("编排器停止")
                    break
            farmer.join(timeout=4.0)
            return farmer.stats.state
        finally:
            if farmer in self._active_farmers:
                self._active_farmers.remove(farmer)
