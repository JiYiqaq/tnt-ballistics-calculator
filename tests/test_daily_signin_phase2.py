# -*- coding: utf-8 -*-
"""Phase 2 TDD tests: Two-stage Sign-in Book (签到本), return-to-city post-quota sign-in, and post-quota continuation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from tnt_calc.account_vault import AccountVault
from tnt_calc.daily_rewards import (
    CITY_SIGNIN_BTN_FALLBACK_XY,
    SIGNIN_CLAIM_BTN_XY,
    SIGNIN_CLOSE_X_XY,
    SignInBookInspector,
    detect_signin_book_open,
    find_city_signin_button,
    inspect_signin_claim_button,
)
from tnt_calc.loadout_inspector import LoadoutInspector, load_template_rgb
from tnt_calc.profiles import AppConfig
from tnt_calc.server_registry import BUILTIN_SERVER_QSEVEN, ServerRegistry
from tnt_calc.task_orchestrator import (
    AutomationJob,
    AutomationPipelineConfig,
    TaskOrchestrator,
    detect_lifecycle_screen,
)
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.styles import APP_STYLESHEET


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def _paste(canvas: np.ndarray, tpl: np.ndarray, center_norm: Tuple[float, float]) -> None:
    H, W, _ = canvas.shape
    th, tw, _ = tpl.shape
    cx = int(round(center_norm[0] * W))
    cy = int(round(center_norm[1] * H))
    x1 = max(0, min(W - tw, cx - tw // 2))
    y1 = max(0, min(H - th, cy - th // 2))
    canvas[y1 : y1 + th, x1 : x1 + tw] = tpl


# =============================================================================
# 1. AccountVault Daily Sign-in Stage Ledger (0 -> 1 -> 2)
# =============================================================================


def test_account_vault_persists_and_resets_daily_signin_stage(tmp_path: Path):
    vp = tmp_path / "vault.json"
    vault = AccountVault(path=vp)
    vault.add_or_update_account(server_id="qseven", username="100001", password="pw")

    assert vault.signin_stage_today("qseven", "100001", date_str="2026-12-25") == 0
    assert vault.record_signin_stage("qseven", "100001", stage=1, date_str="2026-12-25") == 1
    # Monotonic: recording stage 1 after stage 2 never downgrades
    assert vault.record_signin_stage("qseven", "100001", stage=2, date_str="2026-12-25") == 2
    assert vault.record_signin_stage("qseven", "100001", stage=1, date_str="2026-12-25") == 2
    vault.save()

    reloaded = AccountVault.load(vp)
    assert reloaded.signin_stage_today("qseven", "100001", date_str="2026-12-25") == 2

    reloaded.reset_today("qseven", "100001", date_str="2026-12-25")
    assert reloaded.signin_stage_today("qseven", "100001", date_str="2026-12-25") == 0


# =============================================================================
# 2. SignInBookInspector Vision & Interactive Claim Loop
# =============================================================================


class _SimulatedSignInDriver:
    """Synthetic 1920x1080 Main City + 签到本 simulator with active/gray claim button states."""

    def __init__(self, *, available_claims: int = 1, pop_confirm_modal: bool = False) -> None:
        self.available_claims = available_claims
        self.pop_confirm_modal = pop_confirm_modal
        self.dialog_open = False
        self.modal_open = False
        self.claims_made = 0

        self.tpl_city_btn = load_template_rgb("assets/templates/common/city_signin_book_btn.png")
        self.tpl_city_hall = load_template_rgb("assets/templates/common/city_game_hall_label.png")
        self.tpl_hdr = load_template_rgb("assets/templates/common/hdr_signin_book.png")
        self.tpl_gray_btn = load_template_rgb("assets/templates/common/btn_signin_claim_gray.png")
        assert self.tpl_city_btn is not None
        assert self.tpl_hdr is not None
        assert self.tpl_gray_btn is not None

    def capture_frame(self) -> np.ndarray:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:, :] = (65, 145, 210)
        if self.tpl_city_hall is not None:
            _paste(img, self.tpl_city_hall, (0.585, 0.585))
        _paste(img, self.tpl_city_btn, CITY_SIGNIN_BTN_FALLBACK_XY)

        if self.dialog_open:
            img[130:943, 480:1439] = (14, 52, 84)
            _paste(img, self.tpl_hdr, (0.358, 0.168))
            _paste(img, self.tpl_gray_btn, SIGNIN_CLAIM_BTN_XY)
            if self.available_claims > 0:
                # Active warm gold/orange button state
                y1, y2 = int(0.803 * 1080), int(0.839 * 1080)
                x1, x2 = int(0.465 * 1920), int(0.538 * 1920)
                img[y1:y2, x1:x2] = (232, 136, 28)

        if self.modal_open:
            # Standard centered TNT confirmation modal with warm orange '确定' button at (0.50, 0.60)
            img[360:700, 620:1300] = (18, 42, 68)
            img[360:395, 620:1300] = (40, 118, 175)
            img[625:672, 890:1030] = (228, 118, 26)
        return img

    def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
        if self.modal_open:
            if abs(rx - 0.50) < 0.08 and abs(ry - 0.60) < 0.08:
                self.modal_open = False
            return (True, (int(rx * 1920), int(ry * 1080)))

        if not self.dialog_open:
            if abs(rx - CITY_SIGNIN_BTN_FALLBACK_XY[0]) < 0.04 and abs(ry - CITY_SIGNIN_BTN_FALLBACK_XY[1]) < 0.05:
                self.dialog_open = True
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Inside 签到本 dialog
        if abs(rx - SIGNIN_CLAIM_BTN_XY[0]) < 0.05 and abs(ry - SIGNIN_CLAIM_BTN_XY[1]) < 0.04:
            if self.available_claims > 0:
                self.available_claims -= 1
                self.claims_made += 1
                if self.pop_confirm_modal:
                    self.modal_open = True
            return (True, (int(rx * 1920), int(ry * 1080)))

        if abs(rx - SIGNIN_CLOSE_X_XY[0]) < 0.035 and abs(ry - SIGNIN_CLOSE_X_XY[1]) < 0.035:
            self.dialog_open = False
        return (True, (int(rx * 1920), int(ry * 1080)))


def test_signin_book_vision_and_inspector_claim_and_gray_states():
    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    # Case 1: Active claim button + reward confirmation popup
    drv1 = _SimulatedSignInDriver(available_claims=1, pop_confirm_modal=True)
    f_city = drv1.capture_frame()
    bx, by, bscore = find_city_signin_button(f_city)
    assert bscore >= 0.90
    assert abs(bx - CITY_SIGNIN_BTN_FALLBACK_XY[0]) < 0.02
    assert detect_signin_book_open(f_city) is False

    drv1.dialog_open = True
    f_open_active = drv1.capture_frame()
    assert detect_signin_book_open(f_open_active) is True
    assert detect_lifecycle_screen(f_open_active) == "signin_open"
    claimable, chroma = inspect_signin_claim_button(f_open_active)
    assert claimable is True and chroma >= 50.0
    drv1.dialog_open = False

    insp1 = SignInBookInspector(driver=drv1, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    rep1 = insp1.run_signin_check(stage_label="登录首次签到")
    assert rep1.opened is True
    assert rep1.claims_clicked == 1
    assert rep1.already_claimed is False
    assert rep1.closed_cleanly is True
    assert drv1.claims_made == 1
    assert drv1.dialog_open is False

    # Case 2: Already claimed (gray button) -> 0 clicks on claim button, closes cleanly
    drv2 = _SimulatedSignInDriver(available_claims=0)
    drv2.dialog_open = True
    claimable2, chroma2 = inspect_signin_claim_button(drv2.capture_frame())
    assert claimable2 is False and chroma2 < 10.0
    drv2.dialog_open = False

    insp2 = SignInBookInspector(driver=drv2, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    rep2 = insp2.run_signin_check(stage_label="满8局二次签到")
    assert rep2.opened is True
    assert rep2.claims_clicked == 0
    assert rep2.already_claimed is True
    assert rep2.closed_cleanly is True
    assert drv2.dialog_open is False


def test_signin_dark_teal_reward_popup_and_bag_unblocking():
    """Regression test for live Q7 bug: `签到奖励` sub-dialog uses a dark-teal `确 定` button (not orange),
    blocking `签到本` X close and subsequent `我的背包` taps until `确 定` `(0.500, 0.655)` is clicked.
    """
    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    tpl_dark_ok = load_template_rgb("assets/templates/common/btn_dark_confirm.png")
    tpl_rw_hdr = load_template_rgb("assets/templates/common/hdr_signin_reward.png")
    tpl_bag_hdr = load_template_rgb("assets/templates/common/hdr_my_bag.png")
    tpl_dock_bag = load_template_rgb("assets/templates/common/dock_bag_btn.png")
    assert tpl_dark_ok is not None and tpl_rw_hdr is not None and tpl_bag_hdr is not None

    class _DarkTealRewardPopupDriver(_SimulatedSignInDriver):
        def __init__(self) -> None:
            super().__init__(available_claims=1, pop_confirm_modal=True)
            self.bag_open = False

        def capture_frame(self) -> np.ndarray:
            img = super().capture_frame()
            if self.tpl_city_btn is not None and tpl_dock_bag is not None:
                _paste(img, tpl_dock_bag, (0.615, 0.938))
            if self.bag_open:
                img[60:950, 320:1600] = (16, 48, 76)
                _paste(img, tpl_bag_hdr, (0.215, 0.073))
                return img
            if self.modal_open:
                # Overwrite the orange placeholder with the real dark-teal 签到奖励 modal!
                img[300:799, 623:1299] = (14, 24, 36)
                _paste(img, tpl_rw_hdr, (0.387, 0.335))
                _paste(img, tpl_dark_ok, (0.500, 0.655))
            return img

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            if self.modal_open:
                if (abs(rx - 0.500) < 0.055 and abs(ry - 0.655) < 0.045) or (
                    abs(rx - 0.638) < 0.03 and abs(ry - 0.326) < 0.03
                ):
                    self.modal_open = False
                # All other taps (签到本 X, 背包 dock) are swallowed while modal_open is True!
                return (True, (int(rx * 1920), int(ry * 1080)))

            if not self.dialog_open and not self.bag_open:
                if abs(rx - 0.615) < 0.04 and abs(ry - 0.938) < 0.05:
                    self.bag_open = True
                    return (True, (int(rx * 1920), int(ry * 1080)))
            return super().tap_norm(rx, ry)

    # 1. SignInBookInspector must dismiss dark-teal `签到奖励` modal AND close `签到本` cleanly
    drv = _DarkTealRewardPopupDriver()
    insp = SignInBookInspector(driver=drv, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    rep = insp.run_signin_check(stage_label="登录首次签到")
    assert rep.opened is True
    assert rep.claims_clicked == 1
    assert drv.modal_open is False
    assert drv.dialog_open is False
    assert rep.closed_cleanly is True

    # 2. Defense-in-depth: even if `签到奖励` + `签到本` were already left open on screen,
    #    `LoadoutInspector.ensure_bag_open()` must clear both overlays and open `我的背包`!
    drv.dialog_open = True
    drv.modal_open = True
    bag_insp = LoadoutInspector(driver=drv, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    f_bag = bag_insp.ensure_bag_open()
    assert f_bag is not None
    assert drv.modal_open is False
    assert drv.dialog_open is False
    assert drv.bag_open is True


# =============================================================================
# 3. TaskOrchestrator Two-Stage Sign-in + Return-to-City + Post-Quota Continue
# =============================================================================


def test_orchestrator_runs_login_signin_then_15_matches_then_return_city_second_signin(tmp_path: Path):
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    acc = vault.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="100001", password="Secret!")
    vault.save()

    events: List[str] = []

    class _Phase2Backend:
        def ensure_emulator(self, idx: int) -> bool:
            events.append("boot")
            return True

        def login_account(self, srv, account, pwd: str) -> bool:
            events.append("login")
            return True

        def run_signin(self, srv, stage_label: str) -> bool:
            events.append(f"signin:{stage_label}")
            return True

        def check_loadout(self, srv) -> bool:
            events.append("loadout")
            return True

        def enter_arena_room(self, srv) -> bool:
            events.append("enter_room")
            return True

        def farm_matches(self, srv, remaining: int, on_one_match_done) -> Tuple[str, int]:
            events.append(f"farm:{remaining}")
            for _ in range(remaining):
                on_one_match_done()
            return ("DONE", remaining)

        def return_to_city(self, srv) -> bool:
            events.append("return_city")
            return True

        def finish_cleanup(self, idx: int, pkg: str, action: str) -> None:
            events.append(f"cleanup:{action}")

    cfg = AutomationPipelineConfig(
        auto_boot_emulator=True,
        auto_launch_and_login=True,
        auto_daily_signin=True,
        verify_and_equip_loadout=True,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        watchdog_auto_heal=True,
        respect_daily_quota=True,
        post_finish_action="quit_emulator",
    )
    job = AutomationJob(emulator_index=0, server_id=BUILTIN_SERVER_QSEVEN, account_id=acc.account_id)
    orch = TaskOrchestrator(registry=reg, vault=vault, pipeline_config=cfg, test_hooks=_Phase2Backend())
    assert orch.run_jobs_sync([job]) is True

    assert events == [
        "boot",
        "login",
        "signin:登录首次签到",
        "loadout",
        "enter_room",
        "farm:15",
        "return_city",
        "signin:满8局二次签到",
        "cleanup:quit_emulator",
    ]
    assert vault.completed_today(BUILTIN_SERVER_QSEVEN, "100001") == 15
    assert vault.signin_stage_today(BUILTIN_SERVER_QSEVEN, "100001") == 2


def test_orchestrator_post_quota_continue_farming_reenters_room_after_second_signin(tmp_path: Path):
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    acc = vault.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="100001", password="Secret!")
    vault.record_match_completed(BUILTIN_SERVER_QSEVEN, "100001", count=12)  # 3 quota matches left
    vault.save()

    events: List[str] = []

    class _ContinueBackend:
        def ensure_emulator(self, idx: int) -> bool:
            return True

        def login_account(self, srv, account, pwd: str) -> bool:
            events.append("login")
            return True

        def run_signin(self, srv, stage_label: str) -> bool:
            events.append(f"signin:{stage_label}")
            return True

        def check_loadout(self, srv) -> bool:
            events.append("loadout")
            return True

        def enter_arena_room(self, srv) -> bool:
            events.append("enter_room")
            return True

        def farm_matches(self, srv, target: int, on_one_match_done) -> Tuple[str, int]:
            events.append(f"farm:{target}")
            run_n = target if target > 0 else 4
            for _ in range(run_n):
                on_one_match_done()
            return ("DONE", run_n)

        def return_to_city(self, srv) -> bool:
            events.append("return_city")
            return True

        def finish_cleanup(self, idx: int, pkg: str, action: str) -> None:
            events.append(f"cleanup:{action}")

    cfg = AutomationPipelineConfig(
        auto_boot_emulator=False,
        auto_launch_and_login=True,
        auto_daily_signin=True,
        verify_and_equip_loadout=True,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        watchdog_auto_heal=True,
        respect_daily_quota=True,
        post_finish_action="continue_farming",
        manual_max_matches=6,  # Continue 6 extra matches after 15 quota + 2nd sign-in!
    )
    job = AutomationJob(emulator_index=0, server_id=BUILTIN_SERVER_QSEVEN, account_id=acc.account_id)
    orch = TaskOrchestrator(registry=reg, vault=vault, pipeline_config=cfg, test_hooks=_ContinueBackend())
    assert orch.run_jobs_sync([job]) is True

    assert events == [
        "login",
        "signin:登录首次签到",
        "loadout",
        "enter_room",
        "farm:3",
        "return_city",
        "signin:满8局二次签到",
        "enter_room",
        "farm:6",
    ]
    assert vault.completed_today(BUILTIN_SERVER_QSEVEN, "100001") == 21
    assert vault.signin_stage_today(BUILTIN_SERVER_QSEVEN, "100001") == 2


# =============================================================================
# 4. AutoFarmPanel UI: Sign-in Switch & Post-Quota Continuation Spinbox Unlock
# =============================================================================


def test_autofarm_panel_signin_checkbox_and_continue_farming_ui(tmp_path: Path, monkeypatch):
    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    vault.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="100001", password="pw")
    vault.save()

    cfg = AppConfig(auto_mode="full", auto_server_id=BUILTIN_SERVER_QSEVEN, auto_daily_signin=True)
    panel = AutoFarmPanel(cfg, registry=reg, vault=vault)
    panel.show()
    app.processEvents()

    assert panel.chk_daily_signin.isChecked() is True
    assert panel.matches_stack.currentIndex() == 1  # Locked to quota badge when post_action == "none"

    # Selecting "continue_farming" unlocks the spinbox as "续刷局数"
    idx_cont = panel.cb_post_action.findData("continue_farming")
    assert idx_cont >= 0
    panel.cb_post_action.setCurrentIndex(idx_cont)
    app.processEvents()

    assert panel.matches_stack.currentIndex() == 0
    assert panel.lbl_matches_field.text() == "续刷局数"

    pipe_cfg = panel.build_pipeline_config()
    assert pipe_cfg.auto_daily_signin is True
    assert pipe_cfg.post_finish_action == "continue_farming"
    panel.close()
    app.processEvents()
