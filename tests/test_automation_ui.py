# -*- coding: utf-8 -*-
"""GUI tests for upgraded full-lifecycle AutoFarmPanel and management dialogs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tnt_calc.account_vault import AccountVault
from tnt_calc.profiles import AppConfig
from tnt_calc.server_registry import BUILTIN_SERVER_NOT_TNT, BUILTIN_SERVER_QSEVEN, ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.automation_dialogs import (
    AccountVaultDialog,
    BatchQueueDialog,
    ServerRegistryDialog,
)
from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.styles import APP_STYLESHEET


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def test_app_config_persists_full_automation_preferences(tmp_path: Path):
    p = tmp_path / "profiles.json"
    cfg = AppConfig(
        auto_mode="full",
        auto_emulator_index=2,
        auto_server_id=BUILTIN_SERVER_NOT_TNT,
        auto_account_id="not_tnt:10780",
        auto_boot_emulator=True,
        auto_launch_login=True,
        auto_verify_loadout=True,
        auto_enter_room=True,
        auto_watchdog=True,
        auto_respect_quota=True,
        auto_post_action="quit_emulator",
        auto_concurrent_multi=True,
    )
    cfg.save(p)

    loaded = AppConfig.load(p)
    assert loaded.auto_mode == "full"
    assert loaded.auto_emulator_index == 2
    assert loaded.auto_server_id == BUILTIN_SERVER_NOT_TNT
    assert loaded.auto_account_id == "not_tnt:10780"
    assert loaded.auto_post_action == "quit_emulator"
    assert loaded.auto_concurrent_multi is True


def test_autofarm_panel_full_mode_and_management_dialogs(tmp_path: Path, monkeypatch):
    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    vault.add_or_update_account(
        server_id=BUILTIN_SERVER_QSEVEN,
        username="100001",
        password="TestPassword123",
        remark="Q7主号",
    )
    vault.record_match_completed(BUILTIN_SERVER_QSEVEN, "100001", count=5)
    vault.save()

    cfg = AppConfig(auto_mode="room", auto_server_id=BUILTIN_SERVER_QSEVEN)
    panel = AutoFarmPanel(cfg, registry=reg, vault=vault)
    panel.show()
    app.processEvents()

    # 1. Unified full-lifecycle console: legacy room-takeover mode buttons are removed
    assert not hasattr(panel, "btn_mode_full")
    assert not hasattr(panel, "btn_mode_room")
    assert not hasattr(panel, "top_stack")
    assert not hasattr(panel, "cb_device")
    assert "100001" in panel.cb_account.currentText()
    assert "5/15" in panel.cb_account.currentText()
    # Daily quota checkbox overrides manual match spinbox (no visual contradiction!)
    assert panel.matches_stack.currentIndex() == 1
    assert "剩 10 局" in panel.lbl_quota_takeover.text()

    panel.chk_respect_quota.setChecked(False)
    app.processEvents()
    assert panel.matches_stack.currentIndex() == 0
    panel.chk_respect_quota.setChecked(True)
    app.processEvents()
    assert panel.matches_stack.currentIndex() == 1

    pipe_cfg, job = panel.build_single_pipeline_job()
    assert job is not None
    assert job.server_id == BUILTIN_SERVER_QSEVEN
    assert job.account_id == "qseven:100001"
    assert pipe_cfg.verify_and_equip_loadout is True
    assert pipe_cfg.watchdog_auto_heal is True

    # 2. AccountVaultDialog adds an account cleanly without exposing plaintext password
    dlg_acc = AccountVaultDialog(reg, vault, initial_server_id=BUILTIN_SERVER_NOT_TNT, parent=panel)
    dlg_acc.ed_username.setText("10780")
    dlg_acc.ed_password.setText("OrigPass!99")
    dlg_acc.ed_remark.setText("怀旧服号")
    dlg_acc._on_save_account()
    app.processEvents()
    assert vault.find_account(BUILTIN_SERVER_NOT_TNT, "10780") is not None
    assert vault.get_password("not_tnt:10780") == "OrigPass!99"
    dlg_acc.close()

    # 3. ServerRegistryDialog registers a future private server
    dlg_srv = ServerRegistryDialog(reg, parent=panel)
    dlg_srv._on_new_server()
    dlg_srv.ed_id.setText("tnt_s99")
    dlg_srv.ed_name.setText("TNT 99服")
    dlg_srv.ed_pkg.setText("com.tnt.s99")
    dlg_srv.sp_quota.setValue(25)
    dlg_srv._on_save_server()
    app.processEvents()
    assert reg.get_server("tnt_s99") is not None
    assert reg.get_server("tnt_s99").daily_match_quota == 25
    dlg_srv.close()

    # 4. BatchQueueDialog populates sequential/multi-instance jobs
    dlg_batch = BatchQueueDialog(reg, vault, instances=[], parent=panel)
    dlg_batch._populate_all_enabled_accounts(emulator_index=0)
    jobs = dlg_batch.collect_jobs()
    assert len(jobs) == 2
    dlg_batch.close()

    # 5. MainWindow maintains a single unified widescreen size across Assist <-> Farm tab switches (zero resize jumps!)
    win = MainWindow()
    win.show()
    app.processEvents()
    init_size = (win.width(), win.height())
    assert init_size == (MainWindow.UNIFIED_WIDTH, MainWindow.UNIFIED_HEIGHT)
    win._switch_mode("farm")
    app.processEvents()
    assert (win.width(), win.height()) == init_size
    win._switch_mode("assist")
    app.processEvents()
    assert (win.width(), win.height()) == init_size
    win.close()
    panel.close()
    app.processEvents()
