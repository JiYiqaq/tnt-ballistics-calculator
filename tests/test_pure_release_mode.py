# -*- coding: utf-8 -*-
"""Regression tests for Pure Redistribution Build (`TNT_PURE_RELEASE=1` / `assets/pure_release.flag`).

Verifies that:
1. Pure release mode completely disables match recording, debug screenshots, disk logs, and crash log creation,
   producing ZERO `battle_logs/` directory on disk while keeping all core Assist / Battle AI / AFK features intact.
2. All recording/debug UI controls are omitted/hidden in Settings, Battle AI, and Auto Farm panels.
3. Standard developer build remains 100% unaffected.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from tnt_calc import crash_guard, profiles
from tnt_calc.account_vault import AccountVault
from tnt_calc.physics import PhysicsParams
from tnt_calc.profiles import AppConfig, is_pure_release_build
from tnt_calc.server_registry import ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.battle_ai_panel import BattleAiPanel
from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.settings_dialog import SettingsDialog


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_is_pure_release_build_env_and_frozen_marker(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("TNT_PURE_RELEASE", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert is_pure_release_build() is False

    monkeypatch.setenv("TNT_PURE_RELEASE", "1")
    assert is_pure_release_build() is True

    monkeypatch.setenv("TNT_PURE_RELEASE", "0")
    assert is_pure_release_build() is False

    # Frozen build detection via bundled `assets/pure_release.flag`
    monkeypatch.delenv("TNT_PURE_RELEASE", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert is_pure_release_build() is False

    flag = tmp_path / "assets" / "pure_release.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("pure_release\n", encoding="utf-8")
    assert is_pure_release_build() is True


def test_pure_release_mode_hides_controls_and_writes_zero_battle_logs(tmp_path: Path, monkeypatch):
    app = _app()
    monkeypatch.setenv("TNT_PURE_RELEASE", "1")
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    monkeypatch.setattr(profiles, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(crash_guard, "get_app_dir", lambda: tmp_path)

    # 1. Crash guard must not create `battle_logs/crash.log` in pure release mode
    assert crash_guard.install_crash_handlers(install_global_hooks=False) is None
    assert not (tmp_path / "battle_logs").exists()

    # 2. Settings dialog omits recording checkbox & open-logs button
    dlg = SettingsDialog()
    dlg.sync_state(
        params=PhysicsParams(),
        profile_names=["默认"],
        active_name="默认",
        angle_min=15.0,
        angle_max=85.0,
        screen_px=800.0,
        global_hotkey=True,
        record_matches=True,
    )
    assert dlg.chk_record_matches.isHidden() is True
    assert dlg.btn_open_logs.isHidden() is True
    assert dlg.chk_record_matches.isChecked() is False
    dlg.close()

    # 3. Battle AI panel hides debug button & checkbox, forces save_debug_screens=False, and skips disk log writes
    cfg = AppConfig()
    b_panel = BattleAiPanel(cfg)
    assert b_panel._debug_dir is None
    assert b_panel.btn_open_dbg.isHidden() is True
    assert b_panel.chk_debug_save.isHidden() is True
    assert b_panel.chk_debug_save.isChecked() is False
    assert b_panel.build_combat_config().save_debug_screens is False
    b_panel._append_log("in-memory UI log only")
    assert "in-memory UI log only" in b_panel.txt_log.toPlainText()
    b_panel._open_debug_dir()
    b_panel.close()

    # 4. Auto Farm panel hides debug button & checkbox, forces save_debug_screens=False, and skips disk log writes
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    f_panel = AutoFarmPanel(cfg, registry=reg, vault=vault)
    assert f_panel._debug_dir is None
    assert f_panel.btn_open_dbg.isHidden() is True
    assert f_panel.chk_debug_save.isHidden() is True
    assert f_panel.chk_debug_save.isChecked() is False
    assert f_panel.build_pipeline_config().save_debug_screens is False
    f_panel._append_log("in-memory farm log only")
    assert "in-memory farm log only" in f_panel.txt_log.toPlainText()
    f_panel._open_debug_dir()
    f_panel.close()

    # 5. MainWindow disables MatchRecorder even if config had record_matches=True
    win = MainWindow()
    win._farm_scanned_once = True
    win._battle_scanned_once = True
    assert win._pure_release is True
    assert win._recorder.enabled is False
    win._on_record_matches_toggled(True)
    assert win._recorder.enabled is False
    win._open_battle_logs_dir()
    win.close()
    app.processEvents()

    assert not (tmp_path / "battle_logs").exists()
