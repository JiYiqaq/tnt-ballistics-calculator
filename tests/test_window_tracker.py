# -*- coding: utf-8 -*-
"""Tests for automatic Windows game/emulator window detection and live viewport tracking."""

from __future__ import annotations

from tests._local_fixtures import local_sample_path

import sys

import pytest

from tnt_calc.window_tracker import (
    TrackedWindow,
    auto_discover_game_window,
    classify_window_signature,
    query_tracked_rect,
)


def test_classify_known_emulators_and_tnt_windows():
    assert classify_window_signature("雷电模拟器", "LDPlayerMainFrame") == (100, "雷电模拟器")
    assert classify_window_signature("LDPlayer-1", "Qt5QWindowIcon") == (100, "雷电模拟器")
    assert classify_window_signature("MuMu模拟器12", "Qt5156QWindowIcon") == (98, "MuMu模拟器")
    assert classify_window_signature("BlueStacks App Player", "Qt5154QWindowIcon") == (96, "蓝叠模拟器")
    assert classify_window_signature("夜神模拟器", "Qt5QWindowIcon") == (95, "夜神模拟器")
    assert classify_window_signature("逍遥模拟器", "Qt5QWindowIcon") == (94, "逍遥模拟器")
    assert classify_window_signature("这不是TNT - 战斗中", "Chrome_WidgetWin_1") == (88, "TNT游戏窗口")

    # Never self-match our own calculator window or IDE/browser tabs mentioning TNT
    assert classify_window_signature("TNT 弹道计算器", "Qt6121QWindowIcon") is None
    assert classify_window_signature("Visual Studio Code", "Chrome_WidgetWin_1") is None
    assert classify_window_signature("TNT弹道轨迹私服安装包分析 - tnt - Antigravity", "Chrome_WidgetWin_1") is None
    assert classify_window_signature("TNT弹道攻略 - Google Chrome", "Chrome_WidgetWin_1") is None


def test_auto_mode_switch_and_toggle_in_mainwindow(monkeypatch, tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from tnt_calc.profiles import AppConfig
    from tnt_calc.ui import main_window as mw_mod
    from tnt_calc.ui.main_window import MainWindow
    from tnt_calc.ui.styles import APP_STYLESHEET

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    monkeypatch.setattr(mw_mod, "auto_discover_game_window", lambda *a, **kw: None)
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(APP_STYLESHEET)

    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win.show()
    app.processEvents()

    # Default capture mode is auto (zero manual framing needed)
    assert win._config.capture_mode == "auto"
    assert not win.btn_auto_mode.isVisible()

    # Clicking F2 / toggle_live_capture starts live capture directly and auto-shrinks into vertical mini HUD
    win.toggle_live_capture()
    app.processEvents()
    assert win._live_active is True
    assert win._region_picker is None
    assert win._live_hud.isVisible()
    assert not win.isVisible()
    assert win._live_hud.width() <= 115 and win._live_hud.height() <= 295
    assert not hasattr(win, "save_diagnostic_snapshot")
    assert not hasattr(win._live_hud, "btn_snapshot")
    win._live_timer.stop()  # Drive live frames deterministically in offline test

    # Feed a real battle frame -> HUD shows tiered cards (高抛/半抛/低抛); brief occluded frame MUST hold
    from pathlib import Path
    import numpy as np
    from PySide6.QtGui import QImage
    from tnt_calc.vision import MINIMAP_ROI, WIND_ROI

    sample = local_sample_path("media_1797576476545_96354f6d.jpg")
    if sample.exists():
        img = QImage(str(sample)).convertToFormat(QImage.Format.Format_RGB888)
        w, h, bpl = img.width(), img.height(), img.bytesPerLine()
        rgb = np.frombuffer(img.constBits(), np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).astype(np.float32) / 255.0
        mm = rgb[int(h * MINIMAP_ROI[1]) : int(h * MINIMAP_ROI[3]), int(w * MINIMAP_ROI[0]) : int(w * MINIMAP_ROI[2])]
        wd = rgb[int(h * WIND_ROI[1]) : int(h * WIND_ROI[3]), int(w * WIND_ROI[0]) : int(w * WIND_ROI[2])]
        win.apply_live_rois(mm, wd, viewport_aspect=w / h)
        app.processEvents()
        tiers = win._live_hud.visible_tier_names()
        assert tiers == ["高抛", "半抛", "低抛"]
        f_hi = float(win._live_hud._tier_cards[0].lbl_force.text())
        assert 85.0 <= f_hi <= 100.0
        assert "低" in win._live_hud.lbl_dist_elev.text() or "高" in win._live_hud.lbl_dist_elev.text()

        # Brief 1-frame occlusion (blank frame) must hold recommendations rather than flashing to waiting
        blank_mm = np.zeros_like(mm)
        blank_wd = np.zeros_like(wd)
        win.apply_live_rois(blank_mm, blank_wd)
        app.processEvents()
        assert win._live_hud.visible_tier_names() == ["高抛", "半抛", "低抛"]
        assert float(win._live_hud._tier_cards[0].lbl_force.text()) == pytest.approx(f_hi, abs=0.2)

        # Simulate >=6s lobby gap between consecutive matches -> smoother resets & HUD returns to waiting
        win._last_box_seen_ts -= 6.5
        win._last_battle_cue_ts -= 6.5
        win._last_valid_ts -= 6.5
        win.apply_live_rois(blank_mm, blank_wd)
        app.processEvents()
        assert win._smoother.last_box_w is None
        assert win._live_hud.visible_tier_names() == []
        assert win._live_hud.lbl_waiting.isVisible()

        # Match 2 starts cleanly on a fresh frame without stale state
        win.apply_live_rois(mm, wd, viewport_aspect=w / h)
        app.processEvents()
        assert win._live_hud.visible_tier_names() == ["高抛", "半抛", "低抛"]
        assert float(win._live_hud._tier_cards[0].lbl_force.text()) == pytest.approx(f_hi, abs=0.3)

    # Clicking expand restores normal MainWindow while keeping live capture active
    win._expand_from_mini_hud()
    app.processEvents()
    assert win.isVisible()
    assert not win._live_hud.isVisible()
    assert win._live_active is True
    assert win.btn_shrink_hud.isVisible()

    # Clicking shrink returns to mini HUD; stopping live capture (F2) restores MainWindow
    win.btn_shrink_hud.click()
    app.processEvents()
    assert win._live_hud.isVisible()
    assert not win.isVisible()

    win.toggle_live_capture()
    app.processEvents()
    assert win._live_active is False
    assert win.isVisible()
    assert not win._live_hud.isVisible()

    # Selecting manual region exposes "切自动", and clicking it restores auto mode
    win._on_region_selected(100, 100, 800, 500)
    app.processEvents()
    assert win._config.capture_mode == "manual"
    assert win.btn_auto_mode.isVisible()

    win.btn_auto_mode.click()
    app.processEvents()
    assert win._config.capture_mode == "auto"
    assert not win.btn_auto_mode.isVisible()

    win.close()
    app.processEvents()


def test_mainwindow_auto_team_switches_to_red_and_respects_manual_override(monkeypatch, tmp_path):
    import os
    import numpy as np

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from tnt_calc.profiles import AppConfig
    from tnt_calc.ui import main_window as mw_mod
    from tnt_calc.ui.main_window import MainWindow

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    monkeypatch.setattr(mw_mod, "auto_discover_game_window", lambda *a, **kw: None)
    app = QApplication.instance() or QApplication([])

    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._config.self_team = "blue"
    win._refresh_team_button()
    win.toggle_live_capture()
    win._live_timer.stop()

    # Build a RED-team player-turn frame: neon-green box around RED dot (right), BLUE enemy on left
    mm = np.full((198, 320, 3), [0.35, 0.52, 0.40], dtype=np.float32)
    mm[3:5, 10:290] = 0.06
    mm[150:152, 10:290] = 0.06
    mm[3:152, 288:290] = 0.06
    gcol = [139 / 255.0, 1.0, 50 / 255.0]
    mm[15:17, 160:270] = gcol
    mm[81:83, 160:270] = gcol
    mm[15:83, 160:162] = gcol
    mm[15:83, 268:270] = gcol
    yy, xx = np.ogrid[:198, :320]
    for cx, cy, col in ((50, 52, [0.15, 0.60, 0.96]), (215, 52, [0.95, 0.20, 0.20])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.05, 0.05, 0.05]
        mm[r2 <= 10] = col
    sky = np.full((60, 120, 3), [0.35, 0.52, 0.40], dtype=np.float32)

    # 2 consecutive Tier-2 green-box frames automatically switch self_team from blue -> red!
    win.apply_live_rois(mm, sky, viewport_aspect=16.0 / 9.0)
    win.apply_live_rois(mm, sky, viewport_aspect=16.0 / 9.0)
    app.processEvents()
    assert win._config.self_team == "red"
    assert win._auto_team_confirmed is True
    assert win._live_hud.btn_team.text() == "红"
    assert win._facing == -1  # Red (right) shooting Blue (left)!

    # Manual override by user stays respected for the rest of the match
    win._toggle_self_team()
    assert win._config.self_team == "blue"
    assert win._manual_team_override is True
    win.apply_live_rois(mm, sky, viewport_aspect=16.0 / 9.0)
    win.apply_live_rois(mm, sky, viewport_aspect=16.0 / 9.0)
    assert win._config.self_team == "blue"

    # Inter-match lobby reset (>= 6s blank) re-enables automatic team detection for next match!
    win._last_box_seen_ts -= 6.5
    win._last_battle_cue_ts -= 6.5
    win._last_valid_ts -= 6.5
    win.apply_live_rois(np.zeros_like(mm), np.zeros_like(sky))
    assert win._manual_team_override is False
    assert win._auto_team_confirmed is False

    # One-shot lock guarantee: once Tier-1 determines a team, NEVER auto-flip even if opposite Tier-2 arrives later!
    from tnt_calc.vision import FrameDetection

    win._config.self_team = "red"
    win._refresh_team_button()
    t0 = 1000.0
    det_t1_blue = FrameDetection(
        box_rect=(10.0, 10.0, 150.0, 90.0),
        box_color="magenta",
        pass_visible=False,
        inferred_team="blue",
        inferred_team_tier=1,
    )
    # First call sets _match_first_battle_ts; after 3.2s, 6 agreeing Tier-1 frames lock blue PERMANENTLY
    win._maybe_update_auto_team(det_t1_blue, t0)
    for k in range(6):
        win._maybe_update_auto_team(det_t1_blue, t0 + 3.5 + k * 0.25)
    assert win._config.self_team == "blue"
    assert win._auto_team_confirmed is True

    # Subsequent opposite Tier-2 cue in the SAME match MUST be ignored (no mid-game red/blue switching!)
    det_t2_red = FrameDetection(
        box_rect=(10.0, 10.0, 150.0, 90.0),
        box_color="green",
        pass_visible=True,
        inferred_team="red",
        inferred_team_tier=2,
    )
    for k in range(4):
        win._maybe_update_auto_team(det_t2_red, t0 + 10.0 + k * 0.25)
    assert win._config.self_team == "blue"

    # Manual toggle still works at any time and stays locked for the rest of the match
    win._toggle_self_team()
    assert win._config.self_team == "red"
    for k in range(4):
        win._maybe_update_auto_team(det_t1_blue, t0 + 15.0 + k * 0.25)
    assert win._config.self_team == "red"

    win.close()
    app.processEvents()
