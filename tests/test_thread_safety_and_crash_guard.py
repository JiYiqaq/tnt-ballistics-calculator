# -*- coding: utf-8 -*-
"""Regression tests for thread-safe GUI mailbox, off-GUI image ops, and crash forensics."""

from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tnt_calc.account_vault import AccountVault
from tnt_calc.auto_farm import AutoFarmStats
from tnt_calc.loadout_inspector import _resize_rgb
from tnt_calc.match_recorder import save_full_screen_jpg
from tnt_calc.profiles import AppConfig
from tnt_calc.server_registry import ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.battle_ai_panel import BattleAiPanel
from tnt_calc.ui.styles import APP_STYLESHEET


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def test_panels_use_thread_safe_mailbox_not_cross_thread_object_signals(tmp_path: Path, monkeypatch):
    """Worker threads must NEVER marshal raw PyObject/np.ndarray via PySide6 Signal(object)."""
    app = _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    farm_panel = AutoFarmPanel(AppConfig(), registry=reg, vault=vault)
    battle_panel = BattleAiPanel(AppConfig())

    for panel in (farm_panel, battle_panel):
        for forbidden in ("_frameReceived", "_statsReceived", "_logReceived", "_stoppedReceived"):
            assert not hasattr(panel, forbidden), f"{type(panel).__name__} still uses cross-thread signal {forbidden}"
        assert hasattr(panel, "_mailbox")
        assert hasattr(panel, "_drain_ui_events")

    # Simulate burst emissions from a background threading.Thread with a mutating stats instance
    # and full 1080p frames -> must coalesce frames (downsampled), snapshot stats immutably, and keep log order
    st = AutoFarmStats(state="RUNNING", state_label="运行中", matches_completed=1, sniper_shots=2)
    big_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    big_frame[100:300, 200:500, 1] = 220

    def _burst() -> None:
        for i in range(60):
            st.matches_completed = i
            st.sniper_shots = i * 2
            farm_panel._mailbox.post_log(f"farm-log-{i}")
            farm_panel._mailbox.post_stats(st)
            farm_panel._mailbox.post_frame(big_frame, (0.5, 0.5))

            battle_panel._mailbox.post_log(f"battle-log-{i}")
            battle_panel._mailbox.post_stats(st)
            battle_panel._mailbox.post_frame(big_frame, (0.4, 0.6))
        # Mutate after posting to prove GUI received an isolated snapshot
        st.matches_completed = 9999

    th = threading.Thread(target=_burst, daemon=True)
    th.start()
    th.join(timeout=5.0)
    assert not th.is_alive()

    # Stored preview frame must already be downsampled & coalesced to a single latest slot
    pending_f = farm_panel._mailbox.peek_pending_frame_shape()
    assert pending_f is not None and pending_f[0] <= 360 and pending_f[1] <= 640

    farm_panel._drain_ui_events()
    battle_panel._drain_ui_events()
    app.processEvents()

    assert farm_panel._last_stats.matches_completed == 59
    assert battle_panel._last_stats.matches_completed == 59
    assert "farm-log-59" in farm_panel.txt_log.toPlainText()
    assert "battle-log-59" in battle_panel.txt_log.toPlainText()
    assert farm_panel.lbl_preview.pixmap() is not None and not farm_panel.lbl_preview.pixmap().isNull()
    assert battle_panel.lbl_preview.pixmap() is not None and not battle_panel.lbl_preview.pixmap().isNull()

    farm_panel.close()
    battle_panel.close()
    app.processEvents()


def test_loadout_resize_rgb_is_pure_numpy_without_qimage(monkeypatch):
    """Background worker image resize must NOT touch Qt QImage."""
    import tnt_calc.loadout_inspector as li

    def _forbid_qimage(*_a, **_kw):
        raise AssertionError("QImage must not be called inside _resize_rgb")

    monkeypatch.setattr(li, "QImage", _forbid_qimage)

    src = np.zeros((100, 200, 3), dtype=np.uint8)
    src[:, :100, 0] = 200
    src[:, 100:, 2] = 180
    out = _resize_rgb(src, 80, 40)
    assert out.shape == (40, 80, 3)
    assert out.dtype == np.uint8
    assert out[20, 10, 0] > 180 and out[20, 70, 2] > 160


def test_save_full_screen_jpg_safe_from_worker_thread(tmp_path: Path):
    """Saving a non-contiguous slice from a worker thread produces a valid JPEG cleanly."""
    _app()
    out_jpg = tmp_path / "shot.jpg"
    big = np.zeros((540, 960, 4), dtype=np.uint8)
    big[50:250, 100:400, 0] = 240
    big[50:250, 100:400, 1] = 120
    big[:, :, 3] = 255
    non_contig = big[:, :, :3]
    assert not non_contig.flags["C_CONTIGUOUS"]

    ok_box = [False]

    def _w() -> None:
        ok_box[0] = save_full_screen_jpg(out_jpg, non_contig, quality=85)

    t = threading.Thread(target=_w, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert ok_box[0] is True
    assert out_jpg.is_file() and out_jpg.stat().st_size > 1000
    loaded = QImage(str(out_jpg))
    assert not loaded.isNull() and loaded.width() == 960 and loaded.height() == 540


def test_crash_guard_installs_faulthandler_and_log_file(tmp_path: Path):
    """Crash forensics helper writes uncaught thread exceptions to battle_logs/crash.log."""
    from tnt_calc.crash_guard import install_crash_handlers

    log_file = tmp_path / "battle_logs" / "crash.log"
    fh = install_crash_handlers(log_path=log_file, install_global_hooks=False)
    try:
        assert log_file.is_file()
        assert not fh.closed
    finally:
        fh.close()
