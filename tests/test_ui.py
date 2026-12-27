# -*- coding: utf-8 -*-
"""End-to-end GUI smoke & interaction tests for the compact MainWindow."""

from __future__ import annotations

from tests._local_fixtures import local_sample_path

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.styles import APP_STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def test_compact_main_window_and_calculations():
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Unified widescreen workspace (1040x720 default) with side-by-side trajectory canvas visible by default
    assert win.width() >= 920 and win.height() >= 640
    assert win.canvas_drawer.isVisible()

    # Default state: dx=10, dy=0, wind=0, 65° -> force ≈ 55.0
    assert win.tbl_solutions.rowCount() >= 5
    assert "65.0°" in win.lbl_hero_angle.text()
    f_val = float(win.lbl_hero_force.text())
    assert abs(f_val - 55.0) < 0.3

    # Enemy on left + left wind -> effective tailwind -> force drops
    win._set_facing(-1)
    win._set_wind_dir(-1)
    win.sp_wind_mag.setValue(2.5)
    app.processEvents()
    assert "顺风 +2.5" in win.lbl_wind_badge.text()
    f_tail = float(win.lbl_hero_force.text())
    assert f_tail < f_val

    # Enemy on left + right wind -> effective headwind -> force rises
    win._set_wind_dir(1)
    app.processEvents()
    assert "逆风 -2.5" in win.lbl_wind_badge.text()
    f_head = float(win.lbl_hero_force.text())
    assert f_head > f_val

    # Trajectory canvas is permanently visible side-by-side & supports loading backdrop images
    assert not hasattr(win, "btn_toggle_canvas")
    assert win.canvas_drawer.isVisible()
    pix = QPixmap(800, 500)
    pix.fill(QColor("#1e293b"))
    win.canvas.set_backdrop_image(pix, px_per_screen=800.0, self_px=QPointF(100, 350), enemy_px=QPointF(500, 270))
    app.processEvents()
    dx_calc, dy_calc, facing = win.canvas.current_geometry()
    # Default 1 screen = 12 距 => 400px / 800px = 0.5 screen = 6.0 距, dy = 80px / 800px * 12 = 1.2 距
    assert abs(dx_calc - 6.0) < 0.05
    assert abs(dy_calc - 1.2) < 0.05
    assert facing == 1

    win.close()
    app.processEvents()


def test_live_rois_pipeline_updates_mainwindow_and_preview(tmp_path):
    from pathlib import Path
    import numpy as np
    import pytest
    from PySide6.QtGui import QImage
    from tnt_calc.vision import MINIMAP_ROI, WIND_ROI

    sample = local_sample_path("media_1797576476545_96354f6d.jpg")
    if not sample.exists():
        pytest.skip("Local sample screenshot unavailable")

    app = _get_app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win.show()
    app.processEvents()

    img = QImage(str(sample)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    rgb = raw.astype(np.float32) / 255.0

    mm = rgb[int(h * MINIMAP_ROI[1]) : int(h * MINIMAP_ROI[3]), int(w * MINIMAP_ROI[0]) : int(w * MINIMAP_ROI[2])]
    wd = rgb[int(h * WIND_ROI[1]) : int(h * WIND_ROI[3]), int(w * WIND_ROI[0]) : int(w * WIND_ROI[2])]

    # Make sure blue=self before feeding frame
    if win._config.self_team != "blue":
        win._toggle_self_team()

    win.apply_live_rois(mm, wd)
    app.processEvents()

    # Default 1 screen = 12 距 => 1.416 screens ≈ 17.0 距
    assert 16.6 <= win.sp_dx.value() <= 17.4
    assert -1.2 <= win.sp_dy.value() <= 0.0
    assert win.sp_wind_mag.value() == pytest.approx(2.8, abs=0.05)
    assert "顺风 +2.8" in win.lbl_wind_badge.text()
    assert "已锁双点" in win.lbl_live_status.text()
    f_live = float(win.lbl_hero_force.text())
    assert 60.0 <= f_live <= 85.0

    # LiveMonitorPreview is populated directly in the unified two-column view
    assert win.live_preview.mm_thumb.pixmap() is not None and not win.live_preview.mm_thumb.pixmap().isNull()
    assert win.live_preview.wind_thumb.pixmap() is not None and not win.live_preview.wind_thumb.pixmap().isNull()
    assert win.inline_minimap.isVisible()
    assert win.inline_minimap.thumb.pixmap() is not None and not win.inline_minimap.thumb.pixmap().isNull()

    # 65° is clear on sample 1; table column 3 shows "✓通"
    assert win.lbl_obs_clear.isVisible()
    assert not win.btn_avoid_obstacle.isVisible()
    assert win.tbl_solutions.item(0, 3).text() == "✓通"

    # Switch to blocked low angle 15° -> warning & 1-click avoidance button appear
    win._pick_quick_angle(15.0)
    app.processEvents()
    assert win.btn_avoid_obstacle.isVisible()
    assert "⚠ 挡路" in win.btn_avoid_obstacle.text()
    assert not win.lbl_obs_clear.isVisible()

    # Clicking 1-click avoidance switches cleanly to an unobstructed angle
    win.btn_avoid_obstacle.click()
    app.processEvents()
    assert win.lbl_obs_clear.isVisible()
    assert not win.btn_avoid_obstacle.isVisible()

    win.close()
    app.processEvents()


def test_mainwindow_full_screen_scene_gate_blocks_room_and_locks_battle(tmp_path):
    """Verify full-screen room/lobby frames NEVER display angles or open battle_logs, while battle locks cleanly."""
    from pathlib import Path
    import numpy as np
    import pytest
    from PySide6.QtGui import QImage
    from tnt_calc.vision import MINIMAP_ROI, SCENE_BATTLE, SCENE_ROOM, WIND_ROI

    battle_sample = local_sample_path("media_1797576476545_96354f6d.jpg")
    if not battle_sample.exists():
        pytest.skip("Local sample screenshot unavailable")

    app = _get_app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._live_active = True
    win._live_hud.show()

    # Build a synthetic full-screen waiting room
    room = np.full((360, 640, 3), [0.24, 0.22, 0.28], dtype=np.float32)
    room[:, :20] = [0.13, 0.17, 0.25]
    room[:, 620:] = [0.13, 0.17, 0.25]
    room[12:170, 58:158] = [0.16, 0.36, 0.56]
    room[12:170, 58:62] = [0.10, 0.45, 0.78]
    room[12:170, 154:158] = [0.10, 0.45, 0.78]
    for sx in (168, 280, 392):
        room[12:170, sx : sx + 100] = [0.22, 0.23, 0.25]
        room[12:170, sx : sx + 3] = [0.10, 0.10, 0.12]
        room[12:170, sx + 97 : sx + 100] = [0.10, 0.10, 0.12]
        room[16:38, sx + 74 : sx + 92] = [0.76, 0.76, 0.78]
        room[20:34, sx + 78 : sx + 88] = [0.22, 0.23, 0.25]

    rm_mm = room[int(360 * MINIMAP_ROI[1]) : int(360 * MINIMAP_ROI[3]), int(640 * MINIMAP_ROI[0]) : int(640 * MINIMAP_ROI[2])]
    rm_wi = room[int(360 * WIND_ROI[1]) : int(360 * WIND_ROI[3]), int(640 * WIND_ROI[0]) : int(640 * WIND_ROI[2])]

    win.apply_live_rois(rm_mm, rm_wi, viewport_aspect=16.0 / 9.0, game_rgb=room)
    app.processEvents()
    assert win._current_scene == SCENE_ROOM
    assert not win._last_hud_locked
    assert "房间中" in win.lbl_live_status.text()
    assert win._live_hud.visible_tier_names() == []
    assert not win._recorder.is_recording_match

    # Now feed a real full-screen battle screenshot -> immediately locks and displays tiered shot cards!
    img = QImage(str(battle_sample)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    rgb = raw.astype(np.float32) / 255.0
    mm = rgb[int(h * MINIMAP_ROI[1]) : int(h * MINIMAP_ROI[3]), int(w * MINIMAP_ROI[0]) : int(w * MINIMAP_ROI[2])]
    wd = rgb[int(h * WIND_ROI[1]) : int(h * WIND_ROI[3]), int(w * WIND_ROI[0]) : int(w * WIND_ROI[2])]
    win.apply_live_rois(mm, wd, viewport_aspect=w / float(h), game_rgb=rgb)
    app.processEvents()
    assert win._current_scene == SCENE_BATTLE
    assert win._last_hud_locked
    assert "战斗中" in win.lbl_live_status.text()
    assert len(win._live_hud.visible_tier_names()) >= 1
    assert win._recorder.is_recording_match

    # Return to waiting room for 4 frames -> cleanly clears HUD and ends match log
    for _ in range(4):
        win.apply_live_rois(rm_mm, rm_wi, viewport_aspect=16.0 / 9.0, game_rgb=room)
    app.processEvents()
    assert win._current_scene == SCENE_ROOM
    assert not win._last_hud_locked
    assert win._live_hud.visible_tier_names() == []
    assert not win._recorder.is_recording_match

    win.close()
    app.processEvents()


def test_hud_display_stabilizer_calms_micro_jitter_and_snaps_on_wind_or_move(tmp_path):
    """Verify mini HUD suppresses micro-jitter & holds minor changes within 0.85s dwell,
    while snapping immediately on wind changes or >= 0.45 距 relocation.
    """
    from tnt_calc.vision import SCENE_BATTLE, recommend_tiered_shots

    app = _get_app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._live_active = True
    win._current_scene = SCENE_BATTLE
    win._last_hud_locked = True
    win._last_hud_fresh = True
    win._dx = 15.0
    win._dy = 0.0
    win._facing = 1
    win._wind_dir = 0
    win._wind_mag = 0.0
    win._live_hud.show()

    def _push():
        win._tiered_recs = recommend_tiered_shots(
            dx=win._dx,
            dy=win._dy,
            wind_eff=win._effective_wind(),
            angle_min=win._config.angle_min,
            angle_max=win._config.angle_max,
            params=win._params,
            det=None,
        )
        win._sync_mini_hud()
        app.processEvents()

    # 1. Initial lock commits immediately
    _push()
    assert "15.0距" in win._live_hud.lbl_dist_elev.text()
    f0 = win._live_hud._tier_cards[0].lbl_force.text()

    # 2. Tiny micro-jitter (+0.08 距) is suppressed even after dwell elapses
    win._dx = 15.08
    win._hud_last_commit_ts -= 2.0
    _push()
    assert "15.0距" in win._live_hud.lbl_dist_elev.text()
    assert win._live_hud._tier_cards[0].lbl_force.text() == f0

    # 3. Moderate shift (+0.28 距) is held calmly during 0.85s dwell, then updates once dwell passes
    win._dx = 15.28
    win._hud_last_commit_ts += 2.0  # restore recent commit time (< 0.85s)
    _push()
    assert "15.0距" in win._live_hud.lbl_dist_elev.text()

    win._hud_last_commit_ts -= 1.0  # > 0.85s elapsed
    _push()
    assert "15.3距" in win._live_hud.lbl_dist_elev.text()

    # 4. Wind change (+2.5) snaps IMMEDIATELY even within 0.85s dwell!
    win._wind_dir = 1
    win._wind_mag = 2.5
    _push()
    assert "顺+2.5" in win._live_hud.lbl_wind_dir.text()

    # 5. Major movement (+1.2 距) snaps IMMEDIATELY even within 0.85s dwell!
    win._dx = 16.5
    _push()
    assert "16.5距" in win._live_hud.lbl_dist_elev.text()

    win.close()
    app.processEvents()


def test_live_hud_shows_all_three_tiers_when_obstructed_and_badges_easiest_dig():
    """Verify vertical HUD always displays 高抛/半抛/低抛 even when obstructed,
    marking ✓通 on clear tiers, 挡X.X / 易穿X.X in mixed mode, and ★易穿 when all blocked.
    """
    from tnt_calc.physics import ShotSolution
    from tnt_calc.ui.live_hud import LiveHudOverlay
    from tnt_calc.vision import ObstructionResult, TierRecommendation

    app = _get_app()
    hud = LiveHudOverlay()
    hud.show()

    def _sol(ang: float, force: float, name: str) -> ShotSolution:
        return ShotSolution(
            label=name,
            angle_deg=ang,
            force=force,
            flight_time=3.5,
            apex_y=4.0,
            impact_angle_deg=60.0,
            wind_drift_per_05=0.1,
            force_sensitivity=0.4,
            tag=name,
        )

    # 1. Mixed mode: 高抛 clear, 半抛 blocked (0.4), 低抛 blocked (2.1) -> all 3 visible, 半抛 badged 易穿0.4!
    recs_mixed = [
        TierRecommendation("高抛", _sol(76, 95.0, "高抛"), ObstructionResult(blocked=False)),
        TierRecommendation("半抛", _sol(55, 62.0, "半抛"), ObstructionResult(blocked=True, solid_distance_units=0.4)),
        TierRecommendation("低抛", _sol(32, 54.0, "低抛"), ObstructionResult(blocked=True, solid_distance_units=2.1)),
    ]
    hud.update_hud(
        locked=True,
        fresh=True,
        status_text="● 15.0距",
        dx=15.0,
        dy=0.0,
        wind_text="无风",
        wind_eff=0.0,
        facing=1,
        recommendations=recs_mixed,
        enemy_index=0,
        enemy_count=1,
        scene="battle",
    )
    app.processEvents()
    assert hud.visible_tier_names() == ["高抛", "半抛", "低抛"]
    assert hud._tier_cards[0].lbl_note.text() == "✓通"
    assert "易穿0.4" in hud._tier_cards[1].lbl_note.text()
    assert "挡2.1" in hud._tier_cards[2].lbl_note.text()
    assert hud.lbl_filter_hint.isVisible()

    # 2. All-blocked mode: ALL 3 tiers visible, thinnest (低抛 0.5) badged ★易穿0.5!
    recs_all_blk = [
        TierRecommendation("高抛", _sol(74, 94.0, "高抛"), ObstructionResult(blocked=True, solid_distance_units=3.2)),
        TierRecommendation("半抛", _sol(54, 61.5, "半抛"), ObstructionResult(blocked=True, solid_distance_units=1.9)),
        TierRecommendation(
            "低抛",
            _sol(30, 52.0, "低抛"),
            ObstructionResult(blocked=True, solid_distance_units=0.5),
            is_dig_fallback=True,
        ),
    ]
    hud.update_hud(
        locked=True,
        fresh=True,
        status_text="● 15.0距",
        dx=15.0,
        dy=-1.2,
        wind_text="逆-3.5",
        wind_eff=-3.5,
        facing=-1,
        recommendations=recs_all_blk,
        enemy_index=0,
        enemy_count=2,
        scene="battle",
    )
    app.processEvents()
    assert hud.visible_tier_names() == ["高抛", "半抛", "低抛"]
    assert "挡3.2" in hud._tier_cards[0].lbl_note.text()
    assert "挡1.9" in hud._tier_cards[1].lbl_note.text()
    assert "★易穿0.5" in hud._tier_cards[2].lbl_note.text()
    assert "★最易打穿" in hud.lbl_filter_hint.text()
    assert hud.btn_enemy.isVisible()

    hud.close()
    app.processEvents()
