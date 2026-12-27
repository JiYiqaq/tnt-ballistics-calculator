# -*- coding: utf-8 -*-
"""Regression & unit tests for battle-hardened auto-farm insights migrated to the ballistic assistant.

Covers all migrated read-only capabilities:
1. Conditional tall-minimap fallback (0.31 primary + 0.338 fallback only when strictly better)
2. Generalized red/blue border-merged minimap dot stripping (`detect_border_merged_dot`)
3. 3-tier authoritative team lock (BattleInfo rows[0] Tier-3 + Top-Bar gold border Tier-2,
   camera-panning immunity, upward-only correction, manual-override precedence)
4. BattleInfo alive-count ceiling suppressing background multi-candidate decoy dots
5. Instant post-match settlement exit (score_table / card_flip), VS loading & room matching guard
6. Angle-dial real muzzle facing mismatch warning & my-turn highlight on MainWindow + LiveHudOverlay
7. Shot power-bar mark feedback & streamlined single-page SettingsDialog
8. Dual in-world HP bar precision fusion (including hidden minimap lock, HUD-clipped X guard,
   and single-bar back-projection anchor against decoys)
9. Strictly read-only background `AdbFrameGrabber` + MainWindow ADB capture mode & config persistence
"""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS

import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tnt_calc.adb_driver import AdbDevice, AdbDriver, AdbFrameGrabber
from tnt_calc.hud_detectors import (
    BattleInfoRow,
    InWorldHpBar,
    TALL_MINIMAP_ROI,
    detect_active_turn_team_from_top_bar,
    detect_angle_dial_facing,
    detect_battle_info_rows,
    detect_inworld_hp_bars_both,
    detect_room_matching_countdown,
    detect_settlement_or_popup,
    summarize_battle_info_alive_counts,
)
from tnt_calc.profiles import AppConfig
from tnt_calc.ui.live_hud import LiveHudOverlay
from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.settings_dialog import SettingsDialog
from tnt_calc.ui.styles import APP_STYLESHEET
from tnt_calc.vision import (
    MINIMAP_ROI,
    PASS_ROI,
    SCENE_BATTLE,
    SCENE_LOADING,
    SCENE_LOBBY,
    SCENE_ROOM,
    WIND_ROI,
    DotCandidate,
    FrameDetection,
    ObstructionResult,
    TierRecommendation,
    analyze_battle_frame,
    analyze_rois,
    detect_border_merged_dot,
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


def _load_u8(path: Path) -> np.ndarray:
    qi = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
    return np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def _slice_f32(u8: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    H, W, _ = u8.shape
    return u8[int(H * roi[1]) : int(H * roi[3]), int(W * roi[0]) : int(W * roi[2])].astype(np.float32) / 255.0


def _feed_full_u8(win: MainWindow, u8: np.ndarray) -> None:
    H, W, _ = u8.shape
    mm = _slice_f32(u8, MINIMAP_ROI)
    wd = _slice_f32(u8, WIND_ROI)
    pr = _slice_f32(u8, PASS_ROI)
    step = max(1, H // 225)
    small = u8[::step, ::step, :].astype(np.float32) / 255.0
    win.apply_live_rois(
        mm,
        wd,
        viewport_aspect=W / max(1.0, float(H)),
        pass_rgb=pr,
        game_rgb=small,
        full_u8=u8,
    )


def _make_synthetic_minimap_with_border_dot(team: str = "blue") -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Build a crisp 280x448 minimap crop with a viewport box and a dot merged into its right border."""
    mm = np.full((280, 448, 3), [0.35, 0.42, 0.50], dtype=np.float32)
    bx1, by1, bx2, by2 = 120.0, 50.0, 260.0, 140.0
    # Draw crisp 2px viewport box border (blue/cyan for blue team, red for red team)
    bcol = np.array([0.12, 0.72, 0.98], dtype=np.float32) if team == "blue" else np.array([0.96, 0.14, 0.14], dtype=np.float32)
    mm[int(by1) : int(by1) + 2, int(bx1) : int(bx2) + 1] = bcol
    mm[int(by2) - 1 : int(by2) + 1, int(bx1) : int(bx2) + 1] = bcol
    mm[int(by1) : int(by2) + 1, int(bx1) : int(bx1) + 2] = bcol
    mm[int(by1) : int(by2) + 1, int(bx2) - 1 : int(bx2) + 1] = bcol

    # Draw a ringed player dot pressed flush against the right box border at (bx2 - 4, 95)
    cx, cy = bx2 - 4.0, 95.0
    yy, xx = np.mgrid[0:280, 0:448]
    dist = np.hypot(xx - cx, yy - cy)
    # Jet-black outline ring (radius 4.6..6.0)
    mm[(dist >= 4.5) & (dist <= 6.2)] = [0.06, 0.06, 0.06]
    # Vivid team core (radius <= 4.3)
    dot_col = np.array([0.10, 0.58, 0.96], dtype=np.float32) if team == "blue" else np.array([0.94, 0.14, 0.14], dtype=np.float32)
    mm[dist <= 4.2] = dot_col
    # Overpaint box right border across the dot edge (simulates real border merge)
    mm[int(by1) : int(by2) + 1, int(bx2) - 1 : int(bx2) + 1] = bcol
    return mm, (bx1, by1, bx2, by2)


def test_border_merged_dot_rescues_both_teams_and_rejects_empty_box():
    """Verify generalized `detect_border_merged_dot` rescues both blue & red border-merged dots
    and strictly returns None on an empty viewport box.
    """
    for team in ("blue", "red"):
        mm, box = _make_synthetic_minimap_with_border_dot(team)
        cand = detect_border_merged_dot(mm, box, team, roi_h_frac=0.31)
        assert cand is not None, f"Failed to rescue border-merged {team} dot"
        assert abs(cand.x - (box[2] - 4.0)) <= 3.5
        assert abs(cand.y - 95.0) <= 3.5
        # Must NOT detect opposite team in the same empty box
        opp = "red" if team == "blue" else "blue"
        assert detect_border_merged_dot(mm, box, opp, roi_h_frac=0.31) is None

    # Duplicate guard: when the dot is already in existing_dots, return None
    mm_b, box_b = _make_synthetic_minimap_with_border_dot("blue")
    existing = [DotCandidate(x=box_b[2] - 4.0, y=95.0, score=7.0, ring_ratio=0.8)]
    assert detect_border_merged_dot(mm_b, box_b, "blue", existing_dots=existing) is None


def test_real_captures_tall_minimap_and_border_dot_rescue_in_assist_pipeline():
    """Real-capture regression: verify conditional 0.338 tall-minimap fallback & border-merged rescue
    in the ballistic assistant pipeline (`analyze_battle_frame` + `MainWindow`).
    """
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        pytest.skip("Local auto_farm captures unavailable")

    # 1. Tall minimap box rescue (e.g. 193758 / 194139 where 0.31 misses box_rect, 0.338 rescues it!)
    for fn in ("20261221_193758_175_sniper_locked_21_59.jpg", "20261221_194139_731_sniper_locked_17_23.jpg"):
        fp = af_dir / fn
        if fp.exists():
            u8 = _load_u8(fp)
            rgb = u8.astype(np.float32) / 255.0
            det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue", enforce_scene_gate=False)
            assert det.box_rect is not None, f"{fn} tall minimap fallback should recover box_rect"
            assert det.used_tall_minimap is True

    # 2. Border-merged minimap dot rescue inside analyze_rois (191842 / 192823)
    for fn, exp_team in (
        ("20261221_191842_500_sniper_locked_58_59.jpg", "red"),
        ("20261221_192823_786_sniper_locked_32_59.jpg", "red"),
    ):
        fp = af_dir / fn
        if fp.exists():
            u8 = _load_u8(fp)
            rgb = u8.astype(np.float32) / 255.0
            det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue", enforce_scene_gate=False)
            team_dots = det.red_dots if exp_team == "red" else det.blue_dots
            assert team_dots, f"{fn} border-merged rescue should recover {exp_team} dot"
            assert det.border_dot_rescued is True


def test_alive_count_ceiling_and_inworld_hp_bar_fusion_and_hud_clip_guard():
    """Verify:
    1. BattleInfo alive_counts ceiling caps excess decoy dots so 1v1 never triggers '切敌 1/2'.
    2. Single in-world HP bar back-projection boosts the real dot ahead of a brighter decoy dot.
    3. Dual in-world HP bars compute exact dx/dy/facing even with an EMPTY (hidden) minimap.
    4. HUD-clipped HP bar (span_ratio < 0.72) preserves unoccluded minimap X while fusing precision Y.
    """
    # Empty blank minimap + blank wind -> simulates hidden/collapsed minimap!
    blank_mm = np.full((270, 440, 3), [0.18, 0.22, 0.28], dtype=np.float32)
    blank_wd = np.full((120, 220, 3), [0.18, 0.22, 0.28], dtype=np.float32)

    iw_b = InWorldHpBar(team="blue", body_rx=0.25, body_ry=0.60, bar_rx=0.264, bar_ry=0.698, span_ratio=1.0, score=3.6)
    iw_r = InWorldHpBar(team="red", body_rx=0.75, body_ry=0.45, bar_rx=0.764, bar_ry=0.548, span_ratio=1.0, score=3.6)

    # Same-screen dual in-world HP bar fusion with hidden minimap (0.50 screen * 12 = 6.0 距; dy = +0.15 * 6.75 = +1.0125 距)
    det_iw = analyze_rois(
        blank_mm,
        blank_wd,
        units_per_screen=12.0,
        self_team="blue",
        viewport_aspect=16.0 / 9.0,
        inworld_blue=iw_b,
        inworld_red=iw_r,
    )
    assert det_iw.inworld_fusion_source == "inworld_both"
    assert det_iw.facing == 1
    assert det_iw.dx == pytest.approx(6.0, abs=0.05)
    assert det_iw.dy == pytest.approx(0.15 * (12.0 / (16.0 / 9.0)), abs=0.05)

    # HUD-clipped HP bar guard: synthetic minimap with known dx = 8.0 距, clipped red bar shifting X to 5.5 距
    mm_two, box = _make_synthetic_minimap_with_border_dot("blue")
    # Paint a clean red dot inside the minimap well away from blue (blue at x=256, put red at x=163 -> dx_px=93, bw=140 -> ~7.97 距)
    yy, xx = np.mgrid[0:280, 0:448]
    d_r = np.hypot(xx - 163.0, yy - 95.0)
    mm_two[(d_r >= 4.5) & (d_r <= 6.2)] = [0.05, 0.05, 0.05]
    mm_two[d_r <= 4.2] = [0.94, 0.14, 0.14]
    # Also paint a second red decoy dot at x=340, y=95 to test alive_counts=(1, 1) ceiling!
    d_dec = np.hypot(xx - 340.0, yy - 95.0)
    mm_two[(d_dec >= 4.5) & (d_dec <= 6.2)] = [0.04, 0.04, 0.04]
    mm_two[d_dec <= 4.2] = [0.96, 0.12, 0.12]

    det_uncapped = analyze_rois(mm_two, blank_wd, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert len(det_uncapped.red_dots) >= 2

    # With alive_counts=(1, 1) + in-world anchor near the real red dot (rx=(163-120)/140=0.307),
    # decoy dot is eliminated AND real dot is kept!
    iw_r_anchor = InWorldHpBar(team="red", body_rx=0.31, body_ry=0.44, bar_rx=0.324, bar_ry=0.538, span_ratio=0.95, score=3.5)
    det_capped = analyze_rois(
        mm_two,
        blank_wd,
        units_per_screen=12.0,
        self_team="blue",
        viewport_aspect=16.0 / 9.0,
        alive_counts=(1, 1),
        inworld_red=iw_r_anchor,
    )
    assert det_capped.enemy_count == 1
    assert det_capped.enemy_dot is not None
    assert abs(det_capped.enemy_dot.x - 163.0) <= 6.0

    # HUD-clipped horizontal guard: red HP bar clipped (span_ratio=0.52) with shifted X -> keeps minimap dx (~8.0), takes in-world Y!
    iw_b_ok = InWorldHpBar(team="blue", body_rx=0.95, body_ry=0.55, bar_rx=0.96, bar_ry=0.65, span_ratio=1.0, score=3.5)
    iw_r_clip = InWorldHpBar(team="red", body_rx=0.50, body_ry=0.35, bar_rx=0.51, bar_ry=0.45, span_ratio=0.52, score=3.2)
    det_hyb = analyze_rois(
        mm_two,
        blank_wd,
        units_per_screen=12.0,
        self_team="blue",
        viewport_aspect=16.0 / 9.0,
        alive_counts=(1, 1),
        inworld_blue=iw_b_ok,
        inworld_red=iw_r_clip,
    )
    assert det_hyb.inworld_fusion_source == "inworld_hybrid"
    assert det_hyb.dx is not None and 7.2 <= det_hyb.dx <= 8.6
    assert det_hyb.dy == pytest.approx(0.20 * (12.0 / (16.0 / 9.0)), abs=0.05)


def test_mainwindow_tier3_team_lock_overrides_panned_camera_and_respects_manual_override(tmp_path, monkeypatch):
    """Real-capture test: on a real panned-camera turn screenshot (where legacy minimap infer_self_team
    100% misidentifies the enemy as self), MainWindow's Tier-3 BattleInfo lock IMMEDIATELY locks the
    true team and even overrides an earlier weak wrong guess!
    """
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    sample_red = af_dir / "20261221_174555_977_sniper_locked_89_59.jpg"
    sample_blue = af_dir / "20261221_174812_630_sniper_locked_73_58.jpg"
    if not (sample_red.exists() and sample_blue.exists()):
        pytest.skip("Local auto_farm captures unavailable")

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    app = _app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._live_active = True

    # Start with WRONG initial team ("blue") + simulate weak Tier-1 lock; feed true-RED panned frame!
    win._config.self_team = "blue"
    win._auto_team_confirmed = True
    win._auto_team_confidence = 1
    u8_red = _load_u8(sample_red)
    t0 = time.perf_counter()
    _feed_full_u8(win, u8_red)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    app.processEvents()

    assert elapsed_ms < 220.0, f"Enhanced full-frame pipeline too slow: {elapsed_ms:.1f} ms"
    assert win._config.self_team == "red"
    assert win._auto_team_confidence == 3
    assert "红=我·自" in win.btn_team.text()
    assert win._dial_facing in (-1, 1)

    # Manual override must stay respected for the rest of the match
    win._toggle_self_team()
    assert win._config.self_team == "blue"
    assert win._manual_team_override is True
    _feed_full_u8(win, u8_red)
    app.processEvents()
    assert win._config.self_team == "blue"

    # Reset match and test true-BLUE panned frame starting from wrong "red"
    win._reset_match_team_state()
    win._config.self_team = "red"
    _feed_full_u8(win, _load_u8(sample_blue))
    app.processEvents()
    assert win._config.self_team == "blue"
    assert win._auto_team_confidence == 3

    win.close()
    app.processEvents()


def test_instant_settlement_exit_and_room_matching_countdown_guard(tmp_path, monkeypatch):
    """Verify:
    1. Room matchmaking countdown ('倒计时 30..00') NEVER enters battle and displays matching status.
    2. Card-flip settlement frame exits an active battle IMMEDIATELY (without waiting 5.0s NON_BATTLE_HOLD_S!).
    """
    s1 = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    f_match = s1 / "scr_000008_battle.jpg"
    f_card = s1 / "scr_000288_loading.jpg"
    f_battle = af_dir / "20261221_174555_977_sniper_locked_89_59.jpg"
    if not (f_match.exists() and f_card.exists() and f_battle.exists()):
        pytest.skip("Local session/auto_farm captures unavailable")

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    app = _app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._live_active = True
    win._live_hud.show()

    # 1. Room matchmaking countdown must stay in SCENE_ROOM with sub_scene="matching"
    _feed_full_u8(win, _load_u8(f_match))
    app.processEvents()
    assert win._current_scene == SCENE_ROOM
    assert win._current_sub_scene == "matching"
    assert "匹配排队" in win.lbl_live_status.text()
    assert not win._last_hud_locked

    # 2. Enter battle on real battle frame
    _feed_full_u8(win, _load_u8(f_battle))
    app.processEvents()
    assert win._current_scene == SCENE_BATTLE
    assert win._scene_tracker.in_battle is True

    # 3. Feed a single card-flip settlement frame -> INSTANTLY exits battle (zero 5-second wait!)
    _feed_full_u8(win, _load_u8(f_card))
    app.processEvents()
    assert win._scene_tracker.in_battle is False
    assert win._current_sub_scene == "card_flip"
    assert "翻牌" in win.lbl_live_status.text()
    assert not win._last_hud_locked
    assert win._live_hud.visible_tier_names() == []

    win.close()
    app.processEvents()


def test_warm_sunset_battle_map_never_oscillates_to_card_flip(tmp_path, monkeypatch):
    """Regression for Dec 25 incident: warm sunset / brown brick battle maps (high center tan ratio)
    must NEVER trigger false `card_flip` settlement exits or ping-pong between angle/force and '翻牌中',
    while the real post-match '选择奖励' card-flip screen on the same map still exits immediately.
    """
    # 1. Synthetic bright tan/brown scene (zero dark modal backdrop) must NOT trigger card_flip even with scene="lobby"
    warm_syn = np.full((360, 640, 3), (135, 96, 62), dtype=np.uint8)
    assert detect_settlement_or_popup(warm_syn, SCENE_BATTLE) == ("none", None)
    assert detect_settlement_or_popup(warm_syn, SCENE_LOBBY) == ("none", None)

    # 2. Real Dec 25 sunset castle battle sequence + genuine post-match card-flip frame
    s25 = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_133432_501/screens")
    f_battle = s25 / "scr_000043_post_match.jpg"
    f_card = s25 / "scr_000313_lobby_change.jpg"
    if not (f_battle.exists() and f_card.exists()):
        pytest.skip("Local Dec 25 session captures unavailable")

    u8_battle = _load_u8(f_battle)
    u8_card = _load_u8(f_card)
    assert detect_settlement_or_popup(u8_battle, SCENE_BATTLE) == ("none", None)
    assert detect_settlement_or_popup(u8_battle, SCENE_LOBBY) == ("none", None)
    assert detect_settlement_or_popup(u8_card, SCENE_LOBBY)[0] == "card_flip"

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    app = _app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win._live_active = True
    win._live_hud.show()

    # Feed 6 consecutive sunset battle frames -> must stay firmly locked in battle without EVER oscillating to '翻牌中'!
    for _ in range(6):
        _feed_full_u8(win, u8_battle)
        app.processEvents()
        assert win._scene_tracker.in_battle is True
        assert win._current_scene == SCENE_BATTLE
        assert win._current_sub_scene == ""
        assert "翻牌" not in win._last_hud_status
        assert win._last_hud_locked is True

    # Genuine post-match '选择奖励' frame on the same sunset map exits immediately to '翻牌中'
    _feed_full_u8(win, u8_card)
    app.processEvents()
    assert win._scene_tracker.in_battle is False
    assert win._current_sub_scene == "card_flip"
    assert "翻牌" in win._last_hud_status

    win.close()
    app.processEvents()


def test_hud_facing_mismatch_warning_my_turn_border_and_shot_feedback(tmp_path, monkeypatch):
    """Verify:
    1. LiveHudOverlay & MainWindow show explicit turn-around warning when dial_facing != target facing.
    2. Power-bar feedback updates HUD & MainWindow, and SettingsDialog opens cleanly without removed tabs.
    """
    from tnt_calc.physics import ShotSolution

    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    app = _app()

    # 1. HUD facing mismatch & my-turn green border + shot feedback
    hud = LiveHudOverlay()
    hud.show()
    sol = ShotSolution("高抛", 75.0, 92.0, 3.5, 4.0, 60.0, 0.1, 0.4, "高抛")
    recs = [TierRecommendation("高抛", sol, ObstructionResult(blocked=False))]
    hud.update_hud(
        locked=True,
        fresh=True,
        status_text="● 12.0距",
        dx=12.0,
        dy=0.0,
        wind_text="顺+1.5",
        wind_eff=1.5,
        facing=1,             # enemy on RIGHT
        recommendations=recs,
        enemy_index=0,
        enemy_count=1,
        scene="battle",
        dial_facing=-1,       # character currently facing LEFT -> mismatch!
        my_turn=True,
        last_shot_note="上发 91.5 (差-0.5)",
    )
    app.processEvents()
    assert "⚠转右→" in hud.lbl_wind_dir.text()
    assert hud.lbl_shot_feedback.isVisible()
    assert "91.5" in hud.lbl_shot_feedback.text()
    assert "#10b981" in hud.card.styleSheet()

    # Turn character to match enemy -> warning clears cleanly
    hud.update_hud(
        locked=True,
        fresh=True,
        status_text="● 12.0距",
        dx=12.0,
        dy=0.0,
        wind_text="顺+1.5",
        wind_eff=1.5,
        facing=1,
        recommendations=recs,
        enemy_index=0,
        enemy_count=1,
        scene="battle",
        dial_facing=1,
        my_turn=False,
        last_shot_note="",
    )
    app.processEvents()
    assert "⚠" not in hud.lbl_wind_dir.text()
    assert "右→" in hud.lbl_wind_dir.text()
    assert not hud.lbl_shot_feedback.isVisible()
    hud.close()

    # 2. MainWindow shot-power feedback + streamlined SettingsDialog
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win.show()
    win._dx = 14.2
    win._dy = -0.8
    win._facing = 1
    win._wind_dir = 1
    win._wind_mag = 2.4
    win._dial_facing = -1
    win._recalculate(keep_custom=True)
    app.processEvents()
    assert "需向右转身" in win.lbl_hero_dir.text()

    # Simulate aiming during our turn, then charging & firing with measured power_mark = 63.5
    win._update_shot_power_feedback(
        10.0,
        effective_lock=True,
        pass_visible=True,
        prev_pass_visible=True,
        power_fill=42.0,
        power_mark=None,
    )
    win._update_shot_power_feedback(
        10.6,
        effective_lock=True,
        pass_visible=False,
        prev_pass_visible=True,
        power_fill=0.0,
        power_mark=63.5,
    )
    app.processEvents()
    assert win._last_fired_shot is not None
    assert win._last_fired_shot[0] == pytest.approx(14.2, abs=0.05)
    assert win._last_fired_shot[4] == pytest.approx(63.5, abs=0.05)
    assert win.lbl_hero_shot_fb.isVisible()
    assert "63.5" in win.lbl_hero_shot_fb.text()

    dlg = SettingsDialog(win)
    assert not hasattr(dlg, "tabs")
    assert not hasattr(dlg, "cal_tab")
    assert not hasattr(dlg, "table_tab")
    dlg.sync_state(
        params=win._params,
        profile_names=[p.name for p in win._config.profiles],
        active_name=win._active_profile.name,
        angle_min=win._config.angle_min,
        angle_max=win._config.angle_max,
        screen_px=800.0,
        global_hotkey=win._config.global_hotkeys,
    )
    dlg.close()
    win.close()
    app.processEvents()


def test_readonly_adb_frame_grabber_and_mainwindow_adb_mode_persistence(tmp_path, monkeypatch):
    """Verify:
    1. `AdbFrameGrabber` operates strictly read-only (zero tap/touch_hold calls ever).
    2. `MainWindow` in `capture_mode="adb"` consumes frames asynchronously without blocking Qt UI.
    3. `AppConfig` cleanly persists & reloads `capture_mode="adb"`.
    """
    # 1. Config persistence for capture_mode="adb"
    cfg_path = tmp_path / "profiles.json"
    cfg = AppConfig(capture_mode="adb", farm_device_serial="127.0.0.1:5555")
    cfg.save(cfg_path)
    loaded = AppConfig.load(cfg_path)
    assert loaded.capture_mode == "adb"
    assert loaded.farm_device_serial == "127.0.0.1:5555"

    # 2. Read-only mock ADB driver (explodes if ANY touch/input method is ever invoked!)
    sample = (LOCAL_BATTLE_LOGS / "auto_farm/20261221_174555_977_sniper_locked_89_59.jpg")
    frame_u8 = _load_u8(sample) if sample.exists() else np.full((900, 1600, 3), 80, dtype=np.uint8)

    class _ReadOnlyMockAdb(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="127.0.0.1:5555")
            self.capture_calls = 0

        def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
            self.serial = "127.0.0.1:5555"
            self.screen_height, self.screen_width = int(frame_u8.shape[0]), int(frame_u8.shape[1])
            return AdbDevice(serial=self.serial, state="device", model="LDPlayer", width=self.screen_width, height=self.screen_height)

        def capture_frame(self) -> Optional[np.ndarray]:
            self.capture_calls += 1
            return frame_u8

        def tap(self, x: int, y: int) -> bool:  # pragma: no cover
            raise AssertionError("Read-only ADB grabber MUST NEVER invoke tap()!")

        def touch_hold(self, x: int, y: int, duration_ms: int = 65) -> bool:  # pragma: no cover
            raise AssertionError("Read-only ADB grabber MUST NEVER invoke touch_hold()!")

    mock_drv = _ReadOnlyMockAdb()
    grabber = AdbFrameGrabber(driver=mock_drv, poll_interval_s=0.08)
    grabber.start()
    try:
        deadline = time.monotonic() + 2.0
        got_frame = None
        got_seq = 0
        while time.monotonic() < deadline:
            f, seq, lbl, _ = grabber.latest_frame()
            if f is not None and seq >= 1:
                got_frame, got_seq = f, seq
                break
            time.sleep(0.03)
        assert got_frame is not None and got_seq >= 1
        assert mock_drv.capture_calls >= 1

        # 3. Wire into MainWindow in capture_mode="adb" and tick once
        monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
        app = _app()
        win = MainWindow()
        win._recorder.base_dir = tmp_path / "battle_logs"
        win._config.capture_mode = "adb"
        win._live_active = True
        win._adb_grabber = grabber
        win._last_adb_seq = -1

        win._on_live_tick()
        app.processEvents()
        assert win._last_adb_seq >= got_seq
        assert "ADB原生" in win.lbl_live_status.text()
        if sample.exists():
            assert win._current_scene == SCENE_BATTLE
            assert win._config.self_team == "red"

        # Prevent win.close() from double-stopping while we assert clean stop below
        win._adb_grabber = None
        win._live_active = False
        win.close()
        app.processEvents()
    finally:
        grabber.stop(timeout=2.0)
        assert not grabber.is_running


def test_55match_real_frame_regressions_box_wind_backpack_and_hpbar_dots():
    """Replay real 2026-12-25 / 2026-12-26 battle-log failure frames end-to-end:
    1. `scr_000475_turn_cyan.jpg`: rescues top-bezel-clipped yellow 226px box (dx≈13.3, NOT cyan 368px / dx=8.2).
    2. `scr_000704` & `scr_000713` (`我的背包`): never misclassified as SCENE_BATTLE.
    3. `scr_000623` & `scr_000038`: native-resolution wind OCR reads 0.0 / 0.7 (NOT 8.0 / 8.7),
       and segmented bottom-bezel HP-bar red cells are filtered out (R=1, B=1).
    4. `scr_000615..631`: power-bar scanner keeps previous crimson mark stable (94.3) during charge
       and snaps cleanly to true release force (97.9) without right-edge scenery drift.
    """
    from tnt_calc.match_recorder import estimate_power_bar_state
    from tnt_calc.vision import SCENE_ROOM, classify_game_scene

    s26 = (LOCAL_BATTLE_LOGS / "sessions/session_20261226_214805_162/screens")
    s25 = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_133432_501/screens")

    def _slice_all(u8: np.ndarray):
        H, W, _ = u8.shape
        mm = u8[int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]), int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2])].astype(np.float32) / 255.0
        wi = u8[int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]), int(W * WIND_ROI[0]) : int(W * WIND_ROI[2])].astype(np.float32) / 255.0
        pa = u8[int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]), int(W * PASS_ROI[0]) : int(W * PASS_ROI[2])].astype(np.float32) / 255.0
        step = max(1, int(round(H / 225.0)))
        sm = u8[::step, ::step, :].astype(np.float32) / 255.0
        return mm, wi, pa, sm

    f475 = s26 / "scr_000475_turn_cyan.jpg"
    if f475.exists():
        u8 = _load_u8(f475)
        mm, wi, pa, sm = _slice_all(u8)
        sc = classify_game_scene(sm, mm_rgb=mm, wind_rgb=wi)
        assert sc.scene == SCENE_BATTLE
        det = analyze_rois(mm, wi, self_team="red", pass_rgb=pa, scene_cls=sc)
        assert det.box_color == "yellow"
        assert det.box_width is not None and 215.0 <= det.box_width <= 236.0
        assert det.dx is not None and 12.8 <= det.dx <= 13.8

    for bp_name in ("scr_000704_match_open.jpg", "scr_000713_anom_missing_viewport_box.jpg"):
        fp = s26 / bp_name
        if fp.exists():
            u8 = _load_u8(fp)
            mm, wi, _, sm = _slice_all(u8)
            sc = classify_game_scene(sm, mm_rgb=mm, wind_rgb=wi)
            assert sc.scene != SCENE_BATTLE, f"{bp_name} should not trigger SCENE_BATTLE!"
            assert sc.scene == SCENE_ROOM

    f623 = s26 / "scr_000623_charging.jpg"
    if f623.exists():
        u8 = _load_u8(f623)
        mm, wi, pa, sm = _slice_all(u8)
        det = analyze_rois(mm, wi, self_team="red", pass_rgb=pa)
        assert det.wind_dir == 0 and det.wind_mag == pytest.approx(0.0, abs=0.05)
        assert len(det.red_dots) == 1 and len(det.blue_dots) == 1
        assert det.dx is not None and 13.0 <= det.dx <= 13.6

    f038 = s25 / "scr_000038_match_open.jpg"
    if f038.exists():
        u8 = _load_u8(f038)
        mm, wi, pa, _ = _slice_all(u8)
        det = analyze_rois(mm, wi, self_team="red", pass_rgb=pa)
        assert det.wind_dir == 1 and det.wind_mag == pytest.approx(0.7, abs=0.05)

    if (s26 / "scr_000615_shot_launch.jpg").exists() and (s26 / "scr_000627_shot_launch.jpg").exists():
        pf1, pm1 = estimate_power_bar_state(_load_u8(s26 / "scr_000615_shot_launch.jpg"))
        pf2, pm2 = estimate_power_bar_state(_load_u8(s26 / "scr_000617_charging.jpg"))
        pf3, pm3 = estimate_power_bar_state(_load_u8(s26 / "scr_000623_charging.jpg"))
        pf4, pm4 = estimate_power_bar_state(_load_u8(s26 / "scr_000627_shot_launch.jpg"))
        assert pf1 > 5.0 and pf2 > pf1 and pf3 > pf2 and pf4 == 0.0
        assert pm1 is not None and pm2 is not None and pm3 is not None
        assert abs(pm1 - pm2) <= 0.2 and abs(pm2 - pm3) <= 0.2 and 93.0 <= pm1 <= 95.5
        assert pm4 is not None and 96.5 <= pm4 <= 99.0


def test_smoother_symmetric_box_expand_guard_peak_dot_shield_and_terrain_majority():
    """Verify TemporalSmoother rejects 1-frame rogue box expansion, 1-frame dim-then-teleport dot hijack,
    and 1-frame transient translucent-minimap sprites in `terrain_mask`.
    """
    from tnt_calc.vision import TemporalSmoother

    sm = TemporalSmoother()
    static_tm = np.zeros((40, 60), dtype=bool)
    static_tm[30:, :] = True
    sprite_tm = static_tm.copy()
    sprite_tm[5:18, 20:40] = True  # transient pet/buff icon passing behind translucent minimap

    def _mk_det(bw: float, ex: float, ey: float, escore: float, tm: np.ndarray, bcol: str = "yellow") -> FrameDetection:
        sdot = DotCandidate(x=97.0, y=34.0, score=10.8, ring_ratio=1.0)
        edot = DotCandidate(x=ex, y=ey, score=escore, ring_ratio=0.9)
        return FrameDetection(
            box_rect=(57.0, 4.0, 57.0 + bw, 138.0),
            box_color=bcol,
            box_width=bw,
            box_height=134.0,
            red_dots=[sdot],
            blue_dots=[edot],
            self_dot=sdot,
            enemy_dot=edot,
            dx=abs(ex - sdot.x) / (bw / 12.0),
            dy=(sdot.y - ey) / (bw / 12.0),
            facing=1,
            terrain_mask=tm.copy(),
        )

    # Establish stable 226px scale & high-confidence enemy dot (score=10.9) across 3 frames
    for _ in range(3):
        out = sm.update(_mk_det(226.0, 348.0, 36.0, 10.9, static_tm))
        assert out.box_width == pytest.approx(226.0, abs=1.0)
        assert out.dx == pytest.approx(13.33, abs=0.15)

    # 1. Rogue 1-frame full-map cyan expansion (226 -> 368px) must NOT hijack scale or collapse dx!
    out_exp = sm.update(_mk_det(368.0, 348.0, 36.0, 10.9, sprite_tm, bcol="cyan"))
    assert out_exp.box_width == pytest.approx(226.0, abs=1.0)
    assert out_exp.dx == pytest.approx(13.33, abs=0.2)
    # 1-frame transient pet sprite in terrain_mask must be scrubbed by 2-of-3 majority vote!
    assert out_exp.terrain_mask is not None and not bool(out_exp.terrain_mask[10, 30])

    # 2. Single dimmed frame (score=4.79) followed by distant 224px background speck (score=4.88)
    # MUST stay locked on (348, 36) thanks to peak-score memory!
    out_dim = sm.update(_mk_det(226.0, 354.0, 36.0, 4.79, static_tm))
    assert out_dim.enemy_dot is not None and abs(out_dim.enemy_dot.x - 354.0) < 2.0
    out_speck = sm.update(_mk_det(226.0, 175.0, 177.0, 4.88, static_tm))
    assert out_speck.enemy_dot is not None and abs(out_speck.enemy_dot.x - 354.0) < 2.0
    assert out_speck.dx is not None and out_speck.dx > 12.5


def test_shot_launch_no_false_triggers_across_full_turn_and_enemy_jitter(tmp_path):
    """Verify `MatchRecorder._detect_shot_phase` emits exactly ONE `shot_launch` per actual fired turn
    (no mid-charge trigger, no PASS-disappear double-count, no enemy-turn ±1.0 red-mark jitter trigger).
    """
    from tnt_calc.match_recorder import MatchRecorder

    rec = MatchRecorder(base_dir=tmp_path / "logs", enabled=True)
    rec._active = True  # exercise phase detector directly

    events = []
    timeline = [
        # (t, pass_vis, power_fill, power_mark)
        (0.0, True, 0.0, 94.3),
        (0.5, True, 0.0, 94.3),
        (1.0, True, 9.1, 94.3),   # charging start (must NOT fire shot_launch!)
        (1.5, True, 35.0, 94.3),
        (2.0, True, 77.5, 94.3),
        (2.5, True, 94.0, 94.3),
        (3.0, True, 0.0, 97.9),   # real release -> Cue A shot_launch #1!
        (5.5, False, 0.0, 97.9),  # PASS disappears 2.5s later -> MUST NOT double-fire Cue C!
        (8.0, False, 0.0, 96.9),  # enemy turn ±1.0 crimson jitter -> MUST NOT fire Cue B!
        (11.0, False, 0.0, 97.9), # enemy turn ±1.0 crimson jitter -> MUST NOT fire Cue B!
        (14.0, False, 0.0, 94.0), # enemy turn bogus mark shift -> MUST NOT fire Cue B!
    ]
    for t, pv, pf, pm in timeline:
        ev = rec._detect_shot_phase(t_now=t, pass_visible=pv, power_fill=pf, power_mark=pm)
        if ev == "shot_launch":
            events.append((t, pv, pf, pm))
    assert len(events) == 1
    assert events[0][0] == pytest.approx(3.0, abs=0.01)


def test_live_angle_dial_sector_constraint_direct_readout_and_charging_freeze(tmp_path):
    """Verify:
    1. `recommend_tiered_shots(..., sector_min=64, sector_max=89)` prefers reachable in-sector angles
       and flags unreachable low-throw tier as `out_of_sector=True`.
    2. `LiveHudOverlay` displays `超角` dashed style, live `现77°→... ✓` strip, `⚡锁定` charging pill,
       and strictly preserves its compact `<= 115 x 295` geometry with ALL rows visible simultaneously.
    3. `MainWindow` freezes HUD recommendations during active charging (`power_fill >= 2.0`), ignores
       mid-charge `power_mark` noise, and computes exact live-angle force diff after release.
    """
    from tnt_calc.physics import PhysicsParams
    from tnt_calc.vision import recommend_tiered_shots

    params = PhysicsParams()
    recs = recommend_tiered_shots(13.3, 0.0, 0.0, 10.0, 85.0, params, sector_min=64.0, sector_max=89.0)
    by_name = {r.tier_name: r for r in recs}
    assert "高抛" in by_name and not by_name["高抛"].out_of_sector
    assert "半抛" in by_name and not by_name["半抛"].out_of_sector and by_name["半抛"].solution.angle_deg >= 64.0
    assert "低抛" in by_name and by_name["低抛"].out_of_sector

    app = _app()
    hud = LiveHudOverlay()
    hud.show()
    hud.update_hud(
        locked=True,
        fresh=True,
        status_text="● 13.3距",
        dx=13.3,
        dy=0.0,
        wind_text="无风",
        wind_eff=0.0,
        facing=1,
        recommendations=recs,
        enemy_index=0,
        enemy_count=2,
        scene=SCENE_BATTLE,
        dial_facing=1,
        my_turn=True,
        last_shot_note="上发 97.9 (差+0.9)",
        live_dial_note="现77°→97.0 ✓",
        live_dial_blocked=False,
        charging=False,
    )
    app.processEvents()
    assert hud.width() <= 115 and hud.height() <= 295
    assert hud.lbl_live_dial.isVisible() and "77°" in hud.lbl_live_dial.text()
    assert hud.lbl_shot_feedback.isVisible()
    assert hud.btn_enemy.isVisible()
    assert any(c.lbl_note.text() == "超角" for c in hud._tier_cards if c.isVisible())
    hud.close()

    # MainWindow live dial readout + charging freeze + exact dial-angle shot feedback
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"
    win.show()
    win._live_active = True
    win._last_hud_locked = True
    win._last_hud_fresh = True
    win._current_scene = SCENE_BATTLE
    win._last_pass_visible = True
    win._dx = 13.3
    win._dy = 0.0
    win._facing = 1
    win._wind_dir = 0
    win._wind_mag = 0.0
    win._dial_facing = 1
    win._dial_angle_deg = 77.0
    win._dial_sector_min = 64.0
    win._dial_sector_max = 89.0
    win._recalculate(keep_custom=True)
    win._sync_mini_hud(force=True)
    app.processEvents()

    assert win.lbl_hero_dial.isVisible()
    assert "77°" in win.lbl_hero_dial.text() and "64°~89°" in win.lbl_hero_dial.text()
    assert win.btn_sync_dial.isVisible()
    expected_force_77 = win._live_dial_solution.force

    # Start charging: HUD displayed tier cards MUST stay frozen even if _tiered_recs jitters!
    frozen_before = [(r.tier_name, r.solution.angle_deg, r.solution.force) for r in win._hud_disp_recs]
    win._live_charging = True
    win._tiered_recs = recommend_tiered_shots(11.0, 0.0, 0.0, 10.0, 85.0, params)  # simulated mid-charge glitch
    win._sync_mini_hud()
    frozen_during = [(r.tier_name, r.solution.angle_deg, r.solution.force) for r in win._hud_disp_recs]
    assert frozen_during == frozen_before
    assert "⚡锁定" in win._live_hud.lbl_live_dial.text()

    # Mid-charge power_mark noise MUST NOT trigger shot feedback!
    win._update_shot_power_feedback(
        20.0, effective_lock=True, pass_visible=True, prev_pass_visible=True, power_fill=25.0, power_mark=22.4
    )
    assert win._last_shot_feedback == ""

    # Release at 97.9 -> exact diff computed against 77° live dial solution!
    win._live_charging = False
    win._update_shot_power_feedback(
        21.0, effective_lock=True, pass_visible=True, prev_pass_visible=True, power_fill=0.0, power_mark=97.9
    )
    app.processEvents()
    assert win._last_fired_shot is not None and win._last_fired_shot[3] == pytest.approx(77.0, abs=0.1)
    assert "77°应" in win.lbl_hero_shot_fb.text()
    assert f"{expected_force_77:.1f}" in win.lbl_hero_shot_fb.text()

    win._live_active = False
    win.close()
    app.processEvents()
