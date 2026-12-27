# -*- coding: utf-8 -*-
"""Unit & integration tests for automatic per-match telemetry & lossless keyframe recording."""

from __future__ import annotations

from tests._local_fixtures import local_sample_path

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tnt_calc.match_recorder import (
    MatchRecorder,
    estimate_power_bar_state,
    load_raw_rois_png,
    pack_raw_rois_png,
)
from tnt_calc.physics import PhysicsParams
from tnt_calc.vision import (
    DotCandidate,
    FrameDetection,
    SCENE_BATTLE,
    SCENE_LOBBY,
    SCENE_ROOM,
    SceneClassification,
    analyze_rois,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_sample_battle_rois() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    wind = np.full((64, 120, 3), [0.30, 0.58, 0.85], dtype=np.float32)
    pass_roi = np.full((56, 96, 3), [0.40, 0.45, 0.55], dtype=np.float32)
    return mm, wind, pass_roi


def test_raw_roi_pack_and_lossless_replay_roundtrip(tmp_path: Path):
    _ensure_app()
    mm, wind, pass_roi = _make_sample_battle_rois()
    out_png = tmp_path / "raw_001.png"
    rois = pack_raw_rois_png(out_png, mm, wind, pass_roi)
    assert rois is not None and out_png.exists()

    mm2, wind2, pass2 = load_raw_rois_png(out_png, rois)
    assert mm2.shape == mm.shape
    assert wind2.shape == wind.shape
    assert pass2 is not None and pass2.shape == pass_roi.shape
    # Lossless 8-bit RGB roundtrip: max quantization error <= 0.5/255
    assert float(np.abs(mm2 - mm).max()) < 0.005
    assert float(np.abs(wind2 - wind).max()) < 0.005

    # Replaying reloaded raw PNG through analyze_rois reproduces exact detection
    d_orig = analyze_rois(mm, wind, units_per_screen=12.0, self_team="red")
    d_replay = analyze_rois(mm2, wind2, units_per_screen=12.0, self_team="red")
    assert d_orig.box_color == d_replay.box_color == "green"
    assert d_orig.dx is not None and d_replay.dx is not None
    assert abs(d_orig.dx - d_replay.dx) < 0.05


def test_match_recorder_lifecycle_anomalies_and_retention(tmp_path: Path):
    _ensure_app()
    base = tmp_path / "battle_logs"
    rec = MatchRecorder(base_dir=base, enabled=True, max_matches=2)
    params = PhysicsParams()
    mm, wind, pass_roi = _make_sample_battle_rois()

    # 1. Lobby blank frames must NOT open a match folder
    blank_det = FrameDetection()
    rec.record_frame(
        now=100.0,
        mm_rgb=np.zeros_like(mm),
        wind_rgb=np.zeros_like(wind),
        pass_rgb=None,
        raw_det=blank_det,
        smooth_det=blank_det,
        recs=[],
        self_team="blue",
        team_src="auto1",
        hud_status="◐ 等进战斗",
        window_label="雷电模拟器",
        region=(128, 63, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=5.0,
    )
    assert not rec.is_recording_match
    assert not base.exists()

    # 2. Match 1: match_open + turn_pink + anomaly + manual_override + match_end
    det_ok = analyze_rois(mm, wind, units_per_screen=12.0, self_team="red")
    rec.record_frame(
        now=101.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_ok,
        smooth_det=det_ok,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(128, 63, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=42.0,
    )
    assert rec.is_recording_match and rec.current_match_dir is not None
    m1_dir = rec.current_match_dir

    # Trigger an anomaly (box seen, enemy dot missing) -> saves both raw + annotated PNG
    det_anom = FrameDetection(
        box_rect=(160.0, 15.0, 270.0, 83.0),
        box_color="green",
        box_width=110.0,
        self_dot=DotCandidate(215.0, 52.0, 5.5, 0.9),
        enemy_dot=None,
    )
    rec.record_frame(
        now=106.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=None,
        raw_det=det_anom,
        smooth_det=det_ok,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="◐ 缺敌方点",
        window_label="雷电模拟器",
        region=(128, 63, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=38.0,
    )

    # Normal frame + manual override
    rec.record_frame(
        now=109.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=None,
        raw_det=det_ok,
        smooth_det=det_ok,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(128, 63, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=40.0,
    )
    rec.record_manual_override(
        from_team="red",
        to_team="blue",
        last_frame=(mm, wind, det_ok),
        region=(128, 63, 1280, 720),
        now=110.0,
    )
    summary = rec.end_match(reason="lobby_return", now=115.0)
    assert summary is not None
    assert summary["total_frames"] == 3
    assert summary["anomaly_count"] == 1
    assert summary["manual_overrides"] == 1
    assert summary["keyframe_count"] >= 3

    events = [json.loads(line) for line in (m1_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    ev_types = [e["event"] for e in events]
    assert "match_start" in ev_types
    assert "anomaly" in ev_types
    assert "manual_team_override" in ev_types
    assert ev_types[-1] == "match_end"

    # Verify raw + annotated keyframe files actually exist on disk
    anom_ev = next(e for e in events if e["event"] == "anomaly")
    assert anom_ev["raw_frame"] and (m1_dir / anom_ev["raw_frame"]).exists()
    assert anom_ev["anno_frame"] and (m1_dir / anom_ev["anno_frame"]).exists()

    # Verify index.jsonl recorded Match 1
    idx_rows = [json.loads(line) for line in (base / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(idx_rows) == 1 and idx_rows[0]["match_id"] == summary["match_id"]

    # 3. Retention pruning (max_matches=2): start Match 2 and Match 3 -> oldest Match 1 pruned
    for m_idx in range(2):
        t0 = 200.0 + m_idx * 30.0
        for step in range(3):
            rec.record_frame(
                now=t0 + step * 1.0,
                mm_rgb=mm,
                wind_rgb=wind,
                pass_rgb=None,
                raw_det=det_ok,
                smooth_det=det_ok,
                recs=[],
                self_team="red",
                team_src="auto2",
                hud_status="● 18.0距",
                window_label="雷电模拟器",
                region=(128, 63, 1280, 720),
                profile_name="TNT 标准",
                params=params,
                frame_ms=35.0,
            )
        rec.end_match(reason="lobby_return", now=t0 + 10.0)

    remaining_dirs = [p for p in base.iterdir() if p.is_dir() and p.name.startswith("match_")]
    assert len(remaining_dirs) <= 2
    assert not m1_dir.exists()
    rec.close(reason="test_done")


def _make_full_screen_u8(
    h: int = 360,
    w: int = 640,
    bg_rgb: tuple[int, int, int] = (40, 75, 115),
    charge_pct: float = 0.0,
    mark_pct: float | None = None,
) -> np.ndarray:
    """Create a synthetic full game viewport with optional power-bar charge fill & red last-shot mark."""
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = bg_rgb
    x1, x2 = int(w * 0.240), int(w * 0.743)
    y1, y2 = int(h * 0.878), int(h * 0.912)
    bar_w = x2 - x1
    # Idle bluish-gray ruler interior
    arr[y1:y2, x1:x2] = (82, 108, 100)
    if charge_pct > 0.0:
        fill_w = max(5, int(bar_w * min(1.0, charge_pct / 100.0)))
        arr[y1:y2, x1 : x1 + fill_w] = (238, 162, 32)
    if mark_pct is not None:
        mx = x1 + int(round((bar_w - 1) * min(1.0, max(0.0, mark_pct / 100.0))))
        arr[y1:y2, max(x1, mx - 1) : min(x2, mx + 2)] = (210, 28, 28)
    return arr


def test_estimate_power_bar_state_synthetic_and_real():
    _ensure_app()
    from PySide6.QtGui import QImage

    idle = _make_full_screen_u8(charge_pct=0.0, mark_pct=62.0)
    fill0, mark0 = estimate_power_bar_state(idle)
    assert fill0 == 0.0
    assert mark0 is not None and abs(mark0 - 62.0) <= 1.2

    charging = _make_full_screen_u8(charge_pct=54.0, mark_pct=62.0)
    fill1, mark1 = estimate_power_bar_state(charging)
    assert 50.0 <= fill1 <= 58.0
    assert mark1 is not None and abs(mark1 - 62.0) <= 1.2

    # Verify against real game screenshot 1 if available (idle bar + red mark at 100)
    sample = local_sample_path("media_1797576476545_96354f6d.jpg")
    if sample.exists():
        im = QImage(str(sample)).convertToFormat(QImage.Format.Format_RGB888)
        w, h, bpl = im.width(), im.height(), im.bytesPerLine()
        arr = np.frombuffer(im.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()
        rf, rm = estimate_power_bar_state(arr)
        assert rf == 0.0
        assert rm is not None and rm >= 98.0


def test_full_session_unlimited_recording_non_battle_and_shot_burst(tmp_path: Path):
    """Verify continuous session captures lobby/room/battle/post-match screens, shot launches,
    post-shot crater snapshots, unlimited keyframes (>40), and never prunes by default.
    """
    _ensure_app()
    base = tmp_path / "battle_logs"
    rec = MatchRecorder(base_dir=base, enabled=True)  # Defaults: unlimited matches, unlimited MB, unlimited keyframes
    assert rec.max_matches is None
    assert rec.max_total_mb is None
    assert rec.max_keyframes_per_match == 0

    params = PhysicsParams()
    mm, wind, pass_roi = _make_sample_battle_rois()
    det_ok = analyze_rois(mm, wind, units_per_screen=12.0, self_team="red")
    det_ok.scene = SCENE_BATTLE
    det_ok.pass_visible = True

    sdir = rec.begin_session(
        now=10.0,
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
    )
    assert sdir is not None and rec.is_recording_session

    # 1. Non-battle lobby & room ticks (with visual change + window resize event)
    lobby_u8 = _make_full_screen_u8(bg_rgb=(35, 50, 80))
    room_u8 = _make_full_screen_u8(bg_rgb=(120, 60, 95))
    rec.record_non_battle_frame(
        now=10.5,
        scene=SCENE_LOBBY,
        scene_cls=SceneClassification(scene=SCENE_LOBBY, confidence=0.85, cues={"sky": 0.1}),
        full_u8=lobby_u8,
        hud_status="◐ 非战斗",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
    )
    rec.record_non_battle_frame(
        now=11.8,
        scene=SCENE_ROOM,
        scene_cls=SceneClassification(scene=SCENE_ROOM, confidence=0.92, cues={"room_cards": 3.0}),
        full_u8=room_u8,
        hud_status="◐ 房间中",
        window_label="雷电模拟器",
        region=(120, 60, 1280, 720),  # window moved -> triggers window_changed app_event!
        profile_name="TNT 标准",
        params=params,
    )
    assert not rec.is_recording_match

    # 2. Battle frames with charging -> shot_launch -> post_shot_2s -> post_shot_4s
    rec.record_frame(
        now=20.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_ok,
        smooth_det=det_ok,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(120, 60, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=28.0,
        full_u8=_make_full_screen_u8(charge_pct=0.0, mark_pct=50.0),
    )
    assert rec.is_recording_match and rec.current_match_dir is not None
    mdir = rec.current_match_dir

    # Charging frame (power_fill ≈ 72)
    rec.record_frame(
        now=20.5,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_ok,
        smooth_det=det_ok,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(120, 60, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=25.0,
        full_u8=_make_full_screen_u8(charge_pct=72.0, mark_pct=50.0),
    )

    # Release frame (power_fill drops to 0, red mark updates to 72, PASS disappears!)
    det_released = analyze_rois(mm, wind, units_per_screen=12.0, self_team="red")
    det_released.scene = SCENE_BATTLE
    det_released.pass_visible = False
    rec.record_frame(
        now=20.8,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_released,
        smooth_det=det_released,
        recs=[],
        self_team="red",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(120, 60, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=24.0,
        full_u8=_make_full_screen_u8(charge_pct=0.0, mark_pct=72.0),
    )

    # Follow-up frames through +2.5s, +4.5s and beyond 42 seconds -> verify >40 unlimited keyframes!
    for i in range(1, 43):
        t = 20.8 + i * 1.05
        rec.record_frame(
            now=t,
            mm_rgb=mm,
            wind_rgb=wind,
            pass_rgb=pass_roi,
            raw_det=det_released,
            smooth_det=det_released,
            recs=[],
            self_team="red",
            team_src="auto2",
            hud_status="● 18.0距",
            window_label="雷电模拟器",
            region=(120, 60, 1280, 720),
            profile_name="TNT 标准",
            params=params,
            frame_ms=22.0,
            full_u8=_make_full_screen_u8(bg_rgb=(40 + (i % 20), 75, 115), charge_pct=0.0, mark_pct=72.0),
        )

    rec.record_app_event("enemy_cycle", {"enemy_index": 1, "enemy_count": 2}, now=66.0)
    msum = rec.end_match(reason="room_return", now=67.0)
    assert msum is not None
    assert msum["shot_launch_count"] == 1
    assert msum["keyframe_count"] > 40  # Proves old 36-keyframe cap is removed!

    # Post-match settlement frame captured into session
    rec.record_non_battle_frame(
        now=67.3,
        scene=SCENE_ROOM,
        scene_cls=SceneClassification(scene=SCENE_ROOM, confidence=0.90),
        full_u8=_make_full_screen_u8(bg_rgb=(190, 150, 40)),
        hud_status="◐ 房间中",
        window_label="雷电模拟器",
        region=(120, 60, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        just_exited_battle=True,
    )
    ssum = rec.end_session(reason="stopped", now=70.0)
    rec.close(reason="test_done", now=70.0)

    assert ssum is not None
    assert ssum["non_battle_ticks"] == 3
    assert ssum["battle_ticks"] == 45
    assert ssum["shot_launches"] == 1
    assert ssum["screen_frames_saved"] >= 10
    assert msum["match_id"] in ssum["matches"]

    # Verify match events contain shot_launch, post_shot_2s, post_shot_4s, and valid screen links
    m_events = [json.loads(line) for line in (mdir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    reasons = [e.get("reason") for e in m_events if e.get("event") == "state"]
    assert "shot_launch" in reasons
    assert "post_shot_2s" in reasons
    assert "post_shot_4s" in reasons
    shot_ev = next(e for e in m_events if e.get("reason") == "shot_launch")
    assert shot_ev["raw_frame"] and (mdir / shot_ev["raw_frame"]).exists()
    assert shot_ev["anno_frame"] and (mdir / shot_ev["anno_frame"]).exists()
    assert shot_ev["screen_frame"] and (mdir / shot_ev["screen_frame"]).resolve().exists()

    # Verify session events & index & non-battle screens exist on disk
    s_events = [json.loads(line) for line in (sdir / "session_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e.get("event") == "app_event" and e.get("event_type") == "window_changed" for e in s_events)
    assert any(e.get("event") == "app_event" and e.get("event_type") == "enemy_cycle" for e in s_events)
    post_ev = next(e for e in s_events if e.get("just_exited_battle") is True)
    assert post_ev["screen_frame"] and (sdir / post_ev["screen_frame"]).exists()
    assert (base / "sessions" / "index.jsonl").exists()


def test_game_input_observer_strict_viewport_and_foreground_filtering():
    from tnt_calc.input_observer import VK_LBUTTON, GameInputObserver

    vk_state: dict[int, bool] = {VK_LBUTTON: True}  # Held before start -> must NOT fire phantom event
    cursor = [200, 150]
    target_ok = [True]
    fg_ok = [True]
    region = (100, 50, 1000, 500)  # gx=100, gy=50, gw=1000, gh=500

    obs = GameInputObserver(
        key_state_fn=lambda vk: vk_state.get(vk, False),
        cursor_logical_fn=lambda: (cursor[0], cursor[1]),
        cursor_target_ok_fn=lambda _hwnd, _pid: target_ok[0],
        foreground_ok_fn=lambda _hwnd, _pid: fg_ok[0],
    )
    obs.start()
    # Release pre-held button -> no event
    vk_state[VK_LBUTTON] = False
    assert obs.poll(region=region, tracked_hwnd=12345, now=1.0) == []

    # 1. Click inside tracked game viewport -> mouse_down + mouse_click with exact normalized coords
    cursor[:] = [980, 150]  # rx=0.88, ry=0.20
    vk_state[VK_LBUTTON] = True
    ev_down = obs.poll(region=region, tracked_hwnd=12345, now=2.0)
    assert len(ev_down) == 1
    assert ev_down[0].input_type == "mouse_down"
    assert ev_down[0].button == "left"
    assert abs((ev_down[0].rx or 0.0) - 0.88) < 1e-4
    assert abs((ev_down[0].ry or 0.0) - 0.20) < 1e-4

    vk_state[VK_LBUTTON] = False
    ev_up = obs.poll(region=region, tracked_hwnd=12345, now=2.075)
    assert len(ev_up) == 1
    assert ev_up[0].input_type == "mouse_click"
    assert ev_up[0].hold_ms == 75

    # 2. Drag inside viewport -> mouse_drag
    cursor[:] = [500, 300]
    vk_state[VK_LBUTTON] = True
    obs.poll(region=region, tracked_hwnd=12345, now=3.0)
    cursor[:] = [620, 300]  # dx=0.12 >= 0.025
    vk_state[VK_LBUTTON] = False
    ev_drag = obs.poll(region=region, tracked_hwnd=12345, now=3.20)
    assert len(ev_drag) == 1 and ev_drag[0].input_type == "mouse_drag"
    assert ev_drag[0].hold_ms == 200 and (ev_drag[0].drag_dist or 0.0) >= 0.10

    # 3. Click outside viewport OR on overlapping window -> ignored
    cursor[:] = [20, 20]
    vk_state[VK_LBUTTON] = True
    assert obs.poll(region=region, tracked_hwnd=12345, now=4.0) == []
    vk_state[VK_LBUTTON] = False
    assert obs.poll(region=region, tracked_hwnd=12345, now=4.1) == []

    cursor[:] = [500, 300]
    target_ok[0] = False
    vk_state[VK_LBUTTON] = True
    assert obs.poll(region=region, tracked_hwnd=12345, now=4.5) == []
    vk_state[VK_LBUTTON] = False
    obs.poll(region=region, tracked_hwnd=12345, now=4.6)

    # 4. Whitelisted gameplay keys (1, Space) only when game is foreground
    vk_state[0x31] = True  # '1'
    fg_ok[0] = False
    assert obs.poll(region=region, tracked_hwnd=12345, now=5.0) == []
    vk_state[0x31] = False
    assert obs.poll(region=region, tracked_hwnd=12345, now=5.1) == []

    fg_ok[0] = True
    vk_state[0x20] = True  # 'Space'
    kd = obs.poll(region=region, tracked_hwnd=12345, now=6.0)
    assert len(kd) == 1 and kd[0].input_type == "key_down" and kd[0].key == "Space"
    vk_state[0x20] = False
    ku = obs.poll(region=region, tracked_hwnd=12345, now=6.135)
    assert len(ku) == 1 and ku[0].input_type == "key_press" and ku[0].key == "Space" and ku[0].hold_ms == 135
    obs.stop()


def test_recorder_input_timeline_my_turn_and_low_power_self_shot(tmp_path: Path):
    """Verify v2.1 input_events.jsonl timeline, turn start/end, click snapshots, and power <= 5 detection."""
    _ensure_app()
    base = tmp_path / "battle_logs"
    rec = MatchRecorder(base_dir=base, enabled=True)
    params = PhysicsParams()
    mm, wind, pass_roi = _make_sample_battle_rois()

    det_turn = analyze_rois(mm, wind, units_per_screen=12.0, self_team="blue")
    det_turn.scene = SCENE_BATTLE
    det_turn.pass_visible = True

    det_wait = analyze_rois(mm, wind, units_per_screen=12.0, self_team="blue")
    det_wait.scene = SCENE_BATTLE
    det_wait.pass_visible = False

    sdir = rec.begin_session(
        now=10.0,
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
    )
    assert sdir is not None

    # Room click ("开始游戏")
    room_u8 = _make_full_screen_u8(h=720, w=1280, bg_rgb=(90, 60, 110))
    rec.record_non_battle_frame(
        now=10.2,
        scene=SCENE_ROOM,
        scene_cls=SceneClassification(scene=SCENE_ROOM, confidence=0.9),
        full_u8=room_u8,
        hud_status="◐ 房间中",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
    )
    scr_click = rec.record_input_event(
        input_type="mouse_down",
        now=11.0,
        button="left",
        rx=0.89,
        ry=0.68,
        scene=SCENE_ROOM,
        in_battle=False,
        full_u8=room_u8,
        region=(100, 50, 1280, 720),
    )
    assert scr_click is not None
    rec.record_input_event(
        input_type="mouse_click",
        now=11.07,
        button="left",
        rx=0.89,
        ry=0.68,
        end_rx=0.89,
        end_ry=0.68,
        hold_ms=70,
        drag_dist=0.0,
        scene=SCENE_ROOM,
        in_battle=False,
        region=(100, 50, 1280, 720),
    )

    # Battle opens on enemy turn (pass_visible=False), then player's turn 1 starts (pass_visible=True)
    rec.record_frame(
        now=20.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_wait,
        smooth_det=det_wait,
        recs=[],
        self_team="blue",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=20.0,
        full_u8=_make_full_screen_u8(h=720, w=1280, charge_pct=0.0),
    )
    rec.record_frame(
        now=22.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_turn,
        smooth_det=det_turn,
        recs=[],
        self_team="blue",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=20.0,
        full_u8=_make_full_screen_u8(h=720, w=1280, charge_pct=0.0),
    )

    # Simulate cooldown turn low-power self-damage shot: press '1', charge power=3.5 (<= 5!), release Space
    rec.record_input_event(
        input_type="key_press",
        now=22.4,
        key="1",
        hold_ms=55,
        scene=SCENE_BATTLE,
        in_battle=True,
        pass_visible=True,
        full_u8=_make_full_screen_u8(h=720, w=1280, charge_pct=0.0),
        region=(100, 50, 1280, 720),
    )
    low_charge_u8 = _make_full_screen_u8(h=720, w=1280, charge_pct=3.5)
    pf, _ = estimate_power_bar_state(low_charge_u8)
    assert 2.0 <= pf <= 5.0

    rec.record_frame(
        now=22.7,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_turn,
        smooth_det=det_turn,
        recs=[],
        self_team="blue",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=20.0,
        full_u8=low_charge_u8,
    )
    rec.record_frame(
        now=23.0,
        mm_rgb=mm,
        wind_rgb=wind,
        pass_rgb=pass_roi,
        raw_det=det_wait,
        smooth_det=det_wait,
        recs=[],
        self_team="blue",
        team_src="auto2",
        hud_status="● 18.0距",
        window_label="雷电模拟器",
        region=(100, 50, 1280, 720),
        profile_name="TNT 标准",
        params=params,
        frame_ms=20.0,
        full_u8=_make_full_screen_u8(h=720, w=1280, charge_pct=0.0, mark_pct=3.5),
    )

    msum = rec.end_match(reason="room_return", now=30.0)
    assert msum is not None
    assert msum["my_turn_count"] == 1
    assert msum["shot_launch_count"] == 1
    assert msum["input_events"] == 1

    ssum = rec.end_session(reason="stopped", now=32.0)
    rec.close(reason="test_done", now=32.0)
    assert ssum is not None and ssum["input_events"] == 3

    timeline_path = sdir / "input_events.jsonl"
    assert timeline_path.exists()
    tl = [json.loads(line) for line in timeline_path.read_text(encoding="utf-8").splitlines()]
    tl_types = [row["type"] for row in tl]
    assert "scene_change" in tl_types
    assert "mouse_down" in tl_types
    assert "mouse_click" in tl_types
    assert "match_open" in tl_types
    assert "my_turn_start" in tl_types
    assert "key_press" in tl_types
    assert "shot_launch" in tl_types
    assert "my_turn_end" in tl_types
    assert "match_end" in tl_types

    md_row = next(r for r in tl if r["type"] == "mouse_down")
    assert md_row["px"] == int(round(0.89 * 1280))
    assert md_row["py"] == int(round(0.68 * 720))
    assert md_row["screen_frame"] and (sdir / md_row["screen_frame"]).exists()

    shot_row = next(r for r in tl if r["type"] == "shot_launch")
    assert 2.0 <= shot_row["peak_power"] <= 5.0
