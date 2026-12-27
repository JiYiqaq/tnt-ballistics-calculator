# -*- coding: utf-8 -*-
"""Cross-module regression suite from 2026-12-26/27 live Assist, Battle AI, and AFK logs."""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tnt_calc.auto_farm import detect_sniper_scope
from tnt_calc.ballistic_ai import DIAL_CENTER_XY, PowerChargeCalibrator, read_angle_dial_state
from tnt_calc.match_recorder import (
    MatchRecorder,
    REAL_POWER_BAR_ROI,
    estimate_power_bar_state,
    load_raw_rois_png,
)
from tnt_calc.vision import (
    MINIMAP_ROI,
    SCENE_BATTLE,
    SCENE_ROOM,
    WIND_ROI,
    classify_game_scene,
    detect_viewport_box,
    detect_wind,
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _load_rgb_u8(path: Path) -> np.ndarray:
    _app()
    qi = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
    return np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def test_1_wind_ocr_slashed_0_not_misread_as_8():
    """Assist + Battle AI: TNT slashed '0' in '+0.8' (scr_000223/228/229) must read +0.8, not +8.8,
    while genuine '+8.5' (raw_0030) stays +8.5."""
    s26 = (LOCAL_BATTLE_LOGS / "sessions/session_20261226_214805_162/screens")
    for nm in ("scr_000223_anom_multi_candidate_dots.jpg", "scr_000228_wind_change.jpg", "scr_000229_battle.jpg"):
        p = s26 / nm
        if not p.is_file():
            continue
        u8 = _load_rgb_u8(p)
        H, W, _ = u8.shape
        wrgb = u8[int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]), int(W * WIND_ROI[0]) : int(W * WIND_ROI[2])].astype(np.float32) / 255.0
        d, val, conf, _ = detect_wind(wrgb)
        assert d == 1 and abs(val - 0.8) < 0.05, f"Expected +0.8 on {nm}, got ({d}, {val}, c={conf:.2f})"

    rp30 = (LOCAL_BATTLE_LOGS / "match_20261227_131130_501_01/frames/raw_0030_anom_multi_candidate_dots.png")
    evp30 = rp30.parent.parent / "events.jsonl"
    if rp30.is_file() and evp30.is_file():
        for line in evp30.read_text(encoding="utf-8", errors="replace").splitlines():
            if rp30.name in line:
                rec = json.loads(line)
                if rec.get("rois"):
                    _, wrgb30, _ = load_raw_rois_png(rp30, rec["rois"])
                    d30, v30, _, _ = detect_wind(wrgb30)
                    assert d30 == 1 and abs(v30 - 8.5) < 0.05, f"Expected +8.5 on raw_0030, got ({d30}, {v30})"
                    break


def test_2_dim_translucent_yellow_viewport_box_detected():
    """Assist + Battle AI: translucent yellow viewport box over dark shadow must be detected."""
    # Synthetic dim yellow box (RGB ~ 0.63, 0.64, 0.34 over dark background)
    mm = np.full((220, 360, 3), 0.16, dtype=np.float32)
    x1, y1, x2, y2 = 40, 75, 226, 187
    mm[y1 : y1 + 2, x1 : x2 + 1] = (0.63, 0.64, 0.34)
    mm[y2 - 1 : y2 + 1, x1 : x2 + 1] = (0.65, 0.66, 0.33)
    mm[y1 : y2 + 1, x1 : x1 + 2] = (0.64, 0.65, 0.34)
    mm[y1 : y2 + 1, x2 - 1 : x2 + 1] = (0.64, 0.65, 0.34)
    box, col = detect_viewport_box(mm)
    assert box is not None and col == "yellow"
    assert abs((box[2] - box[0]) - (x2 - x1)) <= 4.0

    # Real recorded anomaly frame raw_0037 (yellow viewport box over dark Weapon Box shadow)
    rp = (LOCAL_BATTLE_LOGS / "match_20261227_131130_501_01/frames/raw_0037_anom_missing_viewport_box.png")
    evp = rp.parent.parent / "events.jsonl"
    if rp.is_file() and evp.is_file():
        for line in evp.read_text(encoding="utf-8", errors="replace").splitlines():
            if rp.name in line:
                rec = json.loads(line)
                if rec.get("rois"):
                    mm_r, _, _ = load_raw_rois_png(rp, rec["rois"])
                    rbox, rcol = detect_viewport_box(mm_r)
                    assert rbox is not None, "Failed to detect yellow viewport box in raw_0037"
                    assert 175.0 <= (rbox[2] - rbox[0]) <= 200.0
                    break


def test_3_room_countdown_not_misclassified_as_battle():
    """Assist + Battle AI: dimmed waiting room (倒计时 30) must classify as ROOM, not BATTLE."""
    p_room = (LOCAL_BATTLE_LOGS / "sessions/session_20261226_214805_162/screens/scr_000211_room.jpg")
    if p_room.is_file():
        sc = classify_game_scene(_load_rgb_u8(p_room).astype(np.float32) / 255.0)
        assert sc.scene == SCENE_ROOM, f"Expected SCENE_ROOM on scr_000211_room, got {sc}"

    # Ensure real battle frames stay SCENE_BATTLE
    for nm in (
        str(LOCAL_BATTLE_LOGS / "sessions/session_20261227_131129_417/screens/scr_000011_key_down_W.jpg"),
        str(LOCAL_BATTLE_LOGS / "sessions/session_20261226_214805_162/screens/scr_000113_wind_change.jpg"),
    ):
        pb = Path(nm)
        if pb.is_file():
            sc_b = classify_game_scene(_load_rgb_u8(pb).astype(np.float32) / 255.0)
            assert sc_b.scene == SCENE_BATTLE, f"Expected SCENE_BATTLE on {pb.name}, got {sc_b}"


def test_4_power_bar_ignores_translucent_red_scenery_and_stale_marks(tmp_path: Path):
    """Assist + Battle AI + AFK: empty power bar over red map scenery must NOT emit phantom 27.9 mark."""
    H, W = 720, 1280
    frame = np.full((H, W, 3), 38, dtype=np.uint8)
    ry1, ry2 = int(H * REAL_POWER_BAR_ROI[1]), int(H * REAL_POWER_BAR_ROI[3])
    rx1, rx2 = int(W * 0.258), int(W * 0.725)
    # Left cyan 0-border & right red 100-tick
    frame[ry1:ry2, rx1 - 3 : rx1 - 1] = (40, 180, 230)
    frame[ry1:ry2, rx2 + 1 : rx2 + 4] = (230, 35, 35)
    # Simulated red background terrain blotch shining through lower 45% of the empty translucent bar at 28%
    bx = rx1 + int((rx2 - rx1) * 0.28)
    mid_y = ry1 + (ry2 - ry1) // 2
    frame[mid_y : ry2 + 12, bx - 2 : bx + 3] = (195, 42, 40)

    pf, pm = estimate_power_bar_state(frame)
    assert pf == 0.0
    assert pm is None, f"Red map scenery behind empty bar produced phantom power_mark={pm}"

    # Verify a real crimson last-shot filled bar (0 -> 72%) still reads accurately
    frame2 = np.full((H, W, 3), 38, dtype=np.uint8)
    frame2[ry1:ry2, rx1 - 3 : rx1 - 1] = (40, 180, 230)
    frame2[ry1:ry2, rx2 + 1 : rx2 + 4] = (230, 35, 35)
    fill_x = rx1 + int((rx2 - rx1) * 0.72)
    frame2[ry1 + 2 : ry2 - 2, rx1:fill_x] = (155, 45, 44)
    pf2, pm2 = estimate_power_bar_state(frame2)
    assert pf2 == 0.0
    assert pm2 is not None and abs(pm2 - 72.0) <= 2.0

    # Verify PowerChargeCalibrator ignores an unchanged stale pre-shot red mark
    cal = PowerChargeCalibrator(ms_per_force=50.0, offset_ms=240.0)
    cal.observe_actual_force(target_force=68.0, held_ms=3640, actual_force=52.0, prev_force=52.2)
    assert cal.samples == 0 and abs(cal.offset_ms - 240.0) < 1e-6

    # Verify MatchRecorder does not emit repeated phantom shot_launch from small mark jitter at peak=0
    rec = MatchRecorder(base_dir=tmp_path, enabled=False)
    rec._prev_power_mark = 94.5
    rec._last_pass_true_ts = 10.0
    ev = rec._detect_shot_phase(t_now=11.0, pass_visible=True, power_fill=0.0, power_mark=96.8)
    assert ev != "shot_launch"


def test_5_angle_dial_detects_dim_translucent_red_sector():
    """Battle AI: dimmed translucent red angle sector on dark Weapon Box maps must be detected."""
    # Synthetic dark-map angle dial with dim red sector [20..48 deg] facing left
    H, W = 1080, 1920
    frame = np.full((H, W, 3), 40, dtype=np.uint8)
    cx, cy = DIAL_CENTER_XY[0] * W, DIAL_CENTER_XY[1] * H
    yy, xx = np.mgrid[0:H, 0:W]
    dx = xx - cx
    dy = cy - yy
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.degrees(np.arctan2(dy, np.maximum(1e-3, np.abs(dx))))
    wedge = (rad >= 0.082 * H) & (rad <= 0.155 * H) & (dx <= -2) & (ang >= 20.0) & (ang <= 48.0)
    frame[wedge] = (112, 62, 64)
    st = read_angle_dial_state(frame)
    assert st.facing == "left"
    assert st.sector_min_deg is not None and st.sector_max_deg is not None
    assert 18.0 <= st.sector_min_deg <= 23.0 and 45.0 <= st.sector_max_deg <= 50.0

    # Real recorded dark-map frames (scr_000011 & scr_000228)
    for nm, exp_lo, exp_hi in (
        (str(LOCAL_BATTLE_LOGS / "sessions/session_20261227_131129_417/screens/scr_000011_key_down_W.jpg"), 18.0, 48.0),
        (str(LOCAL_BATTLE_LOGS / "sessions/session_20261226_214805_162/screens/scr_000228_wind_change.jpg"), 42.0, 74.0),
    ):
        p = Path(nm)
        if p.is_file():
            st_r = read_angle_dial_state(_load_rgb_u8(p))
            assert st_r.sector_min_deg is not None and st_r.sector_max_deg is not None, f"Missed sector on {p.name}: {st_r}"
            assert st_r.sector_min_deg >= exp_lo - 5.0 and st_r.sector_max_deg <= exp_hi + 6.0


def test_6_afk_high_ledge_sniper_scope_and_network_spinner_detection():
    """AFK: detect_sniper_scope catches high-ledge/right-edge scopes; spinner detector flags network lag."""
    for nm, exp_rx, exp_ry in (
        ("20261227_143914_032_sniper_locked_79_18.jpg", 0.79, 0.18),
        ("20261227_150456_172_sniper_locked_85_16.jpg", 0.85, 0.16),
        ("20261227_161532_568_sniper_locked_91_59.jpg", 0.91, 0.59),
    ):
        p = (LOCAL_BATTLE_LOGS / "auto_farm") / nm
        if p.is_file():
            sc = detect_sniper_scope(_load_rgb_u8(p))
            assert sc is not None, f"Missed sniper scope on {nm}"
            assert abs(sc[0] - exp_rx) <= 0.06 and abs(sc[1] - exp_ry) <= 0.06, f"Scope mismatch on {nm}: {sc}"

    from tnt_calc.auto_farm import detect_center_loading_spinner

    p_spin = (LOCAL_BATTLE_LOGS / "auto_farm/20261227_170934_604_sniper_not_activated.jpg")
    if p_spin.is_file():
        assert detect_center_loading_spinner(_load_rgb_u8(p_spin)) is True
    p_norm = (LOCAL_BATTLE_LOGS / "auto_farm/20261227_150612_556_sniper_locked_45_59.jpg")
    if p_norm.is_file():
        assert detect_center_loading_spinner(_load_rgb_u8(p_norm)) is False
