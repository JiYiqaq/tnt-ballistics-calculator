# -*- coding: utf-8 -*-
"""Unit & integration tests for pure-touch ADB driver and Sniper Auto-Farm state machine."""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS

import os
import struct
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tnt_calc.adb_driver import (
    AdbDevice,
    AdbDriver,
    decode_raw_screencap,
    parse_adb_devices_output,
)
from tnt_calc.auto_farm import (
    BTN_BATTLE_INFO_TOGGLE,
    BTN_BUFF_SLOT_1,
    BTN_CHAT_TOGGLE,
    BTN_FIRE,
    BTN_MINIMAP_TOGGLE,
    BTN_MOVE_LEFT,
    BTN_MOVE_RIGHT,
    BTN_SNIPER_SKILL,
    BTN_START_GAME,
    CARD_REWARD_TAP,
    AutoFarmConfig,
    SniperAutoFarmer,
    choose_self_move_direction,
    clamp_safe_target_xy,
    detect_active_turn_team_from_top_bar,
    detect_angle_dial_facing,
    detect_battle_chat_open,
    detect_battle_info_rows,
    detect_enemy_highlight,
    detect_inworld_character_hp_bar,
    detect_room_matching_countdown,
    detect_settlement_or_popup,
    detect_sniper_active_badge,
    detect_sniper_scope,
    detect_sniper_skill_ready,
    detect_start_game_button,
    detect_turn_countdown,
    project_enemy_from_minimap,
)
from tnt_calc.profiles import AppConfig
from tnt_calc.vision import (
    MINIMAP_ROI,
    PASS_ROI,
    SCENE_ROOM,
    WIND_ROI,
    analyze_rois,
    classify_game_scene,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _load_u8(path: Path) -> np.ndarray:
    im = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = im.width(), im.height(), im.bytesPerLine()
    return np.frombuffer(im.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def test_adb_devices_parser_and_raw_screencap_decoder():
    raw_txt = (
        "List of devices attached\n"
        "* daemon started successfully\n"
        "emulator-5554          device product:sdk model:SM_G977N device:generic transport_id:1\n"
        "127.0.0.1:5557         offline\n"
    )
    devs = parse_adb_devices_output(raw_txt)
    assert len(devs) == 2
    assert devs[0].serial == "emulator-5554" and devs[0].state == "device" and devs[0].model == "SM G977N"
    assert devs[1].serial == "127.0.0.1:5557" and devs[1].state == "offline"

    # Android 8+ 16-byte RGBA header
    w, h = 240, 140
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 210
    rgba[:, :, 1] = 80
    rgba[:, :, 2] = 45
    rgba[:, :, 3] = 255
    hdr16 = struct.pack("<IIII", w, h, 1, 0)
    rgb = decode_raw_screencap(hdr16 + rgba.tobytes())
    assert rgb is not None and rgb.shape == (h, w, 3)
    assert tuple(rgb[10, 10]) == (210, 80, 45)

    # Android <=7 12-byte BGRA header
    hdr12 = struct.pack("<III", w, h, 5)
    rgb_bgra = decode_raw_screencap(hdr12 + rgba.tobytes())
    assert rgb_bgra is not None and tuple(rgb_bgra[10, 10]) == (45, 80, 210)

    # Corrupt buffer safely returns None
    assert decode_raw_screencap(b"short") is None


def test_deduplicate_adb_devices_merges_same_emulator_tcp_and_console_aliases():
    from tnt_calc.adb_driver import deduplicate_adb_devices

    raw_txt = (
        "List of devices attached\n"
        "127.0.0.1:5555         device product:aosp model:25102RKBEC device:aosp transport_id:2\n"
        "emulator-5554          device product:aosp model:25102RKBEC device:aosp transport_id:1\n"
        "127.0.0.1:5557         device product:aosp model:25102RKBEC device:aosp transport_id:4\n"
        "emulator-5556          device product:aosp model:25102RKBEC device:aosp transport_id:3\n"
        "127.0.0.1:16384        device product:mumu model:MuMu12 device:mumu transport_id:5\n"
    )
    raw_devs = parse_adb_devices_output(raw_txt)
    assert len(raw_devs) == 5

    deduped = deduplicate_adb_devices(raw_devs)
    assert [d.serial for d in deduped] == ["emulator-5554", "emulator-5556", "127.0.0.1:16384"]

    # Single LDPlayer instance with both aliases collapses to 1 device (`emulator-5554`)
    single = deduplicate_adb_devices(raw_devs[:2])
    assert len(single) == 1
    assert single[0].serial == "emulator-5554"
    assert single[0].model == "25102RKBEC"


def test_adb_driver_pure_touch_commands_never_send_keyevents():
    drv = AdbDriver(adb_path="fake_adb.exe", serial="emulator-5554")
    drv.screen_width, drv.screen_height = 1600, 900
    recorded_cmds: List[List[str]] = []

    def _fake_run(args: List[str], *, timeout: float = 5.0, text: bool = True):
        recorded_cmds.append(list(args))
        return (0, "", "")

    drv._run = _fake_run  # type: ignore[method-assign]

    ok1, (px1, py1) = drv.tap_norm(0.50, 0.25)
    assert ok1 and (px1, py1) == (800, 225)
    ok2, (px2, py2) = drv.touch_hold_norm(0.891, 0.862, duration_ms=65)
    assert ok2 and (px2, py2) == (1426, 776)

    assert recorded_cmds[0] == ["-s", "emulator-5554", "shell", "input", "tap", "800", "225"]
    assert recorded_cmds[1] == ["-s", "emulator-5554", "shell", "input", "swipe", "1426", "776", "1426", "776", "65"]
    for cmd in recorded_cmds:
        assert "keyevent" not in cmd


def test_modal_popup_detector_catches_centered_confirm_and_ignores_bottom_shop():
    # Dimmed modal with centered orange "确定" pill button at (0.50, 0.66) + bright shop icons at y=0.92
    H, W = 720, 1280
    frame = np.full((H, W, 3), (28, 32, 44), dtype=np.uint8)
    # Bottom shop bar icons (MUST NEVER BE CLICKED!)
    frame[int(H * 0.88) : int(H * 0.98), int(W * 0.65) : int(W * 0.96)] = (235, 145, 25)
    # Centered confirm pill at x=0.42..0.58, y=0.62..0.69
    frame[int(H * 0.62) : int(H * 0.69), int(W * 0.42) : int(W * 0.58)] = (235, 140, 30)

    kind, xy = detect_settlement_or_popup(frame, "lobby")
    assert kind == "modal_confirm" and xy is not None
    assert 0.46 <= xy[0] <= 0.54
    assert 0.62 <= xy[1] <= 0.69


def test_real_session_detectors_room_sniper_halo_scope_and_settlement():
    _ensure_app()
    sdir = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    if not sdir.exists():
        return

    # 1. Room frame WITH blue chat text at bottom-left must classify as SCENE_ROOM & detect Start button!
    f_room = _load_u8(sdir / "scr_000006_mouse_down_left.jpg")
    H, W, _ = f_room.shape
    step = max(1, H // 225)
    sc_room = classify_game_scene(
        f_room[::step, ::step, :].astype(np.float32) / 255.0,
        mm_rgb=f_room[int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]), int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2])].astype(np.float32) / 255.0,
        wind_rgb=f_room[int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]), int(W * WIND_ROI[0]) : int(W * WIND_ROI[2])].astype(np.float32) / 255.0,
    )
    assert sc_room.scene == SCENE_ROOM
    assert detect_start_game_button(f_room)[0] is True

    # 2. Collapsed BattleInfo with orange lantern background must return 0 rows!
    f_open = _load_u8(sdir / "scr_000098_match_open.jpg")
    assert detect_battle_info_rows(f_open) == []
    assert detect_turn_countdown(f_open)[0] is False

    # 3. Turn start banner (142) vs Sniper skill ready (144) vs Cooldown (188)
    f_banner = _load_u8(sdir / "scr_000142_my_turn_1.jpg")
    f_ready = _load_u8(sdir / "scr_000144_battle.jpg")
    f_cd = _load_u8(sdir / "scr_000188_key_press_1.jpg")
    assert detect_sniper_skill_ready(f_banner)[0] is False
    assert detect_sniper_skill_ready(f_ready)[0] is True
    assert detect_sniper_skill_ready(f_cd)[0] is False

    rows_ready = detect_battle_info_rows(f_ready)
    assert {r.team for r in rows_ready} == {"red", "blue"}
    assert all(r.is_alive for r in rows_ready)

    # 4. Enemy highlight + minimap projection on scr_000160 matches real locked scope scr_000168!
    f_halo = _load_u8(sdir / "scr_000160_mouse_down_left.jpg")
    mm160 = f_halo[int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]), int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2])].astype(np.float32) / 255.0
    wi160 = f_halo[int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]), int(W * WIND_ROI[0]) : int(W * WIND_ROI[2])].astype(np.float32) / 255.0
    pa160 = f_halo[int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]), int(W * PASS_ROI[0]) : int(W * PASS_ROI[2])].astype(np.float32) / 255.0
    det160 = analyze_rois(mm160, wi160, units_per_screen=12.0, self_team="red", pass_rgb=pa160)
    hint = project_enemy_from_minimap(det160)
    assert hint is not None
    halo = detect_enemy_highlight(f_halo, minimap_hint=hint)
    assert halo is not None
    assert abs(halo[0] - 0.232) <= 0.020
    assert abs(halo[1] - 0.583) <= 0.025

    # 5. Scope detection: center (164) & locked enemy (168) hit, non-scope frames return None
    assert detect_sniper_scope(f_ready) is None
    assert detect_sniper_scope(f_halo) is None
    sc_ctr = detect_sniper_scope(_load_u8(sdir / "scr_000164_periodic.jpg"))
    sc_lck = detect_sniper_scope(_load_u8(sdir / "scr_000168_periodic.jpg"))
    assert sc_ctr is not None and abs(sc_ctr[0] - 0.50) <= 0.02 and abs(sc_ctr[1] - 0.50) <= 0.02
    assert sc_lck is not None and abs(sc_lck[0] - 0.231) <= 0.02 and abs(sc_lck[1] - 0.583) <= 0.02

    # 6. Consecutive double-turn countdown signature diff (frozen 9 -> fresh 15)
    cd_fly, _, span_fly, sig_fly = detect_turn_countdown(_load_u8(sdir / "scr_000179_battle.jpg"))
    cd_nxt, _, span_nxt, sig_nxt = detect_turn_countdown(_load_u8(sdir / "scr_000182_battle.jpg"))
    assert cd_fly and cd_nxt
    assert span_fly < 0.40 and span_nxt > 0.55
    assert sig_fly is not None and sig_nxt is not None
    assert float(np.mean(np.abs(sig_nxt - sig_fly))) >= 0.065

    # 7. Settlement score table & card flip
    assert detect_settlement_or_popup(_load_u8(sdir / "scr_000268_loading.jpg"), "loading")[0] == "score_table"
    assert detect_settlement_or_popup(_load_u8(sdir / "scr_000288_loading.jpg"), "loading")[0] == "card_flip"


def test_match2_pink_sky_scope_active_badge_hp_bar_lock_and_no_item_conflict():
    """Regression test on real Match-2 pink-sky screenshot: verifies sky-agnostic Sniper badge + scope
    detection, dead-center in-world HP bar targeting, and strict prevention of 道具互斥 (+43% tap).
    """
    _ensure_app()
    m2_path = (LOCAL_BATTLE_LOGS / "auto_farm/20261220_155637_933_scope_missing.jpg")
    if not m2_path.exists():
        return

    f_pink = _load_u8(m2_path)
    badge_on, b_purp, b_cyan = detect_sniper_active_badge(f_pink)
    assert badge_on is True and b_purp >= 0.05 and b_cyan >= 0.04

    scope = detect_sniper_scope(f_pink)
    assert scope is not None
    assert abs(scope[0] - 0.50) <= 0.02 and abs(scope[1] - 0.50) <= 0.02

    # In-world enemy (red team) segmented HP bar pins exact torso/head ~(0.432, 0.593); wrong team returns None!
    hp_red = detect_inworld_character_hp_bar(f_pink, "red")
    assert hp_red is not None
    assert abs(hp_red[0] - 0.432) <= 0.015
    assert abs(hp_red[1] - 0.593) <= 0.015
    assert detect_inworld_character_hp_bar(f_pink, "blue") is None

    # Anti-conflict guard: calling _execute_self_damage_turn when Sniper active badge is lit MUST refuse
    # and send ZERO taps to Slot 1 (+43% buff)!
    tapped: List[Tuple[float, float]] = []

    class _NoConflictDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock")
            self.screen_width, self.screen_height = 1600, 900

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            tapped.append((rx, ry))
            return (True, self.norm_to_px(rx, ry))

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_NoConflictDriver())
    assert farmer._execute_self_damage_turn(f_pink) is False
    assert tapped == []


def test_sniper_autofarmer_end_to_end_pure_touch_replay_mock():
    """Replay real frames through SniperAutoFarmer with a mocked pure-touch ADB driver."""
    _ensure_app()
    sdir = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    if not sdir.exists():
        return

    frames = {
        "room": _load_u8(sdir / "scr_000307_room.jpg"),
        "ready": _load_u8(sdir / "scr_000144_battle.jpg"),
        "halo": _load_u8(sdir / "scr_000160_mouse_down_left.jpg"),
        "scope_ctr": _load_u8(sdir / "scr_000164_periodic.jpg"),
        "scope_lock": _load_u8(sdir / "scr_000168_periodic.jpg"),
        "cd": _load_u8(sdir / "scr_000188_key_press_1.jpg"),
        "enemy_turn": _load_u8(sdir / "scr_000205_shot_launch.jpg"),
        "score": _load_u8(sdir / "scr_000268_loading.jpg"),
    }

    class _ScriptedDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock-5554")
            self.screen_width, self.screen_height = 1600, 900
            self.actions: List[Tuple[str, float, float, int]] = []
            self.stage = "room"
            self.room_frames = 0
            self.battle_ready_ticks = 0
            self.post_sniper_ticks = 0
            self.post_cd_ticks = 0

        def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
            return AdbDevice(serial="mock-5554", state="device", model="LDPlayer", width=1600, height=900)

        def capture_frame(self) -> Optional[np.ndarray]:
            if self.stage == "room":
                self.room_frames += 1
                return frames["room"]
            if self.stage == "battle_ready":
                self.battle_ready_ticks += 1
                return frames["ready"]
            if self.stage == "halo":
                return frames["halo"]
            if self.stage == "scope_ctr":
                return frames["scope_ctr"]
            if self.stage == "scope_lock":
                return frames["scope_lock"]
            if self.stage == "after_sniper":
                self.post_sniper_ticks += 1
                if self.post_sniper_ticks >= 2:
                    self.stage = "battle_cd"
                return frames["enemy_turn"]
            if self.stage == "battle_cd":
                return frames["cd"]
            if self.stage == "after_cd":
                self.post_cd_ticks += 1
                if self.post_cd_ticks >= 5:
                    self.stage = "done_room"
                return frames["room"]
            return frames["room"]

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.actions.append(("tap", round(rx, 3), round(ry, 3), 0))
            if self.stage == "room" and abs(rx - BTN_START_GAME[0]) < 0.05:
                self.stage = "battle_ready"
            elif self.stage == "battle_ready" and rx > 0.85 and 0.12 <= ry <= 0.30:
                self.stage = "halo"
            elif self.stage == "halo" and abs(rx - BTN_SNIPER_SKILL[0]) < 0.04:
                self.stage = "scope_ctr"
            elif self.stage == "scope_ctr" and abs(rx - 0.235) < 0.05:
                self.stage = "scope_lock"
            return (True, self.norm_to_px(rx, ry))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
            self.actions.append(("hold", round(rx, 3), round(ry, 3), int(duration_ms)))
            if self.stage == "scope_lock" and abs(rx - BTN_FIRE[0]) < 0.04:
                self.stage = "after_sniper"
            elif self.stage == "battle_cd" and abs(rx - BTN_FIRE[0]) < 0.04:
                self.stage = "after_cd"
            return (True, self.norm_to_px(rx, ry))

    drv = _ScriptedDriver()
    cfg = AutoFarmConfig(
        self_buff_taps=2,
        self_fire_hold_ms=65,
        sniper_fire_hold_ms=75,
        max_matches=1,
        save_debug_screens=False,
        fallback_team="red",
    )
    farmer = SniperAutoFarmer(cfg, driver=drv)
    # Speed up sleeps to near-zero for fast deterministic test execution
    farmer._sleep = lambda _s: not farmer._stop_event.is_set()  # type: ignore[method-assign]
    farmer._post_shot_min_ts = 0.0

    # Also skip wall-clock post-shot min delay in test
    orig_arm = farmer._arm_post_shot_wait

    def _fast_arm(ref_frame: np.ndarray, *, min_wait_s: float = 2.4) -> None:
        orig_arm(ref_frame, min_wait_s=min_wait_s)
        farmer._post_shot_min_ts = 0.0

    farmer._arm_post_shot_wait = _fast_arm  # type: ignore[method-assign]

    farmer.start()
    farmer.join(timeout=8.0)
    assert not farmer.is_running
    assert farmer.stats.state == "DONE"
    assert farmer.stats.matches_completed == 1
    assert farmer.stats.sniper_shots == 1
    assert farmer.stats.self_shots == 1

    # Verify exact pure-touch sequence:
    # 1. Start Game -> 2. Enemy row -> 3. Sniper Skill -> 4. Enemy body -> 5. Sniper Fire
    # -> 6. Buff Slot 1 (#1) -> 7. Buff Slot 1 (#2) -> 8. Self-move Left/Right nudge (240ms)
    # -> 9. Self-damage micro-hold Fire (65ms)
    kinds = [a[0] for a in drv.actions]
    assert len(drv.actions) >= 9
    assert drv.actions[0][:3] == ("tap", round(BTN_START_GAME[0], 3), round(BTN_START_GAME[1], 3))
    assert drv.actions[1][0] == "tap" and drv.actions[1][1] > 0.85 and 0.20 <= drv.actions[1][2] <= 0.26
    assert drv.actions[2][:3] == ("tap", round(BTN_SNIPER_SKILL[0], 3), round(BTN_SNIPER_SKILL[1], 3))
    assert drv.actions[3][0] == "tap" and abs(drv.actions[3][1] - 0.235) < 0.03 and abs(drv.actions[3][2] - 0.58) < 0.03
    assert drv.actions[4] == ("hold", round(BTN_FIRE[0], 3), round(BTN_FIRE[1], 3), 75)
    assert drv.actions[5][:3] == ("tap", round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3))
    assert drv.actions[6][:3] == ("tap", round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3))
    assert drv.actions[7][0] == "hold" and drv.actions[7][3] == 240
    assert drv.actions[7][1:3] in (
        (round(BTN_MOVE_LEFT[0], 3), round(BTN_MOVE_LEFT[1], 3)),
        (round(BTN_MOVE_RIGHT[0], 3), round(BTN_MOVE_RIGHT[1], 3)),
    )
    assert drv.actions[8] == ("hold", round(BTN_FIRE[0], 3), round(BTN_FIRE[1], 3), 65)
    assert all(k in ("tap", "hold") for k in kinds)


def test_auto_farm_config_persistence_and_sidebar_ui(tmp_path: Path):
    _ensure_app()
    from tnt_calc.ui.main_window import MainWindow

    cfg = AppConfig(
        farm_adb_path=r"C:\leidian\LDPlayer14\adb.exe",
        farm_device_serial="emulator-5554",
        farm_self_buff_taps=2,
        farm_self_move_ms=260,
        farm_self_fire_hold_ms=70,
        farm_max_matches=15,
        farm_auto_popups=True,
        farm_quick_flip=False,
    )
    p = tmp_path / "profiles.json"
    cfg.save(p)
    reloaded = AppConfig.load(p)
    assert reloaded.farm_adb_path == r"C:\leidian\LDPlayer14\adb.exe"
    assert reloaded.farm_device_serial == "emulator-5554"
    assert reloaded.farm_self_buff_taps == 2
    assert reloaded.farm_self_move_ms == 260
    assert reloaded.farm_self_fire_hold_ms == 70
    assert reloaded.farm_max_matches == 15
    assert reloaded.farm_quick_flip is False

    win = MainWindow()
    win._farm_scanned_once = True  # skip live ADB scan in unit test
    assert win.mode_stack.currentIndex() == 0
    assert win.btn_nav_assist.isChecked()

    win._switch_mode("farm")
    assert win.mode_stack.currentIndex() == 1
    assert win.btn_nav_farm.isChecked()

    # Verify discovered emulator instance is immediately displayed in dedicated full-auto Battle AI panel (never blank!)
    from tnt_calc.emulator_manager import EmulatorInstance

    win.battle_panel._on_instances_loaded(
        [EmulatorInstance(index=0, name="雷电模拟器", android_state=1, width=1920, height=1080)],
        "",
    )
    assert win.battle_panel.cb_emulator.currentIndex() == 0
    assert "雷电模拟器" in win.battle_panel.cb_emulator.currentText()
    assert win.battle_panel._selected_emulator_index() == 0

    win._switch_mode("assist")
    assert win.mode_stack.currentIndex() == 0
    assert win.btn_nav_assist.isChecked()
    win.close()


def test_round2_battle_info_queue_top_bar_scope_and_hud_safe_clamp():
    """Regression suite covering all 13 real debug screenshots from 10+ live matches."""
    _ensure_app()

    # 1. HUD safe target clamping clears Angle Dial + Sniper E (left) & pet badge (right)
    tx_l, ty_l = clamp_safe_target_xy(0.22, 0.63)
    assert abs(tx_l - 0.22) < 1e-4 and ty_l <= 0.595
    tx_r, ty_r = clamp_safe_target_xy(0.90, 0.63)
    assert abs(tx_r - 0.90) < 1e-4 and ty_r <= 0.600
    assert clamp_safe_target_xy(0.50, 0.55) == (0.50, 0.55)

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    # Expected (rows[0]=self team, top_bar team or None, sniper_active bool) across real Round-1/Round-2 captures
    expected = {
        "20261220_155637_933_scope_missing.jpg": ("blue", None, True),
        "20261220_162122_647_sniper_locked_18_59.jpg": ("blue", "blue", True),
        "20261220_162237_505_sniper_locked_31_51.jpg": ("red", None, True),
        "20261220_162408_825_sniper_locked_93_58.jpg": ("red", "red", True),
        "20261220_162530_885_sniper_locked_22_63.jpg": ("red", None, True),
        "20261220_162645_134_sniper_locked_11_59.jpg": ("red", "red", True),
        "20261220_162742_407_sniper_locked_87_59.jpg": ("blue", "blue", True),
        "20261220_162855_721_sniper_locked_67_47.jpg": ("red", "red", True),
        "20261220_163033_524_sniper_locked_34_59.jpg": ("blue", None, True),
        "20261220_163212_543_sniper_locked_74_69.jpg": ("blue", None, True),
        "20261220_163327_435_sniper_locked_23_59.jpg": ("blue", "blue", True),
        "20261220_163456_371_no_enemy_row.jpg": (None, "blue", False),  # Collapsed panel + blue UFO
        "20261220_163504_012_no_enemy_row.jpg": ("blue", "blue", False),  # Bright yellow sky + blue UFO
    }

    for fname, (exp_self, exp_top, exp_active) in expected.items():
        fpath = af_dir / fname
        if not fpath.exists():
            continue
        arr = _load_u8(fpath)
        rows = detect_battle_info_rows(arr)
        if exp_self is None:
            assert rows == [], f"{fname} should have collapsed BattleInfo panel"
        else:
            assert len(rows) >= 2, f"{fname} missed translucent BattleInfo row: {rows}"
            assert rows[0].team == exp_self, f"{fname} rows[0] should be self={exp_self}, got {rows}"
            assert any(r.team != exp_self for r in rows[1:]), f"{fname} missing opposite-team enemy row"

        top_team = detect_active_turn_team_from_top_bar(arr)
        if exp_top is not None:
            assert top_team == exp_top, f"{fname} top bar expected {exp_top}, got {top_team}"

        badge_on = detect_sniper_active_badge(arr)[0]
        scope = detect_sniper_scope(arr)
        if exp_active:
            assert badge_on is True, f"{fname} active badge should be True"
            assert scope is not None, f"{fname} active sniper scope should be detected"
        else:
            assert badge_on is False, f"{fname} active badge should be False"
            # Critical UFO hollow-center regression: solid blue UFO MUST NOT trigger detect_sniper_scope!
            assert scope is None, f"{fname} UFO false-triggered detect_sniper_scope: {scope}"


def test_round2_state_machine_corrects_wrong_team_retries_panel_and_lifts_stuck_scope():
    """Verify state-machine fixes for 163456 (2x panel open retry), 163212/163504 (queue team override),
    and 162530 (upward HUD-clearance retry when scope stays stuck at center).
    """
    _ensure_app()
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    f_col_p = af_dir / "20261220_163456_371_no_enemy_row.jpg"
    f_open_p = af_dir / "20261220_163504_012_no_enemy_row.jpg"
    f_stuck_p = af_dir / "20261220_162530_885_sniper_locked_22_63.jpg"
    f_locked_p = af_dir / "20261220_163327_435_sniper_locked_23_59.jpg"
    if not all(p.exists() for p in (f_col_p, f_open_p, f_stuck_p, f_locked_p)):
        return

    f_col = _load_u8(f_col_p)
    f_open = _load_u8(f_open_p)
    f_stuck = _load_u8(f_stuck_p)
    f_locked = _load_u8(f_locked_p)

    # ---- Scenario A + B: Collapsed panel (2x ≡ tap) + wrong initial team='red' overridden to 'blue' ----
    class _PanelRetryDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock")
            self.screen_width, self.screen_height = 1600, 900
            self.taps: List[Tuple[float, float]] = []
            self.holds: List[Tuple[float, float, int]] = []
            self.toggle_taps = 0
            self.enemy_tapped = False
            self.cast_tapped = False
            self.body_taps = 0

        def capture_frame(self) -> Optional[np.ndarray]:
            if not self.enemy_tapped:
                # 1st ≡ tap still animating (returns collapsed); 2nd ≡ tap reveals open panel!
                return f_open if self.toggle_taps >= 2 else f_col
            if not self.cast_tapped:
                return f_open
            # 1st body tap leaves scope stuck at (0.50, 0.50) (162530); upward retry snaps to enemy (163327)!
            return f_locked if self.body_taps >= 2 else f_stuck

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 4), round(ry, 4)))
            if abs(rx - BTN_BATTLE_INFO_TOGGLE[0]) < 0.03 and abs(ry - BTN_BATTLE_INFO_TOGGLE[1]) < 0.03:
                self.toggle_taps += 1
            elif rx > 0.85 and 0.12 <= ry <= 0.30:
                self.enemy_tapped = True
            elif abs(rx - BTN_SNIPER_SKILL[0]) < 0.03 and abs(ry - BTN_SNIPER_SKILL[1]) < 0.03:
                self.cast_tapped = True
            else:
                self.body_taps += 1
            return (True, self.norm_to_px(rx, ry))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
            self.holds.append((round(rx, 4), round(ry, 4), int(duration_ms)))
            return (True, self.norm_to_px(rx, ry))

    drv = _PanelRetryDriver()
    farmer = SniperAutoFarmer(
        AutoFarmConfig(save_debug_screens=False, fallback_team="red"),
        driver=drv,
    )
    farmer._sleep = lambda _s: True  # type: ignore[method-assign]
    # Simulate an earlier low-confidence wrong guess ('red'), while BattleInfo rows[0] is actually 'blue'!
    farmer._match_team = "red"
    farmer._match_team_locked = True
    farmer._match_team_confidence = 1
    # Force an off-center target near bottom-left HUD so we also exercise clamp + upward retry
    farmer._locate_enemy_on_frames = lambda _fs, _et: ((0.22, 0.63), (0.22, 0.63), "test_bl")  # type: ignore[method-assign]

    _, det = farmer._analyze_battle_frame(f_col)
    ok = farmer._execute_sniper_turn(f_col, det, already_active=False)
    assert ok is True
    # 1. Retried ≡ toggle twice until panel expanded
    assert drv.toggle_taps == 2
    # 2. Corrected team from wrong 'red' to authoritative 'blue' (rows[0]) and tapped RED enemy row (~0.233)!
    assert farmer._match_team == "blue"
    assert farmer._match_team_confidence == 3
    row_taps = [t for t in drv.taps if t[0] > 0.85 and 0.12 <= t[1] <= 0.30]
    assert len(row_taps) == 1 and 0.21 <= row_taps[0][1] <= 0.25
    # 3. Initial body tap was clamped above bottom-left HUD (<= 0.595), and stuck-scope retry moved UPWARD!
    body_taps = [
        t for t in drv.taps
        if not (abs(t[0] - BTN_BATTLE_INFO_TOGGLE[0]) < 0.03 and abs(t[1] - BTN_BATTLE_INFO_TOGGLE[1]) < 0.03)
        and not (t[0] > 0.85 and 0.12 <= t[1] <= 0.30)
        and not (abs(t[0] - BTN_SNIPER_SKILL[0]) < 0.03 and abs(t[1] - BTN_SNIPER_SKILL[1]) < 0.03)
    ]
    assert len(body_taps) == 2
    assert body_taps[0][1] <= 0.595
    assert body_taps[1][1] < body_taps[0][1] - 0.03  # Strictly UPWARD retry, never deeper into bottom HUD!
    assert len(drv.holds) == 1 and abs(drv.holds[0][0] - BTN_FIRE[0]) < 0.02


def test_round3_20_match_edge_cases_lavender_sky_tall_minimap_and_right_hud_split():
    """Regression test covering all 18 real captures from the 20-match stress run (17:32-17:51):
    - Lavender/purple night sky bleed on BattleInfo '第2回合' banner (174834)
    - Tall minimap (y~0.331) + dimmed pale-yellow/peach viewport boxes (173654..174846, 18/18)
    - Bottom-right enemy behind Lv1 pet badge (174327) / Fire Gun button (174128) -> safe y=0.730 slot
    - Far-left enemy nameplate right-shift fusion (174954)
    """
    _ensure_app()

    # 1. Two-sided right-HUD safe split: <=0.655 clamps UP above badges (0.598), >0.655 clamps BELOW Lv1 badge (0.730)
    #    while ALWAYS staying strictly above the Fire Gun cyan ring (y >= 0.750)!
    assert clamp_safe_target_xy(0.90, 0.630) == (0.90, 0.598)
    assert clamp_safe_target_xy(0.94, 0.684) == (0.94, 0.73)
    assert clamp_safe_target_xy(0.92, 0.806) == (0.92, 0.73)
    assert clamp_safe_target_xy(0.80, 0.780)[1] <= 0.695  # Rage/Fly button stays guarded

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    r3_files = sorted(af_dir.glob("20261220_17*.jpg"))
    if not r3_files:
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 2. Every single one of the 18 Round-3 screenshots must detect BOTH red/blue BattleInfo rows AND minimap box!
    for fpath in r3_files:
        arr = _load_u8(fpath)
        rows = detect_battle_info_rows(arr)
        assert len(rows) >= 2 and {r.team for r in rows} == {"red", "blue"}, f"{fpath.name}: {rows}"
        farmer._match_team = rows[0].team
        _, det = farmer._analyze_battle_frame(arr)
        assert det.box_rect is not None, f"{fpath.name}: pale-yellow/tall minimap viewport box missed!"

    # 3. Specific critical fixes:
    # 174834 (lavender night sky): must detect red (us) + blue (enemy) instead of no_enemy_row
    f834 = af_dir / "20261220_174834_174_no_enemy_row.jpg"
    if f834.exists():
        rows834 = detect_battle_info_rows(_load_u8(f834))
        assert [r.team for r in rows834[:2]] == ["red", "blue"]

    # 174128 (Lotus Lantern tall minimap + enemy behind Fire button): no longer falls back to (0.50, 0.50)!
    f41 = af_dir / "20261220_174128_720_enemy_fallback_center.jpg"
    if f41.exists():
        farmer._match_team = "red"
        _, det41 = farmer._analyze_battle_frame(_load_u8(f41))
        proj41 = project_enemy_from_minimap(det41)
        assert proj41 is not None
        assert 0.89 <= proj41[0] <= 0.945 and abs(proj41[1] - 0.73) <= 0.005

    # 174327 (Stone Bridge enemy behind Lv1 pet badge): locks cleanly onto torso at y=0.730 (below Lv1, above Fire)
    f43 = af_dir / "20261220_174327_544_sniper_locked_94_59.jpg"
    if f43.exists():
        farmer._match_team = "blue"
        _, det43 = farmer._analyze_battle_frame(_load_u8(f43))
        proj43 = project_enemy_from_minimap(det43)
        assert proj43 is not None
        assert 0.91 <= proj43[0] <= 0.945 and abs(proj43[1] - 0.73) <= 0.005

    # 174954 (Far-left enemy): minimap projection pins exact x≈0.06 head
    f954 = af_dir / "20261220_174954_200_sniper_locked_11_59.jpg"
    if f954.exists():
        farmer._match_team = "red"
        _, det954 = farmer._analyze_battle_frame(_load_u8(f954))
        proj954 = project_enemy_from_minimap(det954)
        assert proj954 is not None
        assert proj954[0] <= 0.08 and 0.55 <= proj954[1] <= 0.60


def test_round4_red_mint_boxes_slot_battleinfo_cake_drift_and_self_move():
    """Regression suite for Round-4 (~50-match stress run) fixes + self-damage left/right micro-move."""
    _ensure_app()

    # 1. Top-left zoom bar safe clamp avoids [+][-][口] (bezel bottom y=0.442) while preserving top-left minimap coords
    assert clamp_safe_target_xy(0.06, 0.36) == (0.06, 0.456)
    assert clamp_safe_target_xy(0.06, 0.17) == (0.06, 0.17)

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 2. Bright cyan sky BattleInfo (195044) & Turn-3 sky bleed (195949) & phantom 3rd row (193904)
    for fn, exp_teams in [
        ("20261220_195044_332_no_enemy_row.jpg", ["red", "blue"]),
        ("20261220_195949_648_sniper_locked_91_50.jpg", ["blue", "red"]),
        ("20261220_193904_528_sniper_locked_80_32.jpg", ["blue", "red"]),
    ]:
        fp = af_dir / fn
        if fp.exists():
            rows = detect_battle_info_rows(_load_u8(fp))
            assert [r.team for r in rows] == exp_teams, f"{fn}: got {rows}"

    # 3. Red viewport boxes (195220, 200101, 201632) & Mint-cyan box (200849) & Cake-frosting drift (201728)
    target_checks = [
        ("20261220_195220_553_enemy_fallback_center.jpg", "red", "blue", (0.90, 0.945), (0.72, 0.735)),
        ("20261220_201632_841_enemy_fallback_center.jpg", "red", "blue", (0.055, 0.085), (0.28, 0.335)),
        ("20261220_201728_898_sniper_locked_31_59.jpg", "blue", "red", (0.21, 0.25), (0.55, 0.60)),
        ("20261220_200849_722_sniper_locked_84_59.jpg", "red", "blue", (0.91, 0.945), (0.55, 0.60)),
        ("20261220_200101_285_sniper_locked_83_59.jpg", "red", "blue", (0.79, 0.84), (0.55, 0.60)),
    ]
    for fn, st, et, xr, yr in target_checks:
        fp = af_dir / fn
        if not fp.exists():
            continue
        arr = _load_u8(fp)
        farmer._match_team = st
        xy, _, src = farmer._locate_enemy_on_frames([arr, arr], et)
        assert xy is not None, f"{fn} returned None ({src})"
        assert xr[0] <= xy[0] <= xr[1] and yr[0] <= xy[1] <= yr[1], f"{fn}: got {xy} [{src}]"

    # 4. Angle-dial facing & self-damage slight left/right micro-move sequence (ensures self-shots hit platform/self)
    f50 = af_dir / "20261220_195044_332_no_enemy_row.jpg"
    if f50.exists():
        arr50 = _load_u8(f50)
        assert detect_angle_dial_facing(arr50) == "right"
        farmer._match_team = "red"
        _, det50 = farmer._analyze_battle_frame(arr50)
        # On right stone pillar facing right -> 1st nudge turns LEFT inward onto platform; 2nd alternates RIGHT!
        d0 = choose_self_move_direction(arr50, det50, 0, None)
        d1 = choose_self_move_direction(arr50, det50, 1, d0)
        assert d0 == "left" and d1 == "right"

        # Verify pure-touch execution order: Slot 1 (+43%) x2 -> Angle Dial Left nudge -> Fire (65ms), then alternates Right!
        recorded: List[Tuple[str, float, float, int]] = []

        class _MoveDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr50

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                recorded.append(("tap", round(rx, 3), round(ry, 3), 0))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                recorded.append(("hold", round(rx, 3), round(ry, 3), int(duration_ms)))
                return (True, self.norm_to_px(rx, ry))

        mv_farmer = SniperAutoFarmer(
            AutoFarmConfig(self_buff_taps=2, self_move_hold_ms=240, self_fire_hold_ms=65, save_debug_screens=False),
            driver=_MoveDriver(),
        )
        mv_farmer._sleep = lambda _s: True  # type: ignore[method-assign]
        assert mv_farmer._execute_self_damage_turn(arr50, det50) is True
        assert recorded[0][:3] == ("tap", round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3))
        assert recorded[1][:3] == ("tap", round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3))
        assert recorded[2] == ("hold", round(BTN_MOVE_LEFT[0], 3), round(BTN_MOVE_LEFT[1], 3), 240)
        assert recorded[3] == ("hold", round(BTN_FIRE[0], 3), round(BTN_FIRE[1], 3), 65)

        recorded.clear()
        assert mv_farmer._execute_self_damage_turn(arr50, det50) is True
        assert recorded[2] == ("hold", round(BTN_MOVE_RIGHT[0], 3), round(BTN_MOVE_RIGHT[1], 3), 240)

    # 5. Top-left minimap hide/restore around targets behind minimap (193532 / 201632)
    f16 = af_dir / "20261220_201632_841_enemy_fallback_center.jpg"
    if f16.exists():
        arr16 = _load_u8(f16)
        taps16: List[Tuple[float, float]] = []

        class _MinimapHideDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr16

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                taps16.append((round(rx, 3), round(ry, 3)))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        mm_farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_MinimapHideDriver())
        mm_farmer._sleep = lambda _s: True  # type: ignore[method-assign]
        mm_farmer._match_team = "red"
        _, det16 = mm_farmer._analyze_battle_frame(arr16)
        assert mm_farmer._execute_sniper_turn(arr16, det16, already_active=True) is True
        mm_taps = [t for t in taps16 if abs(t[0] - BTN_MINIMAP_TOGGLE[0]) < 0.01 and abs(t[1] - BTN_MINIMAP_TOGGLE[1]) < 0.01]
        assert len(mm_taps) == 2  # Temporarily hidden before body tap AND restored after firing!


def test_round5_border_merged_minimap_dot_and_14_match_audit():
    """Regression test for Round-5's sole miss (204319: far-right red dot merged with red viewport box)
    plus far-left Clown map border-merged dot (194530) and empty-box negative check (195128).
    """
    _ensure_app()
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 1. 204319: Red enemy dot merged with red viewport box right border -> dead-center (0.94, 0.577)!
    f43 = af_dir / "20261220_204319_821_enemy_fallback_center.jpg"
    if f43.exists():
        arr43 = _load_u8(f43)
        farmer._match_team = "blue"
        xy43, _, src43 = farmer._locate_enemy_on_frames([arr43, arr43], "red")
        assert xy43 is not None, f"204319 missed border-merged red dot ({src43})"
        assert 0.91 <= xy43[0] <= 0.945 and 0.55 <= xy43[1] <= 0.60

    # 2. 194530: Far-left red dot merged with orange box left border -> corrected to x<=0.08!
    f45 = af_dir / "20261220_194530_572_sniper_locked_11_59.jpg"
    if f45.exists():
        arr45 = _load_u8(f45)
        farmer._match_team = "blue"
        _, det45 = farmer._analyze_battle_frame(arr45)
        p45 = project_enemy_from_minimap(det45, frame_u8=arr45, enemy_team="red")
        assert p45 is not None and p45[0] <= 0.08 and 0.54 <= p45[1] <= 0.60

    # 3. 195128: Enemy NOT inside viewport box -> fallback MUST strictly return None!
    f51 = af_dir / "20261220_195128_068_enemy_fallback_center.jpg"
    if f51.exists():
        arr51 = _load_u8(f51)
        farmer._match_team = "red"
        _, det51 = farmer._analyze_battle_frame(arr51)
        assert project_enemy_from_minimap(det51, frame_u8=arr51, enemy_team="blue") is None


def test_round6_false_scope_cast_retry_hud_x_fusion_and_vs_loading():
    """Regression suite for Round-6 (71-min / 55+ match stress run):
    - Rejects blue-sky countdown (223930/223949) & blue-snow (225128) false scopes while preserving real scopes (225147)
    - Automatically retries tapping BTN_SNIPER_SKILL once if 1st tap was dropped while skill is still READY
    - Universal HUD-clipped HP-bar X fusion pulls 222401/224327/224606 straight back onto enemy head
    - Recognizes VS pre-battle loading screen (220208/220924) without misclassifying Android home (230500)
    """
    _ensure_app()
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    # 1. False battle scopes MUST return None; real scope on same snow map MUST still return exact coords!
    for fn in (
        "20261220_223930_330_sniper_locked_6_59.jpg",
        "20261220_223949_719_sniper_locked_6_59.jpg",
        "20261220_225128_888_sniper_locked_32_59.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            assert detect_sniper_active_badge(arr)[0] is False
            assert detect_sniper_scope(arr) is None, f"{fn} false-triggered detect_sniper_scope!"

    f_real_snow = af_dir / "20261220_225147_210_sniper_locked_32_59.jpg"
    if f_real_snow.exists():
        arr_rs = _load_u8(f_real_snow)
        assert detect_sniper_active_badge(arr_rs)[0] is True
        sc_rs = detect_sniper_scope(arr_rs)
        assert sc_rs is not None and abs(sc_rs[0] - 0.33) <= 0.02 and abs(sc_rs[1] - 0.58) <= 0.02

    # 2. Dropped 1st Sniper skill tap on snow map (225128) MUST retry BTN_SNIPER_SKILL a 2nd time -> activate (225147)!
    f_drop = af_dir / "20261220_225128_888_sniper_locked_32_59.jpg"
    if f_drop.exists() and f_real_snow.exists():
        arr_drop = _load_u8(f_drop)
        arr_rs = _load_u8(f_real_snow)

        class _CastRetryDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900
                self.cast_taps = 0

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_rs if self.cast_taps >= 2 else arr_drop

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                if abs(rx - BTN_SNIPER_SKILL[0]) < 0.03 and abs(ry - BTN_SNIPER_SKILL[1]) < 0.03:
                    self.cast_taps += 1
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv = _CastRetryDriver()
        farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv)
        farmer._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer._match_team = "red"
        _, det_d = farmer._analyze_battle_frame(arr_drop)
        assert farmer._execute_sniper_turn(arr_drop, det_d, already_active=False) is True
        assert drv.cast_taps == 2

    # 3. Universal HUD-clipped HP-bar X fusion (222401, 224327, 224606)
    farmer2 = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))
    for fn, st, et, xr in [
        ("20261220_222401_555_sniper_locked_29_16.jpg", "blue", "red", (0.19, 0.24)),
        ("20261220_224327_611_sniper_locked_33_59.jpg", "red", "blue", (0.24, 0.29)),
        ("20261220_224606_866_sniper_locked_87_59.jpg", "blue", "red", (0.91, 0.945)),
    ]:
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            farmer2._match_team = st
            xy, _, src = farmer2._locate_enemy_on_frames([arr, arr], et)
            assert xy is not None and xr[0] <= xy[0] <= xr[1], f"{fn}: got {xy} [{src}]"

    # 4. VS loading screen recognized; Android home screen (app crash) NOT misclassified as VS loading or modal!
    for fn in ("20261220_220208_507_unknown_lobby.jpg", "20261220_220924_079_unknown_lobby.jpg"):
        fp = af_dir / fn
        if fp.exists():
            assert detect_settlement_or_popup(_load_u8(fp), "lobby") == ("vs_loading", None)

    f_home = af_dir / "20261220_230500_970_stuck_60s_pause.jpg"
    if f_home.exists():
        assert detect_settlement_or_popup(_load_u8(f_home), "lobby") == ("none", None)


def test_round7_safe_card_flip_no_2v2_slot_tap_chat_guard_and_2v2_battleinfo():
    """Regression suite for the 2v2 room-slot incident + chat-bubble misclick + 2v2 BattleInfo truncation:
    - CARD_REWARD_TAP targets the bottom-row reward card (y≈0.62), strictly clear of room '点击开启' slots (y<=0.44)
      and bottom shop/bag icons (y>=0.88), and SniperAutoFarmer taps card_flip AT MOST ONCE per match!
    - clamp_safe_target_xy steers far-left targets (x<=0.070, y=0.525..0.600) clear of the left chat bubble button.
    - detect_battle_chat_open accurately catches expanded battle chat (131245..132830) with zero false positives,
      and _execute_sniper_turn auto-closes it via BTN_CHAT_TOGGLE before targeting.
    - detect_battle_info_rows detects all 4 player rows on 2v2 panels (133729, 134607, 134956) without truncating
      at the middle '第N回合' banner.
    """
    _ensure_app()

    # 1. Safe card-flip coordinate: strictly below room '点击开启' cards (y<=0.44) & above shop bar (y>=0.88)
    assert 0.44 <= CARD_REWARD_TAP[0] <= 0.56
    assert 0.56 <= CARD_REWARD_TAP[1] <= 0.68

    # 2. Left-edge chat bubble button safe clamp (core x=0.038..0.056, y=0.547..0.573)
    assert clamp_safe_target_xy(0.060, 0.592) == (0.074, 0.592)
    assert clamp_safe_target_xy(0.065, 0.560) == (0.074, 0.560)
    assert clamp_safe_target_xy(0.060, 0.450) == (0.06, 0.45)  # Clear of chat button vertically

    # 3. Single-tap-per-match card flip test (even if card_flip stays on screen > 8 seconds before returning to room!)
    sdir = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    if sdir.exists():
        f_cf = _load_u8(sdir / "scr_000288_loading.jpg")
        f_rm = _load_u8(sdir / "scr_000308_room.jpg")
        assert detect_settlement_or_popup(f_cf, "loading") == ("card_flip", CARD_REWARD_TAP)
        assert detect_settlement_or_popup(f_rm, SCENE_ROOM) == ("none", None)
        assert detect_battle_chat_open(f_rm) is False
        assert detect_battle_chat_open(f_cf) is False

        card_taps: List[Tuple[float, float]] = []

        class _CardFlipOnceDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900
                self.ticks = 0

            def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
                return AdbDevice(serial="mock", state="device", model="LDPlayer", width=1600, height=900)

            def capture_frame(self) -> Optional[np.ndarray]:
                self.ticks += 1
                if self.ticks <= 5:
                    return f_cf
                return f_rm

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                card_taps.append((round(rx, 3), round(ry, 3)))
                return (True, self.norm_to_px(rx, ry))

        drv_cf = _CardFlipOnceDriver()
        farmer_cf = SniperAutoFarmer(
            AutoFarmConfig(quick_flip_card=True, max_matches=1, save_debug_screens=False),
            driver=drv_cf,
        )
        farmer_cf._sleep = lambda _s: not farmer_cf._stop_event.is_set()  # type: ignore[method-assign]
        # Simulate that even if _last_card_tap_ts were aged by 7s during long card display, _card_flipped_for_match blocks 2nd tap!
        orig_cap = drv_cf.capture_frame

        def _cap_and_age():
            if drv_cf.ticks == 3:
                farmer_cf._last_card_tap_ts -= 7.0
            if drv_cf.ticks == 5:
                farmer_cf.stats.matches_completed = 1  # Stops cleanly once room appears after card_flip
            return orig_cap()

        drv_cf.capture_frame = _cap_and_age  # type: ignore[method-assign]
        farmer_cf.start()
        farmer_cf.join(timeout=6.0)
        assert not farmer_cf.is_running
        assert farmer_cf.stats.state == "DONE"
        assert len(card_taps) == 1
        assert card_taps[0] == (round(CARD_REWARD_TAP[0], 3), round(CARD_REWARD_TAP[1], 3))

    # 4. Real-screenshot regression for 2v2 BattleInfo 4-row detection & battle chat open/close
    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    for fn, exp_teams in [
        ("20261221_133729_594_no_enemy_row.jpg", ["blue", "blue", "red", "red"]),
        ("20261221_134607_118_no_enemy_row.jpg", ["red", "red", "blue", "blue"]),
        ("20261221_134956_207_no_enemy_row.jpg", ["red", "red", "blue", "blue"]),
        ("20261221_132830_065_sniper_locked_51_59.jpg", ["blue", "blue", "red", "red"]),
        ("20261221_134309_884_sniper_locked_94_59.jpg", ["blue", "red", "blue", "red"]),
        ("20261221_135705_657_sniper_locked_89_59.jpg", ["blue", "red", "blue", "red"]),
    ]:
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            rows = detect_battle_info_rows(arr)
            assert [r.team for r in rows] == exp_teams, f"{fn}: got {rows}"

    f_chat = af_dir / "20261221_131440_558_sniper_locked_36_59.jpg"
    f_clean = af_dir / "20261221_134309_884_sniper_locked_94_59.jpg"
    if f_chat.exists():
        assert detect_battle_chat_open(_load_u8(f_chat)) is True
    if f_clean.exists():
        assert detect_battle_chat_open(_load_u8(f_clean)) is False

    # Verify _execute_sniper_turn taps BTN_CHAT_TOGGLE first when battle chat is open!
    if f_chat.exists() and f_clean.exists():
        arr_chat = _load_u8(f_chat)
        arr_clean = _load_u8(f_clean)
        chat_close_taps: List[Tuple[float, float]] = []

        class _ChatCloseDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900
                self.closed = False

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_clean if self.closed else arr_chat

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                chat_close_taps.append((round(rx, 3), round(ry, 3)))
                if abs(rx - BTN_CHAT_TOGGLE[0]) < 0.02 and abs(ry - BTN_CHAT_TOGGLE[1]) < 0.02:
                    self.closed = True
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv_cc = _ChatCloseDriver()
        farmer_cc = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv_cc)
        farmer_cc._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_cc._match_team = "red"
        _, det_c = farmer_cc._analyze_battle_frame(arr_chat)
        farmer_cc._execute_sniper_turn(arr_chat, det_c, already_active=True)
        assert chat_close_taps
        assert chat_close_taps[0] == (round(BTN_CHAT_TOGGLE[0], 3), round(BTN_CHAT_TOGGLE[1], 3))


def test_room_matching_countdown_never_cancels_active_matchmaking():
    """Verify that once '开始游戏' becomes '取消游戏' with the centered '倒计时 30..00' box,
    SniperAutoFarmer stays in MATCHING and NEVER re-taps BTN_START_GAME (even after 10+ seconds!).
    """
    _ensure_app()
    s1 = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    s0 = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150940_903/screens")
    if not (s1.exists() and s0.exists()):
        return

    f_idle = _load_u8(s1 / "scr_000308_room.jpg")
    f_match30 = _load_u8(s1 / "scr_000008_battle.jpg")
    f_match_ready = _load_u8(s1 / "scr_000009_battle.jpg")
    f_match26 = _load_u8(s0 / "scr_000024_room.jpg")

    assert detect_room_matching_countdown(f_idle)[0] is False
    assert detect_room_matching_countdown(f_match30)[0] is True
    assert detect_room_matching_countdown(f_match_ready)[0] is True
    assert detect_room_matching_countdown(f_match26)[0] is True

    start_taps: List[Tuple[float, float]] = []

    class _MatchWaitDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock")
            self.screen_width, self.screen_height = 1600, 900
            self.started = False
            self.wait_ticks = 0

        def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
            return AdbDevice(serial="mock", state="device", model="LDPlayer", width=1600, height=900)

        def capture_frame(self) -> Optional[np.ndarray]:
            if not self.started:
                return f_idle
            self.wait_ticks += 1
            if self.wait_ticks >= 8:
                farmer.stop("测试完成")
            return f_match26 if (self.wait_ticks % 2 == 0) else f_match30

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            start_taps.append((round(rx, 3), round(ry, 3)))
            self.started = True
            return (True, self.norm_to_px(rx, ry))

    drv = _MatchWaitDriver()
    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv)
    farmer._sleep = lambda _s: not farmer._stop_event.is_set()  # type: ignore[method-assign]

    # Age _last_start_tap_ts by 15s on every tick while matching: MUST still NEVER re-tap BTN_START_GAME!
    orig_cap = drv.capture_frame

    def _cap_and_age():
        if drv.started:
            farmer._last_start_tap_ts -= 15.0
        return orig_cap()

    drv.capture_frame = _cap_and_age  # type: ignore[method-assign]
    farmer.start()
    farmer.join(timeout=6.0)
    assert not farmer.is_running
    assert len(start_taps) == 1
    assert start_taps[0] == (round(BTN_START_GAME[0], 3), round(BTN_START_GAME[1], 3))


def test_round8_purple_bg_badge_rejection_and_zoom_bar_escape():
    """Regression suite for Round-8 (70-shot live audit):
    - Rejects bright purple/cyan backgrounds (Crystal Ball 185921/185943 & Penguin Airship 195129/195139/195211)
      that previously false-triggered detect_sniper_active_badge and skipped tapping BTN_SNIPER_SKILL!
    - Preserves 100% detection on genuine active Sniper badges (190000, 200340, 200949).
    - Top-left zoom bar safe clamp pushes y=0.335..0.448 strictly below bezel bottom (0.442) to 0.456,
      and stuck-scope retry near zoom bar (185803) escapes DOWNWARD instead of looping back into y=0.432!
    """
    _ensure_app()

    # 1. Zoom bar safe clamp clears exact y=0.4422 bottom bezel
    assert clamp_safe_target_xy(0.15, 0.430) == (0.15, 0.456)
    assert clamp_safe_target_xy(0.19, 0.442) == (0.19, 0.456)
    assert clamp_safe_target_xy(0.15, 0.460) == (0.15, 0.46)

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    # 2. Blue-purple background false-badge frames MUST return False (and skill button is READY!)
    for fn in (
        "20261221_185921_590_sniper_locked_39_59.jpg",
        "20261221_185943_329_sniper_locked_39_59.jpg",
        "20261221_195129_193_sniper_locked_24_59.jpg",
        "20261221_195139_260_sniper_locked_24_59.jpg",
        "20261221_195211_589_sniper_locked_27_59.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            assert detect_sniper_active_badge(arr)[0] is False, f"{fn} false-triggered badge!"
            assert detect_sniper_skill_ready(arr)[0] is True

    # 3. Genuine active badges MUST still return True
    for fn in (
        "20261221_190000_706_sniper_locked_39_59.jpg",
        "20261221_200340_167_sniper_locked_32_59.jpg",
        "20261221_200949_497_sniper_locked_93_73.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            assert detect_sniper_active_badge(arr)[0] is True, f"{fn} missed genuine active badge!"

    # 4. State-machine verification on 185921 (Crystal Ball): MUST tap BTN_SNIPER_SKILL (never skip!)
    f_cb = af_dir / "20261221_185921_590_sniper_locked_39_59.jpg"
    f_cb_act = af_dir / "20261221_190000_706_sniper_locked_39_59.jpg"
    if f_cb.exists() and f_cb_act.exists():
        arr_cb = _load_u8(f_cb)
        arr_cb_act = _load_u8(f_cb_act)
        cast_hits = 0

        class _CrystalBallDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900
                self.casted = False

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_cb_act if self.casted else arr_cb

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                nonlocal cast_hits
                if abs(rx - BTN_SNIPER_SKILL[0]) < 0.03 and abs(ry - BTN_SNIPER_SKILL[1]) < 0.03:
                    cast_hits += 1
                    self.casted = True
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv_cb = _CrystalBallDriver()
        farmer_cb = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv_cb)
        farmer_cb._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_cb._match_team = "red"
        _, det_cb = farmer_cb._analyze_battle_frame(arr_cb)
        assert farmer_cb._execute_sniper_turn(arr_cb, det_cb, already_active=False) is True
        assert cast_hits == 1

    # 5. Zoom-bar stuck-scope retry on 185803 MUST move strictly DOWNWARD below y=0.456 (to 0.482)
    f_zb = af_dir / "20261221_185803_372_sniper_locked_19_43.jpg"
    if f_zb.exists():
        arr_zb = _load_u8(f_zb)
        zb_taps: List[Tuple[float, float]] = []

        class _ZoomBarDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_zb

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                zb_taps.append((round(rx, 4), round(ry, 4)))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv_zb = _ZoomBarDriver()
        farmer_zb = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv_zb)
        farmer_zb._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_zb._match_team = "red"
        farmer_zb._locate_enemy_on_frames = lambda _fs, _et: ((0.15, 0.43), (0.15, 0.43), "test_zb")  # type: ignore[method-assign]
        _, det_zb = farmer_zb._analyze_battle_frame(arr_zb)
        assert farmer_zb._execute_sniper_turn(arr_zb, det_zb, already_active=True) is True
        body_taps_zb = [t for t in zb_taps if t[0] < 0.80]
        assert len(body_taps_zb) == 3
        assert body_taps_zb[0] == (0.15, 0.456)
        assert body_taps_zb[1] == (0.15, 0.482)  # Escapes strictly BELOW zoom bar!
        assert body_taps_zb[2][0] >= 0.225 and body_taps_zb[2][1] >= 0.460


def test_round9_pet_shifted_active_badge_and_blue_sky_scope():
    """Regression suite for Round-9 (50-match pet-equipped audit):
    - Equipping 1+ pets pushes the active Sniper buff icon leftward (~0.052 per slot, from x≈0.880 to x≈0.828).
      Sliding-window detect_sniper_active_badge MUST detect both 0-pet and 1-pet positions while still rejecting
      blue-purple backgrounds (Crystal Ball / Penguin Airship) and genuine non-activated turns (195414)!
    - clamp_safe_target_xy clears the shifted pet/active-badge strip (0.800 <= tx < 0.845, ty >= 0.615 -> 0.598).
    - detect_sniper_scope detects center scopes over cool blue night skies (231159, 230010, 230530).
    """
    _ensure_app()

    # 1. Right HUD pet-shifted safe clamp (clears left-shifted active badge at x=0.808..0.855 & Rage button below)
    assert clamp_safe_target_xy(0.825, 0.650) == (0.825, 0.598)
    assert clamp_safe_target_xy(0.805, 0.680) == (0.805, 0.598)
    assert clamp_safe_target_xy(0.825, 0.550) == (0.825, 0.55)

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    # 2. All pet-shifted active-Sniper captures (22:08..23:11) MUST detect active badge = True!
    pet_samples = [
        "20261221_220832_753_sniper_not_activated.jpg",
        "20261221_221018_592_sniper_not_activated.jpg",
        "20261221_230902_838_sniper_not_activated.jpg",
        "20261221_231159_639_sniper_not_activated.jpg",
    ]
    for fn in pet_samples:
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            assert detect_sniper_active_badge(arr)[0] is True, f"{fn} missed pet-shifted Sniper active badge!"

    # 3. Cool blue night-sky scopes (231159, 230010, 230530) MUST detect center scope ~(0.50, 0.50)!
    for fn in (
        "20261221_230010_885_sniper_not_activated.jpg",
        "20261221_230530_429_sniper_not_activated.jpg",
        "20261221_231159_639_sniper_not_activated.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            sc = detect_sniper_scope(_load_u8(fp))
            assert sc is not None and abs(sc[0] - 0.50) <= 0.03 and abs(sc[1] - 0.50) <= 0.03, f"{fn}: got {sc}"

    # 4. Genuine non-activated frame (195414) MUST remain False!
    f_na = af_dir / "20261221_195414_593_sniper_not_activated.jpg"
    if f_na.exists():
        assert detect_sniper_active_badge(_load_u8(f_na))[0] is False


def test_round10_panning_halo_guard_pale_orange_knot_box_and_already_active_recheck():
    """Regression suite for Round-10 (79-shot live audit):
    - detect_enemy_highlight MUST return None when paired frames are still panning (global_diff >= 22),
      preventing static yellow skies (Eiffel Tower 140740) or golden knots (Chinese Knot 142603) from
      becoming false target locks.
    - Vision pale_orange viewport box + flat red-strip rejection rescues Chinese Knot (142603 -> enemy at 0.87,0.58)
      and Dark Castle (151209 -> crisp pale-orange box).
    - _execute_sniper_turn re-verifies detect_sniper_active_badge on already_active=True so a cooldown turn
      (Astronaut 135854) cannot fire unbuffed, and overrides unanchored halos on the settled post-cast frame (140740).
    """
    _ensure_app()

    # 1. Panning-frame halo guard: bright static gold patch with large global_diff (>=22) MUST return None!
    H, W = 720, 1280
    f_gold = np.full((H, W, 3), (20, 25, 40), dtype=np.uint8)
    f_gold[int(H * 0.20) : int(H * 0.34), int(W * 0.52) : int(W * 0.66)] = (250, 235, 160)
    f_panned = np.full((H, W, 3), (120, 125, 140), dtype=np.uint8)  # global_diff ≈ 100 >= 22
    assert detect_enemy_highlight(f_gold, ref_frame_u8=f_panned) is None

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 2. Chinese Knot (142603): rejects flat red tassel strip, recovers pale-orange box & enemy at (0.87, 0.58)!
    f26 = af_dir / "20261222_142603_541_sniper_locked_59_24.jpg"
    if f26.exists():
        arr26 = _load_u8(f26)
        farmer._match_team = "blue"
        _, det26 = farmer._analyze_battle_frame(arr26)
        assert det26.box_rect is not None and det26.box_color == "orange"
        proj26 = project_enemy_from_minimap(det26, frame_u8=arr26, enemy_team="red")
        assert proj26 is not None
        assert 0.85 <= proj26[0] <= 0.92 and 0.54 <= proj26[1] <= 0.62

    # 3. Dark Castle (151209): recovers pale-orange viewport box cleanly!
    f12 = af_dir / "20261222_151209_706_sniper_locked_14_59.jpg"
    if f12.exists():
        arr12 = _load_u8(f12)
        farmer._match_team = "blue"
        _, det12 = farmer._analyze_battle_frame(arr12)
        assert det12.box_rect is not None and det12.box_color == "orange"

    # 4. Eiffel Tower (140740): settled post-cast minimap overrides unanchored halo -> locks enemy at (0.94, 0.56)!
    f07 = af_dir / "20261222_140740_832_sniper_locked_38_16.jpg"
    if f07.exists():
        arr07 = _load_u8(f07)
        taps07: List[Tuple[float, float]] = []

        class _OverrideDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr07

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                taps07.append((round(rx, 3), round(ry, 3)))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv07 = _OverrideDriver()
        farmer07 = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv07)
        farmer07._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer07._match_team = "red"
        # Simulate pre-cast returning an unanchored halo at (0.38, 0.16)
        farmer07._locate_enemy_on_frames = lambda _fs, _et: ((0.38, 0.16), None, "高亮光圈(0.22)")  # type: ignore[method-assign]
        _, det07 = farmer07._analyze_battle_frame(arr07)
        assert farmer07._execute_sniper_turn(arr07, det07, already_active=True) is True
        body_taps = [t for t in taps07 if not (t[0] > 0.85 and 0.12 <= t[1] <= 0.30)]
        assert body_taps and body_taps[0][0] >= 0.90 and 0.53 <= body_taps[0][1] <= 0.61

    # 5. Astronaut cooldown turn (135854): already_active=True MUST abort and return False when badge is off!
    f58 = af_dir / "20261222_135854_040_sniper_locked_94_57.jpg"
    if f58.exists():
        arr58 = _load_u8(f58)

        class _CooldownDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1600, 900
                self.fired = False

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr58

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                self.fired = True
                return (True, self.norm_to_px(rx, ry))

        drv58 = _CooldownDriver()
        farmer58 = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv58)
        farmer58._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer58._match_team = "blue"
        _, det58 = farmer58._analyze_battle_frame(arr58)
        assert farmer58._execute_sniper_turn(arr58, det58, already_active=True) is False
        assert drv58.fired is False


def test_round11_1080p_chinese_knot_scene_cooldown_ready_and_dim_green_box():
    """Regression suite for Round-11 (1920x1080 live audit):
    - 1920x1080 frames must NEVER be double-downsampled (270x480 -> 135x240) by classify_game_scene;
      Chinese Knot battle screens (190113, 190133, 190154, 190201) must classify as SCENE_BATTLE
      with tall-minimap zoom bar support while genuine 游戏大厅 (204100) stays SCENE_LOBBY.
    - detect_sniper_skill_ready masks strictly inside the circular skill icon and checks the glowing
      white center star so bright blue sky/clouds on cooldown (Stone Pillars 184728 / 184750) return False
      while genuine READY frames (Chinese Knot 190113 / session 144) stay True.
    - detect_viewport_box Step-6 dim_green fallback recovers semi-transparent dark-sky green boxes
      (Rope Bridge 175112 -> enemy projected at ~(0.21, 0.58) instead of fallback center 0.50, 0.50).
    """
    _ensure_app()
    from tnt_calc.vision import SCENE_BATTLE, SCENE_LOBBY

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 1. 1080p Chinese Knot active battle screens MUST classify as SCENE_BATTLE (both own turn & enemy turn!)
    for fn in (
        "20261223_190113_550_unknown_lobby.jpg",
        "20261223_190133_780_unknown_lobby.jpg",
        "20261223_190154_161_unknown_lobby.jpg",
        "20261223_190201_725_stuck_60s_pause.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            arr = _load_u8(fp)
            sc, _ = farmer._analyze_battle_frame(arr)
            assert sc.scene == SCENE_BATTLE, f"{fn} misclassified as {sc.scene} (b={sc.battle_score}, hits={sc.battle_hits})"
            # Direct classify_game_scene on 270x480 (1080p // 4) must ALSO never double-downsample into lobby!
            H, W, _ = arr.shape
            mm = arr[int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]), int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2])].astype(np.float32) / 255.0
            wi = arr[int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]), int(W * WIND_ROI[0]) : int(W * WIND_ROI[2])].astype(np.float32) / 255.0
            sc_270 = classify_game_scene(arr[::4, ::4, :].astype(np.float32) / 255.0, mm_rgb=mm, wind_rgb=wi)
            assert sc_270.scene == SCENE_BATTLE, f"{fn} 270x480 double-downsampled into {sc_270.scene}!"

    # 2. Genuine 游戏大厅 (204100) MUST still classify as SCENE_LOBBY!
    f_lobby = af_dir / "20261222_204100_711_unknown_lobby.jpg"
    if f_lobby.exists():
        sc_lb, _ = farmer._analyze_battle_frame(_load_u8(f_lobby))
        assert sc_lb.scene == SCENE_LOBBY

    # 3. Stone Pillars bright blue sky on cooldown (184728 / 184750) MUST return READY=False;
    #    Chinese Knot 190113 (genuinely READY) MUST return READY=True!
    for fn in (
        "20261223_184728_721_sniper_not_activated.jpg",
        "20261223_184750_689_sniper_not_activated.jpg",
    ):
        fp = af_dir / fn
        if fp.exists():
            assert detect_sniper_skill_ready(_load_u8(fp))[0] is False, f"{fn} false-triggered READY on cooldown!"
    f_rdy = af_dir / "20261223_190113_550_unknown_lobby.jpg"
    if f_rdy.exists():
        assert detect_sniper_skill_ready(_load_u8(f_rdy))[0] is True

    # 4. Rope Bridge dark-sky semi-transparent green viewport box (175112) recovers exact enemy @(0.21, 0.58)!
    f_rb = af_dir / "20261223_175112_278_enemy_fallback_center.jpg"
    if f_rb.exists():
        arr_rb = _load_u8(f_rb)
        farmer._match_team = "blue"
        _, det_rb = farmer._analyze_battle_frame(arr_rb)
        assert det_rb.box_rect is not None and det_rb.box_color == "green"
        proj_rb = project_enemy_from_minimap(det_rb, frame_u8=arr_rb, enemy_team="red")
        assert proj_rb is not None
        assert 0.18 <= proj_rb[0] <= 0.25 and 0.54 <= proj_rb[1] <= 0.62


def test_round12_battleinfo_hide_unmasked_hp_midpan_guard_pastel_boxes_and_disconnect():
    """Regression suite for Round-12 (all-day 1080p live run, 80-screenshot audit):
    1. Top-right BattleInfo occlusion (Airship 232019 at 0.94, 0.18): temporarily collapses BattleInfo via
       BTN_BATTLE_INFO_TOGGLE before tapping enemy body (and restores in finally) so SNIPER_LOCK never clicks
       rows[0] and pans camera back to self; steers to x=0.792 if collapse tap ever drops.
    2. Top-left hidden-minimap unmasked HP-bar refinement (221302 high stone ledge): after hiding minimap,
       detects the newly uncovered enemy HP bar (y_min=0.18, minimap_hidden=True) and refines (0.10, 0.32)
       up onto enemy body ~(0.115, 0.160).
    3. Mid-pan phantom dot rejection & post-cast settled cross-check/X-fusion:
       - Ice Spire 222101 rejects mid-pan ice-brick phantom dots and locks settled enemy @(0.176, 0.580).
       - Mario World 1-1 220508 fuses pet-clipped pre-cast HP bar (x=0.834) with settled post-cast minimap (x=0.940).
    4. Pastel ivory/cream-lime/mint viewport boxes & small terrain sub-box rejection (224033, 232123, 220645, 223242).
    5. Server disconnected banner ('无法连接到服务器', 232838) detected with zero false positives.
    """
    _ensure_app()
    from tnt_calc.auto_farm import _find_border_merged_enemy_dot
    from tnt_calc.hud_detectors import (
        detect_inworld_character_hp_bar_raw,
        detect_server_disconnected_banner,
    )

    # 1. Synthetic unit check for detect_server_disconnected_banner ('无法连接到服务器' cyan-bordered dark toast)
    H_s, W_s = 720, 1280
    synth_disc = np.full((H_s, W_s, 3), 28, dtype=np.uint8)
    assert detect_server_disconnected_banner(synth_disc) is False
    synth_disc[int(H_s * 0.436) : int(H_s * 0.440), int(W_s * 0.40) : int(W_s * 0.60)] = (20, 175, 195)
    synth_disc[int(H_s * 0.502) : int(H_s * 0.506), int(W_s * 0.40) : int(W_s * 0.60)] = (20, 175, 195)
    synth_disc[int(H_s * 0.462) : int(H_s * 0.482), int(W_s * 0.45) : int(W_s * 0.55) : 2] = (235, 240, 242)
    assert detect_server_disconnected_banner(synth_disc) is True

    af_dir = (LOCAL_BATTLE_LOGS / "auto_farm")
    if not af_dir.exists():
        return

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 2. Server disconnected real screenshot (232838 = True, 232749 spinner-only = False)
    f_disc = af_dir / "20261224_232838_988_stuck_60s_pause.jpg"
    f_spin = af_dir / "20261224_232749_578_unknown_lobby.jpg"
    if f_disc.exists():
        assert detect_server_disconnected_banner(_load_u8(f_disc)) is True
    if f_spin.exists():
        assert detect_server_disconnected_banner(_load_u8(f_spin)) is False

    # 3. Ice Spire 222101: settled -> (0.1758, 0.5801); simulated mid-pan boxes -> strictly None!
    f_ice = af_dir / "20261224_222101_186_sniper_locked_94_73.jpg"
    if f_ice.exists():
        arr_ice = _load_u8(f_ice)
        farmer._match_team = "red"
        _, det_ice = farmer._analyze_battle_frame(arr_ice)
        p_ice = project_enemy_from_minimap(det_ice, frame_u8=arr_ice, enemy_team="blue")
        assert p_ice is not None and 0.15 <= p_ice[0] <= 0.21 and 0.55 <= p_ice[1] <= 0.61
        for bx1_sim in range(124, 280, 20):
            b_sim = (float(bx1_sim), 61.5, float(bx1_sim + 221.2), 192.9)
            det_ice.box_rect = b_sim
            assert project_enemy_from_minimap(det_ice, frame_u8=arr_ice, enemy_team="blue") is None

    # 4. Mario World 1-1 220508: pre-cast pet-clipped HP bar (0.834, 0.598) with minimap_hint=None
    #    MUST X-fuse against settled post-cast minimap (0.94, 0.58) -> locks x >= 0.92!
    f_mario = af_dir / "20261224_220508_519_sniper_locked_83_59.jpg"
    if f_mario.exists():
        arr_mario = _load_u8(f_mario)
        mario_taps: List[Tuple[float, float]] = []

        class _MarioDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1920, 1080

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_mario

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                mario_taps.append((round(rx, 4), round(ry, 4)))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        farmer_m = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_MarioDriver())
        farmer_m._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_m._match_team = "red"
        farmer_m._locate_enemy_on_frames = lambda _fs, _et: ((0.834, 0.598), None, "敌方血条(3.40)")  # type: ignore[method-assign]
        _, det_m = farmer_m._analyze_battle_frame(arr_mario)
        assert farmer_m._execute_sniper_turn(arr_mario, det_m, already_active=True) is True
        assert farmer_m.stats.last_target_norm is not None
        assert farmer_m.stats.last_target_norm[0] >= 0.92

    # 5. Top-right BattleInfo occlusion (Airship 232019 at 0.94, 0.187): collapses BattleInfo before body tap!
    f_air = af_dir / "20261224_232019_260_sniper_locked_94_18.jpg"
    if f_air.exists():
        arr_air = _load_u8(f_air)
        farmer._match_team = "blue"
        _, det_air = farmer._analyze_battle_frame(arr_air)
        assert project_enemy_from_minimap(det_air, frame_u8=arr_air, enemy_team="red") is None

        air_taps: List[Tuple[float, float]] = []
        arr_collapsed = arr_air.copy()
        # Simulate collapsed BattleInfo panel (clear top-right panel border so detect_battle_info_rows returns [])
        arr_collapsed[int(1080 * 0.105) : int(1080 * 0.280), int(1920 * 0.805) : int(1920 * 0.970)] = 85

        class _AirshipDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1920, 1080
                self.panel_open = True

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_air if self.panel_open else arr_collapsed

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                air_taps.append((round(rx, 3), round(ry, 3)))
                if abs(rx - BTN_BATTLE_INFO_TOGGLE[0]) < 0.015 and abs(ry - BTN_BATTLE_INFO_TOGGLE[1]) < 0.015:
                    self.panel_open = not self.panel_open
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        drv_air = _AirshipDriver()
        farmer_air = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=drv_air)
        farmer_air._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_air._match_team = "blue"
        farmer_air._locate_enemy_on_frames = lambda _fs, _et: ((0.94, 0.187), (0.94, 0.187), "小地图视口投影")  # type: ignore[method-assign]
        assert farmer_air._execute_sniper_turn(arr_air, det_air, already_active=True) is True
        bi_taps = [
            i for i, t in enumerate(air_taps)
            if abs(t[0] - BTN_BATTLE_INFO_TOGGLE[0]) < 0.015 and abs(t[1] - BTN_BATTLE_INFO_TOGGLE[1]) < 0.015
        ]
        body_idx = next(i for i, t in enumerate(air_taps) if t[0] >= 0.92 and 0.17 <= t[1] <= 0.21)
        assert len(bi_taps) == 2 and bi_taps[0] < body_idx < bi_taps[1]

    # 6. High stone ledge behind minimap (221302): unmasked HP bar refines (0.10, 0.32) -> ~(0.115, 0.160)!
    f_ledge = af_dir / "20261224_221302_679_sniper_locked_10_32.jpg"
    if f_ledge.exists():
        arr_ledge = _load_u8(f_ledge)
        bar_l = detect_inworld_character_hp_bar_raw(
            arr_ledge, "blue", minimap_hint=(0.10, 0.32), minimap_hidden=True
        )
        assert bar_l is not None and 0.10 <= bar_l.body_rx <= 0.14 and bar_l.body_ry <= 0.15

        ledge_taps: List[Tuple[float, float]] = []

        class _LedgeDriver(AdbDriver):
            def __init__(self) -> None:
                super().__init__(adb_path="mock", serial="mock")
                self.screen_width, self.screen_height = 1920, 1080

            def capture_frame(self) -> Optional[np.ndarray]:
                return arr_ledge

            def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
                ledge_taps.append((round(rx, 4), round(ry, 4)))
                return (True, self.norm_to_px(rx, ry))

            def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
                return (True, self.norm_to_px(rx, ry))

        farmer_l = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_LedgeDriver())
        farmer_l._sleep = lambda _s: True  # type: ignore[method-assign]
        farmer_l._match_team = "red"
        farmer_l._locate_enemy_on_frames = lambda _fs, _et: ((0.10, 0.32), (0.10, 0.32), "小地图视口投影")  # type: ignore[method-assign]
        _, det_l = farmer_l._analyze_battle_frame(arr_ledge)
        assert farmer_l._execute_sniper_turn(arr_ledge, det_l, already_active=True) is True
        assert farmer_l.stats.last_target_norm is not None
        assert 0.10 <= farmer_l.stats.last_target_norm[0] <= 0.14
        assert farmer_l.stats.last_target_norm[1] <= 0.17

    # 7. Pastel ivory / cream-lime / snow-yellow / seafoam-mint viewport boxes (224033, 232123, 220645, 223242)
    for fn, xr, yr in [
        ("20261224_224033_590_sniper_locked_28_51.jpg", (0.24, 0.31), (0.47, 0.54)),
        ("20261224_232123_774_sniper_locked_24_58.jpg", (0.19, 0.27), (0.51, 0.60)),
        ("20261224_220645_418_sniper_locked_91_60.jpg", (0.89, 0.945), (0.55, 0.62)),
        ("20261224_223242_945_sniper_locked_94_57.jpg", (0.91, 0.945), (0.53, 0.60)),
    ]:
        fp = af_dir / fn
        if fp.exists():
            arr_p = _load_u8(fp)
            rows_p = detect_battle_info_rows(arr_p)
            st_p = rows_p[0].team
            et_p = "blue" if st_p == "red" else "red"
            farmer._match_team = st_p
            _, det_p = farmer._analyze_battle_frame(arr_p)
            assert det_p.box_rect is not None and (det_p.box_rect[2] - det_p.box_rect[0]) >= 190.0
            proj_p = project_enemy_from_minimap(det_p, frame_u8=arr_p, enemy_team=et_p)
            assert proj_p is not None and xr[0] <= proj_p[0] <= xr[1] and yr[0] <= proj_p[1] <= yr[1], f"{fn}: {proj_p}"


