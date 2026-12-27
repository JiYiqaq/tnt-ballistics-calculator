# -*- coding: utf-8 -*-
"""TDD regression suite for 2026-12-25 (109 matches) & 2026-12-26 (18 matches) live telemetry audit.

Covers:
1. 16:9 emulator 5:3 active-stage pillarbox detection & true-center minimap X projection.
2. Native-resolution minimap dot detection rescuing same-color terrain dots (Volcano lava 115736,
   Rose Heart 210002, Ice Spire 202653 rejecting peak flag, Snow Clocktower 200601, Space 195953).
3. Tall-minimap bottom-clipped viewport box rescue (Stone Pillars 200338), pastel-rose viewport box
   detection (Floating Tree 194102), and dynamic 2-row BattleInfo height mask (Umbrella 201521).
4. Post-cast settled frame overriding decelerating mid-pan pre-cast HP bar locks (gap > 0.024).
5. TaskOrchestrator Stage-2 `签到本` claiming when `respect_daily_quota=False` (both fresh endless/manual
   runs across the 15-match milestone and mid-day resume at >=8 matches with `signin_stage==1`), plus
   built-in `dock_return_city_xy` migration from legacy `(0.943, 0.946)` to `(0.941, 0.940)`.
"""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS

import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QImage

from tnt_calc.account_vault import AccountVault
from tnt_calc.adb_driver import AdbDriver
from tnt_calc.auto_farm import (
    AutoFarmConfig,
    SniperAutoFarmer,
    project_enemy_from_minimap,
)
from tnt_calc.hud_detectors import (
    detect_active_stage_x_norm,
    detect_battle_info_rows,
    detect_inworld_character_hp_bar,
)
from tnt_calc.server_registry import BUILTIN_SERVER_QSEVEN, ServerRegistry
from tnt_calc.task_orchestrator import (
    AutomationJob,
    AutomationPipelineConfig,
    TaskOrchestrator,
)

AF_DIR = (LOCAL_BATTLE_LOGS / "auto_farm")


def _load_u8(path: Path) -> np.ndarray:
    qi = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
    return np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def test_pillarbox_active_stage_detection_and_far_left_projection():
    # Unletterboxed synthetic 16:9 canvas -> full (0.0, 1.0)
    bright = np.full((540, 960, 3), 120, dtype=np.uint8)
    assert detect_active_stage_x_norm(bright) == (0.0, 1.0)

    # Synthetic 1920x1080 with 60px (0.03125) diagonal-striped dark navy pillarbox on both sides
    # and pitch-black space background touching the right stage edge (x=1500..1859 = 12)
    synth_space = np.full((1080, 1920, 3), 110, dtype=np.uint8)
    synth_space[:, 1500:1860, :] = 12  # dark space inside active stage must NOT eat into right stage bound!
    yy, xx = np.mgrid[0:1080, 0:60]
    stripe = (((xx + yy) // 8) % 2) * 7
    for c, base in enumerate((26, 31, 42)):
        synth_space[:, :60, c] = base + stripe
        synth_space[:, 1860:, c] = base + stripe
    sx1, sx2 = detect_active_stage_x_norm(synth_space)
    assert abs(sx1 - 0.03125) <= 0.003
    assert abs(sx2 - 0.96875) <= 0.003

    f_left = AF_DIR / "20261226_113852_904_sniper_locked_7_59.jpg"
    if f_left.exists():
        arr = _load_u8(f_left)
        sx1_r, sx2_r = detect_active_stage_x_norm(arr)
        assert abs(sx1_r - 0.03125) <= 0.003 and abs(sx2_r - 0.96875) <= 0.003
        farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))
        farmer._match_team = "red"
        _, det = farmer._analyze_battle_frame(arr)
        proj = project_enemy_from_minimap(det, frame_u8=arr, enemy_team="blue")
        assert proj is not None
        # Pillarbox-corrected X lands on enemy face (~0.098), not left chat-icon edge (0.073)!
        assert 0.088 <= proj[0] <= 0.112 and 0.56 <= proj[1] <= 0.61


@pytest.mark.skipif(not AF_DIR.exists(), reason="Real battle_logs/auto_farm not present")
def test_native_minimap_dots_rescue_all_five_same_color_terrain_misses():
    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))
    cases = [
        # (filename, self_team, enemy_team, expected_x_range, expected_y_range)
        ("20261226_115736_581_sniper_locked_94_61.jpg", "blue", "red", (0.875, 0.908), (0.575, 0.615)),
        ("20261225_210002_064_sniper_locked_23_59.jpg", "blue", "red", (0.215, 0.250), (0.570, 0.615)),
        ("20261225_202653_153_sniper_locked_79_59.jpg", "red", "blue", (0.785, 0.820), (0.570, 0.615)),
        ("20261225_200601_163_sniper_locked_91_57.jpg", "red", "blue", (0.875, 0.906), (0.570, 0.615)),
        ("20261225_195953_545_sniper_locked_21_58.jpg", "red", "blue", (0.220, 0.260), (0.570, 0.615)),
    ]
    for fname, self_t, enemy_t, xr, yr in cases:
        fp = AF_DIR / fname
        if not fp.exists():
            continue
        arr = _load_u8(fp)
        farmer._match_team = self_t
        _, det = farmer._analyze_battle_frame(arr)
        proj = project_enemy_from_minimap(det, frame_u8=arr, enemy_team=enemy_t)
        assert proj is not None, f"{fname}: project_enemy_from_minimap returned None!"
        assert xr[0] <= proj[0] <= xr[1] and yr[0] <= proj[1] <= yr[1], f"{fname}: got {proj}"


@pytest.mark.skipif(not AF_DIR.exists(), reason="Real battle_logs/auto_farm not present")
def test_tall_minimap_clipped_box_pastel_rose_box_and_dynamic_battleinfo_mask():
    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False))

    # 1. 200338 (Stone Pillars tall minimap): must NOT fall back to (0.50, 0.50)!
    f_pillars = AF_DIR / "20261225_200338_289_enemy_fallback_center.jpg"
    if f_pillars.exists():
        arr_p = _load_u8(f_pillars)
        farmer._match_team = "red"
        xy_p, _, src_p = farmer._locate_enemy_on_frames([arr_p, arr_p], "blue")
        assert xy_p is not None, f"200338 returned None ({src_p})"
        assert 0.180 <= xy_p[0] <= 0.225 and 0.580 <= xy_p[1] <= 0.605, f"200338: got {xy_p} [{src_p}]"

    # 2. 194102 (Pastel-rose viewport box [0.706, 0.620, 0.627]): must detect box_rect & project enemy!
    f_rose = AF_DIR / "20261225_194102_665_sniper_locked_86_59.jpg"
    if f_rose.exists():
        arr_r = _load_u8(f_rose)
        farmer._match_team = "red"
        _, det_r = farmer._analyze_battle_frame(arr_r)
        assert det_r.box_rect is not None, "194102 missed pastel-rose viewport box!"
        proj_r = project_enemy_from_minimap(det_r, frame_u8=arr_r, enemy_team="blue")
        assert proj_r is not None and 0.835 <= proj_r[0] <= 0.880

    # 3. 201521 (Enemy HP bar at y=0.287 right below 2-row 1v1 BattleInfo panel ending at y=0.262):
    #    must detect in-world HP bar directly without needing battle_info_hidden=True!
    f_umb = AF_DIR / "20261225_201521_337_enemy_fallback_center.jpg"
    if f_umb.exists():
        arr_u = _load_u8(f_umb)
        rows_u = detect_battle_info_rows(arr_u)
        assert len(rows_u) == 2
        hp_u = detect_inworld_character_hp_bar(arr_u, "red")
        assert hp_u is not None, "201521 HP bar below 2-row BattleInfo was over-masked by static y<0.36!"
        assert 0.885 <= hp_u[0] <= 0.915 and 0.175 <= hp_u[1] <= 0.210


@pytest.mark.skipif(not AF_DIR.exists(), reason="Real battle_logs/auto_farm not present")
def test_post_cast_settled_frame_overrides_decelerating_midpan_hp_lock():
    """If pre-cast cam_frames locked an enemy HP bar while the camera was still 6% (115px) short of settling,
    Step 3b on the settled post-cast frame MUST override the stale pre-cast coordinate (previously ignored for gap <= 0.22!).
    """
    f_settled = AF_DIR / "20261226_115309_829_sniper_locked_40_59.jpg"
    if not f_settled.exists():
        return
    arr_s = _load_u8(f_settled)
    taps: List[Tuple[float, float]] = []

    class _SettledDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock")
            self.screen_width, self.screen_height = 1920, 1080

        def capture_frame(self) -> Optional[np.ndarray]:
            return arr_s

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            taps.append((round(rx, 4), round(ry, 4)))
            return (True, self.norm_to_px(rx, ry))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
            return (True, self.norm_to_px(rx, ry))

    farmer = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_SettledDriver())
    farmer._sleep = lambda _s: True  # type: ignore[method-assign]
    farmer._match_team = "red"
    # Simulate pre-cast mid-pan HP lock +0.065 (125px) right of settled enemy (~0.385)
    farmer._locate_enemy_on_frames = lambda _fs, _et: ((0.455, 0.593), (0.450, 0.590), "敌方血条(3.90)")  # type: ignore[method-assign]
    _, det_s = farmer._analyze_battle_frame(arr_s)
    assert farmer._execute_sniper_turn(arr_s, det_s, already_active=True) is True
    assert farmer.stats.last_target_norm is not None
    assert 0.370 <= farmer.stats.last_target_norm[0] <= 0.405


def test_orchestrator_claims_second_signin_when_respect_daily_quota_is_unchecked(tmp_path: Path):
    # Case A: Fresh run (0 matches, signin=0) with respect_daily_quota=False & manual_max_matches=20
    # Must claim Stage-1 at login -> farm 15 -> return to city -> claim Stage-2 -> re-enter room -> farm remaining 5!
    reg = ServerRegistry(path=tmp_path / "state_a.json")
    vault = AccountVault(path=tmp_path / "vault_a.json")
    acc = vault.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="100001", password="pw")
    vault.save()

    events_a: List[str] = []

    class _ManualDualSignBackend:
        def ensure_emulator(self, idx: int) -> bool:
            return True

        def login_account(self, srv, account, pwd: str) -> bool:
            events_a.append("login")
            return True

        def run_signin(self, srv, stage_label: str) -> bool:
            events_a.append(f"signin:{stage_label}")
            return True

        def check_loadout(self, srv) -> bool:
            events_a.append("loadout")
            return True

        def enter_arena_room(self, srv) -> bool:
            events_a.append("enter_room")
            return True

        def farm_matches(self, srv, target: int, on_one_match_done) -> Tuple[str, int]:
            events_a.append(f"farm:{target}")
            run_n = target if target > 0 else 3
            for _ in range(run_n):
                on_one_match_done()
            return ("DONE", run_n)

        def return_to_city(self, srv) -> bool:
            events_a.append("return_city")
            return True

        def finish_cleanup(self, idx: int, pkg: str, action: str) -> None:
            events_a.append(f"cleanup:{action}")

    cfg_a = AutomationPipelineConfig(
        auto_boot_emulator=False,
        auto_launch_and_login=True,
        auto_daily_signin=True,
        verify_and_equip_loadout=True,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        respect_daily_quota=False,
        manual_max_matches=20,
    )
    job = AutomationJob(emulator_index=0, server_id=BUILTIN_SERVER_QSEVEN, account_id=acc.account_id)
    orch_a = TaskOrchestrator(registry=reg, vault=vault, pipeline_config=cfg_a, test_hooks=_ManualDualSignBackend())
    assert orch_a.run_jobs_sync([job]) is True
    assert events_a == [
        "login",
        "signin:登录首次签到",
        "loadout",
        "enter_room",
        "farm:15",
        "return_city",
        "signin:满8局二次签到",
        "enter_room",
        "farm:5",
    ]
    assert vault.completed_today(BUILTIN_SERVER_QSEVEN, "100001") == 20
    assert vault.signin_stage_today(BUILTIN_SERVER_QSEVEN, "100001") == 2

    # Case B: Resuming mid-day at 18 matches with signin_stage=1 (exact 2026-12-26 live user state!)
    # and manual_max_matches=0 (infinite): must immediately claim pending Stage-2 sign-in before entering room!
    vault_b = AccountVault(path=tmp_path / "vault_b.json")
    acc_b = vault_b.add_or_update_account(server_id=BUILTIN_SERVER_QSEVEN, username="100001", password="pw")
    vault_b.record_match_completed(BUILTIN_SERVER_QSEVEN, "100001", count=18)
    vault_b.record_signin_stage(BUILTIN_SERVER_QSEVEN, "100001", stage=1)
    vault_b.save()

    events_b: List[str] = []

    class _ResumeBackend(_ManualDualSignBackend):
        def login_account(self, srv, account, pwd: str) -> bool:
            events_b.append("login")
            return True

        def run_signin(self, srv, stage_label: str) -> bool:
            events_b.append(f"signin:{stage_label}")
            return True

        def check_loadout(self, srv) -> bool:
            events_b.append("loadout")
            return True

        def enter_arena_room(self, srv) -> bool:
            events_b.append("enter_room")
            return True

        def farm_matches(self, srv, target: int, on_one_match_done) -> Tuple[str, int]:
            events_b.append(f"farm:{target}")
            on_one_match_done()
            return ("DONE", 1)

    cfg_b = AutomationPipelineConfig(
        auto_boot_emulator=False,
        auto_launch_and_login=True,
        auto_daily_signin=True,
        verify_and_equip_loadout=True,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        respect_daily_quota=False,
        manual_max_matches=0,
    )
    orch_b = TaskOrchestrator(registry=reg, vault=vault_b, pipeline_config=cfg_b, test_hooks=_ResumeBackend())
    assert orch_b.run_jobs_sync([AutomationJob(0, BUILTIN_SERVER_QSEVEN, acc_b.account_id)]) is True
    assert events_b[0:3] == ["login", "signin:满8局二次签到", "loadout"]
    assert events_b[3:] == ["enter_room", "farm:0"]
    assert vault_b.signin_stage_today(BUILTIN_SERVER_QSEVEN, "100001") == 2


def test_server_registry_migrates_legacy_phase1_return_city_coord(tmp_path: Path):
    st_path = tmp_path / "automation_state.json"
    reg0 = ServerRegistry(path=st_path)
    q7 = reg0.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None
    q7.nav_layout.dock_return_city_xy = (0.943, 0.946)
    reg0.save()

    reloaded = ServerRegistry.load(st_path)
    q7_new = reloaded.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7_new is not None
    assert q7_new.nav_layout.dock_return_city_xy == (0.941, 0.940)


def test_loadout_inspector_azure_star_expired_with_decoy_costumes_and_disk_log(tmp_path: Path, monkeypatch):
    """Regression test for live 16:30 exception after 15+ matches when `蔚蓝之星` is consumed:
    tapping a non-Azure-Star costume candidate and dismissing its tooltip MUST NOT evaluate
    `bool(np.ndarray)` (`ValueError: The truth value of an array...`), and `AutoFarmPanel`
    must persist execution logs to `auto_farm.log` on disk.
    """
    from PySide6.QtWidgets import QApplication
    from tnt_calc.loadout_inspector import BAG_GRID_COLS, BAG_GRID_ROWS, LoadoutInspector, load_template_rgb
    from tnt_calc.profiles import AppConfig
    from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)

    hdr_bag = load_template_rgb("assets/templates/common/hdr_my_bag.png")
    azure_icon = load_template_rgb("assets/templates/common/slot_azure_star_inner.png")
    title_monocle = load_template_rgb("assets/templates/common/title_monocle.png")
    assert hdr_bag is not None and azure_icon is not None and title_monocle is not None

    def _paste(canvas: np.ndarray, tpl: np.ndarray, rx: float, ry: float) -> None:
        H, W, _ = canvas.shape
        th, tw, _ = tpl.shape
        x1 = max(0, min(W - tw, int(round(rx * W - tw * 0.5))))
        y1 = max(0, min(H - th, int(round(ry * H - th * 0.5))))
        canvas[y1 : y1 + th, x1 : x1 + tw] = tpl

    class _ExpiredAzureDriver:
        def __init__(self) -> None:
            self.bag_open = True
            self.tooltip_open = False

        def capture_frame(self) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 16, dtype=np.uint8)
            if not self.bag_open:
                return canvas
            _paste(canvas, hdr_bag, 0.212, 0.071)
            # Decoy costume cell in grid visually similar to azure_icon, but tooltip title is NOT 蔚蓝之星!
            _paste(canvas, azure_icon, BAG_GRID_COLS[0], BAG_GRID_ROWS[0])
            if self.tooltip_open:
                _paste(canvas, title_monocle, 0.600, 0.249)
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            if abs(rx - 0.816) < 0.03 and abs(ry - 0.071) < 0.03:
                self.bag_open = False
                self.tooltip_open = False
            elif abs(rx - 0.350) < 0.06 and abs(ry - 0.072) < 0.03:
                self.tooltip_open = False
            elif abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                self.tooltip_open = True
            return (True, (int(rx * 1920), int(ry * 1080)))

    reg = ServerRegistry(path=tmp_path / "state.json")
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None
    # Isolate azure_star rule
    for r in q7.required_equipments:
        r.enabled = r.key == "azure_star"

    drv = _ExpiredAzureDriver()
    insp = LoadoutInspector(driver=drv, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    rep = insp.inspect_and_equip_all()
    assert len(rep.results) == 1
    assert rep.results[0].key == "azure_star"
    assert rep.results[0].satisfied is False
    assert rep.results[0].action_taken == "missing_in_bag"
    assert drv.bag_open is False

    # Verify AutoFarmPanel persists rolling log lines to disk
    vault = AccountVault(path=tmp_path / "vault.json")
    panel = AutoFarmPanel(AppConfig(), registry=reg, vault=vault)
    panel._debug_dir = tmp_path / "auto_farm_logs"
    panel._append_log("[16:30:50] 测试日志自动落盘持久化")
    log_file = panel._debug_dir / "auto_farm.log"
    assert log_file.is_file()
    assert "测试日志自动落盘持久化" in log_file.read_text(encoding="utf-8")
    panel.close()
    app.processEvents()


def test_pass_button_resists_character_left_occlusion_and_pet_toast_bottom_occlusion():
    """Regression test for 2026-12-26 Match-19 freeze on Paper-Airplane map & pet-toast banner:
    - When our character/HP bar/paper-airplane overlaps the left side of PASS, `detect_pass_button` must return True.
    - When `宠物已出战` toast overlaps the bottom edge of PASS (`scr_000023_shot_launch.jpg`), it must return True.
    - Enemy-turn frames without PASS (`scr_000205_shot_launch.jpg`) must remain strictly False.
    """
    from tnt_calc.vision import PASS_ROI, detect_pass_button

    # 1. Real pet-banner bottom occlusion (`scr_000023_shot_launch.jpg`)
    f_pet = (LOCAL_BATTLE_LOGS / "sessions/session_20261225_135415_624/screens/scr_000023_shot_launch.jpg")
    if f_pet.exists():
        arr_pet = _load_u8(f_pet)
        H, W, _ = arr_pet.shape
        pr_pet = arr_pet[
            int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
            int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
        ].astype(np.float32) / 255.0
        assert detect_pass_button(pr_pet) is True

    # 2. Left-side character/HP-bar/paper-airplane occlusion over real 1920x1080 PASS button (Match 19 reproduction)
    f_base = AF_DIR / "20261226_173842_044_sniper_locked_80_20.jpg"
    if f_base.exists():
        arr_occ = _load_u8(f_base).copy()
        H, W, _ = arr_occ.shape
        # Paint character paper-airplane wing + segmented blue HP bar + green stamina bar across left 36% of PASS pill
        arr_occ[int(H * 0.215) : int(H * 0.295), int(W * 0.440) : int(W * 0.486)] = (232, 238, 245)
        arr_occ[int(H * 0.242) : int(H * 0.256), int(W * 0.446) : int(W * 0.488)] = (25, 135, 225)
        arr_occ[int(H * 0.256) : int(H * 0.264), int(W * 0.446) : int(W * 0.488)] = (35, 185, 75)
        pr_occ = arr_occ[
            int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
            int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
        ].astype(np.float32) / 255.0
        assert detect_pass_button(pr_occ) is True

    # 3. Real enemy-turn frame without PASS must NEVER trigger a false positive
    f_enemy = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens/scr_000205_shot_launch.jpg")
    if f_enemy.exists():
        arr_en = _load_u8(f_enemy)
        H, W, _ = arr_en.shape
        pr_en = arr_en[
            int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
            int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
        ].astype(np.float32) / 255.0
        assert detect_pass_button(pr_en) is False


def test_autofarmer_acts_when_pass_fully_occluded_on_own_turn_and_never_double_counts_card_flip():
    """End-to-end state-machine regression for:
    1. Complete 100% PASS occlusion on our turn (active orange countdown + BattleInfo rows[0] == our team):
       must STILL recognize our turn, avoid aborting mid-sniper-turn, and fire!
    2. Post-match `card_flip` / settlement frames whose uncovered map border momentarily classifies as
       `SCENE_BATTLE` (without PASS/countdown/BattleInfo): must NOT trigger a phantom `进入第 X 局战斗`
       or double-count `matches_completed` before returning to the room!
    """
    sdir = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    if not sdir.exists():
        pytest.skip("Recorded session fixtures not present")

    f_room = _load_u8(sdir / "scr_000307_room.jpg")
    f_cd_own = _load_u8(sdir / "scr_000188_key_press_1.jpg").copy()
    # Completely obliterate 100% of PASS_ROI on our own turn (countdown=13 + BattleInfo rows[0]=red still intact!)
    H, W, _ = f_cd_own.shape
    f_cd_own[int(H * 0.195) : int(H * 0.318), int(W * 0.440) : int(W * 0.560)] = (95, 195, 235)

    # Also verify `_execute_sniper_turn` Step 3b does NOT abort when post-cast panned frame has PASS occluded
    f_sniper_active = _load_u8(sdir / "scr_000164_periodic.jpg").copy()
    f_sniper_active[int(H * 0.195) : int(H * 0.318), int(W * 0.440) : int(W * 0.560)] = (95, 195, 235)

    # Post-match flipped-card bleed frame: looks like battle background at top/bottom, NO PASS, NO countdown, NO BattleInfo!
    f_bleed_after_card = _load_u8(sdir / "scr_000205_shot_launch.jpg").copy()
    # Mask out top-right BattleInfo panel so it mimics post-card-flip background bleed (0 rows, 0 PASS, 0 countdown)
    f_bleed_after_card[int(H * 0.10) : int(H * 0.34), int(W * 0.80) : int(W * 0.98)] = (32, 36, 48)
    f_card = _load_u8(sdir / "scr_000288_loading.jpg")

    from tnt_calc.adb_driver import AdbDevice
    from tnt_calc.auto_farm import BTN_FIRE, BTN_START_GAME

    class _OccludedAndCardBleedDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock-5554")
            self.screen_width, self.screen_height = W, H
            self.stage = "room_1"
            self.actions: List[Tuple[str, float, float]] = []
            self.ticks = 0

        def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
            return AdbDevice(serial="mock-5554", state="device", model="LDPlayer", width=W, height=H)

        def capture_frame(self) -> Optional[np.ndarray]:
            self.ticks += 1
            if self.stage == "room_1":
                return f_room
            if self.stage == "battle_occluded_pass":
                return f_cd_own
            if self.stage == "card_settle":
                # 6 frames of card_flip -> exits battle (matches_completed becomes 1), then 4 frames of background bleed,
                # then returns to room_2! Must NOT count a phantom 2nd match during the bleed frames!
                if self.ticks <= 8:
                    return f_card
                if self.ticks <= 13:
                    return f_bleed_after_card
                self.stage = "room_2"
                return f_room
            return f_room

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.actions.append(("tap", round(rx, 3), round(ry, 3)))
            if self.stage == "room_1" and abs(rx - BTN_START_GAME[0]) < 0.05:
                self.stage = "battle_occluded_pass"
            elif self.stage == "room_2" and abs(rx - BTN_START_GAME[0]) < 0.05:
                # If phantom match wasn't double-counted, farmer will try to start Match 2 here -> stop cleanly!
                farmer.stop("verified_match_2_start")
            return (True, self.norm_to_px(rx, ry))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
            self.actions.append(("hold", round(rx, 3), round(ry, 3)))
            if self.stage == "battle_occluded_pass" and abs(rx - BTN_FIRE[0]) < 0.04:
                self.stage = "card_settle"
                self.ticks = 0
            return (True, self.norm_to_px(rx, ry))

    drv = _OccludedAndCardBleedDriver()
    farmer = SniperAutoFarmer(
        AutoFarmConfig(max_matches=2, save_debug_screens=False, fallback_team="red"),
        driver=drv,
    )
    farmer._sleep = lambda _s: not farmer._stop_event.is_set()  # type: ignore[method-assign]
    orig_arm = farmer._arm_post_shot_wait

    def _fast_arm(ref_frame: np.ndarray, *, min_wait_s: float = 2.4) -> None:
        orig_arm(ref_frame, min_wait_s=min_wait_s)
        farmer._post_shot_min_ts = 0.0

    farmer._arm_post_shot_wait = _fast_arm  # type: ignore[method-assign]

    # simulate monotonic clock advancing 1.2s per capture so SceneTracker NON_BATTLE_HOLD_S (5.0s) expires naturally
    fake_now = [100.0]
    import tnt_calc.auto_farm as af_mod
    orig_mono = af_mod.time.monotonic
    af_mod.time.monotonic = lambda: (fake_now.__setitem__(0, fake_now[0] + 1.2) or fake_now[0])
    try:
        farmer.start()
        farmer.join(timeout=5.0)
    finally:
        af_mod.time.monotonic = orig_mono

    # 1. Fired cooldown self-shot even though PASS_ROI was 100% obliterated!
    assert farmer.stats.self_shots == 1
    # 2. Completed strictly 1 match (NOT 2 phantom matches from post-card-flip bleed!), so it tapped Start Game for Match 2!
    assert farmer.stats.matches_completed == 1

    # 3. Also verify `_execute_sniper_turn` Step 3b fires when Sniper is active & countdown is active despite PASS occlusion
    sniper_holds: List[Tuple[float, float]] = []

    class _SniperOccludedDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="mock")
            self.screen_width, self.screen_height = W, H

        def capture_frame(self) -> Optional[np.ndarray]:
            return f_sniper_active

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            return (True, self.norm_to_px(rx, ry))

        def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
            sniper_holds.append((round(rx, 3), round(ry, 3)))
            return (True, self.norm_to_px(rx, ry))

    farmer2 = SniperAutoFarmer(AutoFarmConfig(save_debug_screens=False), driver=_SniperOccludedDriver())
    farmer2._sleep = lambda _s: True  # type: ignore[method-assign]
    farmer2._match_team = "red"
    farmer2._match_team_locked = True
    farmer2._match_team_confidence = 3
    _, det_act = farmer2._analyze_battle_frame(f_sniper_active)
    assert farmer2._execute_sniper_turn(f_sniper_active, det_act, already_active=True) is True
    assert farmer2.stats.sniper_shots == 1
    assert any(abs(hx - BTN_FIRE[0]) < 0.04 for hx, _ in sniper_holds)


def test_find_dock_bag_button_and_ensure_bag_open_in_waiting_room(tmp_path: Path):
    """Regression test for starting automation inside the Waiting Room (`room`):
    1. `find_dock_bag_button` must locate the classic room-dock `背包` sprite around `(0.756, 0.942)`,
       while `detect_lifecycle_screen` continues to classify the screen as `'room'` (never `'main_city'`).
    2. Even on a room frame without a matched template (or while actively matchmaking), `ensure_bag_open`
       must cancel matchmaking if active and tap `room_dock_bag_xy` `(0.755, 0.945)` instead of blindly
       tapping Main City's `(0.615, 0.938)` 4 times.
    """
    from tnt_calc.loadout_inspector import LoadoutInspector, find_dock_bag_button, load_template_rgb
    from tnt_calc.task_orchestrator import detect_lifecycle_screen

    sdir = (LOCAL_BATTLE_LOGS / "sessions/session_20261220_150954_657/screens")
    if sdir.exists() and (sdir / "scr_000307_room.jpg").exists():
        f_room_real = _load_u8(sdir / "scr_000307_room.jpg")
        assert detect_lifecycle_screen(f_room_real) == "room"
        bag_xy = find_dock_bag_button(f_room_real)
        assert bag_xy is not None, "find_dock_bag_button missed Waiting Room dock 背包 icon!"
        assert 0.72 <= bag_xy[0] <= 0.79 and 0.90 <= bag_xy[1] <= 0.98

    hdr_bag = load_template_rgb("assets/templates/common/hdr_my_bag.png")
    assert hdr_bag is not None

    # Synthetic Waiting Room frame (has orange Start Game button at bottom-right, NO dock template pasted)
    class _RoomOnlyBagDriver:
        def __init__(self) -> None:
            self.bag_open = False
            self.taps: List[Tuple[float, float]] = []

        def capture_frame(self) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            if self.bag_open:
                th, tw, _ = hdr_bag.shape
                x1 = int(round(0.212 * 1920 - tw * 0.5))
                y1 = int(round(0.071 * 1080 - th * 0.5))
                canvas[y1 : y1 + th, x1 : x1 + tw] = hdr_bag
            else:
                # Orange Start Game button in room ROI (x=0.84..0.95, y=0.58..0.76)
                canvas[int(1080 * 0.62) : int(1080 * 0.72), int(1920 * 0.86) : int(1920 * 0.93)] = (230, 105, 25)
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 3), round(ry, 3)))
            # Only opens bag at Waiting Room dock coord (~0.755, 0.945), NOT Main City (0.615, 0.938)!
            if abs(rx - 0.755) <= 0.03 and abs(ry - 0.945) <= 0.035:
                self.bag_open = True
            return (True, (int(rx * 1920), int(ry * 1080)))

    reg = ServerRegistry(path=tmp_path / "state_room.json")
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None
    drv = _RoomOnlyBagDriver()
    insp = LoadoutInspector(driver=drv, manifest=q7, step_delay_s=0.01)  # type: ignore[arg-type]
    opened = insp.ensure_bag_open()
    assert opened is not None and drv.bag_open is True
    assert any(abs(tx - 0.755) <= 0.03 for tx, _ in drv.taps)


def test_orchestrator_never_reports_missing_equipment_when_bag_failed_to_open(tmp_path: Path):
    """If `我的背包` could not be opened (`rep.bag_opened is False`), TaskOrchestrator MUST log
    that opening the bag failed rather than falsely claiming `部分装备未找齐（禁忌血杯...）`!
    """
    reg = ServerRegistry(path=tmp_path / "state_log.json")
    vault = AccountVault(path=tmp_path / "vault_log.json")
    logs: List[str] = []

    class _UnopenableBagDriver(AdbDriver):
        def __init__(self) -> None:
            super().__init__(adb_path="mock", serial="emulator-5554")
            self.screen_width, self.screen_height = 1920, 1080

        def get_top_package(self) -> str:
            return "com.qsevenstar.game.u50"

        def capture_frame(self) -> Optional[np.ndarray]:
            # Waiting room frame where bag never opens
            canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            canvas[int(1080 * 0.62) : int(1080 * 0.72), int(1920 * 0.86) : int(1920 * 0.93)] = (230, 105, 25)
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            return (True, self.norm_to_px(rx, ry))

    cfg = AutomationPipelineConfig(
        auto_boot_emulator=False,
        auto_launch_and_login=False,
        auto_daily_signin=False,
        verify_and_equip_loadout=True,
        stop_if_loadout_missing=False,
        auto_enter_hall_create_room=False,
        run_sniper_farm=True,
        respect_daily_quota=False,
        manual_max_matches=1,
    )
    orch = TaskOrchestrator(
        registry=reg,
        vault=vault,
        pipeline_config=cfg,
        on_log=logs.append,
    )
    fake_drv = _UnopenableBagDriver()
    import tnt_calc.loadout_inspector as li_mod
    import tnt_calc.task_orchestrator as to_mod

    orig_init = li_mod.LoadoutInspector.__init__

    def _fast_li_init(self, *args, **kwargs):
        kwargs["step_delay_s"] = 0.01
        orig_init(self, *args, **kwargs)

    orig_emu_get = to_mod.EmulatorManager.get_instance
    orig_emu_bind = to_mod.EmulatorManager.bind_driver_for_instance
    orig_scan = reg.scan_emulator_instance
    orig_run_sniper = orch._run_sniper_session

    li_mod.LoadoutInspector.__init__ = _fast_li_init  # type: ignore[method-assign]
    to_mod.EmulatorManager.get_instance = lambda self, idx: object()  # type: ignore[method-assign]
    to_mod.EmulatorManager.bind_driver_for_instance = lambda self, inst: fake_drv  # type: ignore[method-assign]
    reg.scan_emulator_instance = lambda d, k: ([], [])  # type: ignore[method-assign]
    orch._run_sniper_session = lambda *a, **kw: "DONE"  # type: ignore[method-assign]
    try:
        assert orch.run_jobs_sync([AutomationJob(0, BUILTIN_SERVER_QSEVEN, "")]) is True
    finally:
        li_mod.LoadoutInspector.__init__ = orig_init  # type: ignore[method-assign]
        to_mod.EmulatorManager.get_instance = orig_emu_get  # type: ignore[method-assign]
        to_mod.EmulatorManager.bind_driver_for_instance = orig_emu_bind  # type: ignore[method-assign]
        reg.scan_emulator_instance = orig_scan  # type: ignore[method-assign]
        orch._run_sniper_session = orig_run_sniper  # type: ignore[method-assign]

    joined = "\n".join(logs)
    assert "部分装备未找齐" not in joined, f"Falsely logged missing equipment when bag never opened:\n{joined}"
    assert "未能打开【我的背包】" in joined



