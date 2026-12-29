# -*- coding: utf-8 -*-
"""Unit tests for pre-battle bag/loadout visual inspector and full-lifecycle task orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest
from PySide6.QtGui import QImage

from tnt_calc.account_vault import AccountVault
from tnt_calc.loadout_inspector import (
    BAG_GRID_COLS,
    BAG_GRID_ROWS,
    LoadoutInspector,
    detect_login_or_splash_screen,
    load_template_rgb,
    match_template_ncc,
)
from tnt_calc.server_registry import (
    BUILTIN_SERVER_NOT_TNT,
    BUILTIN_SERVER_QSEVEN,
    ServerRegistry,
)
from tnt_calc.task_orchestrator import (
    AutomationJob,
    AutomationPipelineConfig,
    TaskOrchestrator,
    detect_lifecycle_screen,
)


def _paste_template(canvas: np.ndarray, tpl: np.ndarray, rx_center: float, ry_center: float) -> None:
    H, W, _ = canvas.shape
    th, tw, _ = tpl.shape
    x1 = max(0, min(W - tw, int(round(rx_center * W - tw * 0.5))))
    y1 = max(0, min(H - th, int(round(ry_center * H - th * 0.5))))
    canvas[y1 : y1 + th, x1 : x1 + tw] = tpl


# =============================================================================
# 1. Resolution-Adaptive Pure-NumPy NCC Template Matcher & Screen Classifiers
# =============================================================================


def test_match_template_ncc_finds_bundled_templates_at_1080p_and_900p():
    chalice = load_template_rgb("assets/templates/common/slot_chalice_inner.png")
    handheld = load_template_rgb("assets/templates/common/glyph_weapon_handheld.png")
    monocle = load_template_rgb("assets/templates/common/title_monocle.png")
    azure = load_template_rgb("assets/templates/common/title_azure_star.png")
    assert chalice is not None and handheld is not None and monocle is not None and azure is not None

    # Test on 1920x1080 synthetic bag canvas
    frame_1080 = np.full((1080, 1920, 3), 18, dtype=np.uint8)
    _paste_template(frame_1080, chalice, 0.194, 0.695)
    _paste_template(frame_1080, handheld, 0.398, 0.378)

    hit_c = match_template_ncc(frame_1080, chalice, roi_norm=(0.15, 0.63, 0.24, 0.76))
    assert hit_c is not None
    assert hit_c[2] >= 0.92
    assert abs(hit_c[0] - 0.194) < 0.015 and abs(hit_c[1] - 0.695) < 0.015

    # Scale whole 1920x1080 frame down to 1600x900 and ensure resolution-adaptive NCC still locks >0.88!
    qi = QImage(frame_1080.data, 1920, 1080, 1920 * 3, QImage.Format.Format_RGB888)
    qi_900 = qi.scaled(1600, 900).convertToFormat(QImage.Format.Format_RGB888)
    bpl = qi_900.bytesPerLine()
    frame_900 = np.frombuffer(qi_900.constBits(), dtype=np.uint8).reshape(900, bpl)[:, : 1600 * 3].reshape(900, 1600, 3).copy()

    hit_900 = match_template_ncc(frame_900, handheld, roi_norm=(0.30, 0.30, 0.52, 0.45))
    assert hit_900 is not None
    assert hit_900[2] >= 0.85


def test_detect_login_and_lifecycle_screens_for_both_servers():
    # 1. Q7-style dark login card with golden login button at (0.356..0.644, 0.642..0.712)
    q7_login = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    q7_login[int(1080 * 0.32) : int(1080 * 0.91), int(1920 * 0.325) : int(1920 * 0.675)] = (7, 16, 26)
    q7_login[int(1080 * 0.644) : int(1080 * 0.710), int(1920 * 0.358) : int(1920 * 0.642)] = (206, 167, 105)
    assert detect_login_or_splash_screen(q7_login) == "login_form"
    assert detect_lifecycle_screen(q7_login) == "login_form"

    # 2. Not-TNT-style blue login card with bright lime-green login button + light input boxes
    orig_login = np.full((1080, 1920, 3), 55, dtype=np.uint8)
    orig_login[int(1080 * 0.470) : int(1080 * 0.538), int(1920 * 0.358) : int(1920 * 0.642)] = (195, 212, 232)
    orig_login[int(1080 * 0.556) : int(1080 * 0.625), int(1920 * 0.358) : int(1920 * 0.642)] = (195, 212, 232)
    orig_login[int(1080 * 0.643) : int(1080 * 0.710), int(1920 * 0.358) : int(1920 * 0.642)] = (138, 198, 38)
    assert detect_login_or_splash_screen(orig_login) == "login_form"
    assert detect_lifecycle_screen(orig_login) == "login_form"

    # 3. Bag open screen
    bag_screen = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    hdr_bag = load_template_rgb("assets/templates/common/hdr_my_bag.png")
    assert hdr_bag is not None
    _paste_template(bag_screen, hdr_bag, 0.212, 0.071)
    assert detect_lifecycle_screen(bag_screen) == "bag_open"

    # 4. Create-room dialog
    create_dlg = np.full((1080, 1920, 3), 22, dtype=np.uint8)
    hdr_cdlg = load_template_rgb("assets/templates/common/hdr_create_room_dlg.png")
    assert hdr_cdlg is not None
    _paste_template(create_dlg, hdr_cdlg, 0.377, 0.332)
    assert detect_lifecycle_screen(create_dlg) == "create_room_dialog"


# =============================================================================
# 2. LoadoutInspector Auto-Equip Flow (Missing Item -> Switch Tab -> Tap -> Equip)
# =============================================================================


class _SimulatedBagDriver:
    """Deterministic fake ADB driver simulating `我的背包` equip interactions for unit testing."""

    def __init__(self) -> None:
        self.serial = "emulator-5554"
        self.screen_width = 1920
        self.screen_height = 1080
        self.last_error = ""

        self.bag_open = False
        self.active_tab = "all"
        self.equipped_chalice = False   # starts unequipped -> must auto-equip from 宝物 tab!
        self.equipped_handheld = False  # starts unequipped -> must auto-equip from 武器 tab!
        self.equipped_monocle = True    # already equipped!
        self.equipped_azure = False     # starts unequipped -> must auto-equip from 装扮 tab!
        self.open_tooltip: Optional[str] = None
        self.taps: List[Tuple[float, float]] = []

        self._hdr_bag = load_template_rgb("assets/templates/common/hdr_my_bag.png")
        self._dock_bag = load_template_rgb("assets/templates/common/dock_bag_btn.png")
        self._chalice = load_template_rgb("assets/templates/common/slot_chalice_inner.png")
        self._monocle = load_template_rgb("assets/templates/common/slot_monocle_inner.png")
        self._azure_icon = load_template_rgb("assets/templates/common/slot_azure_star_inner.png")
        self._handheld = load_template_rgb("assets/templates/common/glyph_weapon_handheld.png")
        self._title_monocle = load_template_rgb("assets/templates/common/title_monocle.png")
        self._title_azure = load_template_rgb("assets/templates/common/title_azure_star.png")
        self._btn_equip = load_template_rgb("assets/templates/common/btn_tooltip_equip.png")

    def capture_frame(self) -> np.ndarray:
        canvas = np.full((1080, 1920, 3), 16, dtype=np.uint8)
        if not self.bag_open:
            _paste_template(canvas, self._dock_bag, 0.615, 0.942)
            return canvas

        _paste_template(canvas, self._hdr_bag, 0.212, 0.071)
        if self.equipped_chalice:
            _paste_template(canvas, self._chalice, 0.194, 0.703)
        if self.equipped_monocle:
            _paste_template(canvas, self._monocle, 0.431, 0.377)
        if self.equipped_azure:
            _paste_template(canvas, self._azure_icon, 0.431, 0.273)
        if self.equipped_handheld:
            # Non-empty weapon box
            canvas[int(1080 * 0.66) : int(1080 * 0.73), int(1920 * 0.29) : int(1920 * 0.33)] = (180, 60, 160)

        # Render active tab items in 6x6 grid
        if self.active_tab == "talisman" and not self.equipped_chalice:
            _paste_template(canvas, self._chalice, BAG_GRID_COLS[3], BAG_GRID_ROWS[2])
        elif self.active_tab == "weapon":
            # Cell (0, 0) is throwing bomb (non-handheld), Cell (0, 1) is handheld gun!
            canvas[int(1080 * 0.24) : int(1080 * 0.29), int(1920 * 0.49) : int(1920 * 0.53)] = (90, 90, 95)
            canvas[int(1080 * 0.24) : int(1080 * 0.29), int(1920 * 0.55) : int(1920 * 0.59)] = (190, 70, 150)
        elif self.active_tab == "costume":
            if not self.equipped_azure:
                _paste_template(canvas, self._azure_icon, BAG_GRID_COLS[4], BAG_GRID_ROWS[0])

        # Render tooltip if open
        if self.open_tooltip == "equipped_weapon_handheld":
            _paste_template(canvas, self._handheld, 0.398, 0.378)
        elif self.open_tooltip == "bag_weapon_handheld":
            _paste_template(canvas, self._handheld, 0.450, 0.378)
            _paste_template(canvas, self._btn_equip, 0.450, 0.580)
        elif self.open_tooltip == "bag_chalice":
            _paste_template(canvas, self._btn_equip, 0.550, 0.560)
        elif self.open_tooltip == "equipped_azure":
            _paste_template(canvas, self._title_azure, 0.500, 0.249)
        elif self.open_tooltip == "bag_azure":
            _paste_template(canvas, self._title_azure, 0.600, 0.249)
            _paste_template(canvas, self._btn_equip, 0.600, 0.553)
        return canvas

    def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
        self.taps.append((round(rx, 3), round(ry, 3)))
        if not self.bag_open:
            if abs(rx - 0.615) < 0.05 and ry > 0.88:
                self.bag_open = True
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Close bag X
        if abs(rx - 0.816) < 0.03 and abs(ry - 0.071) < 0.03:
            self.bag_open = False
            self.open_tooltip = None
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Safe dismiss header
        if abs(rx - 0.350) < 0.06 and abs(ry - 0.072) < 0.03:
            self.open_tooltip = None
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Equip buttons inside open tooltip
        if self.open_tooltip == "bag_chalice" and abs(rx - 0.550) < 0.05 and abs(ry - 0.560) < 0.04:
            self.equipped_chalice = True
            self.open_tooltip = None
            return (True, (int(rx * 1920), int(ry * 1080)))
        if self.open_tooltip == "bag_weapon_handheld" and abs(rx - 0.450) < 0.05 and abs(ry - 0.580) < 0.04:
            self.equipped_handheld = True
            self.open_tooltip = None
            return (True, (int(rx * 1920), int(ry * 1080)))
        if self.open_tooltip == "bag_azure" and abs(rx - 0.600) < 0.05 and abs(ry - 0.553) < 0.04:
            self.equipped_azure = True
            self.open_tooltip = None
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Category tabs
        if abs(ry - 0.130) < 0.03:
            self.open_tooltip = None
            if abs(rx - 0.571) < 0.025:
                self.active_tab = "weapon"
            elif abs(rx - 0.624) < 0.025:
                self.active_tab = "talisman"
            elif abs(rx - 0.676) < 0.025:
                self.active_tab = "costume"
            elif abs(rx - 0.518) < 0.025:
                self.active_tab = "all"
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Paper-doll slots
        if abs(rx - 0.312) < 0.03 and abs(ry - 0.695) < 0.04:
            self.open_tooltip = "equipped_weapon_handheld" if self.equipped_handheld else None
            return (True, (int(rx * 1920), int(ry * 1080)))
        if abs(rx - 0.431) < 0.03 and abs(ry - 0.273) < 0.04:
            self.open_tooltip = "equipped_azure" if self.equipped_azure else None
            return (True, (int(rx * 1920), int(ry * 1080)))

        # Bag grid cells
        if self.active_tab == "talisman" and abs(rx - BAG_GRID_COLS[3]) < 0.03 and abs(ry - BAG_GRID_ROWS[2]) < 0.04:
            self.open_tooltip = "bag_chalice"
        elif self.active_tab == "weapon":
            if abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                self.open_tooltip = "bag_weapon_throwing"
            elif abs(rx - BAG_GRID_COLS[1]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                self.open_tooltip = "bag_weapon_handheld"
        elif self.active_tab == "costume" and abs(rx - BAG_GRID_COLS[4]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
            self.open_tooltip = "bag_azure"
        return (True, (int(rx * 1920), int(ry * 1080)))


def test_loadout_inspector_equips_missing_q7_items_and_closes_bag():
    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    sim_drv = _SimulatedBagDriver()
    logs: List[str] = []
    inspector = LoadoutInspector(
        driver=sim_drv,  # type: ignore[arg-type]
        manifest=q7,
        on_log=logs.append,
        step_delay_s=0.01,
    )
    report = inspector.inspect_and_equip_all()

    assert report.all_satisfied is True
    assert sim_drv.equipped_chalice is True
    assert sim_drv.equipped_handheld is True
    assert sim_drv.equipped_monocle is True
    assert sim_drv.equipped_azure is True
    assert sim_drv.bag_open is False  # Cleanly closed bag when done!


def test_loadout_inspector_handles_col1_comparison_tooltip_lower_rows_and_page2():
    """Regression test for live 11:09 bug where `探索镜片` was in Row 1 Col 1 while another eyewear
    item was equipped, pushing the comparison tooltip title to `x=0.0312` (clipped by old `x1=0.04`!),
    plus lower-row tooltips (`y > 0.32`) and multi-page `装扮`/`武器` pagination!
    """
    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    class _EdgeCaseBagDriver(_SimulatedBagDriver):
        def __init__(self) -> None:
            super().__init__()
            self.equipped_chalice = True
            self.equipped_handheld = False   # wearing non-handheld throwing weapon; handheld is on Page 2 Col 1!
            self.equipped_monocle = False    # wearing +7 sunglasses; monocle is on Page 1 Row 1 Col 1!
            self.equipped_azure = False      # wearing permanent face; azure star is on Page 2 Row 5 Col 1!
            self.page = 1

        def capture_frame(self) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 16, dtype=np.uint8)
            if not self.bag_open:
                _paste_template(canvas, self._dock_bag, 0.615, 0.942)
                return canvas

            _paste_template(canvas, self._hdr_bag, 0.212, 0.071)
            _paste_template(canvas, self._chalice, 0.194, 0.703)
            # Equipped slots (non-handheld weapon, +7 sunglasses in eyewear, permanent face in face)
            canvas[int(1080 * 0.66) : int(1080 * 0.73), int(1920 * 0.29) : int(1920 * 0.33)] = (95, 95, 110)
            if self.equipped_monocle:
                _paste_template(canvas, self._monocle, 0.431, 0.377)
            else:
                canvas[int(1080 * 0.34) : int(1080 * 0.41), int(1920 * 0.41) : int(1920 * 0.45)] = (140, 50, 170)
            if self.equipped_azure:
                _paste_template(canvas, self._azure_icon, 0.431, 0.273)
            else:
                canvas[int(1080 * 0.24) : int(1080 * 0.31), int(1920 * 0.41) : int(1920 * 0.45)] = (160, 120, 90)

            if self.active_tab == "weapon":
                if self.page == 1:
                    canvas[int(1080 * 0.24) : int(1080 * 0.29), int(1920 * 0.49) : int(1920 * 0.53)] = (85, 85, 92)
                elif self.page == 2 and not self.equipped_handheld:
                    # Row 4 Col 1 on Page 2
                    cx, cy = int(BAG_GRID_COLS[0] * 1920), int(BAG_GRID_ROWS[3] * 1080)
                    canvas[cy - 28 : cy + 28, cx - 32 : cx + 32] = (185, 72, 155)
            elif self.active_tab == "costume":
                if self.page == 1 and not self.equipped_monocle:
                    # Exact live placement: Row 1 Col 1 (`x=0.5109, y=0.2661`)
                    _paste_template(canvas, self._monocle, BAG_GRID_COLS[0], BAG_GRID_ROWS[0])
                elif self.page == 2 and not self.equipped_azure:
                    # Row 5 Col 1 on Page 2
                    _paste_template(canvas, self._azure_icon, BAG_GRID_COLS[0], BAG_GRID_ROWS[4])

            # Tooltips at EXACT double-comparison left-edge coordinates (`left x = 0.0312` -> center x = 0.0645!)
            if self.open_tooltip == "bag_monocle_col1":
                _paste_template(canvas, self._title_monocle, 0.0645, 0.234)
                _paste_template(canvas, self._btn_equip, 0.0794, 0.552)
            elif self.open_tooltip == "bag_azure_p2_r5_col1":
                # Lower-row tooltip shifted down to y=0.51 (well below old `y2=0.32`!)
                _paste_template(canvas, self._title_azure, 0.0645, 0.510)
                _paste_template(canvas, self._btn_equip, 0.0794, 0.830)
            elif self.open_tooltip == "bag_weapon_p2_r4_col1":
                _paste_template(canvas, self._handheld, 0.0750, 0.575)
                _paste_template(canvas, self._btn_equip, 0.0794, 0.855)
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            # Page navigation buttons
            if self.bag_open and abs(ry - 0.910) < 0.03:
                if abs(rx - 0.723) < 0.03:
                    self.page = min(2, self.page + 1)
                    self.open_tooltip = None
                    return (True, (int(rx * 1920), int(ry * 1080)))
                if abs(rx - 0.597) < 0.03:
                    self.page = max(1, self.page - 1)
                    self.open_tooltip = None
                    return (True, (int(rx * 1920), int(ry * 1080)))

            # Switching tab resets page to 1 (exact TNT behavior)
            if self.bag_open and abs(ry - 0.130) < 0.03:
                self.page = 1

            # Equip taps on Col-1 comparison cards
            if self.open_tooltip == "bag_monocle_col1" and abs(rx - 0.0794) < 0.04 and abs(ry - 0.552) < 0.04:
                self.equipped_monocle = True
                self.open_tooltip = None
                return (True, (int(rx * 1920), int(ry * 1080)))
            if self.open_tooltip == "bag_azure_p2_r5_col1" and abs(rx - 0.0794) < 0.04 and abs(ry - 0.830) < 0.04:
                self.equipped_azure = True
                self.open_tooltip = None
                return (True, (int(rx * 1920), int(ry * 1080)))
            if self.open_tooltip == "bag_weapon_p2_r4_col1" and abs(rx - 0.0794) < 0.04 and abs(ry - 0.855) < 0.04:
                self.equipped_handheld = True
                self.open_tooltip = None
                return (True, (int(rx * 1920), int(ry * 1080)))

            # Grid cell taps
            if self.bag_open and self.active_tab == "costume":
                if self.page == 1 and abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                    self.open_tooltip = "bag_monocle_col1"
                    return (True, (int(rx * 1920), int(ry * 1080)))
                if self.page == 2 and abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[4]) < 0.04:
                    self.open_tooltip = "bag_azure_p2_r5_col1"
                    return (True, (int(rx * 1920), int(ry * 1080)))
            if self.bag_open and self.active_tab == "weapon" and self.page == 2:
                if abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[3]) < 0.04:
                    self.open_tooltip = "bag_weapon_p2_r4_col1"
                    return (True, (int(rx * 1920), int(ry * 1080)))

            return super().tap_norm(rx, ry)

    edge_drv = _EdgeCaseBagDriver()
    logs: List[str] = []
    inspector = LoadoutInspector(
        driver=edge_drv,  # type: ignore[arg-type]
        manifest=q7,
        on_log=logs.append,
        step_delay_s=0.01,
    )
    report = inspector.inspect_and_equip_all()

    assert report.all_satisfied is True, f"Failed rules: {report.missing_labels}; logs={logs}"
    assert edge_drv.equipped_handheld is True
    assert edge_drv.equipped_monocle is True
    assert edge_drv.equipped_azure is True
    assert edge_drv.bag_open is False


def test_loadout_inspector_strips_all_six_red_box_costumes_and_non_drop_face_eyewear():
    """AFK farming (`sniper_farm`) MUST minimize character HP by stripping:
    1. All 6 red-boxed costume slots (`头部`, `上身`, `下身`, `戒指`, `翅膀`, `项链`) whenever occupied;
    2. `五官` and `面饰` whenever wearing non-drop high-HP items (replacing with `蔚蓝之星` & `探索镜片`
       if available in bag, OR leaving bare if drop items are exhausted / server doesn't use `蔚蓝之星`);
    3. While NEVER stripping bottom-row `禁忌血杯`, `手持类武器`, or `宠物`, and NEVER stripping already-worn
       `探索镜片` / `蔚蓝之星`!
    """
    from tnt_calc.loadout_inspector import (
        SLOT_BOTTOM_XY,
        SLOT_EYEWEAR_XY,
        SLOT_FACE_XY,
        SLOT_HEAD_XY,
        SLOT_NECKLACE_XY,
        SLOT_RING_XY,
        SLOT_TOP_XY,
        SLOT_WINGS_XY,
    )

    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    not_tnt = reg.get_server(BUILTIN_SERVER_NOT_TNT)
    assert q7 is not None and not_tnt is not None

    class _FullOutfitBagDriver(_SimulatedBagDriver):
        def __init__(self, *, bag_has_monocle: bool = True, bag_has_azure: bool = True) -> None:
            super().__init__()
            self.equipped_chalice = True
            self.equipped_handheld = True
            self.equipped_monocle = False
            self.equipped_azure = False
            self.bag_has_monocle = bag_has_monocle
            self.bag_has_azure = bag_has_azure
            self.pet_equipped = True
            # Full high-HP PvP outfit worn across all 8 costume slots!
            self.worn_slots = {
                "头部": "pvp_hair",
                "上身": "pvp_top",
                "下身": "pvp_bottom",
                "戒指": "pvp_ring",
                "翅膀": "pvp_wings",
                "项链": "pvp_necklace",
                "五官": "pvp_face_plus8",
                "面饰": "pvp_glasses_plus7",
            }
            self._btn_unequip = load_template_rgb("assets/templates/common/btn_tooltip_unequip.png")
            assert self._btn_unequip is not None
            self._slot_xys = {
                "头部": SLOT_HEAD_XY,
                "上身": SLOT_TOP_XY,
                "下身": SLOT_BOTTOM_XY,
                "戒指": SLOT_RING_XY,
                "翅膀": SLOT_WINGS_XY,
                "项链": SLOT_NECKLACE_XY,
                "五官": SLOT_FACE_XY,
                "面饰": SLOT_EYEWEAR_XY,
            }

        def capture_frame(self) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 16, dtype=np.uint8)
            if not self.bag_open:
                _paste_template(canvas, self._dock_bag, 0.615, 0.942)
                return canvas

            _paste_template(canvas, self._hdr_bag, 0.212, 0.071)
            _paste_template(canvas, self._chalice, 0.194, 0.703)
            # Bottom weapon & pet slots
            canvas[int(1080 * 0.66) : int(1080 * 0.73), int(1920 * 0.29) : int(1920 * 0.33)] = (180, 60, 160)
            canvas[int(1080 * 0.66) : int(1080 * 0.73), int(1920 * 0.41) : int(1920 * 0.45)] = (70, 140, 220)

            for sname, (sx, sy) in self._slot_xys.items():
                cx, cy = int(round(sx * 1920)), int(round(sy * 1080))
                item = self.worn_slots.get(sname)
                if item is None:
                    # Simulate real empty dark-navy slot with desaturated gray placeholder text (mean~40, vivid=0.0)
                    canvas[cy - 36 : cy + 36, cx - 40 : cx + 40] = (22, 34, 52)
                    canvas[cy - 10 : cy + 10, cx - 22 : cx + 22] = (92, 96, 102)
                elif item == "monocle":
                    _paste_template(canvas, self._monocle, sx, sy)
                elif item == "azure_star":
                    _paste_template(canvas, self._azure_icon, sx, sy)
                else:
                    # Vivid high-HP PvP outfit icon
                    canvas[cy - 34 : cy + 34, cx - 38 : cx + 38] = (210, 95, 45)

            if self.active_tab == "costume":
                if self.bag_has_monocle and self.worn_slots["面饰"] != "monocle":
                    _paste_template(canvas, self._monocle, BAG_GRID_COLS[0], BAG_GRID_ROWS[0])
                if self.bag_has_azure and self.worn_slots["五官"] != "azure_star":
                    _paste_template(canvas, self._azure_icon, BAG_GRID_COLS[1], BAG_GRID_ROWS[0])

            # Render open tooltip
            if self.open_tooltip == "equipped_weapon_handheld":
                _paste_template(canvas, self._handheld, 0.398, 0.378)
                _paste_template(canvas, self._btn_unequip, 0.386, 0.909)
            elif self.open_tooltip and self.open_tooltip.startswith("unequip:"):
                sname = self.open_tooltip.split(":", 1)[1]
                tip_x = 0.295 if sname in ("头部", "上身", "下身", "戒指") else 0.505
                tip_y = 0.905 if sname in ("戒指", "项链") else 0.566
                if sname == "五官" and self.worn_slots["五官"] == "azure_star":
                    _paste_template(canvas, self._title_azure, tip_x, 0.249)
                _paste_template(canvas, self._btn_unequip, tip_x, tip_y)
            elif self.open_tooltip == "bag_monocle":
                _paste_template(canvas, self._title_monocle, 0.638, 0.239)
                _paste_template(canvas, self._btn_equip, 0.646, 0.552)
            elif self.open_tooltip == "bag_azure":
                _paste_template(canvas, self._title_azure, 0.638, 0.239)
                _paste_template(canvas, self._btn_equip, 0.646, 0.552)
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            # Unequip tap on open slot tooltip
            if self.open_tooltip and self.open_tooltip.startswith("unequip:"):
                sname = self.open_tooltip.split(":", 1)[1]
                tip_x = 0.295 if sname in ("头部", "上身", "下身", "戒指") else 0.505
                tip_y = 0.905 if sname in ("戒指", "项链") else 0.566
                if abs(rx - tip_x) < 0.05 and abs(ry - tip_y) < 0.04:
                    self.worn_slots[sname] = None
                    self.open_tooltip = None
                    return (True, (int(rx * 1920), int(ry * 1080)))
            if self.open_tooltip == "bag_monocle" and abs(rx - 0.646) < 0.05 and abs(ry - 0.552) < 0.04:
                self.worn_slots["面饰"] = "monocle"
                self.equipped_monocle = True
                self.open_tooltip = None
                return (True, (int(rx * 1920), int(ry * 1080)))
            if self.open_tooltip == "bag_azure" and abs(rx - 0.646) < 0.05 and abs(ry - 0.552) < 0.04:
                self.worn_slots["五官"] = "azure_star"
                self.equipped_azure = True
                self.open_tooltip = None
                return (True, (int(rx * 1920), int(ry * 1080)))

            # Tapping any of the 8 paper-doll slots
            if self.bag_open:
                for sname, (sx, sy) in self._slot_xys.items():
                    if abs(rx - sx) < 0.03 and abs(ry - sy) < 0.04:
                        self.open_tooltip = f"unequip:{sname}" if self.worn_slots[sname] is not None else None
                        return (True, (int(rx * 1920), int(ry * 1080)))
                if self.active_tab == "costume":
                    if self.bag_has_monocle and abs(rx - BAG_GRID_COLS[0]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                        self.open_tooltip = "bag_monocle"
                        return (True, (int(rx * 1920), int(ry * 1080)))
                    if self.bag_has_azure and abs(rx - BAG_GRID_COLS[1]) < 0.03 and abs(ry - BAG_GRID_ROWS[0]) < 0.04:
                        self.open_tooltip = "bag_azure"
                        return (True, (int(rx * 1920), int(ry * 1080)))
            return super().tap_norm(rx, ry)

    # Case 1 (Q7 with monocle + azure star in bag): strip all 6 red-box slots AND equip monocle + azure star!
    drv1 = _FullOutfitBagDriver(bag_has_monocle=True, bag_has_azure=True)
    rep1 = LoadoutInspector(driver=drv1, manifest=q7, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    assert rep1.all_satisfied is True
    for s in ("头部", "上身", "下身", "戒指", "翅膀", "项链"):
        assert drv1.worn_slots[s] is None, f"Slot {s} should have been stripped!"
    assert drv1.worn_slots["面饰"] == "monocle"
    assert drv1.worn_slots["五官"] == "azure_star"
    assert drv1.equipped_chalice is True and drv1.equipped_handheld is True and drv1.pet_equipped is True
    assert set(("头部", "上身", "下身", "戒指", "翅膀", "项链")).issubset(set(rep1.stripped_slots))

    # Case 2 (Drop items sold out for today): ALL 8 slots (including 五官 & 面饰!) MUST be stripped bare!
    drv2 = _FullOutfitBagDriver(bag_has_monocle=False, bag_has_azure=False)
    rep2 = LoadoutInspector(driver=drv2, manifest=q7, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    for s in ("头部", "上身", "下身", "戒指", "翅膀", "项链", "五官", "面饰"):
        assert drv2.worn_slots[s] is None, f"Slot {s} should be stripped bare when drop item unavailable!"

    # Case 3 (Not-TNT server, no azure_star rule): strips 6 red-box slots + 五官, equips monocle in 面饰!
    drv3 = _FullOutfitBagDriver(bag_has_monocle=True, bag_has_azure=False)
    rep3 = LoadoutInspector(driver=drv3, manifest=not_tnt, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    assert rep3.all_satisfied is True
    for s in ("头部", "上身", "下身", "戒指", "翅膀", "项链", "五官"):
        assert drv3.worn_slots[s] is None
    assert drv3.worn_slots["面饰"] == "monocle"


def test_loadout_inspector_waits_for_async_bag_content_load_before_stripping_costumes():
    """Regression test for live 18:09 bug: TNT renders `我的背包` header immediately over a blank
    translucent dark-navy loading shell (`RGB≈(18, 42, 70)`, zero bright interior pixels) while
    fetching paper-doll & inventory data asynchronously. `ensure_bag_open()` MUST wait until the
    bag interior has actually populated before running `_strip_non_essential_costumes()`!
    """
    from tnt_calc.loadout_inspector import (
        SLOT_BOTTOM_XY,
        SLOT_EYEWEAR_XY,
        SLOT_FACE_XY,
        SLOT_HEAD_XY,
        SLOT_NECKLACE_XY,
        SLOT_RING_XY,
        SLOT_TOP_XY,
        SLOT_WINGS_XY,
        is_bag_content_ready,
    )

    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    class _AsyncLoadingBagDriver(_SimulatedBagDriver):
        def __init__(self) -> None:
            super().__init__()
            self.equipped_chalice = True
            self.equipped_handheld = True
            self.equipped_monocle = False
            self.equipped_azure = False
            self.blank_frames_remaining = 3  # First 3 frames after opening bag show blank loading shell!
            self.worn_slots = {
                "头部": "pvp_hair",
                "上身": "pvp_top",
                "下身": "pvp_bottom",
                "戒指": None,
                "翅膀": "pvp_wings",
                "项链": "pvp_necklace",
                "五官": "pvp_face",
                "面饰": "pvp_glasses",
            }
            self._btn_unequip = load_template_rgb("assets/templates/common/btn_tooltip_unequip.png")
            assert self._btn_unequip is not None
            self._slot_xys = {
                "头部": SLOT_HEAD_XY,
                "上身": SLOT_TOP_XY,
                "下身": SLOT_BOTTOM_XY,
                "戒指": SLOT_RING_XY,
                "翅膀": SLOT_WINGS_XY,
                "项链": SLOT_NECKLACE_XY,
                "五官": SLOT_FACE_XY,
                "面饰": SLOT_EYEWEAR_XY,
            }

        def capture_frame(self) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 16, dtype=np.uint8)
            if not self.bag_open:
                _paste_template(canvas, self._dock_bag, 0.615, 0.942)
                return canvas

            _paste_template(canvas, self._hdr_bag, 0.212, 0.071)
            if self.blank_frames_remaining > 0:
                self.blank_frames_remaining -= 1
                # Authentic Stage-1 blank dark-navy loading shell (max channel <= 76)
                canvas[int(1080 * 0.10) : int(1080 * 0.95), int(1920 * 0.15) : int(1920 * 0.85)] = (14, 42, 72)
                assert is_bag_content_ready(canvas) is False
                return canvas

            # Stage-2 loaded bag: bright cyan category tab strip + paper-doll icons
            canvas[int(1080 * 0.115) : int(1080 * 0.150), int(1920 * 0.495) : int(1920 * 0.755)] = (55, 165, 225)
            _paste_template(canvas, self._chalice, 0.194, 0.703)
            canvas[int(1080 * 0.66) : int(1080 * 0.73), int(1920 * 0.29) : int(1920 * 0.33)] = (180, 60, 160)
            for sname, (sx, sy) in self._slot_xys.items():
                cx, cy = int(round(sx * 1920)), int(round(sy * 1080))
                if self.worn_slots.get(sname) is None:
                    canvas[cy - 36 : cy + 36, cx - 40 : cx + 40] = (22, 34, 52)
                    canvas[cy - 10 : cy + 10, cx - 22 : cx + 22] = (92, 96, 102)
                else:
                    canvas[cy - 34 : cy + 34, cx - 38 : cx + 38] = (210, 95, 45)
            if self.open_tooltip == "equipped_weapon_handheld":
                _paste_template(canvas, self._handheld, 0.398, 0.378)
            elif self.open_tooltip and self.open_tooltip.startswith("unequip:"):
                sname = self.open_tooltip.split(":", 1)[1]
                tip_x = 0.295 if sname in ("头部", "上身", "下身", "戒指") else 0.505
                tip_y = 0.905 if sname in ("戒指", "项链") else 0.593
                _paste_template(canvas, self._btn_unequip, tip_x, tip_y)
            assert is_bag_content_ready(canvas) is True
            return canvas

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            if self.open_tooltip and self.open_tooltip.startswith("unequip:"):
                sname = self.open_tooltip.split(":", 1)[1]
                tip_x = 0.295 if sname in ("头部", "上身", "下身", "戒指") else 0.505
                tip_y = 0.905 if sname in ("戒指", "项链") else 0.593
                if abs(rx - tip_x) < 0.05 and abs(ry - tip_y) < 0.04:
                    self.worn_slots[sname] = None
                    self.open_tooltip = None
                    return (True, (int(rx * 1920), int(ry * 1080)))
            if self.bag_open and self.blank_frames_remaining == 0:
                for sname, (sx, sy) in self._slot_xys.items():
                    if abs(rx - sx) < 0.03 and abs(ry - sy) < 0.04:
                        self.open_tooltip = f"unequip:{sname}" if self.worn_slots[sname] is not None else None
                        return (True, (int(rx * 1920), int(ry * 1080)))
            return super().tap_norm(rx, ry)

    drv = _AsyncLoadingBagDriver()
    logs: List[str] = []
    rep = LoadoutInspector(driver=drv, manifest=q7, on_log=logs.append, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    assert rep.bag_opened is True
    for s in ("头部", "上身", "下身", "翅膀", "项链", "五官", "面饰"):
        assert drv.worn_slots[s] is None, f"Slot {s} was NOT stripped after async bag load! logs={logs}"
    assert set(("头部", "上身", "下身", "翅膀", "项链")).issubset(set(rep.stripped_slots))


# =============================================================================
# 3. TaskOrchestrator Watchdog Recovery & Daily Quota Ledger Integration
# =============================================================================


def test_task_orchestrator_recovers_from_crash_and_completes_remaining_quota(tmp_path: Path):
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    acc = vault.add_or_update_account(
        server_id=BUILTIN_SERVER_NOT_TNT,
        username="10780",
        password="SecretPassword!",
        remark="怀旧号",
    )
    # Already completed 13/15 matches today -> only 2 remaining!
    vault.record_match_completed(BUILTIN_SERVER_NOT_TNT, "10780", count=13)
    vault.save()

    events: List[str] = []

    class _FakeOrchestratorBackend:
        def __init__(self) -> None:
            self.crashed_once = False
            self.boot_calls = 0
            self.login_calls = 0
            self.loadout_calls = 0
            self.room_calls = 0
            self.quit_emu_calls = 0

        def ensure_emulator(self, idx: int) -> bool:
            self.boot_calls += 1
            events.append(f"boot:{idx}")
            return True

        def login_account(self, srv, account, pwd: str) -> bool:
            assert pwd == "SecretPassword!"
            self.login_calls += 1
            events.append(f"login:{account.username}")
            return True

        def check_loadout(self, srv) -> bool:
            self.loadout_calls += 1
            events.append(f"loadout:{srv.server_id}")
            return True

        def enter_arena_room(self, srv) -> bool:
            self.room_calls += 1
            events.append("enter_room")
            return True

        def farm_matches(self, srv, remaining: int, on_one_match_done) -> Tuple[str, int]:
            # Simulate completing 1 match, then crashing back to Android desktop!
            if not self.crashed_once:
                self.crashed_once = True
                on_one_match_done()
                events.append("crash_after_1")
                return ("CRASHED", 1)
            for _ in range(remaining):
                on_one_match_done()
            events.append(f"finished_remaining:{remaining}")
            return ("DONE", remaining)

        def finish_cleanup(self, idx: int, pkg: str, action: str) -> None:
            if action == "quit_emulator":
                self.quit_emu_calls += 1
                events.append(f"quit_emu:{idx}")

    backend = _FakeOrchestratorBackend()
    cfg = AutomationPipelineConfig(
        auto_boot_emulator=True,
        auto_launch_and_login=True,
        verify_and_equip_loadout=True,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        watchdog_auto_heal=True,
        respect_daily_quota=True,
        post_finish_action="quit_emulator",
    )
    job = AutomationJob(
        emulator_index=0,
        server_id=BUILTIN_SERVER_NOT_TNT,
        account_id=acc.account_id,
    )
    orch = TaskOrchestrator(
        registry=reg,
        vault=vault,
        pipeline_config=cfg,
        test_hooks=backend,
    )
    ok = orch.run_jobs_sync([job])

    assert ok is True
    assert backend.login_calls == 2  # Initial login + 1 automatic watchdog relogin after crash!
    assert vault.completed_today(BUILTIN_SERVER_NOT_TNT, "10780") == 15
    assert vault.remaining_matches(BUILTIN_SERVER_NOT_TNT, "10780", default_quota=15) == 0
    assert backend.quit_emu_calls == 1


def test_task_orchestrator_respects_server_daily_quota_even_without_saved_account(tmp_path: Path):
    """When `respect_daily_quota=True` and `manual_max_matches=0` (infinite), even a session with no vault account must cap at `srv.daily_match_quota` rather than falling back to 0 (infinite)."""
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")

    seen_targets: List[int] = []

    class _NoAccountBackend:
        def __init__(self) -> None:
            self.crashed_once = False

        def ensure_emulator(self, idx: int) -> bool:
            return True

        def login_account(self, srv, account, pwd: str) -> bool:
            return True

        def check_loadout(self, srv) -> bool:
            return True

        def enter_arena_room(self, srv) -> bool:
            return True

        def farm_matches(self, srv, remaining: int, on_one_match_done) -> Tuple[str, int]:
            seen_targets.append(remaining)
            assert remaining > 0  # Must NEVER pass 0 (infinite loop) when respect_daily_quota is True!
            if not self.crashed_once:
                self.crashed_once = True
                for _ in range(6):
                    on_one_match_done()
                return ("CRASHED", 6)
            for _ in range(remaining):
                on_one_match_done()
            return ("DONE", remaining)

        def finish_cleanup(self, idx: int, pkg: str, action: str) -> None:
            pass

    cfg = AutomationPipelineConfig(
        auto_boot_emulator=False,
        auto_launch_and_login=False,
        verify_and_equip_loadout=False,
        auto_enter_hall_create_room=True,
        run_sniper_farm=True,
        watchdog_auto_heal=True,
        respect_daily_quota=True,
        manual_max_matches=0,  # Infinite in combat spinbox, must be overridden by daily quota (15)!
    )
    job = AutomationJob(
        emulator_index=0,
        server_id=BUILTIN_SERVER_QSEVEN,
        account_id="",
    )
    orch = TaskOrchestrator(
        registry=reg,
        vault=vault,
        pipeline_config=cfg,
        test_hooks=_NoAccountBackend(),
    )
    assert orch.run_jobs_sync([job]) is True
    assert seen_targets == [15, 9]


def test_splash_gate_cream_gold_detection_and_no_false_room_on_blue_castle_backdrop():
    """Regression test for 2026-12-28 cold-boot bug:
    1. Q-Seven `splash_gate` dark-navy button with warm cream-gold '开始游戏' text (RGB~203,185,148)
       must reliably classify as `'splash_gate'` even without high-saturation border pixels.
    2. A dark-blue sky/castle backdrop (like Q-Seven login/splash background mid-fade when the gold
       button is temporarily hidden) that triggers `rm_blue + rm_fs` with zero room-slot structure
       (`rm_slot == 0, rm_wi == 0`) MUST NOT be classified as `'room'` by `detect_lifecycle_screen`
       or `_is_room_or_hall_dock_screen`.
    """
    from tnt_calc.loadout_inspector import _is_room_or_hall_dock_screen

    # 1. Q-Seven splash gate with dark navy button + warm cream-gold text pixels (B=148 > 120)
    splash = np.full((720, 1280, 3), 24, dtype=np.uint8)
    y1, y2 = int(720 * 0.805), int(720 * 0.935)
    x1, x2 = int(1280 * 0.415), int(1280 * 0.613)
    splash[y1:y2, x1:x2] = (14, 24, 36)
    # Warm cream-gold '开始游戏' lettering (~8% of button ROI)
    splash[int(720 * 0.855) : int(720 * 0.885), int(1280 * 0.460) : int(1280 * 0.568)] = (203, 185, 148)
    assert detect_login_or_splash_screen(splash) == "splash_gate"
    assert detect_lifecycle_screen(splash) == "splash_gate"
    assert _is_room_or_hall_dock_screen(splash) is False

    # 2. Dark-blue castle/login backdrop with login button occluded (simulating mid-fade transition)
    # Top-left blue sky (`H~210, S~0.50, V~0.42`) + vertical castle/card edges in upper half, zero room slots
    backdrop = np.full((720, 1280, 3), (38, 68, 108), dtype=np.uint8)
    backdrop[int(720 * 0.06) : int(720 * 0.52), int(1280 * 0.32) : int(1280 * 0.68)] = (14, 22, 34)
    backdrop[int(720 * 0.06) : int(720 * 0.52), int(1280 * 0.14) : int(1280 * 0.18)] = (95, 115, 140)
    backdrop[int(720 * 0.06) : int(720 * 0.52), int(1280 * 0.82) : int(1280 * 0.86)] = (95, 115, 140)
    assert detect_login_or_splash_screen(backdrop) == "none"
    assert detect_lifecycle_screen(backdrop) != "room"
    assert _is_room_or_hall_dock_screen(backdrop) is False


def test_cold_launch_login_guard_loadout_block_and_fast_room_nav_abort(tmp_path: Path):
    """End-to-end regression for 2026-12-28 unlogged-in bag-open & stuck-on-login bug:
    1. `LoadoutInspector` on `login_form` must NEVER tap bottom dock `(0.615, 0.938)` and must set
       `blocked_on_login=True`.
    2. `_navigate_to_arena_room` on `login_form` must abort immediately (in 1 capture) instead of stalling.
    3. `_launch_and_login` after a cold launch (`top_pkg != srv.package_name`) must NEVER prematurely
       succeed on a transient `'room'` screen before credentials are submitted; it must complete
       `splash_gate -> login_form -> credentials -> main_city`.
    """
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None
    acc = vault.add_or_update_account(
        server_id=BUILTIN_SERVER_QSEVEN,
        username="100001",
        password="TestPass123!",
    )

    # Build authentic Q7 splash, login_form, room, and main_city synthetic frames
    splash = np.full((720, 1280, 3), 24, dtype=np.uint8)
    splash[int(720 * 0.805) : int(720 * 0.935), int(1280 * 0.415) : int(1280 * 0.613)] = (14, 24, 36)
    splash[int(720 * 0.855) : int(720 * 0.885), int(1280 * 0.460) : int(1280 * 0.568)] = (203, 185, 148)

    login_f = np.full((720, 1280, 3), 24, dtype=np.uint8)
    login_f[int(720 * 0.32) : int(720 * 0.91), int(1280 * 0.325) : int(1280 * 0.675)] = (7, 16, 26)
    login_f[int(720 * 0.644) : int(720 * 0.710), int(1280 * 0.358) : int(1280 * 0.642)] = (206, 167, 105)

    # Explicit waiting room frame (orange Start Game button) to verify cold-launch refuses pre-login `'room'`!
    room_f = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    room_f[int(1080 * 0.62) : int(1080 * 0.72), int(1920 * 0.86) : int(1920 * 0.93)] = (230, 105, 25)
    assert detect_lifecycle_screen(room_f) == "room"

    city_f = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    dock_bag = load_template_rgb("assets/templates/common/dock_bag_btn.png")
    assert dock_bag is not None
    _paste_template(city_f, dock_bag, 0.615, 0.942)
    assert detect_lifecycle_screen(city_f) == "main_city"

    # (1) LoadoutInspector on login_form must perform ZERO taps and flag blocked_on_login
    class _LoginOnlyDriver:
        def __init__(self) -> None:
            self.taps: List[Tuple[float, float]] = []
            self.captures = 0

        def capture_frame(self) -> np.ndarray:
            self.captures += 1
            return login_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((rx, ry))
            return (True, (0, 0))

    drv_login = _LoginOnlyDriver()
    rep = LoadoutInspector(driver=drv_login, manifest=q7, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    assert rep.bag_opened is False
    assert rep.blocked_on_login is True
    assert drv_login.taps == []

    # (2) _navigate_to_arena_room on login_form must abort in 1 capture
    orch = TaskOrchestrator(registry=reg, vault=vault, pipeline_config=AutomationPipelineConfig())
    orch._sleep = lambda _s: True  # type: ignore[method-assign]
    drv_nav = _LoginOnlyDriver()
    assert orch._navigate_to_arena_room(drv_nav, q7, tag="test") is False  # type: ignore[arg-type]
    assert drv_nav.captures == 1
    assert drv_nav.taps == []

    # (3) _launch_and_login on cold launch refuses transient 'room' frame, then logs in properly
    class _ColdLaunchDriver:
        def __init__(self) -> None:
            self.last_error = ""
            self.started_pkg = False
            self.stage = "stray_room"
            self.inputs: List[str] = []
            self.taps: List[Tuple[float, float]] = []

        def get_top_package(self) -> str:
            return "com.ldmnq.launcher3" if not self.started_pkg else q7.package_name

        def start_package(self, pkg: str, comp: str = "") -> bool:
            self.started_pkg = True
            return True

        def force_stop_package(self, pkg: str) -> bool:
            return True

        def capture_frame(self) -> np.ndarray:
            if self.stage == "stray_room":
                self.stage = "splash"
                return room_f
            if self.stage == "splash":
                return splash
            if self.stage == "login":
                return login_f
            return city_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 3), round(ry, 3)))
            if self.stage == "splash":
                self.stage = "login"
            elif self.stage == "login" and len(self.inputs) == 2:
                self.stage = "city"
            return (True, (0, 0))

        def clear_and_input_text_norm(self, rx: float, ry: float, text: str, clear_count: int = 20) -> bool:
            self.inputs.append(text)
            return True

    drv_cold = _ColdLaunchDriver()
    ok = orch._launch_and_login(drv_cold, q7, acc, "TestPass123!", force_restart=False, tag="test")  # type: ignore[arg-type]
    assert ok is True
    assert drv_cold.started_pkg is True
    assert drv_cold.inputs == ["100001", "TestPass123!"]
    assert drv_cold.stage == "city"


def _make_exit_report_frame(
    width: int = 1920,
    height: int = 1080,
    btn_y0: float = 0.906,
    btn_y1: float = 0.963,
) -> np.ndarray:
    """Build a synthetic Q-Seven `TNT · 启动检查` (`ExitReportActivity`) crash report screen."""
    frame = np.full((height, width, 3), (16, 28, 44), dtype=np.uint8)
    # Top-left warm title + white crash log text lines (strictly in left half)
    frame[int(height * 0.035) : int(height * 0.062), int(width * 0.015) : int(width * 0.16)] = (220, 200, 165)
    for row_frac in (0.09, 0.14, 0.18, 0.22, 0.30, 0.42, 0.56, 0.68, 0.78):
        y = int(height * row_frac)
        frame[y : y + max(2, height // 140), int(width * 0.015) : int(width * 0.42)] = (210, 215, 225)
    # Three symmetrical neutral-gray Material buttons ([保存报告] | [复制报告] | [继续进入游戏])
    by0, by1 = int(height * btn_y0), int(height * btn_y1)
    ty0, ty1 = int(height * ((btn_y0 + btn_y1) * 0.5 - 0.008)), int(height * ((btn_y0 + btn_y1) * 0.5 + 0.008))
    for bx0, bx1 in ((0.019, 0.334), (0.342, 0.658), (0.666, 0.981)):
        frame[by0:by1, int(width * bx0) : int(width * bx1)] = (92, 92, 94)
        frame[ty0:ty1, int(width * (bx0 + 0.11)) : int(width * (bx1 - 0.11))] = (236, 236, 238)
    return frame


def test_startup_crash_report_detection_and_dpi_adaptation():
    """Verify `TNT · 启动检查` (`ExitReportActivity`) visual detection across 1080p, DPI-shifted 720p, and negative guards."""
    from tnt_calc.loadout_inspector import _is_room_or_hall_dock_screen, detect_startup_crash_report_screen

    # 1. Standard 1920x1080 layout
    f_1080 = _make_exit_report_frame(1920, 1080, btn_y0=0.906, btn_y1=0.963)
    xy_1080 = detect_startup_crash_report_screen(f_1080)
    assert xy_1080 is not None
    assert 0.80 <= xy_1080[0] <= 0.85
    assert 0.92 <= xy_1080[1] <= 0.95
    assert detect_login_or_splash_screen(f_1080) == "exit_report"
    assert detect_lifecycle_screen(f_1080) == "exit_report"
    assert _is_room_or_hall_dock_screen(f_1080) is False

    # 2. DPI-shifted 1280x720 layout (buttons shifted higher due to larger Android dp scale)
    f_dpi = _make_exit_report_frame(1280, 720, btn_y0=0.870, btn_y1=0.945)
    xy_dpi = detect_startup_crash_report_screen(f_dpi)
    assert xy_dpi is not None
    assert 0.80 <= xy_dpi[0] <= 0.85
    assert 0.895 <= xy_dpi[1] <= 0.920
    assert detect_login_or_splash_screen(f_dpi) == "exit_report"

    # 3. Negative guard: plain dark navy background without bottom 3 buttons
    navy_only = np.full((720, 1280, 3), (16, 28, 44), dtype=np.uint8)
    assert detect_startup_crash_report_screen(navy_only) is None
    assert detect_login_or_splash_screen(navy_only) == "none"

    # 4. Negative guard: single unbroken gray bar (missing the two narrow dark-navy button gaps)
    single_bar = np.full((720, 1280, 3), (16, 28, 44), dtype=np.uint8)
    single_bar[int(720 * 0.906) : int(720 * 0.963), int(1280 * 0.02) : int(1280 * 0.98)] = (92, 92, 94)
    assert detect_startup_crash_report_screen(single_bar) is None


def test_startup_crash_report_end_to_end_recovery(tmp_path: Path):
    """End-to-end regression for post-crash `TNT · 启动检查` auto-continue:
    1. `LoadoutInspector` on `exit_report` performs zero bag taps and sets `blocked_on_login=True`.
    2. `TaskOrchestrator._launch_and_login` after crash automatically taps `继续进入游戏` (~0.824, 0.935),
       then proceeds through `splash_gate -> login_form -> main_city`.
    3. `TaskOrchestrator._navigate_to_arena_room` taps `继续进入游戏` when encountering `exit_report`.
    4. `SniperAutoFarmer` taps `继续进入游戏` immediately when encountering `exit_report`.
    """
    from tnt_calc.auto_farm import AutoFarmConfig, SniperAutoFarmer

    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None
    acc = vault.add_or_update_account(
        server_id=BUILTIN_SERVER_QSEVEN,
        username="100001",
        password="TestPass123!",
    )

    exit_f = _make_exit_report_frame(1920, 1080)

    splash = np.full((720, 1280, 3), 24, dtype=np.uint8)
    splash[int(720 * 0.805) : int(720 * 0.935), int(1280 * 0.415) : int(1280 * 0.613)] = (14, 24, 36)
    splash[int(720 * 0.855) : int(720 * 0.885), int(1280 * 0.460) : int(1280 * 0.568)] = (203, 185, 148)

    login_f = np.full((720, 1280, 3), 24, dtype=np.uint8)
    login_f[int(720 * 0.32) : int(720 * 0.91), int(1280 * 0.325) : int(1280 * 0.675)] = (7, 16, 26)
    login_f[int(720 * 0.644) : int(720 * 0.710), int(1280 * 0.358) : int(1280 * 0.642)] = (206, 167, 105)

    city_f = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    dock_bag = load_template_rgb("assets/templates/common/dock_bag_btn.png")
    assert dock_bag is not None
    _paste_template(city_f, dock_bag, 0.615, 0.942)

    room_f = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    room_f[int(1080 * 0.62) : int(1080 * 0.72), int(1920 * 0.86) : int(1920 * 0.93)] = (230, 105, 25)

    # (1) LoadoutInspector never clicks dock bag on exit_report
    class _ExitOnlyDriver:
        def __init__(self) -> None:
            self.taps: List[Tuple[float, float]] = []

        def capture_frame(self) -> np.ndarray:
            return exit_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((rx, ry))
            return (True, (0, 0))

    drv_exit = _ExitOnlyDriver()
    rep = LoadoutInspector(driver=drv_exit, manifest=q7, step_delay_s=0.01).inspect_and_equip_all()  # type: ignore[arg-type]
    assert rep.bag_opened is False
    assert rep.blocked_on_login is True
    assert drv_exit.taps == []

    # (2) _launch_and_login after crash passes exit_report -> splash -> login -> main_city
    class _CrashRecoveryDriver:
        def __init__(self) -> None:
            self.last_error = ""
            self.started_pkg = False
            self.stage = "exit_report"
            self.inputs: List[str] = []
            self.taps: List[Tuple[float, float]] = []

        def get_top_package(self) -> str:
            return "com.android.launcher3" if not self.started_pkg else q7.package_name

        def start_package(self, pkg: str, comp: str = "") -> bool:
            self.started_pkg = True
            return True

        def force_stop_package(self, pkg: str) -> bool:
            return True

        def capture_frame(self) -> np.ndarray:
            if self.stage == "exit_report":
                return exit_f
            if self.stage == "splash":
                return splash
            if self.stage == "login":
                return login_f
            return city_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 3), round(ry, 3)))
            if self.stage == "exit_report" and 0.74 <= rx <= 0.92 and 0.88 <= ry <= 0.97:
                self.stage = "splash"
            elif self.stage == "splash":
                self.stage = "login"
            elif self.stage == "login" and len(self.inputs) == 2:
                self.stage = "city"
            return (True, (0, 0))

        def clear_and_input_text_norm(self, rx: float, ry: float, text: str, clear_count: int = 20) -> bool:
            self.inputs.append(text)
            return True

    orch = TaskOrchestrator(registry=reg, vault=vault, pipeline_config=AutomationPipelineConfig())
    orch._sleep = lambda _s: True  # type: ignore[method-assign]
    drv_rec = _CrashRecoveryDriver()
    ok = orch._launch_and_login(drv_rec, q7, acc, "TestPass123!", force_restart=True, tag="test")  # type: ignore[arg-type]
    assert ok is True
    assert drv_rec.started_pkg is True
    assert len(drv_rec.taps) >= 3
    assert 0.80 <= drv_rec.taps[0][0] <= 0.85 and 0.92 <= drv_rec.taps[0][1] <= 0.95
    assert drv_rec.inputs == ["100001", "TestPass123!"]
    assert drv_rec.stage == "city"

    # (3) _navigate_to_arena_room clicks '继续进入游戏' when encountering exit_report
    class _NavExitDriver:
        def __init__(self) -> None:
            self.stage = "exit_report"
            self.taps: List[Tuple[float, float]] = []

        def capture_frame(self) -> np.ndarray:
            return exit_f if self.stage == "exit_report" else room_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 3), round(ry, 3)))
            if self.stage == "exit_report" and 0.74 <= rx <= 0.92 and 0.88 <= ry <= 0.97:
                self.stage = "room"
            return (True, (0, 0))

    drv_nav = _NavExitDriver()
    assert orch._navigate_to_arena_room(drv_nav, q7, tag="test") is True  # type: ignore[arg-type]
    assert len(drv_nav.taps) == 1
    assert 0.80 <= drv_nav.taps[0][0] <= 0.85 and 0.92 <= drv_nav.taps[0][1] <= 0.95

    # (4) SniperAutoFarmer directly taps '继续进入游戏' on exit_report
    class _FakeDev:
        display_label = "emulator-5554 · 1920x1080"

    class _FarmerExitDriver:
        def __init__(self) -> None:
            self.serial = "emulator-5554"
            self.last_error = ""
            self.screen_size = (1920, 1080)
            self.taps: List[Tuple[float, float]] = []
            self.farmer_ref: Optional[SniperAutoFarmer] = None

        def connect_first_available(self, _serial: str = "") -> _FakeDev:
            return _FakeDev()

        def capture_frame(self) -> np.ndarray:
            return exit_f

        def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
            self.taps.append((round(rx, 3), round(ry, 3)))
            if self.farmer_ref is not None:
                self.farmer_ref.stop("verified_exit_report_tap")
            return (True, (0, 0))

    drv_farm = _FarmerExitDriver()
    farmer = SniperAutoFarmer(
        AutoFarmConfig(save_debug_screens=False),
        driver=drv_farm,  # type: ignore[arg-type]
    )
    drv_farm.farmer_ref = farmer
    farmer._sleep = lambda _s: not farmer._stop_event.is_set()  # type: ignore[method-assign]
    farmer._run_loop()
    assert len(drv_farm.taps) == 1
    assert 0.80 <= drv_farm.taps[0][0] <= 0.85 and 0.92 <= drv_farm.taps[0][1] <= 0.95
