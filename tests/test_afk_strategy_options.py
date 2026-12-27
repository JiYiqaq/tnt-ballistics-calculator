# -*- coding: utf-8 -*-
"""Tests for customizable AFK options: optional Sniper skill & selectable turn action
(`self_damage` / `dig_bury` 2+3 / `pass_turn` PASS) + LoadoutInspector & UI coordination.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from PySide6.QtWidgets import QApplication

from tnt_calc.account_vault import AccountVault
from tnt_calc.auto_farm import (
    BTN_BUFF_SLOT_1,
    BTN_FIRE,
    BTN_PASS_TURN,
    BTN_SKILL_SLOT_2,
    BTN_SKILL_SLOT_3,
    AutoFarmConfig,
    SniperAutoFarmer,
)
from tnt_calc.loadout_inspector import LoadoutInspector
from tnt_calc.profiles import AppConfig
from tnt_calc.server_registry import BUILTIN_SERVER_QSEVEN, ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


class _FakeTouchDriver:
    def __init__(self) -> None:
        self.serial = "emulator-5554"
        self.last_error = ""
        self.taps: List[Tuple[float, float]] = []
        self.holds: List[Tuple[float, float, int]] = []
        self._frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def capture_frame(self) -> np.ndarray:
        return self._frame

    def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
        self.taps.append((round(rx, 3), round(ry, 3)))
        return (True, (int(rx * 1920), int(ry * 1080)))

    def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 75) -> Tuple[bool, Tuple[int, int]]:
        self.holds.append((round(rx, 3), round(ry, 3), int(duration_ms)))
        return (True, (int(rx * 1920), int(ry * 1080)))


def test_afk_turn_action_dig_bury_uses_slot2_slot3_and_fires_in_place(monkeypatch):
    drv = _FakeTouchDriver()
    cfg = AutoFarmConfig(
        use_sniper_skill=False,
        afk_turn_action="dig_bury",
        self_fire_hold_ms=70,
        self_move_hold_ms=240,
    )
    farmer = SniperAutoFarmer(cfg, driver=drv)  # type: ignore[arg-type]
    monkeypatch.setattr(farmer, "_sleep", lambda _sec: True)

    ok = farmer._execute_afk_turn_action(drv._frame)
    assert ok is True
    assert drv.taps == [
        (round(BTN_SKILL_SLOT_2[0], 3), round(BTN_SKILL_SLOT_2[1], 3)),
        (round(BTN_SKILL_SLOT_3[0], 3), round(BTN_SKILL_SLOT_3[1], 3)),
    ]
    # Must NOT sideways walk out of own crater — only 1 short stationary fire hold!
    assert drv.holds == [(round(BTN_FIRE[0], 3), round(BTN_FIRE[1], 3), 70)]
    assert farmer.stats.self_shots == 1
    assert farmer.stats.pass_turns == 0


def test_afk_turn_action_pass_turn_taps_only_pass_button(monkeypatch):
    drv = _FakeTouchDriver()
    cfg = AutoFarmConfig(use_sniper_skill=False, afk_turn_action="pass_turn")
    farmer = SniperAutoFarmer(cfg, driver=drv)  # type: ignore[arg-type]
    monkeypatch.setattr(farmer, "_sleep", lambda _sec: True)

    ok = farmer._execute_afk_turn_action(drv._frame)
    assert ok is True
    assert drv.taps == [(round(BTN_PASS_TURN[0], 3), round(BTN_PASS_TURN[1], 3))]
    assert drv.holds == []
    assert farmer.stats.pass_turns == 1
    assert farmer.stats.self_shots == 0


def test_afk_turn_action_self_damage_still_taps_slot1_buff_and_fires(monkeypatch):
    drv = _FakeTouchDriver()
    cfg = AutoFarmConfig(
        use_sniper_skill=True,
        afk_turn_action="self_damage",
        self_buff_taps=2,
        self_move_hold_ms=0,
        self_fire_hold_ms=65,
    )
    farmer = SniperAutoFarmer(cfg, driver=drv)  # type: ignore[arg-type]
    monkeypatch.setattr(farmer, "_sleep", lambda _sec: True)

    ok = farmer._execute_afk_turn_action(drv._frame)
    assert ok is True
    assert drv.taps == [
        (round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3)),
        (round(BTN_BUFF_SLOT_1[0], 3), round(BTN_BUFF_SLOT_1[1], 3)),
    ]
    assert drv.holds == [(round(BTN_FIRE[0], 3), round(BTN_FIRE[1], 3), 65)]
    assert farmer.stats.self_shots == 1


def test_loadout_rules_adapt_to_optional_sniper_and_afk_turn_action():
    reg = ServerRegistry()
    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    assert q7 is not None

    # Default (Sniper + Self-Damage): all 4 rules active
    k_default = [r.key for r in LoadoutInspector.effective_rules_for_combat_mode(q7.required_equipments, "sniper_farm")]
    assert k_default == ["forbidden_blood_chalice", "handheld_weapon", "monocle_lens", "azure_star"]

    # No Sniper + Self-Damage: drops handheld_weapon, keeps chalice + drop gear
    k_no_sn = [
        r.key
        for r in LoadoutInspector.effective_rules_for_combat_mode(
            q7.required_equipments,
            "sniper_farm",
            use_sniper_skill=False,
            afk_turn_action="self_damage",
        )
    ]
    assert k_no_sn == ["forbidden_blood_chalice", "monocle_lens", "azure_star"]

    # No Sniper + 2+3 Dig-Bury: drops BOTH handheld_weapon & chalice, keeps drop gear
    k_dig = [
        r.key
        for r in LoadoutInspector.effective_rules_for_combat_mode(
            q7.required_equipments,
            "sniper_farm",
            use_sniper_skill=False,
            afk_turn_action="dig_bury",
        )
    ]
    assert k_dig == ["monocle_lens", "azure_star"]

    # Sniper + PASS: keeps handheld_weapon + drop gear, drops chalice
    k_pass = [
        r.key
        for r in LoadoutInspector.effective_rules_for_combat_mode(
            q7.required_equipments,
            "sniper_farm",
            use_sniper_skill=True,
            afk_turn_action="pass_turn",
        )
    ]
    assert k_pass == ["handheld_weapon", "monocle_lens", "azure_star"]


def test_config_persistence_and_auto_farm_panel_afk_strategy_controls(tmp_path: Path, monkeypatch):
    app = _app()

    # 1. Config persistence round-trip
    cfg_path = tmp_path / "profiles.json"
    c1 = AppConfig(farm_use_sniper=False, farm_afk_turn_action="dig_bury")
    c1.save(cfg_path)
    c2 = AppConfig.load(cfg_path)
    assert c2.farm_use_sniper is False
    assert c2.farm_afk_turn_action == "dig_bury"

    # 2. Panel UI sync, contextual spinbox enablement, banner update & pipeline config
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    panel = AutoFarmPanel(c2, registry=reg, vault=vault)
    panel.show()
    app.processEvents()

    # Initial loaded state: no Sniper + dig_bury
    assert panel.chk_use_sniper.isChecked() is False
    assert panel.cb_afk_action.currentData() == "dig_bury"
    assert panel.sp_buff_taps.isEnabled() is False
    assert panel.sp_hold_ms.isEnabled() is True
    assert panel.sp_move_ms.isEnabled() is False
    assert "手持" not in panel.lbl_server_rule_hint.text()
    assert "禁忌血杯" not in panel.lbl_server_rule_hint.text()
    assert "镜片" in panel.lbl_server_rule_hint.text()

    pipe_dig = panel.build_pipeline_config()
    assert pipe_dig.use_sniper_skill is False
    assert pipe_dig.afk_turn_action == "dig_bury"

    # Switch to PASS turn -> all 3 self-damage spinboxes disabled
    idx_pass = panel.cb_afk_action.findData("pass_turn")
    assert idx_pass >= 0
    panel.cb_afk_action.setCurrentIndex(idx_pass)
    app.processEvents()
    assert panel.sp_buff_taps.isEnabled() is False
    assert panel.sp_hold_ms.isEnabled() is False
    assert panel.sp_move_ms.isEnabled() is False
    assert panel.build_pipeline_config().afk_turn_action == "pass_turn"

    # Enable Sniper + switch back to self_damage -> all 3 spinboxes enabled & banner restores all items
    panel.chk_use_sniper.setChecked(True)
    panel.cb_afk_action.setCurrentIndex(panel.cb_afk_action.findData("self_damage"))
    app.processEvents()
    assert panel.sp_buff_taps.isEnabled() is True
    assert panel.sp_hold_ms.isEnabled() is True
    assert panel.sp_move_ms.isEnabled() is True
    assert "禁忌血杯" in panel.lbl_server_rule_hint.text()
    assert "手持" in panel.lbl_server_rule_hint.text()

    panel.close()
    app.processEvents()
