# -*- coding: utf-8 -*-
"""Unit tests for full-lifecycle automation core:
- ADB app lifecycle & shell-safe text input (`adb_driver.py`)
- Multi-instance emulator manager (`emulator_manager.py`)
- Extensible private-server registry & package scanner (`server_registry.py`)
- Windows DPAPI encrypted account vault & daily quota ledger (`account_vault.py`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import pytest

from tnt_calc.adb_driver import AdbDriver, escape_adb_input_text
from tnt_calc.emulator_manager import (
    EmulatorInstance,
    EmulatorManager,
    parse_ldconsole_list2,
)
from tnt_calc.server_registry import (
    BUILTIN_SERVER_QSEVEN,
    BUILTIN_SERVER_NOT_TNT,
    EquipmentRule,
    ServerLoginLayout,
    ServerManifest,
    ServerRegistry,
)
from tnt_calc.account_vault import (
    AccountVault,
    dpapi_decrypt_str,
    dpapi_encrypt_str,
)


# =============================================================================
# 1. ADB Shell-Safe Text Escaping & App Lifecycle Helpers
# =============================================================================


def test_escape_adb_input_text_handles_symbols_and_spaces():
    assert escape_adb_input_text("100001") == "'100001'"
    assert escape_adb_input_text("Abc 123") == "'Abc%s123'"
    # Single quote inside password must be safely closed, escaped, and reopened for Android sh
    escaped = escape_adb_input_text("p@ss'w&rd!$(9)")
    assert escaped == "'p@ss'\\''w&rd!$(9)'"


def test_adb_driver_package_and_top_activity_helpers(monkeypatch):
    drv = AdbDriver(adb_path="C:\\fake\\adb.exe", serial="emulator-5554")
    monkeypatch.setattr(drv, "ensure_adb_path", lambda: "C:\\fake\\adb.exe")

    calls: List[List[str]] = []

    def _fake_run(args: List[str], *, timeout: float = 5.0, text: bool = True) -> Tuple[int, Any, str]:
        calls.append(args)
        cmd_str = " ".join(args)
        if "pm list packages -3" in cmd_str:
            return (0, "package:com.qsevenstar.game.u50\r\npackage:com.grapefruit.game.tnt\r\n", "")
        if "resolve-activity" in cmd_str:
            return (
                0,
                "priority=0 preferredOrder=0 match=0x108000\ncom.qsevenstar.game.u50/com.qsevenstar.game.tnt.ExitReportActivity\n",
                "",
            )
        if "dumpsys activity activities" in cmd_str:
            return (
                0,
                "  topResumedActivity=ActivityRecord{3d48d3f u0 com.qsevenstar.game.u50/com.qsevenstar.game.tnt.PlayGate t7}\n",
                "",
            )
        return (0, "", "")

    monkeypatch.setattr(drv, "_run", _fake_run)

    pkgs = drv.list_third_party_packages()
    assert pkgs == ["com.qsevenstar.game.u50", "com.grapefruit.game.tnt"]

    comp = drv.resolve_launcher_component("com.qsevenstar.game.u50")
    assert comp == "com.qsevenstar.game.u50/com.qsevenstar.game.tnt.ExitReportActivity"

    assert drv.get_top_package() == "com.qsevenstar.game.u50"
    assert drv.start_package("com.qsevenstar.game.u50") is True
    assert drv.force_stop_package("com.qsevenstar.game.u50") is True


# =============================================================================
# 2. LDPlayer Multi-Instance Discovery & Lifecycle Parsing
# =============================================================================


def test_parse_ldconsole_list2_states():
    sample = (
        "0,雷电模拟器,0,0,0,-1,-1,1920,1080,280\r\n"
        "1,Q7小号专机,2493238,1705840,2,472,30024,1600,900,240\r\n"
        "2,这不是TNT挂机,264392,853092,1,30008,11908,1920,1080,280\r\n"
    )
    items = parse_ldconsole_list2(sample)
    assert len(items) == 3

    assert items[0].index == 0
    assert items[0].name == "雷电模拟器"
    assert items[0].is_running is False
    assert items[0].is_booting is False
    assert items[0].preferred_serial == "emulator-5554"
    assert items[0].tcp_serial == "127.0.0.1:5555"

    assert items[1].index == 1
    assert items[1].is_booting is True
    assert items[1].is_running is False
    assert items[1].preferred_serial == "emulator-5556"
    assert items[1].tcp_serial == "127.0.0.1:5557"

    assert items[2].index == 2
    assert items[2].is_running is True
    assert items[2].preferred_serial == "emulator-5558"
    assert items[2].width == 1920 and items[2].height == 1080


# =============================================================================
# 3. Extensible Private-Server Registry & Scanner
# =============================================================================


def test_server_registry_builtins_and_custom_extension(tmp_path: Path):
    state_file = tmp_path / "automation_state.json"
    reg = ServerRegistry(path=state_file)

    q7 = reg.get_server(BUILTIN_SERVER_QSEVEN)
    orig = reg.get_server(BUILTIN_SERVER_NOT_TNT)
    assert q7 is not None and orig is not None

    # Verify domain-specific equipment & quota rules requested by user
    assert q7.package_name == "com.qsevenstar.game.u50"
    assert q7.daily_match_quota == 15
    q7_req_keys = [r.key for r in q7.required_equipments if r.enabled]
    assert "forbidden_blood_chalice" in q7_req_keys
    assert "handheld_weapon" in q7_req_keys
    assert "monocle_lens" in q7_req_keys
    assert "azure_star" in q7_req_keys

    assert orig.package_name == "com.grapefruit.game.tnt"
    assert orig.daily_match_quota == 15
    orig_req_keys = [r.key for r in orig.required_equipments if r.enabled]
    assert "forbidden_blood_chalice" in orig_req_keys
    assert "handheld_weapon" in orig_req_keys
    assert "monocle_lens" in orig_req_keys
    assert "azure_star" not in orig_req_keys

    # Add a brand-new future private server and verify persistence
    future_srv = ServerManifest(
        server_id="tnt_future_s3",
        name="TNT 怀旧三服",
        package_name="com.future.tnt.s3",
        launcher_component="com.future.tnt.s3/.MainActivity",
        daily_match_quota=20,
        drop_summary="每日 20 镜片 + 20 圣光石",
        physics_profile="TNT 原版标准 · 2.5风=1° (1屏=12距)",
        login_layout=ServerLoginLayout(),
        required_equipments=[
            EquipmentRule(key="forbidden_blood_chalice", label="禁忌血杯", slot_category="talisman"),
            EquipmentRule(key="handheld_weapon", label="手持类武器", slot_category="weapon"),
            EquipmentRule(key="light_stone", label="圣光石", slot_category="equipment"),
        ],
        builtin=False,
    )
    reg.upsert_server(future_srv)
    reg.record_scanned_packages("ld:0", ["com.qsevenstar.game.u50", "com.future.tnt.s3", "com.newunknown.tnt"])
    reg.save()

    reg2 = ServerRegistry.load(path=state_file)
    loaded_future = reg2.get_server("tnt_future_s3")
    assert loaded_future is not None
    assert loaded_future.daily_match_quota == 20
    assert [r.key for r in loaded_future.required_equipments] == [
        "forbidden_blood_chalice",
        "handheld_weapon",
        "light_stone",
    ]
    installed = reg2.installed_servers_for_instance("ld:0")
    assert [s.server_id for s in installed] == [BUILTIN_SERVER_QSEVEN, "tnt_future_s3"]
    unregistered = reg2.unregistered_packages_for_instance("ld:0")
    assert unregistered == ["com.newunknown.tnt"]


# =============================================================================
# 4. Windows DPAPI Encrypted Account Vault & Daily Quota Ledger
# =============================================================================


def test_dpapi_roundtrip_and_vault_no_plaintext_on_disk(tmp_path: Path):
    secret = "MyS3cr3t!@#_Q7Pass"
    enc = dpapi_encrypt_str(secret)
    assert enc != secret
    assert secret not in enc
    assert dpapi_decrypt_str(enc) == secret

    vault_path = tmp_path / "automation_vault.json"
    vault = AccountVault(path=vault_path)
    acc = vault.add_or_update_account(
        server_id=BUILTIN_SERVER_QSEVEN,
        username="100001",
        password=secret,
        remark="Q7大号",
        daily_target_override=0,
    )
    vault.record_match_completed(BUILTIN_SERVER_QSEVEN, "100001", count=6, date_str="2026-12-25")
    vault.save()

    raw_disk = vault_path.read_text(encoding="utf-8")
    assert secret not in raw_disk  # Password MUST NEVER appear in plaintext on disk!
    assert "100001" in raw_disk

    vault2 = AccountVault.load(path=vault_path)
    accs = vault2.list_accounts(BUILTIN_SERVER_QSEVEN)
    assert len(accs) == 1
    assert accs[0].username == "100001"
    assert accs[0].remark == "Q7大号"
    assert vault2.get_password(accs[0].account_id) == secret
    assert vault2.completed_today(BUILTIN_SERVER_QSEVEN, "100001", date_str="2026-12-25") == 6
    assert vault2.remaining_matches(BUILTIN_SERVER_QSEVEN, "100001", default_quota=15, date_str="2026-12-25") == 9
    # Next day automatically starts fresh at 0/15
    assert vault2.remaining_matches(BUILTIN_SERVER_QSEVEN, "100001", default_quota=15, date_str="2026-12-26") == 15
