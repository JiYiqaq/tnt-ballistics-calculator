# -*- coding: utf-8 -*-
"""Extensible private-server manifest registry and emulator package scanner.

Pre-configured with verified profiles for:
1. `TNT Q-Seven` (`com.qsevenstar.game.u50`):
   - Daily quota: 15 matches (15 镜片 + 15 蔚蓝之星)
   - Pre-battle required checks: 禁忌血杯 (talisman) + 手持类武器 (weapon) + 镜片 + 蔚蓝之星
2. `这不是TNT` (`com.grapefruit.game.tnt`):
   - Daily quota: 15 matches (15 镜片)
   - Pre-battle required checks: 禁忌血杯 (talisman) + 手持类武器 (weapon) + 镜片

Future private servers can be discovered via one-click emulator package scan (`pm list packages -3`)
and registered with custom package names, login coordinates, daily quotas, and equipment templates
without modifying source code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .adb_driver import AdbDriver
from .profiles import get_user_data_dir, resolve_user_data_file

DEFAULT_AUTOMATION_STATE_PATH = get_user_data_dir() / "automation_state.json"

BUILTIN_SERVER_QSEVEN = "qseven"
BUILTIN_SERVER_NOT_TNT = "not_tnt"

# Packages belonging to emulator system/utilities that should be excluded from unknown-game discovery
_IGNORED_THIRD_PARTY_PACKAGES = {
    "com.android.adbkeyboard",
    "com.bignox.app.store.hd",
    "com.bluestacks.appmart",
    "com.flydigi.gamecenter",
    "com.ldmnq.launcher3",
    "com.mumu.launcher",
    "com.mumu.store",
}


@dataclass
class EquipmentRule:
    """One pre-battle equipment/talisman/weapon requirement for a server."""

    key: str                          # e.g. "forbidden_blood_chalice", "handheld_weapon", "monocle_lens", "azure_star"
    label: str                        # Human-readable Chinese display name
    slot_category: str = "equipment"  # "talisman" | "weapon" | "equipment"
    enabled: bool = True
    template_relpath: str = ""        # Optional custom PNG template relative to app/templates dir

    def to_dict(self) -> Dict:
        return {
            "key": self.key,
            "label": self.label,
            "slot_category": self.slot_category,
            "enabled": bool(self.enabled),
            "template_relpath": self.template_relpath,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "EquipmentRule":
        return cls(
            key=str(data.get("key", "")).strip(),
            label=str(data.get("label", "")).strip(),
            slot_category=str(data.get("slot_category", "equipment")).strip() or "equipment",
            enabled=bool(data.get("enabled", True)),
            template_relpath=str(data.get("template_relpath", "")).strip(),
        )


@dataclass
class ServerLoginLayout:
    """Normalized [0..1] 16:9 coordinates for splash gate and login card widgets.

    Verified identical across `TNT Q-Seven` and `这不是TNT` Qt5 Android builds, while remaining
    individually overridable per server for future custom builds.
    """

    exit_report_continue_xy: Tuple[float, float] = (0.824, 0.935)
    splash_start_xy: Tuple[float, float] = (0.514, 0.869)
    username_box_xy: Tuple[float, float] = (0.620, 0.503)
    password_box_xy: Tuple[float, float] = (0.500, 0.590)
    login_btn_xy: Tuple[float, float] = (0.500, 0.677)

    def to_dict(self) -> Dict:
        return {
            "exit_report_continue_xy": list(self.exit_report_continue_xy),
            "splash_start_xy": list(self.splash_start_xy),
            "username_box_xy": list(self.username_box_xy),
            "password_box_xy": list(self.password_box_xy),
            "login_btn_xy": list(self.login_btn_xy),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> "ServerLoginLayout":
        if not isinstance(data, dict):
            return cls()

        def _xy(k: str, default: Tuple[float, float]) -> Tuple[float, float]:
            v = data.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return (float(v[0]), float(v[1]))
            return default

        return cls(
            exit_report_continue_xy=_xy("exit_report_continue_xy", (0.824, 0.935)),
            splash_start_xy=_xy("splash_start_xy", (0.514, 0.869)),
            username_box_xy=_xy("username_box_xy", (0.620, 0.503)),
            password_box_xy=_xy("password_box_xy", (0.500, 0.590)),
            login_btn_xy=_xy("login_btn_xy", (0.500, 0.677)),
        )


@dataclass
class ServerNavLayout:
    """Normalized [0..1] 16:9 navigation coordinates for Main City, Bag, and Arena Hall.

    Calibrated directly on 1920x1080 live Android framebuffer captures.
    """

    dock_bag_xy: Tuple[float, float] = (0.615, 0.938)
    room_dock_bag_xy: Tuple[float, float] = (0.755, 0.945)
    dock_return_city_xy: Tuple[float, float] = (0.941, 0.940)
    city_signin_book_xy: Tuple[float, float] = (0.581, 0.073)
    signin_claim_btn_xy: Tuple[float, float] = (0.501, 0.821)
    signin_close_x_xy: Tuple[float, float] = (0.659, 0.170)
    city_arena_hall_xy: Tuple[float, float] = (0.545, 0.500)
    hall_arena_card_xy: Tuple[float, float] = (0.365, 0.345)
    hall_create_room_xy: Tuple[float, float] = (0.604, 0.785)
    create_room_1v1_xy: Tuple[float, float] = (0.436, 0.483)
    create_room_random_xy: Tuple[float, float] = (0.436, 0.550)
    hall_confirm_create_xy: Tuple[float, float] = (0.455, 0.642)

    def to_dict(self) -> Dict:
        return {
            "dock_bag_xy": list(self.dock_bag_xy),
            "room_dock_bag_xy": list(self.room_dock_bag_xy),
            "dock_return_city_xy": list(self.dock_return_city_xy),
            "city_signin_book_xy": list(self.city_signin_book_xy),
            "signin_claim_btn_xy": list(self.signin_claim_btn_xy),
            "signin_close_x_xy": list(self.signin_close_x_xy),
            "city_arena_hall_xy": list(self.city_arena_hall_xy),
            "hall_arena_card_xy": list(self.hall_arena_card_xy),
            "hall_create_room_xy": list(self.hall_create_room_xy),
            "create_room_1v1_xy": list(self.create_room_1v1_xy),
            "create_room_random_xy": list(self.create_room_random_xy),
            "hall_confirm_create_xy": list(self.hall_confirm_create_xy),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> "ServerNavLayout":
        if not isinstance(data, dict):
            return cls()

        def _xy(k: str, default: Tuple[float, float]) -> Tuple[float, float]:
            v = data.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return (float(v[0]), float(v[1]))
            return default

        d = cls()
        return cls(
            dock_bag_xy=_xy("dock_bag_xy", d.dock_bag_xy),
            room_dock_bag_xy=_xy("room_dock_bag_xy", d.room_dock_bag_xy),
            dock_return_city_xy=_xy("dock_return_city_xy", d.dock_return_city_xy),
            city_signin_book_xy=_xy("city_signin_book_xy", d.city_signin_book_xy),
            signin_claim_btn_xy=_xy("signin_claim_btn_xy", d.signin_claim_btn_xy),
            signin_close_x_xy=_xy("signin_close_x_xy", d.signin_close_x_xy),
            city_arena_hall_xy=_xy("city_arena_hall_xy", d.city_arena_hall_xy),
            hall_arena_card_xy=_xy("hall_arena_card_xy", d.hall_arena_card_xy),
            hall_create_room_xy=_xy("hall_create_room_xy", d.hall_create_room_xy),
            create_room_1v1_xy=_xy("create_room_1v1_xy", d.create_room_1v1_xy),
            create_room_random_xy=_xy("create_room_random_xy", d.create_room_random_xy),
            hall_confirm_create_xy=_xy("hall_confirm_create_xy", d.hall_confirm_create_xy),
        )


@dataclass
class ServerManifest:
    """Complete adapter specification for one TNT private server client."""

    server_id: str
    name: str
    package_name: str
    launcher_component: str = ""
    daily_match_quota: int = 15
    drop_summary: str = ""
    physics_profile: str = "TNT 原版标准 · 2.5风=1° (1屏=12距)"
    login_layout: ServerLoginLayout = field(default_factory=ServerLoginLayout)
    nav_layout: ServerNavLayout = field(default_factory=ServerNavLayout)
    required_equipments: List[EquipmentRule] = field(default_factory=list)
    builtin: bool = False

    def to_dict(self) -> Dict:
        return {
            "server_id": self.server_id,
            "name": self.name,
            "package_name": self.package_name,
            "launcher_component": self.launcher_component,
            "daily_match_quota": int(self.daily_match_quota),
            "drop_summary": self.drop_summary,
            "physics_profile": self.physics_profile,
            "login_layout": self.login_layout.to_dict(),
            "nav_layout": self.nav_layout.to_dict(),
            "required_equipments": [r.to_dict() for r in self.required_equipments],
            "builtin": bool(self.builtin),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ServerManifest":
        return cls(
            server_id=str(data["server_id"]).strip(),
            name=str(data.get("name", data["server_id"])).strip(),
            package_name=str(data.get("package_name", "")).strip(),
            launcher_component=str(data.get("launcher_component", "")).strip(),
            daily_match_quota=max(0, int(data.get("daily_match_quota", 15))),
            drop_summary=str(data.get("drop_summary", "")).strip(),
            physics_profile=str(data.get("physics_profile", "TNT 原版标准 · 2.5风=1° (1屏=12距)")).strip(),
            login_layout=ServerLoginLayout.from_dict(data.get("login_layout")),
            nav_layout=ServerNavLayout.from_dict(data.get("nav_layout")),
            required_equipments=[
                EquipmentRule.from_dict(item) for item in data.get("required_equipments", []) if isinstance(item, dict)
            ],
            builtin=bool(data.get("builtin", False)),
        )


def build_builtin_servers() -> List[ServerManifest]:
    """Return built-in private server adapters for TNT Q-Seven and 这不是TNT."""
    return [
        ServerManifest(
            server_id=BUILTIN_SERVER_QSEVEN,
            name="TNT Q-Seven (Q7服)",
            package_name="com.qsevenstar.game.u50",
            launcher_component="com.qsevenstar.game.u50/com.qsevenstar.game.tnt.ExitReportActivity",
            daily_match_quota=15,
            drop_summary="每日 15 镜片 + 15 蔚蓝之星",
            physics_profile="TNT Q-Seven（私服可标定档）",
            login_layout=ServerLoginLayout(),
            nav_layout=ServerNavLayout(),
            required_equipments=[
                EquipmentRule(
                    key="forbidden_blood_chalice",
                    label="禁忌血杯（扣血宝物）",
                    slot_category="talisman",
                    enabled=True,
                    template_relpath="assets/templates/common/chalice_icon_raw.png",
                ),
                EquipmentRule(
                    key="handheld_weapon",
                    label="手持类武器（神枪手前置）",
                    slot_category="weapon",
                    enabled=True,
                ),
                EquipmentRule(
                    key="monocle_lens",
                    label="镜片（对局掉落装）",
                    slot_category="equipment",
                    enabled=True,
                ),
                EquipmentRule(
                    key="azure_star",
                    label="蔚蓝之星（Q7专属掉落装）",
                    slot_category="equipment",
                    enabled=True,
                ),
            ],
            builtin=True,
        ),
        ServerManifest(
            server_id=BUILTIN_SERVER_NOT_TNT,
            name="这不是TNT",
            package_name="com.grapefruit.game.tnt",
            launcher_component="com.grapefruit.game.tnt/.Activity",
            daily_match_quota=15,
            drop_summary="每日 15 镜片",
            physics_profile="这不是TNT（私服可标定档）",
            login_layout=ServerLoginLayout(),
            nav_layout=ServerNavLayout(),
            required_equipments=[
                EquipmentRule(
                    key="forbidden_blood_chalice",
                    label="禁忌血杯（扣血宝物）",
                    slot_category="talisman",
                    enabled=True,
                    template_relpath="assets/templates/common/chalice_icon_raw.png",
                ),
                EquipmentRule(
                    key="handheld_weapon",
                    label="手持类武器（神枪手前置）",
                    slot_category="weapon",
                    enabled=True,
                ),
                EquipmentRule(
                    key="monocle_lens",
                    label="镜片（对局掉落装）",
                    slot_category="equipment",
                    enabled=True,
                ),
            ],
            builtin=True,
        ),
    ]


class ServerRegistry:
    """Persistent registry of private servers and cached per-instance installed APK scan results."""

    def __init__(
        self,
        servers: Optional[List[ServerManifest]] = None,
        scanned_packages: Optional[Dict[str, List[str]]] = None,
        path: Optional[Path] = None,
    ) -> None:
        self.path = Path(path) if path is not None else resolve_user_data_file("automation_state.json")
        self.servers: List[ServerManifest] = list(servers) if servers is not None else build_builtin_servers()
        self.scanned_packages: Dict[str, List[str]] = dict(scanned_packages or {})

    def list_servers(self) -> List[ServerManifest]:
        return list(self.servers)

    def get_server(self, server_id: str) -> Optional[ServerManifest]:
        for s in self.servers:
            if s.server_id == server_id:
                return s
        return None

    def find_by_package(self, package_name: str) -> Optional[ServerManifest]:
        pkg = package_name.strip()
        for s in self.servers:
            if s.package_name == pkg:
                return s
        return None

    def upsert_server(self, manifest: ServerManifest) -> None:
        for i, s in enumerate(self.servers):
            if s.server_id == manifest.server_id:
                self.servers[i] = manifest
                return
        self.servers.append(manifest)

    def delete_server(self, server_id: str) -> bool:
        for i, s in enumerate(self.servers):
            if s.server_id == server_id and not s.builtin:
                del self.servers[i]
                return True
        return False

    def record_scanned_packages(self, instance_key: str, packages: List[str]) -> None:
        cleaned = []
        seen = set()
        for p in packages:
            ps = p.strip()
            if ps and ps not in _IGNORED_THIRD_PARTY_PACKAGES and ps not in seen:
                seen.add(ps)
                cleaned.append(ps)
        self.scanned_packages[instance_key] = cleaned

    def installed_servers_for_instance(self, instance_key: str) -> List[ServerManifest]:
        pkgs = set(self.scanned_packages.get(instance_key, []))
        if not pkgs:
            return []
        return [s for s in self.servers if s.package_name in pkgs]

    def unregistered_packages_for_instance(self, instance_key: str) -> List[str]:
        pkgs = self.scanned_packages.get(instance_key, [])
        known = {s.package_name for s in self.servers}
        return [p for p in pkgs if p not in known and p not in _IGNORED_THIRD_PARTY_PACKAGES]

    def scan_emulator_instance(self, driver: AdbDriver, instance_key: str = "default") -> Tuple[List[ServerManifest], List[str]]:
        """Actively scan third-party packages inside an online emulator via ADB and update cache."""
        pkgs = driver.list_third_party_packages()
        self.record_scanned_packages(instance_key, pkgs)
        # Also auto-populate missing launcher_component for registered servers present on device
        for srv in self.servers:
            if srv.package_name in pkgs and not srv.launcher_component:
                comp = driver.resolve_launcher_component(srv.package_name)
                if comp:
                    srv.launcher_component = comp
        self.save()
        return (self.installed_servers_for_instance(instance_key), self.unregistered_packages_for_instance(instance_key))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "servers": [s.to_dict() for s in self.servers],
            "scanned_packages": self.scanned_packages,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ServerRegistry":
        target = Path(path) if path is not None else resolve_user_data_file("automation_state.json")
        builtins = build_builtin_servers()
        if not target.exists():
            return cls(servers=builtins, scanned_packages={}, path=target)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            loaded = [ServerManifest.from_dict(item) for item in data.get("servers", []) if isinstance(item, dict)]
            by_id = {s.server_id: s for s in loaded}
            merged: List[ServerManifest] = []
            for b in builtins:
                if b.server_id in by_id:
                    saved_b = by_id.pop(b.server_id)
                    saved_b.builtin = True
                    # Migrate legacy Phase-1 default return-to-city coordinate (0.943, 0.946) -> calibrated (0.941, 0.940)
                    if (
                        abs(saved_b.nav_layout.dock_return_city_xy[0] - 0.943) < 1e-4
                        and abs(saved_b.nav_layout.dock_return_city_xy[1] - 0.946) < 1e-4
                    ):
                        saved_b.nav_layout.dock_return_city_xy = b.nav_layout.dock_return_city_xy
                    merged.append(saved_b)
                else:
                    merged.append(b)
            for extra in loaded:
                if extra.server_id in by_id:
                    merged.append(extra)
            raw_scan = data.get("scanned_packages", {})
            scanned = {
                str(k): [str(p) for p in v if isinstance(p, str)]
                for k, v in raw_scan.items()
                if isinstance(v, list)
            } if isinstance(raw_scan, dict) else {}
            return cls(servers=merged, scanned_packages=scanned, path=target)
        except Exception:
            return cls(servers=builtins, scanned_packages={}, path=target)
