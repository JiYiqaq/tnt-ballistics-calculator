# -*- coding: utf-8 -*-
"""Profile and settings persistence (presets + user-calibrated server profiles)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .physics import PhysicsParams

_USER_DATA_DIR_NAME = "TNTBallisticsCalculator"


def get_exe_dir() -> Path:
    """Return directory containing the `.exe` (when frozen) or project root (from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_app_dir() -> Path:
    """Return writable runtime/log directory beside the `.exe` (or parent dir when dev-anchored).

    Developer `--onedir` anchoring: when running frozen from a rebuilt subfolder such as
    `dist/TNT弹道计算器/TNT弹道计算器.exe` whose parent directory contains `dev_unlimited.flag`,
    anchor `get_app_dir()` to that parent directory (`dist/`) so developer accounts, configs,
    unlimited-recording flag, and multi-GB training `battle_logs/` stay unified and safe across
    PyInstaller rebuilds. End-user distributions never contain `dev_unlimited.flag`.
    """
    exe_dir = get_exe_dir()
    if getattr(sys, "frozen", False):
        if (exe_dir / "dev_unlimited.flag").is_file():
            return exe_dir
        parent = exe_dir.parent
        if parent != exe_dir and (parent / "dev_unlimited.flag").is_file():
            return parent
    return exe_dir


def get_user_data_dir() -> Path:
    """Return persistent directory for lightweight user configs (`profiles.json`, vault, servers).

    Resolution order:
    1. Explicit `TNT_DATA_DIR` environment override (for isolated tests / custom setups).
    2. Source-tree execution (non-frozen) -> `get_app_dir()` (keeps dev/pytest isolated from `%LOCALAPPDATA%`).
    3. Developer local machine (`dev_unlimited.flag` in `get_app_dir()`) -> `get_app_dir()` (keeps all dev
       configs alongside training `battle_logs/`).
    4. Explicit portable override (`portable.flag` beside `.exe`) -> `get_exe_dir()`.
    5. Standard frozen end-user installs -> `%LOCALAPPDATA%/TNTBallisticsCalculator` (Windows) so
       upgrading to a newer release folder preserves encrypted accounts & settings automatically,
       while bulky `battle_logs/` stays in `get_app_dir()` (never bloating C: drive).
    """
    env_dir = os.environ.get("TNT_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if not getattr(sys, "frozen", False):
        return get_app_dir()
    app_dir = get_app_dir()
    if (app_dir / "dev_unlimited.flag").is_file():
        return app_dir
    exe_dir = get_exe_dir()
    if (exe_dir / "portable.flag").is_file():
        return exe_dir
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / _USER_DATA_DIR_NAME
    return Path.home() / ".local" / "share" / _USER_DATA_DIR_NAME


def resolve_user_data_file(filename: str) -> Path:
    """Resolve persistent config path with one-time non-destructive migration from legacy exe dirs."""
    target_dir = get_user_data_dir()
    target = target_dir / filename
    if target.is_file():
        return target

    exe_dir = get_exe_dir()
    if target_dir.resolve() != exe_dir.resolve():
        candidates: List[Path] = [exe_dir / filename]
        # Support upgrading from legacy v2.15.0 single-file exe into a subfolder beside it
        parent = exe_dir.parent
        if parent != exe_dir and (parent / "TNT弹道计算器.exe").is_file():
            candidates.append(parent / filename)
        for legacy in candidates:
            try:
                if legacy.is_file() and legacy.stat().st_size > 0:
                    target_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(legacy, target)
                    break
            except OSError:
                continue
    return target


def get_resource_path(relative: str) -> Path:
    """Resolve bundled read-only resource path for both PyInstaller frozen and source runs."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / relative


def is_pure_release_build() -> bool:
    """Return True when running the stripped redistribution build (no match recording, no debug screenshots/logs)."""
    env_val = os.environ.get("TNT_PURE_RELEASE", "").strip().lower()
    if env_val in ("1", "true", "yes", "on"):
        return True
    if env_val in ("0", "false", "no", "off"):
        return False
    if getattr(sys, "frozen", False):
        return get_resource_path("assets/pure_release.flag").is_file()
    return False


def is_dev_unlimited_recording() -> bool:
    """Return True on the author's local machine (`dev_unlimited.flag` beside exe or `TNT_DEV_UNLIMITED=1`).

    Standard end users (without the marker) automatically get bounded rolling-retention recording
    (<= 80 MB total, latest 6 matches / 4 sessions / 25 AFK images) and a clean UI without raw dev controls.
    """
    if is_pure_release_build():
        return False
    env_val = os.environ.get("TNT_DEV_UNLIMITED", "").strip().lower()
    if env_val in ("1", "true", "yes", "on"):
        return True
    if env_val in ("0", "false", "no", "off"):
        return False
    return (get_app_dir() / "dev_unlimited.flag").is_file()


DEFAULT_CONFIG_PATH = get_user_data_dir() / "profiles.json"


@dataclass
class ServerProfile:
    """Named physics profile for a server or weapon class."""

    name: str
    description: str
    params: PhysicsParams
    builtin: bool = False

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "params": self.params.to_dict(),
            "builtin": self.builtin,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ServerProfile":
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            params=PhysicsParams.from_dict(data.get("params", {})),
            builtin=bool(data.get("builtin", False)),
        )


def build_default_profiles() -> List[ServerProfile]:
    """Built-in profiles anchored to the 300-point TNT table & 95-power 2.5-wind=1° law."""
    return [
        ServerProfile(
            name="TNT 原版标准 · 2.5风=1° (1屏=12距)",
            description="基于你上传的 300 点无风力度表拟合（MAE=0.106力）+ 95力高抛 2.5风=1° 精确风力系数 (k_w=0.00680)，默认按 1 屏 = 12 距换算。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.006800,
                units_per_screen=12.0,
            ),
            builtin=True,
        ),
        ServerProfile(
            name="TNT 原版标准 · 2.5风=1° (1屏=10距)",
            description="同 300 点表 + 2.5风=1° 参数，标尺按 1 屏 = 10 距换算（备用 10 格屏距习惯）。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.006800,
                units_per_screen=10.0,
            ),
            builtin=True,
        ),
        ServerProfile(
            name="这不是TNT（私服可标定档）",
            description="《这不是TNT》专用可编辑档，默认 1屏=12距 + 300点表 + 2.5风=1° (k_w=0.00680)，可在标定页录入实测微调。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.006800,
                units_per_screen=12.0,
            ),
            builtin=False,
        ),
        ServerProfile(
            name="TNT Q-Seven（私服可标定档）",
            description="《TNT Q-Seven》专用可编辑档，默认 1屏=12距 + 300点表 + 2.5风=1° (k_w=0.00680)，可在标定页录入实测微调。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.006800,
                units_per_screen=12.0,
            ),
            builtin=False,
        ),
        ServerProfile(
            name="备用 · 中风档 1风≈1° (1屏=12距)",
            description="备用中等风力预设（约比 2.5风=1° 强 2.4 倍，1屏=12距）。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.016000,
                units_per_screen=12.0,
            ),
            builtin=True,
        ),
        ServerProfile(
            name="备用 · 强风2倍档 1风≈2° (1屏=12距)",
            description="备用强风预设（类弹弹堂 1风≈2° 体系，1屏=12距）。",
            params=PhysicsParams(
                gravity=1.0,
                v_scale=0.078303,
                v_offset=0.045329,
                drag=0.089870,
                x_offset=0.343373,
                wind_accel=0.032000,
                units_per_screen=12.0,
            ),
            builtin=True,
        ),
    ]


@dataclass
class AppConfig:
    """Persisted application preferences & profiles."""

    active_profile: str = "TNT 原版标准 · 2.5风=1° (1屏=12距)"
    always_on_top: bool = True
    global_hotkeys: bool = True
    auto_mini_hud: bool = True  # 开启实时识别时自动缩小为迷你浮窗
    hud_pos: Optional[List[int]] = None  # [x, y] 迷你浮窗上次拖动停靠位置
    wind_mode: str = "screen"  # "screen" (←左/→右) or "relative" (顺风/逆风)
    angle_min: float = 10.0
    angle_max: float = 85.0
    calibrated_screen_px: float = 800.0  # 1 屏对应的屏幕像素宽度（用于手动选点记忆）
    capture_mode: str = "auto"  # "auto" (自动识别游戏/模拟器窗口) or "manual" (手动F3框选)
    game_region: Optional[List[int]] = None  # [x, y, w, h] 手动框选时的全局桌面坐标
    self_team: str = "blue"  # "blue" or "red"
    record_matches: bool = True  # 自动记录每局遥测日志与关键帧到 battle_logs/
    # Pure-touch ADB Sniper / True Ballistic AI Auto-Farm preferences
    farm_adb_path: str = ""
    farm_device_serial: str = ""
    farm_combat_mode: str = "sniper_farm"   # "sniper_farm" | "ballistic_ai"
    farm_use_sniper: bool = True            # True = 优先使用神枪手（无手持武器/无技能可取消）
    farm_afk_turn_action: str = "self_damage"  # "self_damage" | "dig_bury" | "pass_turn"
    farm_ballistic_props: bool = True
    farm_ballistic_ult: bool = True
    farm_power_ms_per_force: float = 51.25
    farm_self_buff_taps: int = 2
    farm_self_move_ms: int = 240
    farm_self_fire_hold_ms: int = 65
    farm_max_matches: int = 0
    farm_auto_popups: bool = True
    farm_quick_flip: bool = True
    # Dedicated Active PvP Combat AI (`⚔ 对战` tab — playing to WIN, never swaps bag gear!)
    pvp_emulator_index: int = 0
    pvp_server_id: str = "qseven"
    pvp_account_id: str = ""
    pvp_auto_boot: bool = True
    pvp_auto_login: bool = True
    pvp_auto_room: bool = True
    pvp_watchdog: bool = True
    pvp_post_action: str = "none"           # "none" | "close_app" | "quit_emulator"
    pvp_tactic: str = "smart_siege"         # "smart_siege" | "high_lob"
    pvp_allow_slope_walk: bool = True       # 左右走位找斜坡拓展武器限制角度
    pvp_allow_flight_escape: bool = True    # 不可破坏障碍/死角卡位时自动用【飞行】安全换位
    pvp_use_props: bool = True
    pvp_use_ult: bool = True
    pvp_ult_pierces_terrain: bool = False   # 穿墙/无视地形类大招：遇障碍也直接放大招
    pvp_power_ms_per_force: float = 51.25
    pvp_power_offset_ms: float = 160.0
    pvp_max_matches: int = 1                # Default 1 match (win current match & stop; 0 = continuous PvP)
    pvp_auto_start_room: bool = True
    pvp_quick_flip: bool = True
    pvp_auto_popups: bool = True
    # Full-lifecycle Automation Agent preferences
    auto_mode: str = "full"                # "full" (一键全自动一条龙) or "room" (房间内接管)
    auto_emulator_index: int = 0
    auto_server_id: str = "qseven"
    auto_account_id: str = ""
    auto_boot_emulator: bool = True
    auto_launch_login: bool = True
    auto_daily_signin: bool = True
    auto_verify_loadout: bool = True
    auto_stop_missing_loadout: bool = False
    auto_enter_room: bool = True
    auto_watchdog: bool = True
    auto_respect_quota: bool = True
    auto_post_action: str = "none"         # "none" | "continue_farming" | "close_app" | "quit_emulator"
    auto_concurrent_multi: bool = False
    profiles: List[ServerProfile] = field(default_factory=build_default_profiles)

    def get_profile(self, name: str) -> ServerProfile:
        for p in self.profiles:
            if p.name == name:
                return p
        return self.profiles[0]

    def upsert_profile(self, profile: ServerProfile) -> None:
        for i, p in enumerate(self.profiles):
            if p.name == profile.name:
                self.profiles[i] = profile
                return
        self.profiles.append(profile)

    def delete_profile(self, name: str) -> bool:
        for i, p in enumerate(self.profiles):
            if p.name == name and not p.builtin:
                del self.profiles[i]
                if self.active_profile == name:
                    self.active_profile = self.profiles[0].name
                return True
        return False

    def save(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path is not None else resolve_user_data_file("profiles.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_profile": self.active_profile,
            "always_on_top": self.always_on_top,
            "global_hotkeys": self.global_hotkeys,
            "auto_mini_hud": self.auto_mini_hud,
            "hud_pos": self.hud_pos,
            "wind_mode": self.wind_mode,
            "angle_min": self.angle_min,
            "angle_max": self.angle_max,
            "calibrated_screen_px": self.calibrated_screen_px,
            "capture_mode": self.capture_mode,
            "game_region": self.game_region,
            "self_team": self.self_team,
            "record_matches": self.record_matches,
            "farm_adb_path": self.farm_adb_path,
            "farm_device_serial": self.farm_device_serial,
            "farm_combat_mode": self.farm_combat_mode,
            "farm_use_sniper": self.farm_use_sniper,
            "farm_afk_turn_action": self.farm_afk_turn_action,
            "farm_ballistic_props": self.farm_ballistic_props,
            "farm_ballistic_ult": self.farm_ballistic_ult,
            "farm_power_ms_per_force": self.farm_power_ms_per_force,
            "farm_self_buff_taps": self.farm_self_buff_taps,
            "farm_self_move_ms": self.farm_self_move_ms,
            "farm_self_fire_hold_ms": self.farm_self_fire_hold_ms,
            "farm_max_matches": self.farm_max_matches,
            "farm_auto_popups": self.farm_auto_popups,
            "farm_quick_flip": self.farm_quick_flip,
            "pvp_emulator_index": self.pvp_emulator_index,
            "pvp_server_id": self.pvp_server_id,
            "pvp_account_id": self.pvp_account_id,
            "pvp_auto_boot": self.pvp_auto_boot,
            "pvp_auto_login": self.pvp_auto_login,
            "pvp_auto_room": self.pvp_auto_room,
            "pvp_watchdog": self.pvp_watchdog,
            "pvp_post_action": self.pvp_post_action,
            "pvp_tactic": self.pvp_tactic,
            "pvp_allow_slope_walk": self.pvp_allow_slope_walk,
            "pvp_allow_flight_escape": self.pvp_allow_flight_escape,
            "pvp_use_props": self.pvp_use_props,
            "pvp_use_ult": self.pvp_use_ult,
            "pvp_ult_pierces_terrain": self.pvp_ult_pierces_terrain,
            "pvp_power_ms_per_force": self.pvp_power_ms_per_force,
            "pvp_power_offset_ms": self.pvp_power_offset_ms,
            "pvp_max_matches": self.pvp_max_matches,
            "pvp_auto_start_room": self.pvp_auto_start_room,
            "pvp_quick_flip": self.pvp_quick_flip,
            "pvp_auto_popups": self.pvp_auto_popups,
            "auto_mode": self.auto_mode,
            "auto_emulator_index": self.auto_emulator_index,
            "auto_server_id": self.auto_server_id,
            "auto_account_id": self.auto_account_id,
            "auto_boot_emulator": self.auto_boot_emulator,
            "auto_launch_login": self.auto_launch_login,
            "auto_daily_signin": self.auto_daily_signin,
            "auto_verify_loadout": self.auto_verify_loadout,
            "auto_stop_missing_loadout": self.auto_stop_missing_loadout,
            "auto_enter_room": self.auto_enter_room,
            "auto_watchdog": self.auto_watchdog,
            "auto_respect_quota": self.auto_respect_quota,
            "auto_post_action": self.auto_post_action,
            "auto_concurrent_multi": self.auto_concurrent_multi,
            "profiles": [p.to_dict() for p in self.profiles],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        target = Path(path) if path is not None else resolve_user_data_file("profiles.json")
        defaults = build_default_profiles()
        if not target.exists():
            cfg = cls(profiles=defaults)
            return cfg
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            loaded = [ServerProfile.from_dict(item) for item in data.get("profiles", [])]
            # Ensure all built-in presets exist even if user file is older
            existing_names = {p.name for p in loaded}
            merged = list(loaded)
            for bp in defaults:
                if bp.name not in existing_names:
                    merged.insert(0, bp)
            cfg = cls(
                active_profile=str(data.get("active_profile", defaults[0].name)),
                always_on_top=bool(data.get("always_on_top", True)),
                global_hotkeys=bool(data.get("global_hotkeys", True)),
                auto_mini_hud=bool(data.get("auto_mini_hud", True)),
                hud_pos=list(data["hud_pos"]) if isinstance(data.get("hud_pos"), list) and len(data["hud_pos"]) == 2 else None,
                wind_mode=str(data.get("wind_mode", "screen")),
                angle_min=float(data.get("angle_min", 10.0)),
                angle_max=float(data.get("angle_max", 85.0)),
                calibrated_screen_px=float(data.get("calibrated_screen_px", 800.0)),
                capture_mode=str(data.get("capture_mode", "auto")) if str(data.get("capture_mode", "auto")) in ("auto", "manual", "adb") else "auto",
                game_region=list(data["game_region"]) if isinstance(data.get("game_region"), list) and len(data["game_region"]) == 4 else None,
                self_team=str(data.get("self_team", "blue")),
                record_matches=bool(data.get("record_matches", True)),
                farm_adb_path=str(data.get("farm_adb_path", "")),
                farm_device_serial=str(data.get("farm_device_serial", "")),
                farm_combat_mode=(
                    str(data.get("farm_combat_mode", "sniper_farm"))
                    if str(data.get("farm_combat_mode", "sniper_farm")) in ("sniper_farm", "ballistic_ai")
                    else "sniper_farm"
                ),
                farm_use_sniper=bool(data.get("farm_use_sniper", True)),
                farm_afk_turn_action=(
                    str(data.get("farm_afk_turn_action", "self_damage"))
                    if str(data.get("farm_afk_turn_action", "self_damage"))
                    in ("self_damage", "dig_bury", "pass_turn")
                    else "self_damage"
                ),
                farm_ballistic_props=bool(data.get("farm_ballistic_props", True)),
                farm_ballistic_ult=bool(data.get("farm_ballistic_ult", True)),
                farm_power_ms_per_force=(
                    51.25
                    if abs(float(data.get("farm_power_ms_per_force", 51.25)) - 50.0) < 1e-6
                    else max(42.0, min(60.0, float(data.get("farm_power_ms_per_force", 51.25))))
                ),
                farm_self_buff_taps=max(1, min(3, int(data.get("farm_self_buff_taps", 2)))),
                farm_self_move_ms=max(0, min(800, int(data.get("farm_self_move_ms", 240)))),
                farm_self_fire_hold_ms=max(25, min(250, int(data.get("farm_self_fire_hold_ms", 65)))),
                farm_max_matches=max(0, int(data.get("farm_max_matches", 0))),
                farm_auto_popups=bool(data.get("farm_auto_popups", True)),
                farm_quick_flip=bool(data.get("farm_quick_flip", True)),
                pvp_emulator_index=max(0, int(data.get("pvp_emulator_index", data.get("auto_emulator_index", 0)))),
                pvp_server_id=str(data.get("pvp_server_id", data.get("auto_server_id", "qseven"))).strip() or "qseven",
                pvp_account_id=str(data.get("pvp_account_id", data.get("auto_account_id", ""))).strip(),
                pvp_auto_boot=bool(data.get("pvp_auto_boot", True)),
                pvp_auto_login=bool(data.get("pvp_auto_login", True)),
                pvp_auto_room=bool(data.get("pvp_auto_room", True)),
                pvp_watchdog=bool(data.get("pvp_watchdog", True)),
                pvp_post_action=(
                    str(data.get("pvp_post_action", "none"))
                    if str(data.get("pvp_post_action", "none")) in ("none", "close_app", "quit_emulator")
                    else "none"
                ),
                pvp_tactic=(
                    str(data.get("pvp_tactic", "smart_siege"))
                    if str(data.get("pvp_tactic", "smart_siege")) in ("smart_siege", "high_lob")
                    else "smart_siege"
                ),
                pvp_allow_slope_walk=bool(data.get("pvp_allow_slope_walk", True)),
                pvp_allow_flight_escape=bool(data.get("pvp_allow_flight_escape", True)),
                pvp_use_props=bool(data.get("pvp_use_props", True)),
                pvp_use_ult=bool(data.get("pvp_use_ult", True)),
                pvp_ult_pierces_terrain=bool(data.get("pvp_ult_pierces_terrain", False)),
                pvp_power_ms_per_force=(
                    51.25
                    if (
                        abs(float(data.get("pvp_power_ms_per_force", 51.25)) - 50.0) < 1e-6
                        and abs(float(data.get("pvp_power_offset_ms", 160.0)) - 240.0) < 1e-6
                    )
                    else max(42.0, min(60.0, float(data.get("pvp_power_ms_per_force", 51.25))))
                ),
                pvp_power_offset_ms=(
                    160.0
                    if (
                        abs(float(data.get("pvp_power_ms_per_force", 51.25)) - 50.0) < 1e-6
                        and abs(float(data.get("pvp_power_offset_ms", 160.0)) - 240.0) < 1e-6
                    )
                    else max(-150.0, min(450.0, float(data.get("pvp_power_offset_ms", 160.0))))
                ),
                pvp_max_matches=max(0, int(data.get("pvp_max_matches", 1))),
                pvp_auto_start_room=bool(data.get("pvp_auto_start_room", True)),
                pvp_quick_flip=bool(data.get("pvp_quick_flip", True)),
                pvp_auto_popups=bool(data.get("pvp_auto_popups", True)),
                auto_mode=str(data.get("auto_mode", "full")) if str(data.get("auto_mode", "full")) in ("full", "room") else "full",
                auto_emulator_index=max(0, int(data.get("auto_emulator_index", 0))),
                auto_server_id=str(data.get("auto_server_id", "qseven")).strip() or "qseven",
                auto_account_id=str(data.get("auto_account_id", "")).strip(),
                auto_boot_emulator=bool(data.get("auto_boot_emulator", True)),
                auto_launch_login=bool(data.get("auto_launch_login", True)),
                auto_daily_signin=bool(data.get("auto_daily_signin", True)),
                auto_verify_loadout=bool(data.get("auto_verify_loadout", True)),
                auto_stop_missing_loadout=bool(data.get("auto_stop_missing_loadout", False)),
                auto_enter_room=bool(data.get("auto_enter_room", True)),
                auto_watchdog=bool(data.get("auto_watchdog", True)),
                auto_respect_quota=bool(data.get("auto_respect_quota", True)),
                auto_post_action=(
                    str(data.get("auto_post_action", "none"))
                    if str(data.get("auto_post_action", "none"))
                    in ("none", "continue_farming", "close_app", "quit_emulator")
                    else "none"
                ),
                auto_concurrent_multi=bool(data.get("auto_concurrent_multi", False)),
                profiles=merged or defaults,
            )
            if not any(p.name == cfg.active_profile for p in cfg.profiles):
                cfg.active_profile = cfg.profiles[0].name
            return cfg
        except Exception:
            return cls(profiles=defaults)
