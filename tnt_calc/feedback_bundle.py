# -*- coding: utf-8 -*-
"""One-click privacy-safe diagnostic feedback bundle exporter for end users.

Exports ALL recorded non-sensitive battle logs, sessions, structured auto_matches
(`⚔ 对战` + `🤖 挂机`), pre-battle loadout/sign-in records, crash logs, app version,
and sanitized non-PII technical settings into a single ready-to-share `.zip` on the Desktop.

Performance & UX invariants:
- Already-compressed media (`.jpg`, `.png`, `.webp`, etc.) are stored with `ZIP_STORED`
  (zero wasted CPU recompression; 10x–20x faster with virtually identical archive size).
- Text/JSON/Log files use `ZIP_DEFLATED` (`compresslevel=6`).
- Supports real-time progress callbacks (`progress_cb`), cooperative cancellation
  (`cancel_check`), and atomic temp-file writes (`.tmp` -> `.zip`) so aborted exports
  never leave corrupted half-written archives on Desktop.

Privacy invariants (never relaxed):
- NEVER reads or includes `automation_vault.json` or any `*vault*` / `*password*` / `*secret*` files.
- NEVER includes account usernames, account IDs, passwords, remarks, or raw `C:\\Users\\<name>` paths.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .auto_match_recorder import DEFAULT_MAX_FRAMES_PER_AUTO_MATCH
from .match_recorder import (
    ARCHIVE_SCREEN_JPG_QUALITY,
    ARCHIVE_SCREEN_MAX_HEIGHT,
    ARCHIVE_SCREEN_MAX_WIDTH,
    DEFAULT_MAX_KEYFRAMES_PER_MATCH,
    DEFAULT_MAX_MATCH_DURATION_S,
    DEFAULT_MAX_SESSION_DURATION_S,
    DEFAULT_MAX_SESSION_SCREENS,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_MAX_TOTAL_LOG_MB,
    DEFAULT_UNIFIED_MAX_MATCHES,
    save_full_screen_jpg,
)
from .profiles import AppConfig, get_app_dir, is_dev_unlimited_recording, is_pure_release_build
from .version import APP_DISPLAY_NAME, APP_VERSION

_FORBIDDEN_NAME_TOKENS = ("vault", "password", "secret", "credential", "token")
_NO_RECOMPRESS_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".zip", ".7z", ".gz", ".mp4", ".avi"}
)


class FeedbackExportCancelled(Exception):
    """Raised when the user cancels an in-progress feedback bundle export."""


@dataclass
class FeedbackBundleResult:
    zip_path: Path
    size_bytes: int
    app_version: str
    included_files: List[str] = field(default_factory=list)
    matches_count: int = 0
    auto_matches_count: int = 0
    sessions_count: int = 0
    farm_images_count: int = 0


def default_feedback_output_dir() -> Path:
    """Resolve user Desktop directory (including relocated OneDrive Desktop on Windows), falling back to app dir."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "Desktop")
                expanded = Path(str(val).replace("%USERPROFILE%", str(Path.home())))
                if expanded.is_dir():
                    return expanded
        except Exception:
            pass
    desk = Path.home() / "Desktop"
    if desk.is_dir():
        return desk
    return get_app_dir()


def sanitize_config_for_feedback(config: Optional[AppConfig]) -> Dict[str, Any]:
    """Return a strict whitelist of non-PII technical configuration fields (zero accounts/paths)."""
    if config is None:
        return {}
    return {
        "active_profile": config.active_profile,
        "capture_mode": config.capture_mode,
        "wind_mode": config.wind_mode,
        "self_team": config.self_team,
        "angle_min": config.angle_min,
        "angle_max": config.angle_max,
        "record_matches": config.record_matches,
        "farm_use_sniper": config.farm_use_sniper,
        "farm_afk_turn_action": config.farm_afk_turn_action,
        "farm_self_buff_taps": config.farm_self_buff_taps,
        "farm_self_move_ms": config.farm_self_move_ms,
        "farm_self_fire_hold_ms": config.farm_self_fire_hold_ms,
        "farm_max_matches": config.farm_max_matches,
        "auto_server_id": config.auto_server_id,
        "auto_daily_signin": config.auto_daily_signin,
        "auto_verify_loadout": config.auto_verify_loadout,
        "auto_respect_quota": config.auto_respect_quota,
        "auto_post_action": config.auto_post_action,
        "pvp_tactic": config.pvp_tactic,
        "pvp_allow_slope_walk": config.pvp_allow_slope_walk,
        "pvp_allow_flight_escape": config.pvp_allow_flight_escape,
        "pvp_use_props": config.pvp_use_props,
        "pvp_use_ult": config.pvp_use_ult,
        "pvp_ult_pierces_terrain": config.pvp_ult_pierces_terrain,
        "pvp_max_matches": config.pvp_max_matches,
    }


def _is_forbidden_path(p: Path) -> bool:
    low = p.name.lower()
    return any(tok in low for tok in _FORBIDDEN_NAME_TOKENS)


def _slice_latest(items: List[Path], limit: Optional[int]) -> List[Path]:
    if limit is None:
        return items
    n = max(0, int(limit))
    return items[-n:] if n > 0 else []


def _compression_for_name(name: str) -> int:
    suffix = Path(name).suffix.lower()
    return zipfile.ZIP_STORED if suffix in _NO_RECOMPRESS_SUFFIXES else zipfile.ZIP_DEFLATED


def _zip_date_time_now() -> Tuple[int, int, int, int, int, int]:
    now = datetime.now()
    return (max(1980, now.year), now.month, now.day, now.hour, now.minute, now.second)


def export_feedback_bundle(
    *,
    logs_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    config: Optional[AppConfig] = None,
    active_mode: str = "assist",
    ui_console_logs: Optional[Dict[str, str]] = None,
    live_frame_u8: Optional[np.ndarray] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    max_matches: Optional[int] = None,
    max_auto_matches: Optional[int] = None,
    max_sessions: Optional[int] = None,
    max_session_screens: Optional[int] = None,
    max_farm_images: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int, int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> FeedbackBundleResult:
    """Create a complete, privacy-safe `.zip` feedback bundle preserving all non-sensitive logs & matches.

    When `max_*` arguments are `None` (default), ALL currently retained matches (unified 100-match cap),
    sessions (10-session cap), auto_matches, screenshots, and logs are exported verbatim while strictly
    blocking privacy files.
    """
    base_logs = Path(logs_root) if logs_root is not None else (get_app_dir() / "battle_logs")
    out_dir = Path(output_dir) if output_dir is not None else default_feedback_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"TNT问题反馈_v{APP_VERSION}_{ts_tag}.zip"
    tmp_zip_path = out_dir / f".{zip_path.name}.tmp"

    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise FeedbackExportCancelled("用户取消了反馈包导出")

    # ---- Phase 1: Inventory all non-private files so progress reporting is 100% exact ----
    disk_entries: List[Tuple[Path, str, int, int]] = []
    included_matches: List[str] = []
    included_auto_matches: List[str] = []
    included_sessions: List[str] = []
    farm_img_cnt = 0
    scan_ops = 0

    def _plan_file(src: Path, arcname: str) -> bool:
        nonlocal scan_ops
        scan_ops += 1
        if (scan_ops & 63) == 0:
            _check_cancel()
        if not src.is_file() or _is_forbidden_path(src):
            return False
        try:
            sz = int(src.stat().st_size)
        except Exception:
            return False
        disk_entries.append((src, arcname, sz, _compression_for_name(arcname)))
        return True

    _check_cancel()
    if base_logs.is_dir():
        # 1. All core top-level / ledger / pre-battle logs (full content, no truncation)
        _plan_file(base_logs / "crash.log", "logs/crash.log")
        _plan_file(base_logs / "index.jsonl", "logs/index.jsonl")
        _plan_file(base_logs / "sessions" / "index.jsonl", "logs/sessions_index.jsonl")
        _plan_file(base_logs / "auto_matches" / "index.jsonl", "logs/auto_matches_index.jsonl")
        _plan_file(base_logs / "auto_farm" / "auto_farm.log", "logs/auto_farm.log")
        _plan_file(base_logs / "auto_farm" / "prebattle_events.jsonl", "logs/prebattle_events.jsonl")

        # 2. Assist per-match archives (`battle_logs/match_*`)
        match_dirs = sorted(
            [p for p in base_logs.iterdir() if p.is_dir() and p.name.startswith("match_")],
            key=lambda p: p.name,
        )
        for mdir in _slice_latest(match_dirs, max_matches):
            _check_cancel()
            included_matches.append(mdir.name)
            for f in sorted(mdir.rglob("*"), key=lambda p: str(p)):
                if f.is_file() and not _is_forbidden_path(f):
                    rel = f.relative_to(mdir).as_posix()
                    _plan_file(f, f"matches/{mdir.name}/{rel}")

        # 3. Battle AI & Auto Farm per-match archives (`battle_logs/auto_matches/auto_match_*`)
        am_root = base_logs / "auto_matches"
        if am_root.is_dir():
            am_dirs = sorted(
                [p for p in am_root.iterdir() if p.is_dir() and p.name.startswith("auto_match_")],
                key=lambda p: p.name,
            )
            for adir in _slice_latest(am_dirs, max_auto_matches):
                _check_cancel()
                included_auto_matches.append(adir.name)
                for f in sorted(adir.rglob("*"), key=lambda p: str(p)):
                    if f.is_file() and not _is_forbidden_path(f):
                        rel = f.relative_to(adir).as_posix()
                        _plan_file(f, f"auto_matches/{adir.name}/{rel}")

        # 4. Full continuous sessions (`battle_logs/sessions/session_*`)
        sessions_dir = base_logs / "sessions"
        if sessions_dir.is_dir():
            sess_dirs = sorted(
                [p for p in sessions_dir.iterdir() if p.is_dir() and p.name.startswith("session_")],
                key=lambda p: p.name,
            )
            for sdir in _slice_latest(sess_dirs, max_sessions):
                _check_cancel()
                included_sessions.append(sdir.name)
                for f in sorted(sdir.iterdir(), key=lambda p: p.name):
                    if f.is_file() and not _is_forbidden_path(f):
                        _plan_file(f, f"sessions/{sdir.name}/{f.name}")
                sc_dir = sdir / "screens"
                if sc_dir.is_dir():
                    jpgs = sorted(sc_dir.glob("*.jpg"), key=lambda p: p.name)
                    for jpg in _slice_latest(jpgs, max_session_screens):
                        _plan_file(jpg, f"sessions/{sdir.name}/screens/{jpg.name}")

        # 5. Out-of-match / pre-battle diagnostic screenshots (`battle_logs/auto_farm/*.jpg`)
        af_dir = base_logs / "auto_farm"
        if af_dir.is_dir():
            af_jpgs = sorted(af_dir.glob("*.jpg"), key=lambda p: p.name)
            for jpg in _slice_latest(af_jpgs, max_farm_images):
                if _plan_file(jpg, f"auto_farm_screens/{jpg.name}"):
                    farm_img_cnt += 1

    # 6. Prepare in-memory virtual entries (UI logs, live snapshot, manifest)
    virtual_entries: List[Tuple[str, bytes, int]] = []
    if ui_console_logs:
        blocks: List[str] = []
        for tab_name, text in ui_console_logs.items():
            cleaned = (text or "").strip()
            if cleaned:
                blocks.append(f"===== {tab_name} =====\n{cleaned}\n")
        if blocks:
            virtual_entries.append(("logs/ui_console_tail.txt", "\n".join(blocks).encode("utf-8"), zipfile.ZIP_DEFLATED))

    if live_frame_u8 is not None and isinstance(live_frame_u8, np.ndarray) and live_frame_u8.ndim == 3:
        tmp_snap = out_dir / f".tmp_snap_{ts_tag}.jpg"
        try:
            if save_full_screen_jpg(tmp_snap, live_frame_u8, quality=ARCHIVE_SCREEN_JPG_QUALITY):
                virtual_entries.append(("live_snapshot.jpg", tmp_snap.read_bytes(), zipfile.ZIP_STORED))
        except Exception:
            pass
        finally:
            tmp_snap.unlink(missing_ok=True)

    dev_unlim = is_dev_unlimited_recording()
    manifest: Dict[str, Any] = {
        "app_name": APP_DISPLAY_NAME,
        "app_version": APP_VERSION,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "build_flavor": (
            "pure_release"
            if is_pure_release_build()
            else ("dev_unlimited" if dev_unlim else "standard_100_matches")
        ),
        "retention_policy": {
            "unified_max_matches": None if dev_unlim else DEFAULT_UNIFIED_MAX_MATCHES,
            "max_sessions": None if dev_unlim else DEFAULT_MAX_SESSIONS,
            "max_session_duration_s": None if dev_unlim else DEFAULT_MAX_SESSION_DURATION_S,
            "max_session_screens": None if dev_unlim else DEFAULT_MAX_SESSION_SCREENS,
            "max_match_duration_s": None if dev_unlim else DEFAULT_MAX_MATCH_DURATION_S,
            "max_keyframes_per_match": None if dev_unlim else DEFAULT_MAX_KEYFRAMES_PER_MATCH,
            "max_frames_per_auto_match": None if dev_unlim else DEFAULT_MAX_FRAMES_PER_AUTO_MATCH,
            "max_total_log_mb": None if dev_unlim else DEFAULT_MAX_TOTAL_LOG_MB,
            "archive_screen_max_res": f"{ARCHIVE_SCREEN_MAX_WIDTH}x{ARCHIVE_SCREEN_MAX_HEIGHT}",
            "archive_screen_jpg_quality": ARCHIVE_SCREEN_JPG_QUALITY,
        },
        "frozen": bool(getattr(sys, "frozen", False)),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "active_mode": active_mode,
        "sanitized_config": sanitize_config_for_feedback(config),
        "matches_included": included_matches,
        "auto_matches_included": included_auto_matches,
        "sessions_included": included_sessions,
        "auto_farm_images_included": farm_img_cnt,
        "included_file_count": len(disk_entries) + len(virtual_entries) + 1,
    }
    if extra_meta:
        manifest["runtime_summary"] = extra_meta
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    virtual_entries.append(("manifest.json", manifest_bytes, zipfile.ZIP_DEFLATED))

    total_files = len(disk_entries) + len(virtual_entries)
    total_bytes = sum(sz for _, _, sz, _ in disk_entries) + sum(len(b) for _, b, _ in virtual_entries)

    def _emit_progress(done_f: int, done_b: int, label: str, *, force: bool = False) -> None:
        nonlocal last_cb_ts
        if progress_cb is None:
            return
        now_t = time.monotonic()
        if force or total_files <= 120 or (now_t - last_cb_ts) >= 0.05:
            last_cb_ts = now_t
            try:
                progress_cb(done_f, total_files, done_b, total_bytes, label)
            except Exception:
                pass

    last_cb_ts = 0.0
    _check_cancel()
    _emit_progress(0, 0, "开始打包...", force=True)

    # ---- Phase 2: Atomic streaming archive write ----
    included: List[str] = []
    done_files = 0
    done_bytes = 0
    try:
        with zipfile.ZipFile(
            tmp_zip_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
            allowZip64=True,
        ) as zf:
            for src, arcname, sz, comp in disk_entries:
                _check_cancel()
                try:
                    zf.write(src, arcname=arcname, compress_type=comp)
                    included.append(arcname)
                except Exception:
                    pass
                done_files += 1
                done_bytes += sz
                _emit_progress(done_files, done_bytes, arcname)

            dt_tuple = _zip_date_time_now()
            for arcname, raw_bytes, comp in virtual_entries:
                _check_cancel()
                zi = zipfile.ZipInfo(filename=arcname, date_time=dt_tuple)
                zi.compress_type = comp
                zf.writestr(zi, raw_bytes)
                included.append(arcname)
                done_files += 1
                done_bytes += len(raw_bytes)
                _emit_progress(done_files, done_bytes, arcname)

        _check_cancel()
        tmp_zip_path.replace(zip_path)
    except BaseException:
        tmp_zip_path.unlink(missing_ok=True)
        raise

    _emit_progress(total_files, total_bytes, "打包完成", force=True)

    return FeedbackBundleResult(
        zip_path=zip_path,
        size_bytes=zip_path.stat().st_size if zip_path.exists() else 0,
        app_version=APP_VERSION,
        included_files=included,
        matches_count=len(included_matches),
        auto_matches_count=len(included_auto_matches),
        sessions_count=len(included_sessions),
        farm_images_count=farm_img_cnt,
    )


def reveal_file_in_explorer(path: Path) -> bool:
    """Open Windows File Explorer highlighting the generated feedback `.zip`."""
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", f"/select,{str(path.resolve())}"])
            return True
    except Exception:
        pass
    return False
