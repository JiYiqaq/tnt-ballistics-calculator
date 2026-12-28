# -*- coding: utf-8 -*-
"""High-density per-match structured telemetry & keyframe recorder for `⚔ 对战` and `🤖 挂机`.

Mirrors the richness of `MatchRecorder` (`🎯 辅助`) for automated PvP & AFK matches:
- Stores every match under `battle_logs/auto_matches/auto_match_YYYYMMDD_HHMMSS_mmm_NN/`
  containing:
  - `events.jsonl`: `match_start`, `team_locked`, `ballistic_turn`, `sniper_turn`, `afk_turn`,
    `popup`, `anomaly`, and `match_end` (all stamped with `app_version`).
  - `frames/*.jpg`: full-resolution 1080p snapshots at every decision milestone
    (PvP turn start, pre-fire locked angle/skills, post-shot crimson mark & trajectory;
    AFK sniper lock, post-shot, popup/disconnect/stuck anomalies).
- Appends one summary line per match to `battle_logs/auto_matches/index.jsonl`.
- Enforces strict rolling match-count retention (`max_matches=200` by default): when the
  201st match starts, the oldest `auto_match_*` directory is automatically removed.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .match_recorder import (
    ARCHIVE_SCREEN_JPG_QUALITY,
    DEFAULT_MAX_TOTAL_LOG_MB,
    DEFAULT_UNIFIED_MAX_MATCHES,
    enforce_logs_disk_budget,
    prune_unified_matches,
    save_full_screen_jpg,
    trim_log_file_if_needed,
)
from .version import APP_VERSION

AUTO_MATCH_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_RECORDED_MATCHES = DEFAULT_UNIFIED_MAX_MATCHES
DEFAULT_MAX_FRAMES_PER_AUTO_MATCH = 120
_MAX_EVENTS_PER_AUTO_MATCH = 2000
_MAX_PREBATTLE_IMAGES = 100


def _wall_iso_ms() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class AutoBattleMatchRecorder:
    """Per-match structured JSONL + full-screen JPEG archive for Battle AI & Auto Farm."""

    def __init__(
        self,
        base_dir: Optional[Path],
        *,
        enabled: bool = True,
        max_matches: Optional[int] = DEFAULT_MAX_RECORDED_MATCHES,
        max_frames_per_match: int = DEFAULT_MAX_FRAMES_PER_AUTO_MATCH,
        max_total_mb: Optional[float] = None,
    ) -> None:
        self.base_dir: Optional[Path] = Path(base_dir) if base_dir is not None else None
        self.enabled: bool = bool(enabled and self.base_dir is not None)
        self.max_matches: Optional[int] = (
            int(max_matches) if (max_matches is not None and int(max_matches) > 0) else None
        )
        self.max_frames_per_match: int = max(0, int(max_frames_per_match))
        self.max_total_mb: Optional[float] = (
            float(max_total_mb) if (max_total_mb is not None and float(max_total_mb) > 0) else None
        )

        self._seq: int = 0
        self._active: bool = False
        self._match_id: str = ""
        self._match_dir: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._events_path: Optional[Path] = None
        self._start_ts: float = 0.0
        self._started_iso: str = ""
        self._combat_mode: str = "sniper_farm"
        self._team: str = ""
        self._turn_seq: int = 0
        self._frame_seq: int = 0
        self._event_seq: int = 0
        self._counts: Dict[str, int] = {}

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_match_dir(self) -> Optional[Path]:
        return self._match_dir

    def _write_event(self, payload: Dict[str, Any]) -> None:
        if not self.enabled or not self._active or self._events_path is None:
            return
        if self._event_seq >= _MAX_EVENTS_PER_AUTO_MATCH and payload.get("event") != "match_end":
            return
        try:
            with self._events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._event_seq += 1
        except Exception:
            pass

    def _prune_old_matches(self) -> None:
        if not self.enabled or self.base_dir is None:
            return
        if not self.base_dir.is_dir():
            return
        try:
            if self.max_matches is not None:
                if self.base_dir.name == "auto_matches":
                    prune_unified_matches(
                        self.base_dir.parent,
                        self.max_matches,
                        active_match_dir=self._match_dir,
                        keep_slots_for_new=1,
                    )
                else:
                    dirs = sorted(
                        [
                            p
                            for p in self.base_dir.iterdir()
                            if p.is_dir() and p.name.startswith("auto_match_") and p != self._match_dir
                        ],
                        key=lambda p: p.name,
                    )
                    while len(dirs) >= self.max_matches:
                        oldest = dirs.pop(0)
                        shutil.rmtree(oldest, ignore_errors=True)
            if self.max_total_mb is not None:
                logs_root = self.base_dir.parent if self.base_dir.name == "auto_matches" else self.base_dir
                enforce_logs_disk_budget(
                    logs_root,
                    self.max_total_mb,
                    active_dirs=[self._match_dir],
                )
        except Exception:
            pass

    def _collect_recent_prebattle_refs(self, now_dt: datetime, window_s: float = 180.0) -> List[Dict[str, Any]]:
        """Attach lightweight pointers to pre-battle events recorded right before this match opened."""
        if self.base_dir is None or self.base_dir.name != "auto_matches":
            return []
        pb_log = self.base_dir.parent / "auto_farm" / "prebattle_events.jsonl"
        if not pb_log.is_file():
            return []
        refs: List[Dict[str, Any]] = []
        try:
            lines = pb_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                w_ts = str(row.get("wall_ts") or "")
                if not w_ts:
                    continue
                ev_dt = datetime.fromisoformat(w_ts)
                delta = (now_dt - ev_dt).total_seconds()
                if -5.0 <= delta <= window_s:
                    refs.append(
                        {
                            "wall_ts": w_ts,
                            "tag": row.get("tag"),
                            "detail": row.get("detail"),
                            "frame": row.get("frame"),
                        }
                    )
        except Exception:
            pass
        return refs[-8:]

    def begin_match(
        self,
        *,
        combat_mode: str,
        device_label: str = "",
        config_summary: Optional[Dict[str, Any]] = None,
        first_frame: Optional[np.ndarray] = None,
    ) -> Optional[Path]:
        if not self.enabled or self.base_dir is None:
            return None
        if self._active:
            self.end_match(reason="interrupted_by_new_match")

        self._prune_old_matches()
        self._seq += 1
        dt = datetime.now()
        base_id = f"{dt.strftime('auto_match_%Y%m%d_%H%M%S')}_{dt.microsecond // 1000:03d}_{self._seq:02d}"
        match_id = base_id
        suffix = 1
        while (self.base_dir / match_id).exists():
            match_id = f"{base_id}_{suffix}"
            suffix += 1

        mdir = self.base_dir / match_id
        fdir = mdir / "frames"
        try:
            fdir.mkdir(parents=True, exist_ok=True)
        except Exception:
            return None

        self._active = True
        self._match_id = match_id
        self._match_dir = mdir
        self._frames_dir = fdir
        self._events_path = mdir / "events.jsonl"
        self._start_ts = time.monotonic()
        self._started_iso = dt.isoformat(timespec="seconds")
        self._combat_mode = str(combat_mode or "sniper_farm")
        self._team = ""
        self._turn_seq = 0
        self._frame_seq = 0
        self._event_seq = 0
        self._counts = {
            "ballistic_turns": 0,
            "sniper_turns": 0,
            "self_damage_turns": 0,
            "dig_bury_turns": 0,
            "pass_turns": 0,
            "popups": 0,
            "anomalies": 0,
        }

        open_frame_rel = self.save_frame(first_frame, "match_open") if first_frame is not None else None
        recent_pb = self._collect_recent_prebattle_refs(dt)
        start_ev: Dict[str, Any] = {
            "event": "match_start",
            "schema": AUTO_MATCH_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "match_id": match_id,
            "started_at": self._started_iso,
            "wall_ts": _wall_iso_ms(),
            "combat_mode": self._combat_mode,
            "device_label": device_label,
            "config": config_summary or {},
            "open_frame": open_frame_rel,
        }
        if recent_pb:
            start_ev["recent_prebattle"] = recent_pb
        self._write_event(start_ev)
        return mdir

    def save_frame(
        self,
        frame_u8: Optional[np.ndarray],
        tag: str,
        *,
        quality: int = ARCHIVE_SCREEN_JPG_QUALITY,
    ) -> Optional[str]:
        """Save a crisp 720p-capped frame inside the active match's `frames/` folder and return its relative path."""
        if not self.enabled or not self._active or self._frames_dir is None or frame_u8 is None:
            return None
        if not isinstance(frame_u8, np.ndarray) or frame_u8.ndim != 3:
            return None
        if self.max_frames_per_match > 0 and self._frame_seq >= self.max_frames_per_match:
            return None
        self._frame_seq += 1
        safe = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:40] or "frame"
        fname = f"f{self._frame_seq:03d}_{safe}.jpg"
        out = self._frames_dir / fname
        try:
            if save_full_screen_jpg(out, frame_u8, quality=quality):
                return f"frames/{fname}"
        except Exception:
            pass
        return None

    def record_team_locked(self, team: str, confidence: int, source: str) -> None:
        if not self._active:
            return
        self._team = team
        self._write_event(
            {
                "event": "team_locked",
                "t": round(max(0.0, time.monotonic() - self._start_ts), 2),
                "wall_ts": _wall_iso_ms(),
                "team": team,
                "confidence": int(confidence),
                "source": source,
            }
        )

    def record_ballistic_turn(
        self,
        *,
        telemetry: Dict[str, Any],
        start_frame: Optional[np.ndarray] = None,
        pre_fire_frame: Optional[np.ndarray] = None,
        post_shot_frame: Optional[np.ndarray] = None,
    ) -> None:
        if not self._active:
            return
        self._turn_seq += 1
        self._counts["ballistic_turns"] = self._counts.get("ballistic_turns", 0) + 1
        t_idx = self._turn_seq
        frames: Dict[str, str] = {}
        if start_frame is not None:
            rel = self.save_frame(start_frame, f"t{t_idx:02d}_pvp_start")
            if rel:
                frames["turn_start"] = rel
        if pre_fire_frame is not None:
            rel = self.save_frame(pre_fire_frame, f"t{t_idx:02d}_pvp_pre_fire")
            if rel:
                frames["pre_fire"] = rel
        if post_shot_frame is not None:
            rel = self.save_frame(post_shot_frame, f"t{t_idx:02d}_pvp_post_shot")
            if rel:
                frames["post_shot"] = rel

        row: Dict[str, Any] = {
            "event": "ballistic_turn",
            "app_version": APP_VERSION,
            "turn_idx": t_idx,
            "t": round(max(0.0, time.monotonic() - self._start_ts), 2),
            "wall_ts": _wall_iso_ms(),
            "frames": frames,
        }
        row.update(telemetry)
        self._write_event(row)

    def record_afk_turn(
        self,
        *,
        kind: str,
        telemetry: Dict[str, Any],
        key_frame: Optional[np.ndarray] = None,
        post_frame: Optional[np.ndarray] = None,
    ) -> None:
        if not self._active:
            return
        self._turn_seq += 1
        key_map = {
            "sniper": "sniper_turns",
            "self_damage": "self_damage_turns",
            "dig_bury": "dig_bury_turns",
            "pass_turn": "pass_turns",
        }
        cnt_key = key_map.get(kind, "self_damage_turns")
        self._counts[cnt_key] = self._counts.get(cnt_key, 0) + 1
        t_idx = self._turn_seq
        frames: Dict[str, str] = {}
        if key_frame is not None:
            rel = self.save_frame(key_frame, f"t{t_idx:02d}_{kind}_key")
            if rel:
                frames["key"] = rel
        if post_frame is not None:
            rel = self.save_frame(post_frame, f"t{t_idx:02d}_{kind}_post")
            if rel:
                frames["post_shot"] = rel

        row: Dict[str, Any] = {
            "event": "sniper_turn" if kind == "sniper" else "afk_turn",
            "app_version": APP_VERSION,
            "turn_idx": t_idx,
            "kind": kind,
            "t": round(max(0.0, time.monotonic() - self._start_ts), 2),
            "wall_ts": _wall_iso_ms(),
            "frames": frames,
        }
        row.update(telemetry)
        self._write_event(row)

    def record_anomaly(
        self,
        *,
        tag: str,
        detail: str = "",
        frame: Optional[np.ndarray] = None,
        is_popup: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._active:
            return
        if is_popup:
            self._counts["popups"] = self._counts.get("popups", 0) + 1
        else:
            self._counts["anomalies"] = self._counts.get("anomalies", 0) + 1
        rel = self.save_frame(frame, tag) if frame is not None else None
        row: Dict[str, Any] = {
            "event": "popup" if is_popup else "anomaly",
            "app_version": APP_VERSION,
            "t": round(max(0.0, time.monotonic() - self._start_ts), 2),
            "wall_ts": _wall_iso_ms(),
            "tag": tag,
            "detail": detail,
            "frame": rel,
        }
        if extra:
            row.update(extra)
        self._write_event(row)

    def end_match(self, *, reason: str = "completed", extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if not self._active or self.base_dir is None:
            return None
        duration_s = round(max(0.0, time.monotonic() - self._start_ts), 1)
        summary: Dict[str, Any] = {
            "event": "match_end",
            "schema": AUTO_MATCH_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "match_id": self._match_id,
            "combat_mode": self._combat_mode,
            "team": self._team,
            "started_at": self._started_iso,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "duration_s": duration_s,
            "end_reason": reason,
            "turns_total": self._turn_seq,
            "frames_saved": self._frame_seq,
            **self._counts,
        }
        if extra:
            summary.update(extra)
        self._write_event(summary)

        # Write summary.json inside match dir and append index.jsonl
        try:
            if self._match_dir is not None:
                (self._match_dir / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            idx_path = self.base_dir / "index.jsonl"
            trim_log_file_if_needed(idx_path)
            idx_row = {k: v for k, v in summary.items() if k != "event"}
            with idx_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(idx_row, ensure_ascii=False) + "\n")
        except Exception:
            pass

        self._active = False
        self._match_dir = None
        self._frames_dir = None
        self._events_path = None
        return summary


def record_prebattle_event(
    debug_dir: Optional[Path],
    *,
    tag: str,
    detail: str,
    frame: Optional[np.ndarray] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Record a pre-battle loadout/sign-in anomaly event + full-screen snapshot under `battle_logs/auto_farm/`."""
    if debug_dir is None:
        return None
    saved_path: Optional[Path] = None
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        if frame is not None and isinstance(frame, np.ndarray) and frame.ndim == 3:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            safe = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:36] or "prebattle"
            out = debug_dir / f"prebattle_{ts}_{safe}.jpg"
            if save_full_screen_jpg(out, frame, quality=ARCHIVE_SCREEN_JPG_QUALITY):
                saved_path = out
            pb_jpgs = sorted(debug_dir.glob("prebattle_*.jpg"), key=lambda p: p.name)
            while len(pb_jpgs) > _MAX_PREBATTLE_IMAGES:
                oldest = pb_jpgs.pop(0)
                oldest.unlink(missing_ok=True)

        log_path = debug_dir / "prebattle_events.jsonl"
        if log_path.exists() and log_path.stat().st_size > 524_288:
            tail = log_path.read_bytes()[-262_144:]
            nl = tail.find(b"\n")
            log_path.write_bytes(tail[nl + 1 :] if nl >= 0 else tail)

        row: Dict[str, Any] = {
            "app_version": APP_VERSION,
            "wall_ts": _wall_iso_ms(),
            "tag": tag,
            "detail": detail,
            "frame": saved_path.name if saved_path is not None else None,
        }
        if extra:
            row.update(extra)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return saved_path
