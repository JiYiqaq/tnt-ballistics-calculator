# -*- coding: utf-8 -*-
"""High-density asynchronous battle & full-session telemetry/screen recorder.

Captures TWO complementary, cross-linked passive archives under `battle_logs/`:
1. **Continuous Full-Session Archive** (`sessions/session_YYYYMMDD_HHMMSS_mmm/`):
   - Records EVERY live tick (~4.2 FPS) across ALL game states (lobby, room, shop,
     matchmaking, loading, battle, cutscenes, victory/defeat settlement, popups).
   - Saves native-resolution crisp game-viewport screenshots (`screens/scr_XXXXXX_<tag>.jpg`,
     JPG q=90) continuously (~1 FPS outside battle, ~2 FPS in battle, boosted to full ~4.2 FPS
     during shot charging/launch/flight/impact bursts, scene switches, visual transitions,
     anomalies, and post-match settlement screens).
   - Logs all user/app interactions (`manual_team_override`, `enemy_cycle`, profile/region
     changes, window switches, live start/stop).
2. **Per-Match Lossless Archive** (`match_YYYYMMDD_HHMMSS_mmm_NN/`):
   - Logs EVERY battle tick to `events.jsonl` (both raw & smoothed detections, power-bar
     charging/last-shot force mark, visual motion delta, shot launch & post-impact phases,
     cross-linked to the session's native full-screen JPEG).
   - Saves unlimited lossless 1:1 RGB888 ROI keyframes (`frames/raw_XXXX_<tag>.png`:
     minimap + wind + PASS) every 1.0 s continuously AND immediately on match open,
     shot launch, +2.5 s / +4.5 s post-shot crater snapshots, turns, wind changes,
     distance jumps, anomalies, and manual overrides.

Strictly passive & local: only captures the tracked game viewport; all disk I/O and image
encoding run on a dedicated background daemon thread so the live HUD never stutters.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

from .physics import PhysicsParams
from .version import APP_VERSION
from .vision import SCENE_LABELS, FrameDetection, SceneClassification, TierRecommendation

RECORDER_SCHEMA_VERSION = "2.1"

# Unified rolling retention & archival defaults for standard users
DEFAULT_UNIFIED_MAX_MATCHES = 100
DEFAULT_MAX_SESSIONS = 10
DEFAULT_MAX_SESSION_DURATION_S = 1800.0  # Auto-rotate long Assist sessions every 30 min
DEFAULT_MAX_SESSION_SCREENS = 1500       # Or every 1,500 frames (~135 MB ceiling per segment)
DEFAULT_MAX_MATCH_DURATION_S = 1200.0    # Hard 20-min ceiling per Assist match (breaks phantom-battle deadlock)
DEFAULT_MAX_KEYFRAMES_PER_MATCH = 300    # Standard cap on non-forced periodic PNG keyframes per Assist match
DEFAULT_MAX_TOTAL_LOG_MB = 1024.0        # Global 1.0 GB hard disk ceiling across entire battle_logs/
ARCHIVE_SCREEN_MAX_WIDTH = 1280
ARCHIVE_SCREEN_MAX_HEIGHT = 720
ARCHIVE_SCREEN_JPG_QUALITY = 80

# Normalized power-bar interior coordinates:
# - `REAL_POWER_BAR_ROI`: calibrated directly on live 1920x1080 / 1736x976 TNT 16:9 gameplay frames
# - `POWER_BAR_ROI`: legacy synthetic ROI retained as automatic fallback
REAL_POWER_BAR_ROI = (0.2586, 0.920, 0.7252, 0.956)
POWER_BAR_ROI = (0.240, 0.878, 0.743, 0.912)


def _wall_iso_ms() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def compute_raw_rois_layout(
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    pass_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Optional[List[int]]]:
    """Compute exact slice rects for `pack_raw_rois_png` synchronously in O(1)."""
    mh, mw, _ = mm_rgb.shape
    wh, ww, _ = wind_rgb.shape
    pass_rect: Optional[List[int]] = None
    if pass_rgb is not None and pass_rgb.shape[0] > 0 and pass_rgb.shape[1] > 0:
        ph, pw = pass_rgb.shape[0], pass_rgb.shape[1]
        pass_rect = [mw + 2, wh + 2, pw, ph]
    return {
        "mm": [0, 0, mw, mh],
        "wind": [mw + 2, 0, ww, wh],
        "pass": pass_rect,
    }


def save_full_screen_jpg(
    out_path: Path,
    frame_u8: np.ndarray,
    quality: int = ARCHIVE_SCREEN_JPG_QUALITY,
    *,
    max_width: Optional[int] = ARCHIVE_SCREEN_MAX_WIDTH,
    max_height: Optional[int] = ARCHIVE_SCREEN_MAX_HEIGHT,
) -> bool:
    """Save RGB888 uint8 viewport frame as a crisp JPEG (downscaled to <=720p by default for compact storage)."""
    try:
        if frame_u8.ndim != 3 or frame_u8.shape[2] != 3:
            return False
        h, w, _ = frame_u8.shape
        if h < 20 or w < 30:
            return False
        arr = np.ascontiguousarray(frame_u8, dtype=np.uint8)
        raw = arr.tobytes()
        qi = QImage(raw, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        if (max_width is not None and max_width > 0 and w > max_width) or (
            max_height is not None and max_height > 0 and h > max_height
        ):
            tw = int(max_width) if (max_width is not None and max_width > 0) else w
            th = int(max_height) if (max_height is not None and max_height > 0) else h
            qi = qi.scaled(
                tw,
                th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return bool(qi.save(str(out_path), "JPG", int(max(50, min(100, quality)))))
    except Exception:
        return False


def _extract_match_ts_key(dir_name: str) -> str:
    for pref in ("auto_match_", "match_"):
        if dir_name.startswith(pref):
            return dir_name[len(pref) :]
    return dir_name


def _extract_auto_farm_img_ts(file_name: str) -> Optional[str]:
    """Extract `YYYYMMDD_HHMMSS` from `prebattle_YYYYMMDD_HHMMSS_...` or `YYYYMMDD_HHMMSS_...`."""
    stem = file_name
    if stem.startswith("prebattle_"):
        stem = stem[len("prebattle_") :]
    if len(stem) >= 15 and stem[:8].isdigit() and stem[8] == "_" and stem[9:15].isdigit():
        return stem[:15]
    return None


def trim_log_file_if_needed(
    path: Path,
    max_bytes: int = 1_048_576,
    keep_bytes: int = 524_288,
) -> None:
    """Keep append-only `.jsonl` / `.log` index files strictly bounded on clean newline boundaries."""
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            tail = path.read_bytes()[-keep_bytes:]
            nl = tail.find(b"\n")
            path.write_bytes(tail[nl + 1 :] if nl >= 0 else tail)
    except Exception:
        pass


def enforce_logs_disk_budget(
    logs_root: Path,
    max_total_mb: Optional[float],
    *,
    active_dirs: Optional[List[Optional[Path]]] = None,
) -> int:
    """Hard physical disk-budget circuit breaker across the ENTIRE `battle_logs/` directory tree.

    Scans `match_*`, `auto_matches/auto_match_*`, and `sessions/session_*` chronologically and evicts
    oldest non-active archives (then stale `auto_farm/*.jpg` if still over budget) until total disk
    usage under `logs_root` is `<= max_total_mb`.
    """
    if max_total_mb is None or float(max_total_mb) <= 0.0 or not logs_root.is_dir():
        return 0
    max_bytes = int(float(max_total_mb) * 1024 * 1024)

    protected: set[Path] = set()
    for ad in active_dirs or ():
        if ad is not None:
            try:
                protected.add(ad.resolve())
            except Exception:
                protected.add(ad)

    def _dir_size(d: Path) -> int:
        total_b = 0
        try:
            for f in d.rglob("*"):
                if f.is_file():
                    try:
                        total_b += f.stat().st_size
                    except Exception:
                        pass
        except Exception:
            pass
        return total_b

    def _ts_key(p: Path) -> Tuple[str, str]:
        nm = p.name
        for pref in ("auto_match_", "session_", "match_"):
            if nm.startswith(pref):
                return (nm[len(pref) :], nm)
        return (nm, nm)

    candidates: List[Path] = []
    try:
        for p in logs_root.iterdir():
            if p.is_dir() and p.name.startswith("match_"):
                if p.resolve() not in protected:
                    candidates.append(p)
        am_root = logs_root / "auto_matches"
        if am_root.is_dir():
            for p in am_root.iterdir():
                if p.is_dir() and p.name.startswith("auto_match_"):
                    if p.resolve() not in protected:
                        candidates.append(p)
        sess_root = logs_root / "sessions"
        if sess_root.is_dir():
            for p in sess_root.iterdir():
                if p.is_dir() and p.name.startswith("session_"):
                    if p.resolve() not in protected:
                        candidates.append(p)
    except Exception:
        return 0

    total = _dir_size(logs_root)
    if total <= max_bytes:
        return 0

    candidates.sort(key=_ts_key)
    removed = 0
    for oldest in candidates:
        if total <= max_bytes:
            break
        sz = _dir_size(oldest)
        shutil.rmtree(oldest, ignore_errors=True)
        total = max(0, total - sz)
        removed += 1

    # Final fallback: if still over budget after evicting non-active match/session dirs, trim oldest `auto_farm/*.jpg`
    if total > max_bytes:
        af_dir = logs_root / "auto_farm"
        if af_dir.is_dir():
            jpgs = sorted(af_dir.glob("*.jpg"), key=lambda p: p.name)
            while total > max_bytes and len(jpgs) > 10:
                old_j = jpgs.pop(0)
                try:
                    sz_j = old_j.stat().st_size
                except Exception:
                    sz_j = 0
                old_j.unlink(missing_ok=True)
                total = max(0, total - sz_j)
                removed += 1

    return removed


def prune_unified_matches(
    logs_root: Path,
    max_matches: Optional[int],
    *,
    active_match_dir: Optional[Path] = None,
    keep_slots_for_new: int = 1,
) -> int:
    """Enforce ONE unified chronological match cap across Assist (`match_*`) & Auto (`auto_matches/auto_match_*`).

    When matches are pruned to fit `max_matches`, also cleans up out-of-match `auto_farm/*.jpg` snapshots
    strictly older than the oldest retained match (keeping a 10-minute pre-battle grace buffer).
    """
    if max_matches is None or int(max_matches) <= 0:
        return 0
    cap = int(max_matches)
    if not logs_root.is_dir():
        return 0

    active_resolved: Optional[Path] = None
    if active_match_dir is not None:
        try:
            active_resolved = active_match_dir.resolve()
        except Exception:
            active_resolved = active_match_dir

    candidates: List[Path] = []
    active_exists = False
    try:
        for p in logs_root.iterdir():
            if p.is_dir() and p.name.startswith("match_"):
                if active_resolved is not None and p.resolve() == active_resolved:
                    active_exists = True
                else:
                    candidates.append(p)
        am_root = logs_root / "auto_matches"
        if am_root.is_dir():
            for p in am_root.iterdir():
                if p.is_dir() and p.name.startswith("auto_match_"):
                    if active_resolved is not None and p.resolve() == active_resolved:
                        active_exists = True
                    else:
                        candidates.append(p)
    except Exception:
        return 0

    candidates.sort(key=lambda p: (_extract_match_ts_key(p.name), p.name))
    target_existing = max(0, cap - max(0, int(keep_slots_for_new)) - (1 if active_exists else 0))
    removed = 0
    while len(candidates) > target_existing:
        oldest = candidates.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)
        removed += 1

    # Sync out-of-match `auto_farm/*.jpg` retention to the unified match time window once full
    if removed > 0 or (len(candidates) + (1 if active_exists else 0)) >= cap:
        af_dir = logs_root / "auto_farm"
        if af_dir.is_dir() and candidates:
            oldest_ts = _extract_match_ts_key(candidates[0].name)[:15]
            if len(oldest_ts) == 15 and oldest_ts[:8].isdigit() and oldest_ts[9:15].isdigit():
                try:
                    cutoff_dt = datetime.strptime(oldest_ts, "%Y%m%d_%H%M%S") - timedelta(minutes=10)
                    cutoff_str = cutoff_dt.strftime("%Y%m%d_%H%M%S")
                    for jpg in af_dir.glob("*.jpg"):
                        img_ts = _extract_auto_farm_img_ts(jpg.name)
                        if img_ts is not None and img_ts < cutoff_str:
                            jpg.unlink(missing_ok=True)
                except Exception:
                    pass
    return removed


def save_scene_thumb_png(out_path: Path, scene_rgb: np.ndarray) -> bool:
    """Save a compact downsampled full-screen viewport thumbnail PNG for scene-classifier debugging."""
    try:
        sh, sw, _ = scene_rgb.shape
        if sh < 20 or sw < 30:
            return False
        step = max(1, sh // 240)
        sub = scene_rgb[::step, ::step, :]
        u8 = np.ascontiguousarray(np.clip(np.rint(sub * 255.0), 0, 255).astype(np.uint8))
        h, w, _ = u8.shape
        raw = u8.tobytes()
        qi = QImage(raw, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        return bool(qi.save(str(out_path)))
    except Exception:
        return False


def pack_raw_rois_png(
    out_path: Path,
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    pass_rgb: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Optional[List[int]]]]:
    """Save lossless 1:1 RGB888 composite PNG of raw (un-annotated) ROIs and return exact slice rects."""
    try:
        mh, mw, _ = mm_rgb.shape
        wh, ww, _ = wind_rgb.shape
        ph, pw = (pass_rgb.shape[0], pass_rgb.shape[1]) if pass_rgb is not None else (0, 0)

        right_w = max(ww, pw)
        right_h = wh + (ph + 2 if pass_rgb is not None else 0)
        cw = mw + 2 + right_w
        ch = max(mh, right_h)

        buf = np.zeros((ch, cw, 3), dtype=np.uint8)
        buf[0:mh, 0:mw] = np.clip(np.rint(mm_rgb * 255.0), 0, 255).astype(np.uint8)
        buf[0:wh, mw + 2 : mw + 2 + ww] = np.clip(np.rint(wind_rgb * 255.0), 0, 255).astype(np.uint8)
        pass_rect: Optional[List[int]] = None
        if pass_rgb is not None and ph > 0 and pw > 0:
            py0 = wh + 2
            px0 = mw + 2
            buf[py0 : py0 + ph, px0 : px0 + pw] = np.clip(np.rint(pass_rgb * 255.0), 0, 255).astype(np.uint8)
            pass_rect = [px0, py0, pw, ph]

        buf = np.ascontiguousarray(buf)
        raw = buf.tobytes()
        qi = QImage(raw, cw, ch, cw * 3, QImage.Format.Format_RGB888).copy()
        if not qi.save(str(out_path)):
            return None
        return {
            "mm": [0, 0, mw, mh],
            "wind": [mw + 2, 0, ww, wh],
            "pass": pass_rect,
        }
    except Exception:
        return None


def load_raw_rois_png(
    png_path: Path,
    rois: Dict[str, Optional[List[int]]],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Reload exact lossless float32 [0,1] (mm_rgb, wind_rgb, pass_rgb) arrays from a saved raw keyframe."""
    im = QImage(str(png_path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = im.width(), im.height(), im.bytesPerLine()
    arr = np.frombuffer(im.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).astype(np.float32) / 255.0

    mx, my, mw, mh = rois["mm"]  # type: ignore[misc]
    wx, wy, ww, wh = rois["wind"]  # type: ignore[misc]
    mm_rgb = arr[my : my + mh, mx : mx + mw].copy()
    wind_rgb = arr[wy : wy + wh, wx : wx + ww].copy()
    pass_rgb: Optional[np.ndarray] = None
    p_rect = rois.get("pass")
    if p_rect is not None:
        px, py, pw, ph = p_rect
        pass_rgb = arr[py : py + ph, px : px + pw].copy()
    return mm_rgb, wind_rgb, pass_rgb


def _scan_power_bar_patch(pb: np.ndarray, *, strict_red_tick: bool = False) -> Tuple[float, Optional[float]]:
    """Extract `(live_gold_fill_0_100, last_shot_red_mark_0_100)` from a cropped power-bar interior strip."""
    bar_w = pb.shape[1]
    if bar_w < 30 or pb.shape[0] < 4:
        return (0.0, None)

    r = pb[:, :, 0].astype(np.int16)
    g = pb[:, :, 1].astype(np.int16)
    b = pb[:, :, 2].astype(np.int16)
    start_zone = max(3, int(bar_w * 0.045))

    # 1. Live charging fill: bright golden-orange bar sweeping rightward from 0 (RGB ~ [249, 196, 84])
    gold_col = ((r > 185) & (g > 105) & ((r - b) > 80)).mean(axis=0) > 0.38
    power_fill = 0.0
    gold_last_on = -1
    if np.any(gold_col[:start_zone]):
        last_on = -1
        gap = 0
        for idx in range(bar_w):
            if gold_col[idx]:
                last_on = idx
                gap = 0
            elif last_on >= 0:
                gap += 1
                if gap > 4:
                    break
        if last_on >= 2:
            gold_last_on = last_on
            power_fill = round(min(100.0, max(0.0, (last_on / max(1, bar_w - 1)) * 100.0)), 1)

    # 2a. Real game persistent last-shot translucent crimson bar from 0 -> F_last (RGB ~ [146, 48, 45]).
    # Over bright blue sky/cyan ocean waves, lower-half B rises to ~87 so `r - b` narrows to ~22-30 while
    # upper-half stays strongly crimson (`r - g > 46, r - b > 32`); requiring strong upper-half crimson AND
    # consistent lower-half crimson rejects red lower-edge map scenery (e.g. ChineseKnot) while staying 100%
    # accurate over bright cyan shark-ocean backgrounds!
    crim_top = (r > 100) & ((r - g) > 46) & ((r - b) > 32) & (g < 95)
    crim_bot = (r > 96) & ((r - g) > 34) & ((r - b) > 18) & (g < 98)
    if pb.shape[0] >= 6:
        mh_c = pb.shape[0] // 2
        crimson_col = (crim_top[:mh_c, :].mean(axis=0) > 0.30) & (crim_bot[mh_c:, :].mean(axis=0) > 0.30)
    else:
        crimson_col = crim_top.mean(axis=0) > 0.45
    power_mark: Optional[float] = None
    scan_start = 0 if gold_last_on < 0 else min(bar_w - 1, gold_last_on + 2)
    probe_end = min(bar_w, scan_start + max(start_zone, 8))
    if probe_end > scan_start and np.any(crimson_col[scan_start:probe_end]):
        c_last = -1
        gap = 0
        for idx in range(scan_start, bar_w):
            if crimson_col[idx]:
                c_last = idx
                gap = 0
            elif c_last >= 0:
                gap += 1
                if gap > 7:
                    break
        # Ignore full-width 100% crimson artifacts if bar border wasn't isolated, and ignore tiny 2px gold-edge fringe
        min_valid_idx = 2 if gold_last_on < 0 else (gold_last_on + max(6, int(bar_w * 0.03)))
        if min_valid_idx <= c_last < int(bar_w * 0.995):
            power_mark = round(min(100.0, max(0.0, (c_last / max(1, bar_w - 1)) * 100.0)), 1)

    # 2b. Narrow vertical red tick fallback (1..6 px pure-red stripe), ignoring the orange-red anti-aliased
    # leading edge of an active gold charging bar. On anchored 16:9 modern bars (`strict_red_tick=True`),
    # require BOTH upper and lower halves of the bar to contain red so red map scenery shining through the
    # bottom edge of an empty translucent power bar never produces a phantom last-shot mark (e.g. 27.9)!
    if power_mark is None:
        red_mask = (r > 155) & (g < 68) & (b < 68)
        if strict_red_tick and pb.shape[0] >= 6:
            mh = pb.shape[0] // 2
            red_col = (red_mask[:mh, :].mean(axis=0) > 0.40) & (red_mask[mh:, :].mean(axis=0) > 0.40)
        else:
            red_col = red_mask.mean(axis=0) > 0.35
        red_xs = np.where(red_col)[0]
        if gold_last_on >= 0:
            edge_guard = gold_last_on + max(8, int(bar_w * 0.045))
            red_xs = red_xs[red_xs > edge_guard]
        if len(red_xs) > 0:
            splits = np.where(np.diff(red_xs) > 3)[0] + 1
            clusters = np.split(red_xs, splits)
            narrow = [c for c in clusters if 1 <= len(c) <= max(6, int(bar_w * 0.025))]
            if narrow:
                best = max(narrow, key=lambda c: float(red_col[c].mean()))
                power_mark = round(min(100.0, max(0.0, (float(best.mean()) / max(1, bar_w - 1)) * 100.0)), 1)

    return (power_fill, power_mark)


def estimate_power_bar_state(frame_u8: Optional[np.ndarray]) -> Tuple[float, Optional[float]]:
    """Passively estimate bottom power-bar `(live_charge_fill_0_100, last_shot_red_mark_0_100)` in <0.25 ms."""
    if frame_u8 is None or frame_u8.ndim != 3 or frame_u8.shape[2] != 3:
        return (0.0, None)
    H, W, _ = frame_u8.shape
    if H < 120 or W < 200:
        return (0.0, None)

    # Primary: Real 16:9 ruler track (y=0.920..0.956), auto-anchored to left cyan 0-border & right red 100-tick.
    # Verify vertical stripe continuity across ry1:ry2 (and keep right anchor in [0.705..0.738]*W) so stray red
    # map scenery to the right of the 100-tick never widens rx2 by 25-30px!
    ry1, ry2 = int(H * REAL_POWER_BAR_ROI[1]), int(H * REAL_POWER_BAR_ROI[3])
    rx1, rx2 = int(W * REAL_POWER_BAR_ROI[0]), int(W * REAL_POWER_BAR_ROI[2])
    anchored_16_9 = False
    if (ry2 - ry1) >= 4:
        band = frame_u8[ry1:ry2, :, :].astype(np.int16)
        lx_lo, lx_hi = int(0.242 * W), int(0.282 * W)
        rx_lo, rx_hi = int(0.705 * W), int(0.738 * W)
        c_band = band[:, lx_lo:lx_hi, :]
        c_col = ((c_band[:, :, 2] - c_band[:, :, 0] > 45) & (c_band[:, :, 1] > 80)).mean(axis=0) > 0.55
        r_band = band[:, rx_lo:rx_hi, :]
        r_col = (
            (r_band[:, :, 0] - r_band[:, :, 2] > 85)
            & (r_band[:, :, 0] - r_band[:, :, 1] > 85)
            & (r_band[:, :, 0] > 140)
        ).mean(axis=0) > 0.55
        c_hits = np.where(c_col)[0]
        r_hits = np.where(r_col)[0]
        if len(c_hits) > 0 and len(r_hits) > 0:
            cand_x1 = lx_lo + int(c_hits[0]) + 2
            cand_x2 = rx_lo + int(r_hits[0]) - 2
            if (cand_x2 - cand_x1) >= int(0.38 * W):
                rx1, rx2 = cand_x1, cand_x2
                anchored_16_9 = True

    if (rx2 - rx1) >= 40 and (ry2 - ry1) >= 4:
        pf, pm = _scan_power_bar_patch(frame_u8[ry1:ry2, rx1:rx2], strict_red_tick=anchored_16_9)
        if pf > 0.0 or pm is not None:
            return (pf, pm)
        if anchored_16_9:
            return (0.0, None)

    # Fallback: Legacy synthetic POWER_BAR_ROI (y=0.878..0.912)
    lx1, ly1 = int(W * POWER_BAR_ROI[0]), int(H * POWER_BAR_ROI[1])
    lx2, ly2 = int(W * POWER_BAR_ROI[2]), int(H * POWER_BAR_ROI[3])
    if (lx2 - lx1) >= 40 and (ly2 - ly1) >= 4:
        return _scan_power_bar_patch(frame_u8[ly1:ly2, lx1:lx2])
    return (0.0, None)


def compute_frame_motion(
    curr_small_rgb: Optional[np.ndarray],
    prev_small_rgb: Optional[np.ndarray],
) -> float:
    """Fast mean absolute pixel delta [0..1] between consecutive downsampled viewport frames."""
    if curr_small_rgb is None or prev_small_rgb is None:
        return 1.0
    if curr_small_rgb.shape != prev_small_rgb.shape:
        return 1.0
    try:
        # Subsample ~4x for <0.08 ms motion score
        c = curr_small_rgb[::4, ::4, :]
        p = prev_small_rgb[::4, ::4, :]
        return float(np.mean(np.abs(c - p)))
    except Exception:
        return 1.0


def render_annotated_frame_png(
    out_path: Path,
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    det: FrameDetection,
    *,
    region: Optional[Tuple[int, int, int, int]] = None,
    self_team: str = "blue",
    team_src: str = "auto",
    recs: Optional[List[TierRecommendation]] = None,
    status_text: str = "",
) -> bool:
    """Render a 2x zoomed human-readable diagnostic PNG with detected boxes, dots, wind, and footer."""
    try:
        scale = 2
        mh, mw, _ = mm_rgb.shape
        wh, ww, _ = wind_rgb.shape
        mm_u8 = np.ascontiguousarray(np.clip(mm_rgb * 255.0, 0, 255).astype(np.uint8))
        wi_u8 = np.ascontiguousarray(np.clip(wind_rgb * 255.0, 0, 255).astype(np.uint8))
        qi_mm = QImage(mm_u8.data, mw, mh, mw * 3, QImage.Format.Format_RGB888).copy().scaled(mw * scale, mh * scale)
        qi_wi = QImage(wi_u8.data, ww, wh, ww * 3, QImage.Format.Format_RGB888).copy().scaled(ww * scale, wh * scale)

        pad = 12
        footer_h = 54
        cw = pad * 3 + qi_mm.width() + qi_wi.width()
        ch = pad * 2 + max(qi_mm.height(), qi_wi.height()) + footer_h
        canvas = QImage(cw, ch, QImage.Format.Format_RGB32)
        canvas.fill(QColor("#0f172a"))

        pa = QPainter(canvas)
        pa.setRenderHint(QPainter.RenderHint.Antialiasing)
        ox, oy = pad, pad
        pa.drawImage(ox, oy, qi_mm)

        if det.minimap_bounds is not None:
            bx1, by1, bx2, by2 = det.minimap_bounds
            pa.setPen(QPen(QColor("#facc15"), 1, Qt.PenStyle.DashLine))
            pa.drawRect(ox + bx1 * scale, oy + by1 * scale, (bx2 - bx1) * scale, (by2 - by1) * scale)
        if det.box_rect is not None:
            rx1, ry1, rx2, ry2 = det.box_rect
            box_pen_col = {
                "green": "#4ade80",
                "yellow": "#facc15",
                "cyan": "#22d3ee",
                "orange": "#fb923c",
                "magenta": "#f472b6",
            }.get(det.box_color or "", "#f472b6")
            pa.setPen(QPen(QColor(box_pen_col), 2))
            pa.drawRect(
                int(ox + rx1 * scale),
                int(oy + ry1 * scale),
                int((rx2 - rx1) * scale),
                int((ry2 - ry1) * scale),
            )
        font_sm = QFont("Consolas", 9)
        pa.setFont(font_sm)
        for d in det.blue_dots:
            pa.setPen(QPen(QColor("#38bdf8"), 2))
            pa.drawEllipse(int(ox + (d.x - 6) * scale), int(oy + (d.y - 6) * scale), 12 * scale, 12 * scale)
            pa.drawText(int(ox + (d.x + 7) * scale), int(oy + d.y * scale), f"B:{d.score:.1f}")
        for d in det.red_dots:
            pa.setPen(QPen(QColor("#fb7185"), 2))
            pa.drawEllipse(int(ox + (d.x - 6) * scale), int(oy + (d.y - 6) * scale), 12 * scale, 12 * scale)
            pa.drawText(int(ox + (d.x + 7) * scale), int(oy + d.y * scale), f"R:{d.score:.1f}")

        wx0, wy0 = ox + qi_mm.width() + pad, oy
        pa.drawImage(wx0, wy0, qi_wi)
        if det.wind_arrow_rect is not None:
            ax1, ay1, ax2, ay2 = det.wind_arrow_rect
            pa.setPen(QPen(QColor("#38bdf8"), 2))
            pa.drawRect(wx0 + ax1 * scale, wy0 + ay1 * scale, (ax2 - ax1) * scale, (ay2 - ay1) * scale)

        fy = ch - footer_h + 16
        pa.setPen(QColor("#e2e8f0"))
        box_s = f"{det.box_width:.1f}x{det.box_height or 0:.1f}" if det.box_width else "NONE"
        dx_s = f"dx={det.dx:.2f} dy={det.dy:.2f}" if det.dx is not None and det.dy is not None else "dx=NONE"
        rec_s = " ".join(f"{r.tier_name}:{r.solution.angle_deg:.0f}°/{r.solution.force:.1f}" for r in (recs or [])[:3])
        sc_lbl = SCENE_LABELS.get(det.scene, det.scene)
        pa.drawText(
            pad,
            fy,
            f"scene={det.scene}({sc_lbl}) region={region}  team={self_team}({team_src})  box={box_s}({det.box_color})  B={len(det.blue_dots)} R={len(det.red_dots)}",
        )
        pa.setPen(QColor("#94a3b8"))
        pa.drawText(
            pad,
            fy + 20,
            f"{dx_s}  wind=({det.wind_dir},{det.wind_mag},c={det.wind_conf:.2f})  {rec_s or status_text}",
        )
        pa.end()
        return bool(canvas.save(str(out_path)))
    except Exception:
        return False


def _serialize_detection(
    det: FrameDetection,
    *,
    self_team: str,
    team_src: str,
    recs: Optional[List[TierRecommendation]],
    hud_status: str,
    frame_ms: float,
    raw_det: Optional[FrameDetection] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "scene": det.scene,
        "scene_conf": round(det.scene_confidence, 2),
        "scene_cues": {k: round(float(v), 3) for k, v in det.scene_cues.items()} if det.scene_cues else {},
        "bezel_q": round(det.bezel_quality, 2),
        "box_rect": [round(v, 1) for v in det.box_rect] if det.box_rect else None,
        "box_color": det.box_color,
        "box_w": round(det.box_width, 1) if det.box_width is not None else None,
        "box_h": round(det.box_height, 1) if det.box_height is not None else None,
        "bounds": list(det.minimap_bounds) if det.minimap_bounds else None,
        "blue_dots": [[round(d.x, 1), round(d.y, 1), round(d.score, 2), round(d.ring_ratio, 2)] for d in det.blue_dots],
        "red_dots": [[round(d.x, 1), round(d.y, 1), round(d.score, 2), round(d.ring_ratio, 2)] for d in det.red_dots],
        "self_team": self_team,
        "team_src": team_src,
        "pass_visible": det.pass_visible,
        "inferred_team": det.inferred_team,
        "inferred_tier": det.inferred_team_tier,
        "dx": round(det.dx, 2) if det.dx is not None else None,
        "dy": round(det.dy, 2) if det.dy is not None else None,
        "facing": det.facing,
        "wind_dir": det.wind_dir,
        "wind_mag": round(det.wind_mag, 1) if det.wind_mag is not None else None,
        "wind_conf": round(det.wind_conf, 3),
        "recs": [
            {
                "tier": r.tier_name,
                "ang": round(r.solution.angle_deg, 1),
                "force": round(r.solution.force, 1),
                "blocked": r.obstruction.blocked,
                "dig": r.is_dig_fallback,
                "solid": round(r.obstruction.solid_distance_units, 2),
            }
            for r in (recs or [])
        ],
        "hud_status": hud_status,
        "frame_ms": round(frame_ms, 1),
    }
    if raw_det is not None:
        out["raw_dx"] = round(raw_det.dx, 2) if raw_det.dx is not None else None
        out["raw_dy"] = round(raw_det.dy, 2) if raw_det.dy is not None else None
        out["raw_box_w"] = round(raw_det.box_width, 1) if raw_det.box_width is not None else None
        out["raw_wind_dir"] = raw_det.wind_dir
        out["raw_wind_mag"] = round(raw_det.wind_mag, 1) if raw_det.wind_mag is not None else None
        out["raw_blue_cnt"] = len(raw_det.blue_dots)
        out["raw_red_cnt"] = len(raw_det.red_dots)
    return out


class _AsyncWriteWorker:
    """Single-threaded FIFO background disk I/O worker that never stalls the Qt UI thread."""

    def __init__(self, async_write: bool = True, max_queue: int = 360) -> None:
        self.async_write = async_write
        self.max_queue = max_queue
        self.dropped_count: int = 0
        self._q: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue(maxsize=max_queue)
        self._fps: Dict[Path, Any] = {}
        self._closed: bool = False
        self._thread: Optional[threading.Thread] = None
        if async_write:
            self._thread = threading.Thread(target=self._run, name="tnt-recorder-io", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            task = self._q.get()
            try:
                if task is None:
                    self._close_all_fps()
                    return
                task()
            except Exception:
                pass
            finally:
                self._q.task_done()

    def _close_all_fps(self) -> None:
        for fp in list(self._fps.values()):
            try:
                fp.flush()
                fp.close()
            except Exception:
                pass
        self._fps.clear()

    def submit(self, fn: Callable[[], None], *, droppable: bool = False) -> bool:
        if self._closed:
            return False
        if not self.async_write:
            try:
                fn()
            except Exception:
                pass
            return True
        if droppable and self._q.qsize() >= int(self.max_queue * 0.85):
            self.dropped_count += 1
            return False
        try:
            self._q.put_nowait(fn)
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def write_jsonl(self, path: Path, payload: Dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"

        def _do() -> None:
            fp = self._fps.get(path)
            if fp is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                fp = path.open("a", encoding="utf-8")
                self._fps[path] = fp
            fp.write(line)
            fp.flush()

        self.submit(_do, droppable=False)

    def close_jsonl(self, path: Path) -> None:
        def _do() -> None:
            fp = self._fps.pop(path, None)
            if fp is not None:
                try:
                    fp.flush()
                    fp.close()
                except Exception:
                    pass

        self.submit(_do, droppable=False)

    def flush(self, timeout: float = 10.0) -> None:
        if not self.async_write or self._closed:
            return
        done = threading.Event()
        try:
            self._q.put(done.set, timeout=timeout)
            done.wait(timeout=timeout)
        except Exception:
            pass

    def shutdown(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        if not self.async_write:
            self._close_all_fps()
            return
        try:
            self._q.put(None, timeout=timeout)
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


class MatchRecorder:
    """High-density unlimited per-match & full-session telemetry + screen recorder."""

    # Per-match lossless ROI cadence (unlimited keyframes by default)
    PERIODIC_RAW_INTERVAL_S = 1.0
    TURN_FRAME_COOLDOWN_S = 0.5
    ANOMALY_COOLDOWN_S = 0.8
    POST_SHOT_DELAYS_S = (2.5, 4.5)

    # Full-session native-resolution JPEG cadence (like a smart adaptive screen recorder)
    SESSION_BATTLE_SCREEN_INTERVAL_S = 0.5
    SESSION_IDLE_SCREEN_INTERVAL_S = 2.5
    SESSION_STATIC_SCREEN_INTERVAL_S = 30.0
    SESSION_MOTION_SCREEN_COOLDOWN_S = 0.45
    SESSION_MOTION_THRESHOLD = 0.042
    SESSION_STATIC_THRESHOLD = 0.012
    SESSION_STATIC_HOLD_S = 10.0
    SHOT_BURST_WINDOW_S = 6.0
    INPUT_BURST_WINDOW_S = 3.5
    INPUT_SCREEN_MIN_INTERVAL_S = 0.25
    TURN_START_BURST_S = 3.0
    POST_MATCH_BURST_S = 15.0
    MATCH_OPEN_BURST_S = 2.5
    FULL_SCREEN_JPG_QUALITY = ARCHIVE_SCREEN_JPG_QUALITY

    def __init__(
        self,
        base_dir: Path,
        enabled: bool = True,
        max_matches: Optional[int] = None,
        max_sessions: Optional[int] = None,
        max_session_duration_s: Optional[float] = None,
        max_session_screens: Optional[int] = None,
        max_match_duration_s: Optional[float] = None,
        max_total_mb: Optional[float] = None,
        max_keyframes_per_match: int = 0,
        async_write: bool = True,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.enabled = enabled
        self.max_matches: Optional[int] = int(max_matches) if (max_matches is not None and int(max_matches) > 0) else None
        self.max_sessions: Optional[int] = int(max_sessions) if (max_sessions is not None and int(max_sessions) > 0) else None
        self.max_session_duration_s: Optional[float] = (
            float(max_session_duration_s)
            if (max_session_duration_s is not None and float(max_session_duration_s) > 0)
            else None
        )
        self.max_session_screens: Optional[int] = (
            int(max_session_screens)
            if (max_session_screens is not None and int(max_session_screens) > 0)
            else None
        )
        self.max_match_duration_s: Optional[float] = (
            float(max_match_duration_s)
            if (max_match_duration_s is not None and float(max_match_duration_s) > 0)
            else None
        )
        self.max_total_mb: Optional[float] = float(max_total_mb) if (max_total_mb is not None and float(max_total_mb) > 0) else None
        self.max_keyframes_per_match: int = max(0, int(max_keyframes_per_match))

        self._worker = _AsyncWriteWorker(async_write=async_write)

        # ---- Per-match state ----
        self._active: bool = False
        self._match_seq: int = 0
        self._match_id: str = ""
        self._match_dir: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._events_path: Optional[Path] = None
        self._start_ts: float = 0.0
        self._started_iso: str = ""

        self._total_frames: int = 0
        self._locked_frames: int = 0
        self._anomaly_count: int = 0
        self._manual_overrides: int = 0
        self._keyframe_count: int = 0
        self._screen_match_count: int = 0
        self._shot_launch_count: int = 0
        self._my_turn_count: int = 0
        self._match_input_events: int = 0
        self._wind_changes: int = 0
        self._frame_ms_sum: float = 0.0
        self._last_periodic_raw_ts: float = 0.0
        self._last_turn_frame_ts: float = 0.0
        self._last_anomaly_ts: float = 0.0

        self._prev_box_color: Optional[str] = None
        self._prev_wind: Optional[Tuple[int, float]] = None
        self._prev_team: Optional[str] = None
        self._prev_dx_dy: Optional[Tuple[float, float]] = None
        self._prev_pass_visible: Optional[bool] = None
        self._pass_seen_streak: int = 0
        self._my_turn_active: bool = False
        self._my_turn_false_streak: int = 0
        self._peak_power_fill: float = 0.0
        self._last_shot_peak_power: float = 0.0
        self._prev_power_mark: Optional[float] = None
        self._last_shot_launch_ts: float = -999.0
        self._last_pass_true_ts: float = -999.0
        self._shot_fired_this_turn: bool = False
        self._pending_post_shots: List[Tuple[float, str]] = []

        self._last_window_label: str = ""
        self._last_region: Optional[Tuple[int, int, int, int]] = None
        self._last_profile: str = ""
        self._last_team: str = "blue"
        self._last_team_src: str = "auto"

        # ---- Continuous full-session state ----
        self._session_active: bool = False
        self._session_seq: int = 0
        self._session_id: str = ""
        self._session_dir: Optional[Path] = None
        self._session_screens_dir: Optional[Path] = None
        self._session_events_path: Optional[Path] = None
        self._session_input_path: Optional[Path] = None
        self._session_start_ts: float = 0.0
        self._session_started_iso: str = ""
        self._session_ticks: int = 0
        self._session_battle_ticks: int = 0
        self._session_non_battle_ticks: int = 0
        self._session_screen_count: int = 0
        self._session_app_events: int = 0
        self._session_input_events: int = 0
        self._session_timeline_seq: int = 0
        self._session_shot_launches: int = 0
        self._session_frame_ms_sum: float = 0.0
        self._session_scene_counts: Dict[str, int] = {}
        self._session_matches: List[str] = []
        self._session_last_scene: Optional[str] = None
        self._session_last_screen_ts: float = -999.0
        self._session_last_input_screen_ts: float = -999.0
        self._session_last_motion_ts: float = 0.0
        self._session_last_no_win_ts: float = -999.0
        self._session_burst_until_ts: float = 0.0
        self._session_prev_small_rgb: Optional[np.ndarray] = None
        self._session_last_region: Optional[Tuple[int, int, int, int]] = None
        self._session_last_viewport_wh: Optional[Tuple[int, int]] = None
        self._session_last_window_label: str = ""
        self._session_profile_name: str = ""
        self._session_params: Optional[PhysicsParams] = None

    @property
    def is_recording_match(self) -> bool:
        return self._active

    @property
    def current_match_dir(self) -> Optional[Path]:
        return self._match_dir

    @property
    def is_recording_session(self) -> bool:
        return self._session_active

    @property
    def current_session_dir(self) -> Optional[Path]:
        return self._session_dir

    @property
    def dropped_bg_tasks(self) -> int:
        return self._worker.dropped_count

    def flush(self, timeout: float = 10.0) -> None:
        self._worker.flush(timeout=timeout)

    def close(self, reason: str = "app_closed", now: Optional[float] = None) -> None:
        """Cleanly finalize any active match & session and drain the background I/O worker."""
        self.end_match(reason=reason, now=now)
        self.end_session(reason=reason, now=now)
        self._worker.shutdown(timeout=5.0)

    def set_enabled(self, enabled: bool) -> None:
        if self.enabled and not enabled:
            if self._active:
                self.end_match(reason="disabled")
            if self._session_active:
                self.end_session(reason="disabled")
        self.enabled = enabled

    # =========================================================================
    # Full-Session Continuous Screen-Recording Layer (ALL scenes: lobby/room/battle/settlement)
    # =========================================================================

    def begin_session(
        self,
        *,
        now: Optional[float] = None,
        window_label: str = "",
        region: Optional[Tuple[int, int, int, int]] = None,
        profile_name: str = "",
        params: Optional[PhysicsParams] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Start a continuous full-session archive under `battle_logs/sessions/`."""
        if not self.enabled:
            return None
        if self._session_active:
            return self._session_dir
        self._prune_old_sessions()

        t_now = time.monotonic() if now is None else now
        self._session_seq += 1
        dt = datetime.now()
        base_id = f"{dt.strftime('session_%Y%m%d_%H%M%S')}_{dt.microsecond // 1000:03d}"
        sid = base_id
        suffix = 1
        sessions_root = self.base_dir / "sessions"
        while (sessions_root / sid).exists():
            sid = f"{base_id}_{suffix}"
            suffix += 1

        sdir = sessions_root / sid
        scdir = sdir / "screens"
        try:
            scdir.mkdir(parents=True, exist_ok=True)
        except Exception:
            return None

        self._session_active = True
        self._session_id = sid
        self._session_dir = sdir
        self._session_screens_dir = scdir
        self._session_events_path = sdir / "session_events.jsonl"
        self._session_input_path = sdir / "input_events.jsonl"
        self._session_start_ts = t_now
        self._session_started_iso = dt.isoformat(timespec="seconds")
        self._session_ticks = 0
        self._session_battle_ticks = 0
        self._session_non_battle_ticks = 0
        self._session_screen_count = 0
        self._session_app_events = 0
        self._session_input_events = 0
        self._session_timeline_seq = 0
        self._session_shot_launches = 0
        self._session_frame_ms_sum = 0.0
        self._session_scene_counts = {}
        self._session_matches = []
        self._session_last_scene = None
        self._session_last_screen_ts = -999.0
        self._session_last_input_screen_ts = -999.0
        self._session_last_motion_ts = t_now
        self._session_last_no_win_ts = -999.0
        self._session_burst_until_ts = t_now + 2.0
        self._session_prev_small_rgb = None
        self._session_last_region = region
        self._session_last_viewport_wh = None
        self._session_last_window_label = window_label
        self._session_profile_name = profile_name
        self._session_params = params

        payload: Dict[str, Any] = {
            "event": "session_start",
            "schema": RECORDER_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "session_id": sid,
            "started_at": self._session_started_iso,
            "wall_ts": _wall_iso_ms(),
            "window_label": window_label,
            "region": list(region) if region else None,
            "profile": profile_name,
            "params": params.to_dict() if params is not None else None,
        }
        if extra:
            payload.update(extra)
        self._worker.write_jsonl(self._session_events_path, payload)
        return sdir

    def _trigger_session_burst(self, t_now: float, duration_s: float) -> None:
        self._session_burst_until_ts = max(self._session_burst_until_ts, t_now + duration_s)

    def _session_needs_rotation(self, t_now: float) -> Optional[str]:
        if not self._session_active:
            return None
        if (
            self.max_session_duration_s is not None
            and (t_now - self._session_start_ts) >= self.max_session_duration_s
        ):
            return "auto_rotate_duration"
        if (
            self.max_session_screens is not None
            and self._session_screen_count >= self.max_session_screens
        ):
            return "auto_rotate_screens"
        return None

    def _maybe_rotate_session(
        self,
        t_now: float,
        *,
        window_label: Optional[str] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
        profile_name: Optional[str] = None,
        params: Optional[PhysicsParams] = None,
    ) -> bool:
        """Rotate an oversized/long-running continuous session into a fresh segment without splitting active matches.

        Triggers rolling cleanup of expired sessions (`max_sessions`) so 24/7 idle or active Assist runs
        always stay bounded on disk.
        """
        if not self.enabled or not self._session_active or self._active:
            return False
        rotate_reason = self._session_needs_rotation(t_now)
        if rotate_reason is None:
            return False

        prev_sid = self._session_id
        prev_label = window_label if window_label else self._session_last_window_label
        prev_region = region if region is not None else self._session_last_region
        prev_profile = profile_name if profile_name else self._session_profile_name
        prev_params = params if params is not None else self._session_params
        prev_scene = self._session_last_scene
        prev_small_rgb = self._session_prev_small_rgb
        prev_motion_ts = self._session_last_motion_ts

        self.end_session(reason=rotate_reason, now=t_now)
        new_dir = self.begin_session(
            now=t_now,
            window_label=prev_label,
            region=prev_region,
            profile_name=prev_profile,
            params=prev_params,
            extra={"continued_from": prev_sid, "rotate_reason": rotate_reason},
        )
        if new_dir is None:
            return False
        # Preserve idle/static continuity so silent background rotation doesn't spike burst screenshots
        self._session_last_scene = prev_scene
        self._session_prev_small_rgb = prev_small_rgb
        self._session_last_motion_ts = prev_motion_ts
        self._session_burst_until_ts = t_now
        return True

    def _write_timeline_entry(self, entry_type: str, data: Dict[str, Any], *, t_now: float) -> None:
        """Append a compact high-signal entry to `sessions/session_*/input_events.jsonl`."""
        if not self._session_active or self._session_input_path is None:
            return
        self._session_timeline_seq += 1
        row: Dict[str, Any] = {
            "seq": self._session_timeline_seq,
            "t": round(max(0.0, t_now - self._session_start_ts), 3),
            "wall_ts": _wall_iso_ms(),
            "type": entry_type,
            "match_id": self._match_id if self._active else None,
        }
        row.update(data)
        self._worker.write_jsonl(self._session_input_path, row)

    def _save_session_screen_async(
        self,
        *,
        full_u8: np.ndarray,
        tag: str,
        droppable: bool = True,
    ) -> Optional[str]:
        if not self._session_active or self._session_screens_dir is None:
            return None
        if self.max_session_screens is not None:
            # Absolute per-segment hard cap (1.5x soft rotation threshold) so even a deferred
            # mid-battle rotation or high-frequency auto-clicker burst can never bloat one segment.
            hard_cap = max(self.max_session_screens + 2, int(round(self.max_session_screens * 1.5)))
            if self._session_screen_count >= hard_cap:
                return None
        idx = self._session_screen_count + 1
        safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:36] or "frame"
        fname = f"scr_{idx:06d}_{safe_tag}.jpg"
        out_path = self._session_screens_dir / fname
        frame_copy = np.ascontiguousarray(full_u8, dtype=np.uint8).copy()
        q = self.FULL_SCREEN_JPG_QUALITY

        def _do() -> None:
            save_full_screen_jpg(out_path, frame_copy, quality=q)

        if not self._worker.submit(_do, droppable=droppable):
            return None
        self._session_screen_count = idx
        return f"screens/{fname}"

    def _maybe_save_session_screen(
        self,
        *,
        t_now: float,
        full_u8: Optional[np.ndarray],
        scene: str,
        in_battle: bool,
        screen_diff: float,
        tag: str,
        force_critical: bool = False,
    ) -> Optional[str]:
        """Adaptive screen-recorder capture policy: high FPS on action/change, calm when frozen."""
        if full_u8 is None or not self._session_active:
            return None

        if screen_diff >= self.SESSION_STATIC_THRESHOLD:
            self._session_last_motion_ts = t_now

        dt_last = t_now - self._session_last_screen_ts
        in_burst = t_now <= self._session_burst_until_ts
        scene_changed = self._session_last_scene is not None and scene != self._session_last_scene

        should_save = False
        droppable = True
        if force_critical or scene_changed or self._session_screen_count == 0:
            should_save = True
            droppable = False
        elif in_burst:
            should_save = True
            droppable = True
        elif in_battle:
            if dt_last >= self.SESSION_BATTLE_SCREEN_INTERVAL_S:
                should_save = True
        else:
            # Outside battle (lobby/room/loading/settlement/menu)
            if screen_diff >= self.SESSION_MOTION_THRESHOLD and dt_last >= self.SESSION_MOTION_SCREEN_COOLDOWN_S:
                should_save = True
                tag = f"{scene}_change"
            else:
                idle_for = t_now - self._session_last_motion_ts
                interval = (
                    self.SESSION_STATIC_SCREEN_INTERVAL_S
                    if idle_for >= self.SESSION_STATIC_HOLD_S
                    else self.SESSION_IDLE_SCREEN_INTERVAL_S
                )
                if dt_last >= interval:
                    should_save = True

        if not should_save:
            return None

        rel = self._save_session_screen_async(full_u8=full_u8, tag=tag, droppable=droppable)
        if rel is not None:
            self._session_last_screen_ts = t_now
        return rel

    def _match_rel_to_session_screen(self, session_screen_rel: Optional[str]) -> Optional[str]:
        if not session_screen_rel or not self._session_id:
            return None
        return f"../sessions/{self._session_id}/{session_screen_rel}"

    def record_no_window_tick(
        self,
        *,
        now: Optional[float] = None,
        hud_status: str = "◐ 搜窗中",
    ) -> None:
        """Keep session timeline unbroken when live capture is active but no game window is currently found."""
        if not self.enabled or not self._session_active or self._session_events_path is None:
            return
        t_now = time.monotonic() if now is None else now
        if not self._active:
            self._maybe_rotate_session(t_now)
            if not self._session_active or self._session_events_path is None:
                return
        if (t_now - self._session_last_no_win_ts) < 5.0:
            return
        self._session_last_no_win_ts = t_now
        self._session_ticks += 1
        self._session_non_battle_ticks += 1
        self._session_scene_counts["no_window"] = self._session_scene_counts.get("no_window", 0) + 1
        self._worker.write_jsonl(
            self._session_events_path,
            {
                "event": "tick",
                "seq": self._session_ticks,
                "t": round(max(0.0, t_now - self._session_start_ts), 2),
                "wall_ts": _wall_iso_ms(),
                "scene": "no_window",
                "in_battle": False,
                "hud_status": hud_status,
            },
        )

    def record_non_battle_frame(
        self,
        *,
        now: Optional[float] = None,
        scene: str,
        scene_cls: Optional[SceneClassification] = None,
        full_u8: Optional[np.ndarray] = None,
        game_small: Optional[np.ndarray] = None,
        hud_status: str = "",
        window_label: str = "",
        region: Optional[Tuple[int, int, int, int]] = None,
        profile_name: str = "",
        params: Optional[PhysicsParams] = None,
        just_exited_battle: bool = False,
        frame_ms: float = 0.0,
    ) -> None:
        """Record EVERY non-battle tick (lobby, room, shop, loading, victory/defeat settlement) into the continuous session."""
        if not self.enabled:
            return
        t_now = time.monotonic() if now is None else now

        if not self._session_active:
            self.begin_session(
                now=t_now,
                window_label=window_label,
                region=region,
                profile_name=profile_name,
                params=params,
            )
            if not self._session_active:
                return
        elif not self._active and not just_exited_battle:
            self._maybe_rotate_session(
                t_now,
                window_label=window_label,
                region=region,
                profile_name=profile_name,
                params=params,
            )
            if not self._session_active:
                return

        if just_exited_battle:
            # Capture full victory/defeat/settlement flow at high FPS!
            self._trigger_session_burst(t_now, self.POST_MATCH_BURST_S)

        motion_src = game_small
        if motion_src is None and full_u8 is not None:
            step = max(1, full_u8.shape[0] // 225)
            motion_src = full_u8[::step, ::step, :].astype(np.float32) / 255.0

        screen_diff = compute_frame_motion(motion_src, self._session_prev_small_rgb)
        if motion_src is not None:
            self._session_prev_small_rgb = motion_src

        # Track window resize / move / switch
        if region is not None and (region != self._session_last_region or window_label != self._session_last_window_label):
            if self._session_last_region is not None:
                self.record_app_event(
                    "window_changed",
                    {
                        "from_window": self._session_last_window_label,
                        "to_window": window_label,
                        "from_region": list(self._session_last_region),
                        "to_region": list(region),
                    },
                    now=t_now,
                )
            self._session_last_region = region
            self._session_last_window_label = window_label

        prev_scene = self._session_last_scene
        tag = "post_match" if just_exited_battle else scene
        scr_rel = self._maybe_save_session_screen(
            t_now=t_now,
            full_u8=full_u8,
            scene=scene,
            in_battle=False,
            screen_diff=screen_diff,
            tag=tag,
            force_critical=just_exited_battle,
        )

        self._session_ticks += 1
        self._session_non_battle_ticks += 1
        self._session_frame_ms_sum += max(0.0, frame_ms)
        self._session_scene_counts[scene] = self._session_scene_counts.get(scene, 0) + 1
        self._session_last_scene = scene

        cues = {k: round(float(v), 3) for k, v in scene_cls.cues.items()} if scene_cls and scene_cls.cues else {}
        vw_vh = [int(full_u8.shape[1]), int(full_u8.shape[0])] if full_u8 is not None else None
        if vw_vh is not None:
            self._session_last_viewport_wh = (vw_vh[0], vw_vh[1])
        if prev_scene != scene or just_exited_battle:
            self._write_timeline_entry(
                "scene_change",
                {
                    "from_scene": prev_scene,
                    "to_scene": scene,
                    "just_exited_battle": just_exited_battle,
                    "hud_status": hud_status,
                    "screen_frame": scr_rel,
                },
                t_now=t_now,
            )
        if self._session_events_path is not None:
            self._worker.write_jsonl(
                self._session_events_path,
                {
                    "event": "tick",
                    "seq": self._session_ticks,
                    "t": round(max(0.0, t_now - self._session_start_ts), 2),
                    "wall_ts": _wall_iso_ms(),
                    "window_label": window_label,
                    "region": list(region) if region else None,
                    "viewport_wh": vw_vh,
                    "scene": scene,
                    "scene_conf": round(scene_cls.confidence, 2) if scene_cls is not None else 0.0,
                    "scene_cues": cues,
                    "in_battle": False,
                    "just_exited_battle": just_exited_battle,
                    "screen_diff": round(screen_diff, 4),
                    "screen_frame": scr_rel,
                    "hud_status": hud_status,
                    "frame_ms": round(frame_ms, 1),
                },
            )

    def record_app_event(
        self,
        event_type: str,
        data: Optional[Dict[str, Any]] = None,
        *,
        now: Optional[float] = None,
        mirror_match: bool = True,
    ) -> None:
        """Record any user/UI/configuration event into active session and active match timelines."""
        if not self.enabled:
            return
        t_now = time.monotonic() if now is None else now
        extra = dict(data) if data else {}
        if self._session_active and self._session_events_path is not None:
            self._session_app_events += 1
            self._worker.write_jsonl(
                self._session_events_path,
                {
                    "event": "app_event",
                    "event_type": event_type,
                    "t": round(max(0.0, t_now - self._session_start_ts), 2),
                    "wall_ts": _wall_iso_ms(),
                    "match_id": self._match_id if self._active else None,
                    **extra,
                },
            )
        if mirror_match and self._active and self._events_path is not None:
            self._worker.write_jsonl(
                self._events_path,
                {
                    "event": "app_event",
                    "event_type": event_type,
                    "t": round(max(0.0, t_now - self._start_ts), 2),
                    "wall_ts": _wall_iso_ms(),
                    **extra,
                },
            )

    def record_input_event(
        self,
        *,
        input_type: str,
        now: Optional[float] = None,
        button: Optional[str] = None,
        key: Optional[str] = None,
        rx: Optional[float] = None,
        ry: Optional[float] = None,
        end_rx: Optional[float] = None,
        end_ry: Optional[float] = None,
        hold_ms: Optional[int] = None,
        drag_dist: Optional[float] = None,
        scene: str = "",
        in_battle: bool = False,
        pass_visible: Optional[bool] = None,
        full_u8: Optional[np.ndarray] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[str]:
        """Record one passive in-game mouse/key observation with instant crisp full-screen snapshot."""
        if not self.enabled or not self._session_active:
            return None
        t_now = time.monotonic() if now is None else now
        if not self._active:
            self._maybe_rotate_session(t_now, region=region)
            if not self._session_active:
                return None
        self._trigger_session_burst(t_now, self.INPUT_BURST_WINDOW_S)

        vw_vh: Optional[Tuple[int, int]] = None
        if full_u8 is not None and full_u8.ndim == 3:
            vw_vh = (int(full_u8.shape[1]), int(full_u8.shape[0]))
            self._session_last_viewport_wh = vw_vh
        elif self._session_last_viewport_wh is not None:
            vw_vh = self._session_last_viewport_wh
        elif region is not None:
            vw_vh = (int(region[2]), int(region[3]))

        px = int(round(rx * vw_vh[0])) if (rx is not None and vw_vh is not None) else None
        py = int(round(ry * vw_vh[1])) if (ry is not None and vw_vh is not None) else None
        end_px = int(round(end_rx * vw_vh[0])) if (end_rx is not None and vw_vh is not None) else None
        end_py = int(round(end_ry * vw_vh[1])) if (end_ry is not None and vw_vh is not None) else None

        power_fill: Optional[float] = None
        power_mark: Optional[float] = None
        if in_battle and full_u8 is not None:
            pf, pm = estimate_power_bar_state(full_u8)
            power_fill = pf
            power_mark = pm

        scr_rel: Optional[str] = None
        if full_u8 is not None and (t_now - self._session_last_input_screen_ts) >= self.INPUT_SCREEN_MIN_INTERVAL_S:
            if button is not None:
                tag = f"{input_type}_{button}"
            elif key is not None:
                tag = f"{input_type}_{key}"
            else:
                tag = input_type
            scr_rel = self._save_session_screen_async(full_u8=full_u8, tag=tag, droppable=False)
            if scr_rel is not None:
                self._session_last_screen_ts = t_now
                self._session_last_input_screen_ts = t_now

        self._session_input_events += 1
        my_turn = self._my_turn_active if self._active else bool(pass_visible)
        turn_num = self._my_turn_count if self._active else 0

        core: Dict[str, Any] = {
            "input_type": input_type,
            "button": button,
            "key": key,
            "rx": round(rx, 4) if rx is not None else None,
            "ry": round(ry, 4) if ry is not None else None,
            "px": px,
            "py": py,
            "end_rx": round(end_rx, 4) if end_rx is not None else None,
            "end_ry": round(end_ry, 4) if end_ry is not None else None,
            "end_px": end_px,
            "end_py": end_py,
            "hold_ms": int(hold_ms) if hold_ms is not None else None,
            "drag_dist": round(drag_dist, 4) if drag_dist is not None else None,
            "viewport_wh": [vw_vh[0], vw_vh[1]] if vw_vh is not None else None,
            "scene": scene or (self._session_last_scene or "unknown"),
            "in_battle": bool(in_battle),
            "my_turn": bool(my_turn),
            "turn": turn_num,
            "pass_visible": pass_visible,
            "power_fill": power_fill,
            "power_mark": power_mark,
            "screen_frame": scr_rel,
        }
        # Compact payload (drop None fields for cleaner JSONL inspection)
        compact = {k: v for k, v in core.items() if v is not None}

        self._write_timeline_entry(input_type, compact, t_now=t_now)

        if self._session_events_path is not None:
            self._worker.write_jsonl(
                self._session_events_path,
                {
                    "event": "input_event",
                    "t": round(max(0.0, t_now - self._session_start_ts), 3),
                    "wall_ts": _wall_iso_ms(),
                    "match_id": self._match_id if self._active else None,
                    **compact,
                },
            )
        if self._active and self._events_path is not None:
            self._match_input_events += 1
            match_compact = dict(compact)
            if scr_rel is not None:
                match_compact["screen_frame"] = self._match_rel_to_session_screen(scr_rel)
            self._worker.write_jsonl(
                self._events_path,
                {
                    "event": "input_event",
                    "t": round(max(0.0, t_now - self._start_ts), 3),
                    "wall_ts": _wall_iso_ms(),
                    **match_compact,
                },
            )
        return scr_rel

    def end_session(self, reason: str = "stopped", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Close the active continuous session, flush all pending screens/logs, and append `sessions/index.jsonl`."""
        if not self._session_active:
            return None
        t_now = time.monotonic() if now is None else now
        duration_s = round(max(0.0, t_now - self._session_start_ts), 1)
        avg_ms = round(self._session_frame_ms_sum / max(1, self._session_ticks), 1)

        summary: Dict[str, Any] = {
            "event": "session_end",
            "schema": RECORDER_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "session_id": self._session_id,
            "started_at": self._session_started_iso,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "end_reason": reason,
            "duration_s": duration_s,
            "window_label": self._session_last_window_label,
            "region": list(self._session_last_region) if self._session_last_region else None,
            "total_ticks": self._session_ticks,
            "battle_ticks": self._session_battle_ticks,
            "non_battle_ticks": self._session_non_battle_ticks,
            "screen_frames_saved": self._session_screen_count,
            "shot_launches": self._session_shot_launches,
            "app_events": self._session_app_events,
            "input_events": self._session_input_events,
            "scene_counts": dict(self._session_scene_counts),
            "matches": list(self._session_matches),
            "avg_frame_ms": avg_ms,
            "dropped_bg_tasks": self._worker.dropped_count,
        }

        sdir = self._session_dir
        ev_path = self._session_events_path
        in_path = self._session_input_path
        if ev_path is not None:
            self._worker.write_jsonl(ev_path, summary)
            self._worker.close_jsonl(ev_path)
        if in_path is not None:
            self._worker.close_jsonl(in_path)

        ticks = self._session_ticks
        app_ev = self._session_app_events
        input_ev = self._session_input_events
        self._session_active = False
        self._session_dir = None
        self._session_screens_dir = None
        self._session_events_path = None
        self._session_input_path = None
        self._session_prev_small_rgb = None
        self._session_last_viewport_wh = None

        self.flush()

        # Remove completely empty 0-tick toggles so sessions/ stays clean
        if ticks == 0 and app_ev == 0 and input_ev == 0:
            if sdir is not None and sdir.exists():
                shutil.rmtree(sdir, ignore_errors=True)
            return None

        try:
            idx_path = self.base_dir / "sessions" / "index.jsonl"
            idx_path.parent.mkdir(parents=True, exist_ok=True)
            trim_log_file_if_needed(idx_path)
            idx_row = {k: v for k, v in summary.items() if k != "event"}
            with idx_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(idx_row, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return summary

    # =========================================================================
    # Per-Match Lossless Archive Layer (Unlimited keyframes + shot/crater tracking)
    # =========================================================================

    def _begin_match(
        self,
        *,
        now: float,
        window_label: str,
        region: Optional[Tuple[int, int, int, int]],
        profile_name: str,
        params: PhysicsParams,
    ) -> None:
        self._prune_old_matches()
        self._match_seq += 1
        dt = datetime.now()
        base_id = f"{dt.strftime('match_%Y%m%d_%H%M%S')}_{dt.microsecond // 1000:03d}_{self._match_seq:02d}"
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
            return

        self._active = True
        self._match_id = match_id
        self._match_dir = mdir
        self._frames_dir = fdir
        self._events_path = mdir / "events.jsonl"
        self._start_ts = now
        self._started_iso = dt.isoformat(timespec="seconds")
        self._total_frames = 0
        self._locked_frames = 0
        self._anomaly_count = 0
        self._manual_overrides = 0
        self._keyframe_count = 0
        self._screen_match_count = 0
        self._shot_launch_count = 0
        self._my_turn_count = 0
        self._match_input_events = 0
        self._wind_changes = 0
        self._frame_ms_sum = 0.0
        self._last_periodic_raw_ts = 0.0
        self._last_turn_frame_ts = 0.0
        self._last_anomaly_ts = 0.0
        self._prev_box_color = None
        self._prev_wind = None
        self._prev_team = None
        self._prev_dx_dy = None
        self._prev_pass_visible = None
        self._pass_seen_streak = 0
        self._my_turn_active = False
        self._my_turn_false_streak = 0
        self._peak_power_fill = 0.0
        self._last_shot_peak_power = 0.0
        self._prev_power_mark = None
        self._last_shot_launch_ts = -999.0
        self._last_pass_true_ts = -999.0
        self._shot_fired_this_turn = False
        self._pending_post_shots = []
        self._last_window_label = window_label
        self._last_region = region
        self._last_profile = profile_name

        if self._session_active:
            self._session_matches.append(match_id)
            self._trigger_session_burst(now, self.MATCH_OPEN_BURST_S)

        self._worker.write_jsonl(
            self._events_path,
            {
                "event": "match_start",
                "schema": RECORDER_SCHEMA_VERSION,
                "app_version": APP_VERSION,
                "match_id": match_id,
                "session_id": self._session_id if self._session_active else None,
                "started_at": self._started_iso,
                "wall_ts": _wall_iso_ms(),
                "window_label": window_label,
                "region": list(region) if region else None,
                "profile": profile_name,
                "params": params.to_dict(),
            },
        )

    def _save_keyframe(
        self,
        *,
        tag: str,
        mm_rgb: np.ndarray,
        wind_rgb: np.ndarray,
        pass_rgb: Optional[np.ndarray],
        det: FrameDetection,
        region: Optional[Tuple[int, int, int, int]],
        self_team: str,
        team_src: str,
        recs: Optional[List[TierRecommendation]],
        hud_status: str,
        save_annotated: bool = False,
        force: bool = False,
        droppable: bool = False,
    ) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Optional[List[int]]]]]:
        if self._frames_dir is None:
            return (None, None, None)
        if self.max_keyframes_per_match > 0:
            # Stop routine periodic PNGs at `max_keyframes_per_match`; also enforce an absolute
            # `+40` hard ceiling on forced keyframes so runaway anomaly loops cannot bloat a match.
            hard_cap = self.max_keyframes_per_match + 40
            if self._keyframe_count >= hard_cap or (not force and self._keyframe_count >= self.max_keyframes_per_match):
                return (None, None, None)

        idx = self._keyframe_count + 1
        safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:36] or "kf"
        raw_name = f"raw_{idx:04d}_{safe_tag}.png"
        raw_path = self._frames_dir / raw_name
        rois = compute_raw_rois_layout(mm_rgb, wind_rgb, pass_rgb)

        mm_copy = np.ascontiguousarray(mm_rgb, dtype=np.float32).copy()
        wi_copy = np.ascontiguousarray(wind_rgb, dtype=np.float32).copy()
        pa_copy = np.ascontiguousarray(pass_rgb, dtype=np.float32).copy() if pass_rgb is not None else None

        anno_rel: Optional[str] = None
        anno_path: Optional[Path] = None
        recs_copy = list(recs) if recs else []
        if save_annotated:
            anno_name = f"anno_{idx:04d}_{safe_tag}.png"
            anno_path = self._frames_dir / anno_name
            anno_rel = f"frames/{anno_name}"

        def _do() -> None:
            pack_raw_rois_png(raw_path, mm_copy, wi_copy, pa_copy)
            if anno_path is not None:
                render_annotated_frame_png(
                    anno_path,
                    mm_copy,
                    wi_copy,
                    det,
                    region=region,
                    self_team=self_team,
                    team_src=team_src,
                    recs=recs_copy,
                    status_text=hud_status,
                )

        if not self._worker.submit(_do, droppable=droppable):
            return (None, None, None)

        self._keyframe_count = idx
        return (f"frames/{raw_name}", anno_rel, rois)

    def _save_standalone_match_screen(
        self,
        *,
        full_u8: np.ndarray,
        tag: str,
        droppable: bool = True,
    ) -> Optional[str]:
        """Fallback full-screen save inside `match_dir/frames/` when no session is open."""
        if self._frames_dir is None:
            return None
        idx = self._screen_match_count + 1
        safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in tag)[:36] or "scr"
        fname = f"screen_{idx:04d}_{safe_tag}.jpg"
        out_path = self._frames_dir / fname
        frame_copy = np.ascontiguousarray(full_u8, dtype=np.uint8).copy()
        q = self.FULL_SCREEN_JPG_QUALITY

        def _do() -> None:
            save_full_screen_jpg(out_path, frame_copy, quality=q)

        if not self._worker.submit(_do, droppable=droppable):
            return None
        self._screen_match_count = idx
        return f"frames/{fname}"

    def _emit_battle_timeline_milestones(
        self,
        *,
        t_now: float,
        is_match_open: bool,
        turn_event: Optional[str],
        shot_event: Optional[str],
        smooth_det: FrameDetection,
        self_team: str,
        team_src: str,
        power_mark: Optional[float],
        scr_session_rel: Optional[str],
    ) -> None:
        if is_match_open:
            self._write_timeline_entry(
                "match_open",
                {
                    "self_team": self_team,
                    "team_src": team_src,
                    "dx": round(smooth_det.dx, 2) if smooth_det.dx is not None else None,
                    "dy": round(smooth_det.dy, 2) if smooth_det.dy is not None else None,
                    "wind_dir": smooth_det.wind_dir,
                    "wind_mag": round(smooth_det.wind_mag, 1) if smooth_det.wind_mag is not None else None,
                    "screen_frame": scr_session_rel,
                },
                t_now=t_now,
            )
        if turn_event == "my_turn_start":
            self._write_timeline_entry(
                "my_turn_start",
                {
                    "turn": self._my_turn_count,
                    "self_team": self_team,
                    "dx": round(smooth_det.dx, 2) if smooth_det.dx is not None else None,
                    "dy": round(smooth_det.dy, 2) if smooth_det.dy is not None else None,
                    "wind_dir": smooth_det.wind_dir,
                    "wind_mag": round(smooth_det.wind_mag, 1) if smooth_det.wind_mag is not None else None,
                    "screen_frame": scr_session_rel,
                },
                t_now=t_now,
            )
        if shot_event == "shot_launch":
            self._write_timeline_entry(
                "shot_launch",
                {
                    "turn": self._my_turn_count,
                    "peak_power": self._last_shot_peak_power,
                    "power_mark": power_mark,
                    "screen_frame": scr_session_rel,
                },
                t_now=t_now,
            )
        if turn_event == "my_turn_end":
            self._write_timeline_entry(
                "my_turn_end",
                {
                    "turn": self._my_turn_count,
                    "shot_event": shot_event,
                    "screen_frame": scr_session_rel,
                },
                t_now=t_now,
            )

    def _detect_shot_phase(
        self,
        *,
        t_now: float,
        pass_visible: Optional[bool],
        power_fill: float,
        power_mark: Optional[float],
    ) -> Optional[str]:
        """Passively detect charging, shot launch, and scheduled post-impact crater windows.

        Guards against real-match false positives observed in 2026-12-26 logs:
        - Never fires `shot_launch` mid-charge (`power_fill >= 1.5`).
        - Never fires `shot_launch` on enemy-turn crimson-bar ±1.0 jitter.
        - Never double-counts a single shot when PASS disappears 2-4s after Cue A already fired.
        """
        shot_event: Optional[str] = None

        if pass_visible is True:
            if self._prev_pass_visible is False:
                # Fresh own turn started -> re-arm single-shot guard
                self._shot_fired_this_turn = False
            self._last_pass_true_ts = t_now

        # 1. Check live power charging (including low-power <= 5 self-damage shots)
        if power_fill >= 1.5:
            if self._shot_fired_this_turn and (t_now - self._last_shot_launch_ts) >= 3.0:
                # Consecutive speed turn where player immediately charges again
                self._shot_fired_this_turn = False
            self._peak_power_fill = max(self._peak_power_fill, power_fill)
            shot_event = "charging"

        # 2. Detect shot launch release (cooldown 2.0 s to avoid double-triggering on one shot)
        launch_detected = False
        near_my_turn = (pass_visible is True) or ((t_now - self._last_pass_true_ts) <= 3.5)
        if (t_now - self._last_shot_launch_ts) >= 2.0 and power_fill <= 0.8:
            # Cue A: power bar was charged (>= 1.8, catches low-power self-shots too) and dropped back near 0
            if self._peak_power_fill >= 1.8:
                launch_detected = True
            # Cue B: persistent red last-shot power mark visibly moved (>= 3.5 force) near our turn
            elif (
                not self._shot_fired_this_turn
                and near_my_turn
                and power_mark is not None
                and self._prev_power_mark is not None
                and abs(power_mark - self._prev_power_mark) >= 3.5
            ):
                launch_detected = True
            # Cue C: PASS button had been solidly visible (>= 2 ticks) and just disappeared without prior Cue A/B
            elif (
                not self._shot_fired_this_turn
                and self._prev_pass_visible is True
                and self._pass_seen_streak >= 2
                and pass_visible is False
            ):
                launch_detected = True

        if launch_detected:
            self._last_shot_launch_ts = t_now
            self._last_shot_peak_power = round(self._peak_power_fill, 1)
            self._peak_power_fill = 0.0
            self._shot_fired_this_turn = True
            self._shot_launch_count += 1
            if self._session_active:
                self._session_shot_launches += 1
                self._trigger_session_burst(t_now, self.SHOT_BURST_WINDOW_S)
            self._pending_post_shots = [
                (t_now + delay, f"post_shot_{int(delay)}s") for delay in self.POST_SHOT_DELAYS_S
            ]
            shot_event = "shot_launch"
        elif self._pending_post_shots and t_now >= self._pending_post_shots[0][0]:
            _, post_tag = self._pending_post_shots.pop(0)
            shot_event = post_tag

        # Update tracking states (never overwrite baseline power_mark mid-charge!)
        if pass_visible is True:
            self._pass_seen_streak += 1
        elif pass_visible is False:
            self._pass_seen_streak = 0
        if pass_visible is not None:
            self._prev_pass_visible = pass_visible
        if power_mark is not None and power_fill < 1.5:
            self._prev_power_mark = power_mark

        return shot_event

    def record_frame(
        self,
        *,
        now: Optional[float] = None,
        mm_rgb: np.ndarray,
        wind_rgb: np.ndarray,
        pass_rgb: Optional[np.ndarray],
        raw_det: FrameDetection,
        smooth_det: FrameDetection,
        recs: List[TierRecommendation],
        self_team: str,
        team_src: str,
        hud_status: str,
        window_label: str,
        region: Optional[Tuple[int, int, int, int]],
        profile_name: str,
        params: PhysicsParams,
        frame_ms: float,
        in_battle: bool = True,
        scene_rgb: Optional[np.ndarray] = None,
        full_u8: Optional[np.ndarray] = None,
    ) -> None:
        """Observe one live battle frame; records full telemetry every tick + unlimited lossless ROIs + crisp screens."""
        if not self.enabled:
            return
        t_now = time.monotonic() if now is None else now

        # Visual motion & passive power-bar state (<0.3 ms combined)
        motion_src = scene_rgb
        if motion_src is None and full_u8 is not None:
            step = max(1, full_u8.shape[0] // 225)
            motion_src = full_u8[::step, ::step, :].astype(np.float32) / 255.0
        screen_diff = compute_frame_motion(motion_src, self._session_prev_small_rgb)
        if motion_src is not None:
            self._session_prev_small_rgb = motion_src

        power_fill, power_mark = estimate_power_bar_state(full_u8)

        # Hard match-duration safety fuse: breaks any stuck/phantom-battle deadlock so single match & session
        # can NEVER grow unbounded across hours of AFK or misclassified non-game windows!
        if (
            self._active
            and self.max_match_duration_s is not None
            and (t_now - self._start_ts) >= self.max_match_duration_s
        ):
            self.end_match(reason="max_duration_reached", now=t_now)

        # Do not open a match folder while idling in room / loading / lobby screen
        is_battle_signal = in_battle and (
            (raw_det.box_rect is not None)
            or (raw_det.self_dot is not None and raw_det.enemy_dot is not None)
        )
        if not self._active:
            if not is_battle_signal:
                # Still record into continuous session if one is active — and check rotation so a
                # stuck `in_battle=True` screen without minimap box/dots can NEVER bypass rotation!
                if self._session_active:
                    self._maybe_rotate_session(
                        t_now,
                        window_label=window_label,
                        region=region,
                        profile_name=profile_name,
                        params=params,
                    )
                    if not self._session_active:
                        return
                    self._record_battle_session_tick(
                        t_now=t_now,
                        det=smooth_det,
                        raw_det=raw_det,
                        recs=recs,
                        self_team=self_team,
                        team_src=team_src,
                        hud_status=hud_status,
                        window_label=window_label,
                        region=region,
                        frame_ms=frame_ms,
                        in_battle=in_battle,
                        full_u8=full_u8,
                        screen_diff=screen_diff,
                        power_fill=power_fill,
                        power_mark=power_mark,
                        shot_event=None,
                        match_raw_rel=None,
                        screen_tag=smooth_det.scene or "battle_wait",
                        force_screen=False,
                    )
                return
            self._begin_match(
                now=t_now,
                window_label=window_label,
                region=region,
                profile_name=profile_name,
                params=params,
            )
            if not self._active:
                return
            if scene_rgb is not None and full_u8 is None and self._frames_dir is not None:
                sc_copy = np.ascontiguousarray(scene_rgb, dtype=np.float32).copy()
                sc_path = self._frames_dir / "scene_001_match_open.png"
                self._worker.submit(lambda: save_scene_thumb_png(sc_path, sc_copy), droppable=False)

        self._total_frames += 1
        self._frame_ms_sum += max(0.0, frame_ms)
        self._last_team = self_team
        self._last_team_src = team_src
        self._last_region = region
        t_rel = round(max(0.0, t_now - self._start_ts), 2)

        locked = smooth_det.dx is not None and smooth_det.box_width is not None
        if locked:
            self._locked_frames += 1

        # Detect shot charging / launch / post-impact crater windows
        shot_event = self._detect_shot_phase(
            t_now=t_now,
            pass_visible=raw_det.pass_visible,
            power_fill=power_fill,
            power_mark=power_mark,
        )
        if shot_event == "charging" and self._session_active:
            self._trigger_session_burst(t_now, 1.5)

        # Detect explicit player turn start / end from PASS button visibility
        turn_event: Optional[str] = None
        if raw_det.pass_visible is True:
            self._my_turn_false_streak = 0
            if not self._my_turn_active:
                self._my_turn_active = True
                self._my_turn_count += 1
                turn_event = "my_turn_start"
                if self._session_active:
                    self._trigger_session_burst(t_now, self.TURN_START_BURST_S)
        elif raw_det.pass_visible is False and self._my_turn_active:
            self._my_turn_false_streak += 1
            if shot_event == "shot_launch" or self._my_turn_false_streak >= 2:
                self._my_turn_active = False
                self._my_turn_false_streak = 0
                turn_event = "my_turn_end"

        # Detect anomalies on raw single-frame recognition
        anomaly_type: Optional[str] = None
        if raw_det.box_rect is not None:
            if raw_det.self_dot is None and raw_det.enemy_dot is None:
                anomaly_type = "missing_both_dots"
            elif raw_det.self_dot is None:
                anomaly_type = "missing_self_dot"
            elif raw_det.enemy_dot is None:
                anomaly_type = "missing_enemy_dot"
            elif len(raw_det.blue_dots) >= 3 or len(raw_det.red_dots) >= 3:
                anomaly_type = "multi_candidate_dots"
            elif raw_det.wind_dir is not None and raw_det.wind_dir != 0 and raw_det.wind_conf < 0.36:
                anomaly_type = "low_wind_conf"
        elif raw_det.self_dot is not None and raw_det.enemy_dot is not None:
            anomaly_type = "missing_viewport_box"

        if anomaly_type is not None and (t_now - self._last_anomaly_ts) >= self.ANOMALY_COOLDOWN_S:
            self._last_anomaly_ts = t_now
            self._anomaly_count += 1
            if self._session_active:
                self._trigger_session_burst(t_now, 2.0)

            raw_rel, anno_rel, rois = self._save_keyframe(
                tag=f"anom_{anomaly_type}",
                mm_rgb=mm_rgb,
                wind_rgb=wind_rgb,
                pass_rgb=pass_rgb,
                det=raw_det,
                region=region,
                self_team=self_team,
                team_src=team_src,
                recs=recs,
                hud_status=hud_status,
                save_annotated=True,
                droppable=False,
            )

            scr_session_rel = self._record_battle_session_tick(
                t_now=t_now,
                det=smooth_det,
                raw_det=raw_det,
                recs=recs,
                self_team=self_team,
                team_src=team_src,
                hud_status=hud_status,
                window_label=window_label,
                region=region,
                frame_ms=frame_ms,
                in_battle=in_battle,
                full_u8=full_u8,
                screen_diff=screen_diff,
                power_fill=power_fill,
                power_mark=power_mark,
                shot_event=shot_event,
                match_raw_rel=raw_rel,
                screen_tag=f"anom_{anomaly_type}",
                force_screen=True,
            )
            match_scr_rel = self._match_rel_to_session_screen(scr_session_rel)
            if match_scr_rel is None and full_u8 is not None:
                match_scr_rel = self._save_standalone_match_screen(
                    full_u8=full_u8, tag=f"anom_{anomaly_type}", droppable=False
                )

            self._emit_battle_timeline_milestones(
                t_now=t_now,
                is_match_open=(self._total_frames == 1),
                turn_event=turn_event,
                shot_event=shot_event,
                smooth_det=smooth_det,
                self_team=self_team,
                team_src=team_src,
                power_mark=power_mark,
                scr_session_rel=scr_session_rel,
            )

            if self._events_path is not None:
                ev = {
                    "event": "anomaly",
                    "t": t_rel,
                    "wall_ts": _wall_iso_ms(),
                    "anomaly_type": anomaly_type,
                    "raw_frame": raw_rel,
                    "anno_frame": anno_rel,
                    "screen_frame": match_scr_rel,
                    "rois": rois,
                    "power_fill": power_fill,
                    "power_mark": power_mark,
                    "screen_diff": round(screen_diff, 4),
                    "shot_event": shot_event,
                    "turn_event": turn_event,
                    "my_turn": self._my_turn_active,
                    "turn": self._my_turn_count,
                    **_serialize_detection(
                        raw_det,
                        self_team=self_team,
                        team_src=team_src,
                        recs=recs,
                        hud_status=hud_status,
                        frame_ms=frame_ms,
                    ),
                }
                self._worker.write_jsonl(self._events_path, ev)
            return

        # Determine significant combat transitions + continuous periodic lossless ROI cadence
        reason: str = "tick"
        save_kf = False
        save_anno = False
        force_screen = False
        kf_droppable = True

        cur_wind = (
            (smooth_det.wind_dir, round(smooth_det.wind_mag, 1))
            if (smooth_det.wind_dir is not None and smooth_det.wind_mag is not None)
            else None
        )
        if self._total_frames == 1:
            reason = "match_open"
            save_kf = True
            save_anno = True
            force_screen = True
            kf_droppable = False
        elif shot_event in ("shot_launch", "post_shot_2s", "post_shot_4s"):
            reason = shot_event
            save_kf = True
            save_anno = True
            force_screen = True
            kf_droppable = False
        elif turn_event == "my_turn_start":
            reason = f"my_turn_{self._my_turn_count}"
            save_kf = True
            save_anno = True
            force_screen = True
            kf_droppable = False
        elif raw_det.box_color is not None and raw_det.box_color != self._prev_box_color:
            reason = f"turn_{raw_det.box_color}"
            if (t_now - self._last_turn_frame_ts) >= self.TURN_FRAME_COOLDOWN_S:
                save_kf = True
                save_anno = (raw_det.box_color == "green") or (raw_det.pass_visible is True)
                kf_droppable = False
            if self._session_active:
                self._trigger_session_burst(t_now, 2.0)
        elif cur_wind is not None and self._prev_wind is not None and cur_wind != self._prev_wind:
            self._wind_changes += 1
            reason = "wind_change"
            if (t_now - self._last_turn_frame_ts) >= self.TURN_FRAME_COOLDOWN_S:
                save_kf = True
                kf_droppable = False
        elif self._prev_team is not None and self_team != self._prev_team:
            reason = "team_change"
            save_kf = True
            save_anno = True
            force_screen = True
            kf_droppable = False
        elif (
            smooth_det.dx is not None
            and smooth_det.dy is not None
            and self._prev_dx_dy is not None
            and (abs(smooth_det.dx - self._prev_dx_dy[0]) >= 0.8 or abs(smooth_det.dy - self._prev_dx_dy[1]) >= 0.8)
        ):
            if abs(smooth_det.dx - self._prev_dx_dy[0]) >= 3.5:
                reason = "dx_jump"
                if (t_now - self._last_turn_frame_ts) >= self.TURN_FRAME_COOLDOWN_S:
                    save_kf = True
                    save_anno = True
                    force_screen = True
                    kf_droppable = False
                if self._session_active:
                    self._trigger_session_burst(t_now, 2.5)
            else:
                reason = "target_shift"
        elif shot_event == "charging":
            reason = "charging"
            if (t_now - self._last_periodic_raw_ts) >= 0.5:
                save_kf = True
        elif (t_now - self._last_periodic_raw_ts) >= self.PERIODIC_RAW_INTERVAL_S:
            reason = "periodic"
            save_kf = True

        if raw_det.box_color is not None:
            self._prev_box_color = raw_det.box_color
        if cur_wind is not None:
            self._prev_wind = cur_wind
        self._prev_team = self_team
        if smooth_det.dx is not None and smooth_det.dy is not None:
            self._prev_dx_dy = (smooth_det.dx, smooth_det.dy)

        raw_rel: Optional[str] = None
        anno_rel: Optional[str] = None
        rois: Optional[Dict[str, Optional[List[int]]]] = None
        if save_kf:
            self._last_periodic_raw_ts = t_now
            if reason not in ("periodic", "charging"):
                self._last_turn_frame_ts = t_now
            raw_rel, anno_rel, rois = self._save_keyframe(
                tag=reason,
                mm_rgb=mm_rgb,
                wind_rgb=wind_rgb,
                pass_rgb=pass_rgb,
                det=smooth_det,
                region=region,
                self_team=self_team,
                team_src=team_src,
                recs=recs,
                hud_status=hud_status,
                save_annotated=save_anno,
                droppable=kf_droppable,
            )

        # Save / link full-resolution viewport screenshot
        scr_session_rel = self._record_battle_session_tick(
            t_now=t_now,
            det=smooth_det,
            raw_det=raw_det,
            recs=recs,
            self_team=self_team,
            team_src=team_src,
            hud_status=hud_status,
            window_label=window_label,
            region=region,
            frame_ms=frame_ms,
            in_battle=in_battle,
            full_u8=full_u8,
            screen_diff=screen_diff,
            power_fill=power_fill,
            power_mark=power_mark,
            shot_event=shot_event,
            match_raw_rel=raw_rel,
            screen_tag=reason if reason != "tick" else "battle",
            force_screen=force_screen,
        )
        match_scr_rel = self._match_rel_to_session_screen(scr_session_rel)
        if match_scr_rel is None and full_u8 is not None and (force_screen or save_kf):
            match_scr_rel = self._save_standalone_match_screen(
                full_u8=full_u8, tag=reason, droppable=not force_screen
            )

        # Mirror high-signal battle milestones into concise `sessions/session_*/input_events.jsonl`
        self._emit_battle_timeline_milestones(
            t_now=t_now,
            is_match_open=(self._total_frames == 1),
            turn_event=turn_event,
            shot_event=shot_event,
            smooth_det=smooth_det,
            self_team=self_team,
            team_src=team_src,
            power_mark=power_mark,
            scr_session_rel=scr_session_rel,
        )

        # Log EVERY battle tick to match events.jsonl (zero missing telemetry frames!)
        if self._events_path is not None:
            ev = {
                "event": "state",
                "t": t_rel,
                "wall_ts": _wall_iso_ms(),
                "reason": reason,
                "raw_frame": raw_rel,
                "anno_frame": anno_rel,
                "screen_frame": match_scr_rel,
                "rois": rois,
                "power_fill": power_fill,
                "power_mark": power_mark,
                "screen_diff": round(screen_diff, 4),
                "shot_event": shot_event,
                "turn_event": turn_event,
                "my_turn": self._my_turn_active,
                "turn": self._my_turn_count,
                **_serialize_detection(
                    smooth_det,
                    self_team=self_team,
                    team_src=team_src,
                    recs=recs,
                    hud_status=hud_status,
                    frame_ms=frame_ms,
                    raw_det=raw_det,
                ),
            }
            self._worker.write_jsonl(self._events_path, ev)

    def _record_battle_session_tick(
        self,
        *,
        t_now: float,
        det: FrameDetection,
        raw_det: FrameDetection,
        recs: List[TierRecommendation],
        self_team: str,
        team_src: str,
        hud_status: str,
        window_label: str,
        region: Optional[Tuple[int, int, int, int]],
        frame_ms: float,
        in_battle: bool,
        full_u8: Optional[np.ndarray],
        screen_diff: float,
        power_fill: float,
        power_mark: Optional[float],
        shot_event: Optional[str],
        match_raw_rel: Optional[str],
        screen_tag: str,
        force_screen: bool,
    ) -> Optional[str]:
        """Mirror battle tick & adaptive native screen capture into the continuous session archive."""
        if not self._session_active or self._session_events_path is None:
            return None

        prev_scene = self._session_last_scene
        scene_name = det.scene if det.scene else ("battle" if in_battle else "unknown")
        scr_rel = self._maybe_save_session_screen(
            t_now=t_now,
            full_u8=full_u8,
            scene=scene_name,
            in_battle=in_battle,
            screen_diff=screen_diff,
            tag=screen_tag,
            force_critical=force_screen,
        )

        self._session_ticks += 1
        if in_battle:
            self._session_battle_ticks += 1
        else:
            self._session_non_battle_ticks += 1
        self._session_frame_ms_sum += max(0.0, frame_ms)
        self._session_scene_counts[scene_name] = self._session_scene_counts.get(scene_name, 0) + 1
        self._session_last_scene = scene_name
        if region is not None:
            self._session_last_region = region
        if window_label:
            self._session_last_window_label = window_label

        match_raw_from_session = (
            f"../../{self._match_id}/{match_raw_rel}" if (match_raw_rel and self._active and self._match_id) else None
        )
        vw_vh = [int(full_u8.shape[1]), int(full_u8.shape[0])] if full_u8 is not None else None
        if vw_vh is not None:
            self._session_last_viewport_wh = (vw_vh[0], vw_vh[1])
        if prev_scene != scene_name:
            self._write_timeline_entry(
                "scene_change",
                {
                    "from_scene": prev_scene,
                    "to_scene": scene_name,
                    "in_battle": in_battle,
                    "screen_frame": scr_rel,
                },
                t_now=t_now,
            )
        self._worker.write_jsonl(
            self._session_events_path,
            {
                "event": "tick",
                "seq": self._session_ticks,
                "t": round(max(0.0, t_now - self._session_start_ts), 2),
                "wall_ts": _wall_iso_ms(),
                "window_label": window_label,
                "region": list(region) if region else None,
                "viewport_wh": vw_vh,
                "in_battle": in_battle,
                "match_id": self._match_id if self._active else None,
                "screen_diff": round(screen_diff, 4),
                "power_fill": power_fill,
                "power_mark": power_mark,
                "shot_event": shot_event,
                "screen_frame": scr_rel,
                "match_raw_frame": match_raw_from_session,
                **_serialize_detection(
                    det,
                    self_team=self_team,
                    team_src=team_src,
                    recs=recs,
                    hud_status=hud_status,
                    frame_ms=frame_ms,
                    raw_det=raw_det,
                ),
            },
        )
        return scr_rel

    def record_manual_override(
        self,
        *,
        from_team: str,
        to_team: str,
        last_frame: Optional[Tuple[np.ndarray, np.ndarray, FrameDetection]] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
        recs: Optional[List[TierRecommendation]] = None,
        now: Optional[float] = None,
        full_u8: Optional[np.ndarray] = None,
    ) -> None:
        if not self.enabled:
            return
        t_now = time.monotonic() if now is None else now
        scr_session_rel: Optional[str] = None
        if self._session_active:
            self._trigger_session_burst(t_now, 2.0)
            if full_u8 is not None:
                scr_session_rel = self._save_session_screen_async(
                    full_u8=full_u8, tag=f"override_{to_team}", droppable=False
                )
            self.record_app_event(
                "manual_team_override",
                {"from_team": from_team, "to_team": to_team, "screen_frame": scr_session_rel},
                now=t_now,
                mirror_match=False,
            )

        if not self._active:
            return

        self._manual_overrides += 1
        raw_rel, anno_rel, rois = (None, None, None)
        if last_frame is not None:
            mm_rgb, wind_rgb, det = last_frame
            raw_rel, anno_rel, rois = self._save_keyframe(
                tag=f"override_{to_team}",
                mm_rgb=mm_rgb,
                wind_rgb=wind_rgb,
                pass_rgb=None,
                det=det,
                region=region,
                self_team=to_team,
                team_src="manual",
                recs=recs,
                hud_status="manual_override",
                save_annotated=True,
                force=True,
                droppable=False,
            )
        if self._events_path is not None:
            self._worker.write_jsonl(
                self._events_path,
                {
                    "event": "manual_team_override",
                    "t": round(max(0.0, t_now - self._start_ts), 2),
                    "wall_ts": _wall_iso_ms(),
                    "from_team": from_team,
                    "to_team": to_team,
                    "raw_frame": raw_rel,
                    "anno_frame": anno_rel,
                    "screen_frame": self._match_rel_to_session_screen(scr_session_rel),
                    "rois": rois,
                },
            )

    def end_match(self, reason: str = "lobby_return", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not self._active:
            return None
        t_now = time.monotonic() if now is None else now
        duration_s = round(max(0.0, t_now - self._start_ts), 1)
        lock_rate = round(self._locked_frames / max(1, self._total_frames), 3)
        avg_ms = round(self._frame_ms_sum / max(1, self._total_frames), 1)

        summary = {
            "event": "match_end",
            "schema": RECORDER_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "match_id": self._match_id,
            "session_id": self._session_id if self._session_active else None,
            "started_at": self._started_iso,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "end_reason": reason,
            "duration_s": duration_s,
            "window_label": self._last_window_label,
            "region": list(self._last_region) if self._last_region else None,
            "profile": self._last_profile,
            "self_team_final": self._last_team,
            "team_src_final": self._last_team_src,
            "total_frames": self._total_frames,
            "locked_frames": self._locked_frames,
            "lock_rate": lock_rate,
            "anomaly_count": self._anomaly_count,
            "manual_overrides": self._manual_overrides,
            "keyframe_count": self._keyframe_count,
            "shot_launch_count": self._shot_launch_count,
            "my_turn_count": self._my_turn_count,
            "input_events": self._match_input_events,
            "wind_changes": self._wind_changes,
            "avg_frame_ms": avg_ms,
        }

        self._write_timeline_entry(
            "match_end",
            {
                "end_reason": reason,
                "duration_s": duration_s,
                "my_turn_count": self._my_turn_count,
                "shot_launch_count": self._shot_launch_count,
                "input_events": self._match_input_events,
            },
            t_now=t_now,
        )

        ev_path = self._events_path
        if ev_path is not None:
            self._worker.write_jsonl(ev_path, summary)
            self._worker.close_jsonl(ev_path)

        mdir = self._match_dir
        total_frames = self._total_frames
        manual_overrides = self._manual_overrides
        self._active = False
        self._match_dir = None
        self._frames_dir = None
        self._events_path = None

        # Flush worker so all PNGs/JPGs and events.jsonl are guaranteed on disk & handles closed
        self.flush()

        # Remove negligible <= 2-frame noise glitches; persist genuine matches into index.jsonl
        if total_frames <= 2 and manual_overrides == 0:
            if mdir is not None and mdir.exists():
                shutil.rmtree(mdir, ignore_errors=True)
            return None

        try:
            idx_path = self.base_dir / "index.jsonl"
            trim_log_file_if_needed(idx_path)
            with idx_path.open("a", encoding="utf-8") as fp:
                idx_row = {k: v for k, v in summary.items() if k != "event"}
                fp.write(json.dumps(idx_row, ensure_ascii=False) + "\n")
        except Exception:
            pass

        # If a long-running Assist session hit its rotation threshold mid-battle, rotate cleanly now!
        if self._session_active and reason not in ("app_closed", "stopped", "disabled"):
            self._maybe_rotate_session(t_now)
        return summary

    def _prune_old_sessions(self) -> None:
        if self.max_sessions is None and self.max_total_mb is None:
            return
        sessions_root = self.base_dir / "sessions"
        if not sessions_root.is_dir():
            return
        try:
            sess_dirs = sorted(
                [
                    p
                    for p in sessions_root.iterdir()
                    if p.is_dir() and p.name.startswith("session_") and p != self._session_dir
                ],
                key=lambda p: p.name,
            )
            if self.max_sessions is not None:
                while len(sess_dirs) >= self.max_sessions:
                    oldest = sess_dirs.pop(0)
                    shutil.rmtree(oldest, ignore_errors=True)
            if self.max_total_mb is not None:
                self._enforce_combined_disk_budget()
        except Exception:
            pass

    def _enforce_combined_disk_budget(self) -> None:
        if self.max_total_mb is None or not self.base_dir.is_dir():
            return
        enforce_logs_disk_budget(
            self.base_dir,
            self.max_total_mb,
            active_dirs=[self._match_dir, self._session_dir],
        )

    def _prune_old_matches(self) -> None:
        if self.max_matches is None and self.max_total_mb is None:
            return
        if not self.base_dir.exists():
            return
        try:
            if self.max_matches is not None:
                prune_unified_matches(
                    self.base_dir,
                    self.max_matches,
                    active_match_dir=self._match_dir,
                    keep_slots_for_new=1,
                )

            if self.max_total_mb is not None:
                self._enforce_combined_disk_budget()
        except Exception:
            pass
