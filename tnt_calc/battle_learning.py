# -*- coding: utf-8 -*-
"""Online battle learning, indestructible-obstacle memory & TNT flight escape engine (v2.9.0).

Pure NumPy + standard library (zero PIL/scipy/torch runtime dependencies):
1. **TNT Flight Physics (`get_flight_physics_params`)**: Empirically fitted from 6 live Q7 flights
   spanning 36°–80° and strong winds (-8.9..+9.5): wind-immune (`wind_accel=0.0`), RMSE = 0.125 units.
2. **Post-Shot Outcome Observation (`evaluate_previous_shot`)**: Compares enemy HP bar fraction from
   BattleInfo between turn N and turn N+1 (zero extra turn delay):
   - Confirms hits (`hp_drop >= 0.012`).
   - Detects **indestructible obstacles**: when a dig/breach shot yields 0 enemy damage AND the minimap
     terrain density around the predicted impact point remains intact (no crater blasted), marks the
     zone as indestructible both for the current match and in the persistent cross-match map store.
   - Detects **invisible/unmapped obstacles**: when a supposedly unobstructed shot yields 0 enemy
     damage, blacklists that `±4°` angle band from the same firing spot so the AI immediately pivots
     to another trajectory instead of repeating 0-damage shots.
3. **Cross-Match Map Fingerprint Store (`BattleMemoryStore`)**: Bounded (`<= 60` maps, `<= 8` zones/map,
   `< 32 KB` JSON) local store remembering confirmed indestructible obstacles across matches without
   storing any player names, accounts, or personal data.
4. **Safe TNT Flight Escape (`plan_flight_escape`)**: When trapped behind an indestructible obstacle,
   overhead ceiling, or hopeless out-of-range pit, searches wind-immune TNT flight arcs strictly onto
   verified thick, cliff-free landing pads where a clean follow-up attack is unlocked.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hud_detectors import detect_battle_info_rows
from .physics import PhysicsParams, position_at, velocity_at
from .vision import DotCandidate, FrameDetection, detect_overhead_ceiling

# Empirically fitted Q7 TNT Flight Skill physics (6 live flights, 36°..80°, wind -8.9..+9.5):
# - Wind-immune (`wind_accel = 0.0`)
# - Clean 2-parameter air-drag parabola (`v_scale = 0.095386`, `drag = 0.108171`, `RMSE = 0.125 units`)
FLIGHT_V_SCALE_BASE: float = 0.095386
FLIGHT_DRAG_BASE: float = 0.108171
FLIGHT_REF_UNITS_PER_SCREEN: float = 12.0

_FP_W: int = 16
_FP_H: int = 10
_FP_BITS: int = _FP_W * _FP_H  # 160 bits
_MAX_STORE_MAPS: int = 60
_MAX_ZONES_PER_MAP: int = 8


def get_flight_physics_params(units_per_screen: float = 12.0) -> PhysicsParams:
    """Return TNT Flight Skill physics scaled consistently to `units_per_screen` (always wind-immune)."""
    u = float(units_per_screen) if units_per_screen and units_per_screen > 1.0 else FLIGHT_REF_UNITS_PER_SCREEN
    ratio = u / FLIGHT_REF_UNITS_PER_SCREEN
    sr = math.sqrt(max(0.25, ratio))
    return PhysicsParams(
        gravity=1.0,
        v_scale=FLIGHT_V_SCALE_BASE * sr,
        v_offset=0.0,
        drag=FLIGHT_DRAG_BASE / sr,
        x_offset=0.0,
        wind_accel=0.0,  # TNT Flight skill is wind-immune!
        units_per_screen=u,
    )


@dataclass
class IndestructibleZone:
    """Normalized minimap region confirmed (or suspected) to resist artillery destruction."""

    nx: float  # [0..1] inside minimap_bounds
    ny: float  # [0..1] inside minimap_bounds
    radius: float = 0.055  # Normalized radius inside minimap_bounds
    confirmations: int = 1
    last_seen_ts: float = 0.0

    def contains_norm(self, x_norm: float, y_norm: float, pad: float = 0.0) -> bool:
        r = max(0.015, float(self.radius) + float(pad))
        return math.hypot(float(x_norm) - float(self.nx), float(y_norm) - float(self.ny)) <= r


@dataclass
class BlockedAngleBand:
    """In-match angle band blacklisted after an allegedly clean shot produced 0 enemy damage."""

    angle_deg: float
    half_width_deg: float
    facing_sign: int
    self_nx: float
    self_ny: float
    misses: int = 1

    def matches(
        self,
        angle_deg: float,
        facing_sign: int,
        self_nx: Optional[float],
        self_ny: Optional[float],
    ) -> bool:
        if int(facing_sign) != int(self.facing_sign):
            return False
        if abs(float(angle_deg) - float(self.angle_deg)) > float(self.half_width_deg):
            return False
        if self_nx is not None and self_ny is not None:
            # Automatically expires if the character moved significantly (> ~1.8 units) away from the spot
            if math.hypot(float(self_nx) - float(self.self_nx), float(self_ny) - float(self.self_ny)) > 0.095:
                return False
        return True


@dataclass
class ShotOutcomeSnapshot:
    """Snapshot stored at fire time and resolved on our next turn with zero extra turn latency."""

    turn_idx: int
    angle_deg: float
    force: float
    dx: float
    dy: float
    wind_eff: float
    facing_sign: int
    was_dig_shot: bool
    was_flight: bool
    was_ultimate: bool
    enemy_hp_before: Optional[float]
    self_xy_norm: Optional[Tuple[float, float]]
    hit_point_norm: Optional[Tuple[float, float]]
    hit_patch_solid_ratio: Optional[float]
    map_fingerprint: str = ""
    flight_expected_norm: Optional[Tuple[float, float]] = None
    enemy_hp_source: str = ""


@dataclass
class ShotEvaluationResult:
    """Outcome summary returned when evaluating the previous shot on the following turn."""

    outcome: str  # "hit" | "indestructible_detected" | "invisible_obstacle" | "flight_landed" | "unknown"
    hp_drop: Optional[float] = None
    summary: str = ""
    new_zone: Optional[IndestructibleZone] = None
    new_band: Optional[BlockedAngleBand] = None


@dataclass
class FlightEscapePlan:
    """Verified safe TNT Flight Skill relocation shot."""

    target_facing: str  # "left" | "right"
    target_angle_deg: int
    target_force: float
    land_xy_orig: Tuple[float, float]
    land_xy_norm: Tuple[float, float]
    unlocks_clean_attack: bool
    post_land_angle_deg: Optional[int]
    score: float
    reason: str = ""


def minimap_point_to_norm(
    pt_orig: Optional[Tuple[float, float]],
    bounds: Optional[Tuple[int, int, int, int]],
) -> Optional[Tuple[float, float]]:
    if pt_orig is None or bounds is None:
        return None
    bx1, by1, bx2, by2 = bounds
    bw = max(1.0, float(bx2 - bx1))
    bh = max(1.0, float(by2 - by1))
    nx = (float(pt_orig[0]) - float(bx1)) / bw
    ny = (float(pt_orig[1]) - float(by1)) / bh
    if not (-0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05):
        return None
    return (round(float(np.clip(nx, 0.0, 1.0)), 4), round(float(np.clip(ny, 0.0, 1.0)), 4))


def measure_solid_ratio_at_norm(
    det: Optional[FrameDetection],
    pt_norm: Optional[Tuple[float, float]],
    radius_px: int = 6,
) -> Optional[float]:
    """Measure fraction of solid pixels inside a small disk around `pt_norm` in `det.terrain_mask`."""
    if det is None or det.terrain_mask is None or det.minimap_bounds is None or pt_norm is None:
        return None
    mask = det.terrain_mask
    H, W = mask.shape
    sc = float(det.terrain_scale or 1.0)
    bx1, by1, bx2, by2 = det.minimap_bounds
    cx = int(round((bx1 + float(pt_norm[0]) * max(1.0, float(bx2 - bx1))) * sc))
    cy = int(round((by1 + float(pt_norm[1]) * max(1.0, float(by2 - by1))) * sc))
    r = max(3, int(round(float(radius_px) * sc)))
    y1, y2 = max(0, cy - r), min(H, cy + r + 1)
    x1, x2 = max(0, cx - r), min(W, cx + r + 1)
    if y2 <= y1 or x2 <= x1:
        return None
    patch = mask[y1:y2, x1:x2]
    return float(patch.mean()) if patch.size > 0 else None


def compute_minimap_fingerprint(det: Optional[FrameDetection]) -> str:
    """Compute a 160-bit (40-hex-char) structural terrain fingerprint invariant to dots & viewport boxes."""
    if det is None or det.terrain_mask is None or det.minimap_bounds is None:
        return ""
    mask = det.terrain_mask
    H, W = mask.shape
    sc = float(det.terrain_scale or 1.0)
    bx1 = max(0, min(W - 1, int(round(det.minimap_bounds[0] * sc))))
    by1 = max(0, min(H - 1, int(round(det.minimap_bounds[1] * sc))))
    bx2 = max(bx1 + 4, min(W, int(round(det.minimap_bounds[2] * sc))))
    by2 = max(by1 + 4, min(H, int(round(det.minimap_bounds[3] * sc))))
    roi = mask[by1:by2, bx1:bx2]
    if roi.size < 64:
        return ""

    # Block-average into (_FP_H, _FP_W) cells so small craters never flip the map identity
    rh, rw = roi.shape
    y_edges = np.linspace(0, rh, _FP_H + 1).astype(np.int32)
    x_edges = np.linspace(0, rw, _FP_W + 1).astype(np.int32)
    bits = 0
    for r in range(_FP_H):
        ya, yb = int(y_edges[r]), max(int(y_edges[r]) + 1, int(y_edges[r + 1]))
        for c in range(_FP_W):
            xa, xb = int(x_edges[c]), max(int(x_edges[c]) + 1, int(x_edges[c + 1]))
            cell = roi[ya:yb, xa:xb]
            bits = (bits << 1) | (1 if (cell.size > 0 and float(cell.mean()) >= 0.35) else 0)
    return f"{bits:040x}"


def fingerprint_hamming(fp_a: str, fp_b: str) -> int:
    if not fp_a or not fp_b or len(fp_a) != len(fp_b):
        return _FP_BITS
    try:
        return (int(fp_a, 16) ^ int(fp_b, 16)).bit_count()
    except ValueError:
        return _FP_BITS


def read_top_hud_hp_ratios(frame: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """Read `(blue_hp_frac, red_hp_frac)` from the fixed-position Top-Center 1v1/2v2 HUD HP bars.

    In TNT Q7 battles, Team 1 (Blue) ALWAYS occupies the top-left HP bar (`x=0.330..0.422`) and
    Team 2 (Red) ALWAYS occupies the top-right HP bar (`x=0.606..0.698`) at `y=0.0535..0.0615`.
    Unlike the collapsible/row-shifting top-right BattleInfo panel, these two top HUD bars never
    shift rows and achieved 85/85 (100.0%) coverage on live matches while rejecting uniform/synthetic frames.
    """
    if frame is None or frame.ndim != 3:
        return None
    H, W, _ = frame.shape
    if H < 240 or W < 360:
        return None

    y1 = int(round(0.0535 * H))
    y2 = max(y1 + 2, int(round(0.0615 * H)))
    ay1 = int(round(0.0420 * H))
    ay2 = max(ay1 + 2, int(round(0.0500 * H)))
    if y2 > H or ay2 > H:
        return None

    def _active_fill_mask(patch: np.ndarray) -> np.ndarray:
        r = patch[:, :, 0].astype(np.int16)
        g = patch[:, :, 1].astype(np.int16)
        b = patch[:, :, 2].astype(np.int16)
        is_grn = (g > 115) & ((g - r) > 25) & ((g - b) > 30)
        is_red = (r > 180) & (g < 85) & (b < 85)
        return is_grn | is_red

    vals: List[float] = []
    any_real_bar = False
    for x1f, x2f in ((0.330, 0.422), (0.606, 0.698)):
        x1 = max(0, int(round(x1f * W)))
        x2 = min(W, int(round(x2f * W)))
        if x2 - x1 < 16:
            return None
        sub = frame[y1:y2, x1:x2]
        abv = frame[ay1:ay2, x1:x2]
        f_bar = _active_fill_mask(sub)
        f_abv = _active_fill_mask(abv)
        bar_frac = float((f_bar.mean(axis=0) >= 0.35).mean())
        abv_frac = float((f_abv.mean(axis=0) >= 0.35).mean())
        diff = float(np.abs(sub.astype(np.float32).mean(axis=(0, 1)) - abv.astype(np.float32).mean(axis=(0, 1))).mean())
        # Reject uniform green/red backgrounds where the nameplate strip above is equally filled AND has
        # virtually no color/luminance step against the HP bar (still allows crisp HP bars over green forest canopies!)
        if abv_frac >= 0.55 and diff < 12.0:
            return None
        if bar_frac >= 0.04 and diff >= 8.0:
            any_real_bar = True
        vals.append(round(bar_frac, 4))

    if not any_real_bar:
        return None
    return (vals[0], vals[1])


def read_enemy_hp_ratio_with_source(frame: Optional[np.ndarray], match_team: str) -> Tuple[Optional[float], str]:
    """Read `(enemy_hp_ratio, source_tag)` (`'top_hud'` or `'battle_info'`) so cross-turn HP comparisons
    NEVER subtract incompatible HUD bar scales!"""
    if frame is None or match_team not in ("red", "blue"):
        return (None, "")
    top_hp = read_top_hud_hp_ratios(frame)
    if top_hp is not None:
        blue_hp, red_hp = top_hp
        return (red_hp if match_team == "blue" else blue_hp, "top_hud")

    enemy_team = "blue" if match_team == "red" else "red"
    try:
        rows = detect_battle_info_rows(frame)
    except Exception:
        return (None, "")
    enemy_rows = [r for i, r in enumerate(rows) if i > 0 and r.team == enemy_team]
    if not enemy_rows:
        enemy_rows = [r for r in rows if r.team == enemy_team]
    if not enemy_rows:
        return (None, "")
    return (round(float(sum(max(0.0, float(r.hp_green_frac)) for r in enemy_rows)), 4), "battle_info")


def read_enemy_hp_ratio(frame: Optional[np.ndarray], match_team: str) -> Optional[float]:
    """Read total enemy team HP bar ratio (prefers fixed Top-Center HUD bars, falls back to BattleInfo)."""
    val, _ = read_enemy_hp_ratio_with_source(frame, match_team)
    return val


class BattleMemoryStore:
    """Thread-safe bounded cross-match persistence for confirmed indestructible obstacle zones.

    Stores ONLY structural map fingerprints and normalized obstacle coordinates (zero PII, zero
    player/account names, strictly capped at <= 60 maps and <= 8 zones per map -> < 32 KB on disk).
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._maps: Dict[str, Dict[str, Any]] = {}
        if path is not None:
            self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self._lock:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                maps = raw.get("maps", {})
                if isinstance(maps, dict):
                    self._maps = {str(k): v for k, v in list(maps.items())[:_MAX_STORE_MAPS] if isinstance(v, dict)}
            except Exception:
                self._maps = {}

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Enforce hard map cap (evict least-recently-used maps)
                if len(self._maps) > _MAX_STORE_MAPS:
                    ordered = sorted(
                        self._maps.items(),
                        key=lambda kv: float(kv[1].get("updated_ts", 0.0)),
                        reverse=True,
                    )
                    self._maps = dict(ordered[:_MAX_STORE_MAPS])
                payload = {
                    "schema": "1.0",
                    "maps": self._maps,
                }
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self.path)
            except Exception:
                pass

    def _find_matching_key(self, fp: str, max_hamming: int = 22) -> Optional[str]:
        if not fp:
            return None
        if fp in self._maps:
            return fp
        best_k: Optional[str] = None
        best_d = max_hamming + 1
        for k in self._maps.keys():
            d = fingerprint_hamming(fp, k)
            if d < best_d:
                best_d = d
                best_k = k
        return best_k

    def get_confirmed_zones(self, fp: str, *, min_confirmations: int = 2) -> List[IndestructibleZone]:
        if not fp:
            return []
        with self._lock:
            key = self._find_matching_key(fp)
            if key is None:
                return []
            rec = self._maps.get(key, {})
            out: List[IndestructibleZone] = []
            for z in rec.get("zones", []):
                try:
                    conf = int(z.get("confirmations", 1))
                    if conf >= min_confirmations:
                        out.append(
                            IndestructibleZone(
                                nx=float(z["nx"]),
                                ny=float(z["ny"]),
                                radius=float(z.get("radius", 0.055)),
                                confirmations=conf,
                                last_seen_ts=float(z.get("last_seen_ts", 0.0)),
                            )
                        )
                except Exception:
                    continue
            return out

    def record_indestructible_zone(self, fp: str, zone: IndestructibleZone) -> None:
        if not fp:
            return
        now = time.time()
        with self._lock:
            key = self._find_matching_key(fp) or fp
            rec = self._maps.setdefault(key, {"updated_ts": now, "zones": []})
            rec["updated_ts"] = now
            zones: List[Dict[str, Any]] = rec.setdefault("zones", [])
            merged = False
            for z in zones:
                if math.hypot(float(z["nx"]) - zone.nx, float(z["ny"]) - zone.ny) <= 0.065:
                    c_old = int(z.get("confirmations", 1))
                    w_old = float(min(c_old, 6))
                    z["nx"] = round((float(z["nx"]) * w_old + zone.nx) / (w_old + 1.0), 4)
                    z["ny"] = round((float(z["ny"]) * w_old + zone.ny) / (w_old + 1.0), 4)
                    z["radius"] = round(max(float(z.get("radius", 0.055)), float(zone.radius)), 4)
                    z["confirmations"] = min(20, c_old + 1)
                    z["last_seen_ts"] = now
                    merged = True
                    break
            if not merged:
                zones.append(
                    {
                        "nx": round(float(zone.nx), 4),
                        "ny": round(float(zone.ny), 4),
                        "radius": round(float(zone.radius), 4),
                        "confirmations": max(1, int(zone.confirmations)),
                        "last_seen_ts": now,
                    }
                )
                if len(zones) > _MAX_ZONES_PER_MAP:
                    zones.sort(key=lambda item: (int(item.get("confirmations", 1)), float(item.get("last_seen_ts", 0.0))), reverse=True)
                    del zones[_MAX_ZONES_PER_MAP:]
        self.save()


def evaluate_previous_shot(
    *,
    last_shot: Optional[ShotOutcomeSnapshot],
    cur_frame: np.ndarray,
    cur_det: FrameDetection,
    match_team: str,
    match_memory: Dict[str, Any],
    memory_store: Optional[BattleMemoryStore] = None,
) -> Optional[ShotEvaluationResult]:
    """Compare turn N's shot snapshot against turn N+1's live HUD & minimap (zero extra delay!)."""
    if last_shot is None:
        return None

    # 1. Flight relocation verification (detect wall-slam failed flights so we don't repeat them!)
    if last_shot.was_flight:
        cur_self_norm = (
            minimap_point_to_norm((cur_det.self_dot.x, cur_det.self_dot.y), cur_det.minimap_bounds)
            if cur_det.self_dot is not None
            else None
        )
        msg = "✈ 上回合飞行位移完成"
        if cur_self_norm is not None and last_shot.flight_expected_norm is not None:
            err_norm = math.hypot(
                cur_self_norm[0] - last_shot.flight_expected_norm[0],
                cur_self_norm[1] - last_shot.flight_expected_norm[1],
            )
            moved_norm = (
                math.hypot(
                    cur_self_norm[0] - last_shot.self_xy_norm[0],
                    cur_self_norm[1] - last_shot.self_xy_norm[1],
                )
                if last_shot.self_xy_norm is not None
                else 999.0
            )
            if err_norm >= 0.14 and moved_norm <= 0.10 and last_shot.self_xy_norm is not None:
                failed_list: List[Dict[str, Any]] = match_memory.setdefault("failed_flights", [])
                failed_list.append(
                    {
                        "facing_sign": int(last_shot.facing_sign),
                        "angle_deg": float(last_shot.angle_deg),
                        "self_nx": float(last_shot.self_xy_norm[0]),
                        "self_ny": float(last_shot.self_xy_norm[1]),
                    }
                )
                msg = (
                    f"⚠ 上回合飞行疑似撞障未脱困（落点偏差 {err_norm:.3f}、位移 {moved_norm:.3f}），"
                    f"已暂避该站位 {last_shot.angle_deg:.0f}°±14° 飞行起飞角"
                )
            else:
                msg = f"✈ 上回合飞行着陆核验完成（落点归一化偏差 {err_norm:.3f}）"
        return ShotEvaluationResult(outcome="flight_landed", summary=msg)

    # 2. Combat shot HP delta check (strictly compare matching HUD sources!)
    cur_enemy_hp, cur_hp_src = read_enemy_hp_ratio_with_source(cur_frame, match_team)
    prev_enemy_hp = last_shot.enemy_hp_before
    prev_hp_src = str(getattr(last_shot, "enemy_hp_source", "") or "")
    if cur_enemy_hp is None or prev_enemy_hp is None or prev_enemy_hp <= 0.005:
        return ShotEvaluationResult(outcome="unknown")
    if prev_hp_src and cur_hp_src and prev_hp_src != cur_hp_src:
        return ShotEvaluationResult(outcome="unknown")

    hp_drop = round(float(prev_enemy_hp - cur_enemy_hp), 4)
    if hp_drop >= 0.012 or (prev_enemy_hp > 0.01 and cur_enemy_hp <= 0.002):
        match_memory["shots_evaluated"] = int(match_memory.get("shots_evaluated", 0)) + 1
        match_memory["shots_hit"] = int(match_memory.get("shots_hit", 0)) + 1
        match_memory["consec_zero_dmg_digs"] = 0
        return ShotEvaluationResult(
            outcome="hit",
            hp_drop=hp_drop,
            summary=f"🎯 上回合命中确认（敌方血条下降 {hp_drop * 100:.1f}%）",
        )

    # Enemy HP INCREASED significantly (e.g. Medkit / pet heal): do NOT misclassify as invisible obstacle!
    if hp_drop <= -0.020:
        match_memory["consec_zero_dmg_digs"] = 0
        return ShotEvaluationResult(
            outcome="enemy_healed",
            hp_drop=hp_drop,
            summary=f"ℹ 敌方上回合血量回升 {-hp_drop * 100:.1f}%（疑似加血/吸血），不计入空炮黑名单",
        )

    # Zero enemy damage (`-0.020 < hp_drop < 0.008`): diagnose indestructible obstacle vs ineffective dig vs invisible obstacle!
    if hp_drop < 0.008:
        match_memory["shots_evaluated"] = int(match_memory.get("shots_evaluated", 0)) + 1

        # Case A: Previous shot was a dig/breach shot hitting a known obstacle point
        if last_shot.was_dig_shot:
            if last_shot.hit_point_norm is not None and last_shot.hit_patch_solid_ratio is not None:
                cur_solid = measure_solid_ratio_at_norm(cur_det, last_shot.hit_point_norm, radius_px=6)
                if (
                    cur_solid is not None
                    and cur_solid >= 0.42
                    and cur_solid >= float(last_shot.hit_patch_solid_ratio) - 0.12
                ):
                    match_memory["consec_zero_dmg_digs"] = 0
                    zone = IndestructibleZone(
                        nx=float(last_shot.hit_point_norm[0]),
                        ny=float(last_shot.hit_point_norm[1]),
                        radius=0.058,
                        confirmations=1,
                        last_seen_ts=time.time(),
                    )
                    zones: List[IndestructibleZone] = match_memory.setdefault("indestructible_zones", [])
                    if not any(z.contains_norm(zone.nx, zone.ny, pad=0.01) for z in zones):
                        zones.append(zone)
                    if memory_store is not None and last_shot.map_fingerprint:
                        memory_store.record_indestructible_zone(last_shot.map_fingerprint, zone)
                    return ShotEvaluationResult(
                        outcome="indestructible_detected",
                        hp_drop=hp_drop,
                        new_zone=zone,
                        summary=(
                            f"🛡 检测到不可破坏障碍物！上回合破障弹撞击点 ({zone.nx:.2f},{zone.ny:.2f}) "
                            f"掩体几乎未损毁（实心率 {last_shot.hit_patch_solid_ratio:.2f}→{cur_solid:.2f}）且敌方 0 掉血，"
                            "已标记为无敌区，后续禁止继续傻轰 22，优先绕角或飞行脱困"
                        ),
                    )

            # Consecutive zero-damage dig escalation: if 2+ consecutive dig turns from the same spot
            # deal 0 enemy damage, blacklist this blocked angle band so the AI switches angle or uses Flight
            # instead of hammering an unbreachable thick wall 4 turns in a row!
            consec = int(match_memory.get("consec_zero_dmg_digs", 0)) + 1
            match_memory["consec_zero_dmg_digs"] = consec
            if consec >= 2 and last_shot.self_xy_norm is not None:
                band = BlockedAngleBand(
                    angle_deg=float(last_shot.angle_deg),
                    half_width_deg=6.5,
                    facing_sign=int(last_shot.facing_sign),
                    self_nx=float(last_shot.self_xy_norm[0]),
                    self_ny=float(last_shot.self_xy_norm[1]),
                    misses=consec,
                )
                bands: List[BlockedAngleBand] = match_memory.setdefault("blocked_angle_bands", [])
                merged = False
                for b in bands:
                    if b.matches(band.angle_deg, band.facing_sign, band.self_nx, band.self_ny):
                        b.misses += 1
                        b.half_width_deg = min(10.0, b.half_width_deg + 2.0)
                        merged = True
                        break
                if not merged:
                    bands.append(band)
                return ShotEvaluationResult(
                    outcome="dig_ineffective",
                    hp_drop=hp_drop,
                    new_band=band,
                    summary=(
                        f"⚠ 连续 {consec} 回合破障弹（{last_shot.angle_deg:.0f}°）均造成 0 伤害，疑似过厚/难穿障碍，"
                        f"已暂避 {band.angle_deg:.0f}°±{band.half_width_deg:.0f}° 角度带以切换绕角或飞行脱困"
                    ),
                )

        # Case B: Allegedly unobstructed shot (or ultimate) yielded 0 damage -> blacklist angle band at this spot!
        if (not last_shot.was_dig_shot) and last_shot.self_xy_norm is not None:
            match_memory["consec_zero_dmg_digs"] = 0
            # On non-ceiling maps, a low/mid shot (`<= 46°`) hitting an unsegmented lip/mound right in front
            # of the muzzle blocks the entire low wedge: ban upward `[angle-8°, angle+16°]` so the next turn
            # leaps straight into High Lob (`>= 60°`) instead of creeping `+8°` turn after turn (`25->33->41`)!
            # On a 2nd low/mid invisible-obstacle miss from the same spot, extend ban up to `max(angle+20°, 58°)`.
            has_ceil = bool(detect_overhead_ceiling(cur_det)[0]) if cur_det.terrain_mask is not None else False
            ang_f = float(last_shot.angle_deg)
            bands = match_memory.setdefault("blocked_angle_bands", [])
            same_spot_low_misses = sum(
                1
                for b in bands
                if b.facing_sign == int(last_shot.facing_sign)
                and b.angle_deg <= 55.0
                and math.hypot(b.self_nx - float(last_shot.self_xy_norm[0]), b.self_ny - float(last_shot.self_xy_norm[1])) <= 0.065
            )
            if ang_f <= 42.0 and not has_ceil:
                if same_spot_low_misses >= 1:
                    hi_ban = max(ang_f + 20.0, 58.0)
                    lo_ban = max(-10.0, ang_f - 10.0)
                    band_center = 0.5 * (lo_ban + hi_ban)
                    band_hw = 0.5 * (hi_ban - lo_ban)
                else:
                    band_center = ang_f + 4.0
                    band_hw = 12.0
            elif ang_f <= 64.0 and not has_ceil:
                band_center = max(10.0, ang_f - 1.5)
                band_hw = 8.5
            else:
                band_center = ang_f
                band_hw = 4.5
            band = BlockedAngleBand(
                angle_deg=band_center,
                half_width_deg=band_hw,
                facing_sign=int(last_shot.facing_sign),
                self_nx=float(last_shot.self_xy_norm[0]),
                self_ny=float(last_shot.self_xy_norm[1]),
                misses=1,
            )
            merged = False
            for b in bands:
                if b.matches(ang_f, band.facing_sign, band.self_nx, band.self_ny):
                    b.misses += 1
                    if ang_f <= 42.0 and not has_ceil:
                        lo_b = min(b.angle_deg - b.half_width_deg, ang_f - 8.0)
                        hi_b = max(b.angle_deg + b.half_width_deg, max(ang_f + 18.0, 58.0))
                        b.angle_deg = 0.5 * (lo_b + hi_b)
                        b.half_width_deg = min(36.0, 0.5 * (hi_b - lo_b))
                    else:
                        b.half_width_deg = min(14.0, b.half_width_deg + 2.5)
                    merged = True
                    break
            if not merged:
                bands.append(band)
            return ShotEvaluationResult(
                outcome="invisible_obstacle",
                hp_drop=hp_drop,
                new_band=band,
                summary=(
                    f"⚠ 上回合 {last_shot.angle_deg:.0f}° 弹道疑似受隐形障碍/偏差影响造成 0 伤害，"
                    f"本局已暂避该站位 {band.angle_deg:.0f}°±{band.half_width_deg:.0f}° 角度带"
                ),
            )

    return ShotEvaluationResult(outcome="unknown", hp_drop=hp_drop)


def _trace_flight_landing(
    det: FrameDetection,
    *,
    angle_deg: float,
    force: float,
    facing_sign: int,
    flight_params: PhysicsParams,
    ppu_x: float,
    ppu_y: float,
    pit_escape: bool = False,
) -> Optional[Tuple[float, float, float]]:
    """Trace wind-immune TNT flight arc on `det.terrain_mask` and verify thick, gentle-slope, cliff-free landing pad.

    Returns `(land_x_orig, land_y_orig, dist_units)` ONLY if the character lands safely from above
    (`vy < 0`) onto thick, gentle-slope, cliff-free solid ground well inside the minimap edges; else `None`!
    When `pit_escape=True` and launching steeply upward (`>= 58°`) out of a blasted pit shaft, tolerates
    up to 3 consecutive solid samples of morphological-closing artifact right above the pit mouth while
    still rejecting real thick ceilings (`>= 4` consecutive solid samples).
    """
    mask = det.terrain_mask
    if mask is None or det.self_dot is None or det.minimap_bounds is None:
        return None
    H, W = mask.shape
    sc = float(det.terrain_scale or 1.0)
    bx1, by1, bx2, by2 = det.minimap_bounds
    mm_w = max(1.0, float(bx2 - bx1))
    mm_h = max(1.0, float(by2 - by1))

    # Strict horizontal safety margin: never risk flying near map edges (8% inset on each side)
    safe_x1 = bx1 + 0.08 * mm_w
    safe_x2 = bx2 - 0.08 * mm_w
    safe_y1 = by1 + 0.05 * mm_h
    safe_y2 = by2 - 0.08 * mm_h

    sx, sy = float(det.self_dot.x), float(det.self_dot.y)
    # Launch point slightly above character feet so immediate ground pixels don't false-collide
    start_y_orig = sy - max(3.0, 0.30 * ppu_y)

    dt = 0.08
    max_t = 18.0
    prev_t = 0.0
    t = dt
    climb_solid_streak = 0
    climb_solid_total = 0
    while t <= max_t:
        x_u, y_u = position_at(t, angle_deg, force, 0.0, flight_params)
        mx = sx + float(facing_sign) * x_u * ppu_x
        my = start_y_orig - y_u * ppu_y

        # Out of horizontal bounds or fell into bottom abyss -> REJECT immediately!
        if mx < bx1 + 2.0 or mx > bx2 - 2.0 or my > by2 - 2.0:
            return None

        # Only check mask collision when inside vertical minimap range (open-sky top arc is allowed)
        if my >= by1 + 1.0:
            cx = int(round(mx * sc))
            cy = int(round(my * sc))
            hit_solid = 0 <= cx < W and 0 <= cy < H and bool(mask[cy, cx])
            # Add a small ±1px character-body clearance envelope during flight ascent (t >= 0.34s)
            # so trajectories that graze right through wide walls/helms (e.g. PirateShip helm) are rejected!
            if not hit_solid and t >= 0.34 and 2 <= cx < W - 2 and 2 <= cy < H - 2:
                _, vy_chk = velocity_at(t, angle_deg, force, 0.0, flight_params)
                if vy_chk >= -0.05:
                    hit_solid = bool(mask[cy - 1 : cy + 2, cx - 1 : cx + 2].mean() >= 0.55)
            if hit_solid:
                # Ignore first 0.28s right next to launch feet
                if t < 0.28:
                    prev_t = t
                    t += dt
                    continue
                # Must be descending (`vy < 0`) so we land ON TOP of ground, never slamming into a roof/wall!
                _, vy = velocity_at(t, angle_deg, force, 0.0, flight_params)
                if vy >= -0.05:
                    # Deep-pit vertical takeoff grace: narrow blasted pit mouths often get bridged by 1-3px
                    # morphological closing right above `self_dot`. Tolerate <=3 consecutive solid samples
                    # during steep upward takeoff (`>= 58°`, within 2.8u of launch pit), while rejecting real roofs!
                    rise_u = (sy - my) / max(1e-3, ppu_y)
                    horiz_u = abs(mx - sx) / max(1e-3, ppu_x)
                    if (
                        pit_escape
                        and angle_deg >= 58.0
                        and vy > 0.15
                        and 0.0 <= rise_u <= 2.8
                        and horiz_u <= 2.0
                    ):
                        climb_solid_streak += 1
                        climb_solid_total += 1
                        if climb_solid_streak <= 3 and climb_solid_total <= 4:
                            prev_t = t
                            t += dt
                            continue
                    return None
                # Refine impact point to surface pixel by stepping back slightly
                land_mx, land_my = mx, my
                for sub in range(1, 5):
                    ts = prev_t + (t - prev_t) * (sub / 4.0)
                    xs, ys = position_at(ts, angle_deg, force, 0.0, flight_params)
                    msx = sx + float(facing_sign) * xs * ppu_x
                    msy = start_y_orig - ys * ppu_y
                    csx, csy = int(round(msx * sc)), int(round(msy * sc))
                    if 0 <= csx < W and 0 <= csy < H and mask[csy, csx]:
                        land_mx, land_my = msx, msy
                        break

                # Enforce strict inset safe zone
                if not (safe_x1 <= land_mx <= safe_x2 and safe_y1 <= land_my <= safe_y2):
                    return None

                # Distance check: must meaningfully relocate (>= 2.2 units away)
                dist_u = math.hypot((land_mx - sx) / max(1e-3, ppu_x), (land_my - sy) / max(1e-3, ppu_y))
                if dist_u < 2.2:
                    return None

                # Verify thick solid floor underneath + clear headroom above + wide gentle-slope cliff-free pad!
                lcx = int(round(land_mx * sc))
                lcy = int(round(land_my * sc))
                head_h = max(6, int(round(8.0 * sc)))
                if lcy - head_h < 0:
                    return None
                # Headroom must be mostly open air (reject landing inside a solid wall or under a low roof)
                if float(mask[lcy - head_h : max(lcy - 1, lcy - head_h + 1), max(0, lcx - 2) : min(W, lcx + 3)].mean()) > 0.18:
                    return None
                # Thick ground directly underneath (>= 8px solid depth & >= 78% solid so thin specks/shoulders fail)
                foot_d = max(7, int(round(8.0 * sc)))
                if lcy + foot_d >= H:
                    return None
                if float(mask[lcy : lcy + foot_d, max(0, lcx - 3) : min(W, lcx + 4)].mean()) < 0.78:
                    return None
                # Wide cliff-free lateral pad check (±7px left & right must have >=92% continuous solid ground)
                pad_w = max(6, int(round(7.0 * sc)))
                if lcx - pad_w < 1 or lcx + pad_w >= W - 1:
                    return None
                y_pad_lo = max(0, lcy - max(4, int(round(5.0 * sc))))
                y_pad_hi = min(H, lcy + max(7, int(round(9.0 * sc))))
                pad_strip = mask[y_pad_lo:y_pad_hi, lcx - pad_w : lcx + pad_w + 1]
                if pad_strip.size == 0 or float(pad_strip.any(axis=0).mean()) < 0.92:
                    return None

                # Slope flatness guard: reject steep cliff shoulders (e.g. sloping statue arm/head) where
                # the character slides off into the pit right after touchdown!
                def _flank_surface_y(col_indices: Sequence[int]) -> Optional[float]:
                    ys: List[int] = []
                    for col_x in col_indices:
                        col_slice = mask[y_pad_lo:y_pad_hi, col_x]
                        hits = np.where(col_slice)[0]
                        if len(hits) > 0:
                            ys.append(int(y_pad_lo + hits[0]))
                    return float(np.median(ys)) if ys else None

                left_y = _flank_surface_y(range(lcx - pad_w, min(lcx, lcx - pad_w + 3)))
                right_y = _flank_surface_y(range(max(lcx + 1, lcx + pad_w - 2), lcx + pad_w + 1))
                if left_y is None or right_y is None:
                    return None
                max_slope_dy = max(5.0, 6.0 * sc)
                if abs(left_y - right_y) > max_slope_dy:
                    return None

                # Place landed character dot slightly above the surface (matches minimap dot height)
                stand_y_orig = land_my - max(1.5, 0.14 * ppu_y)
                return (land_mx, stand_y_orig, dist_u)
            else:
                climb_solid_streak = 0
        else:
            climb_solid_streak = 0
        prev_t = t
        t += dt

    return None


def plan_flight_escape(
    *,
    det: Optional[FrameDetection],
    wind_eff: float,
    a_lo: int,
    a_hi: int,
    req_facing_sign: int,
    attack_params: PhysicsParams,
    indestructible_zones: Sequence[IndestructibleZone] = (),
    eval_landing_fn: Optional[Callable[[FrameDetection, float, float, float, int], Tuple[bool, float, Optional[int]]]] = None,
    min_improvement_score: float = 15.0,
    pit_escape: bool = False,
    allow_elev_escape: bool = False,
    failed_flights: Sequence[Dict[str, Any]] = (),
) -> Optional[FlightEscapePlan]:
    """Search for a 100%-cliff-safe TNT Flight relocation that escapes an indestructible/trapped spot.

    Uses the Q7-calibrated wind-immune TNT Flight Skill model (`FLIGHT_V_SCALE_BASE`, `FLIGHT_DRAG_BASE`).
    Only approves takeoff when a verified thick, gentle-slope, cliff-free landing pad either:
    - Unlocks a clean unobstructed follow-up attack (`unlocks_clean_attack == True`), OR
    - (Strictly when `allow_elev_escape=True`) climbs cleanly to high ground (`>= 2.2` units upward)
      with substantially improved firing geometry (never retreating backwards onto a worse spot!).
    """
    if (
        det is None
        or det.terrain_mask is None
        or det.self_dot is None
        or det.enemy_dot is None
        or det.minimap_bounds is None
        or det.box_width is None
        or det.box_width <= 15.0
    ):
        return None

    ppu_x = det.box_width / max(1.0, attack_params.units_per_screen)
    ppu_y = ppu_x
    if (
        det.box_height is not None
        and det.box_height > 12.0
        and det.viewport_aspect is not None
        and 1.1 <= det.viewport_aspect <= 2.6
    ):
        cand_y = det.box_height / max(1.0, attack_params.units_per_screen / det.viewport_aspect)
        if 0.55 * ppu_x <= cand_y <= 1.50 * ppu_x:
            ppu_y = cand_y

    flight_params = get_flight_physics_params(attack_params.units_per_screen)
    ex, ey = float(det.enemy_dot.x), float(det.enemy_dot.y)
    cur_dx = float(det.dx) if det.dx is not None else abs(ex - det.self_dot.x) / max(1e-3, ppu_x)

    # Search angles strictly inside the currently reachable weapon sector `[a_lo, a_hi]`
    ang_lo = max(18, int(a_lo))
    ang_hi = min(84 if pit_escape else 82, int(a_hi))
    if ang_lo > ang_hi:
        return None

    ang_step = 3 if pit_escape else 4
    cand_angles = list(range(ang_lo, ang_hi + 1, ang_step))
    if ang_hi not in cand_angles:
        cand_angles.append(ang_hi)
    cand_forces = [20.0, 26.0, 32.0, 38.0, 44.0, 50.0, 58.0, 66.0, 74.0, 82.0]

    best_plan: Optional[FlightEscapePlan] = None
    self_norm_cur = minimap_point_to_norm((det.self_dot.x, det.self_dot.y), det.minimap_bounds)
    # Prioritize flying toward enemy side (or backing up ONLY if it unlocks clean attack / high-ground pit escape)
    facing_candidates = [int(req_facing_sign), -int(req_facing_sign)]

    for f_sign in facing_candidates:
        f_name = "right" if f_sign > 0 else "left"
        for ang in cand_angles:
            if failed_flights and self_norm_cur is not None:
                skip_failed = any(
                    int(ff.get("facing_sign", 0)) == f_sign
                    and abs(float(ff.get("angle_deg", -999.0)) - float(ang)) <= 14.0
                    and math.hypot(
                        float(ff.get("self_nx", -9.0)) - self_norm_cur[0],
                        float(ff.get("self_ny", -9.0)) - self_norm_cur[1],
                    )
                    <= 0.08
                    for ff in failed_flights
                )
                if skip_failed:
                    continue
            for force in cand_forces:
                land = _trace_flight_landing(
                    det,
                    angle_deg=float(ang),
                    force=float(force),
                    facing_sign=f_sign,
                    flight_params=flight_params,
                    ppu_x=ppu_x,
                    ppu_y=ppu_y,
                    pit_escape=pit_escape,
                )
                if land is None:
                    continue
                lx, ly, fly_dist_u = land
                # Avoid landing directly on top of the enemy (< 1.6 units) where self-blast risk is high
                new_dx_px = ex - lx
                new_dx = abs(new_dx_px) / max(1e-3, ppu_x)
                new_dy = (ly - ey) / max(1e-3, ppu_y)
                climb_u = (float(det.self_dot.y) - ly) / max(1e-3, ppu_y)
                if new_dx < 1.6:
                    continue
                land_norm = minimap_point_to_norm((lx, ly), det.minimap_bounds)
                if land_norm is None:
                    continue
                # Never land inside a known indestructible zone
                if any(z.contains_norm(land_norm[0], land_norm[1], pad=0.01) for z in indestructible_zones):
                    continue

                new_facing_sign = 1 if new_dx_px >= 0.0 else -1
                new_wind_eff = float(wind_eff) if new_facing_sign == req_facing_sign else -float(wind_eff)

                # Simulate standing at `(lx, ly)` and evaluate whether our follow-up attack is unlocked!
                det_land = replace(
                    det,
                    self_dot=DotCandidate(x=lx, y=ly, score=10.0, ring_ratio=1.0),
                    dx=new_dx,
                    dy=new_dy,
                    facing=new_facing_sign,
                )

                unlocks_clean = False
                post_ang: Optional[int] = None
                attack_quality = 0.0
                if eval_landing_fn is not None:
                    unlocks_clean, attack_quality, post_ang = eval_landing_fn(
                        det_land, new_dx, new_dy, new_wind_eff, new_facing_sign
                    )
                    # Strict landing-value gate:
                    # - Unobstructed clean follow-up shot (`unlocks_clean=True`) is always eligible.
                    # - Otherwise ONLY accept if `allow_elev_escape=True` AND we genuinely climb to
                    #   high ground (`>= 2.2u` upward) AND post-landing attack quality is strongly positive.
                    if not unlocks_clean:
                        if not (allow_elev_escape and climb_u >= 2.2 and attack_quality >= 16.0):
                            continue
                else:
                    # Fallback heuristic when no attack evaluator is passed: prefer closing distance & high ground
                    attack_quality = max(0.0, (cur_dx - new_dx) * 2.5) + max(0.0, climb_u * 2.0)

                # Backward-facing flight safety gate: never fly AWAY from the enemy unless landing
                # directly unlocks a clean unobstructed shot (or climbs straight out of a deep pit
                # >= 2.5u upward without retreating far from the enemy)!
                if f_sign != req_facing_sign and not unlocks_clean:
                    if not (allow_elev_escape and climb_u >= 2.5 and new_dx <= cur_dx + 3.0):
                        continue

                # Total score favors clean unobstructed follow-up attack, high-ground climb, safe mid-range, & same-facing takeoff
                score = attack_quality + max(0.0, climb_u * 1.8)
                if unlocks_clean:
                    score += 40.0
                if f_sign == req_facing_sign:
                    score += 5.0  # No extra facing flip needed before takeoff
                if 3.5 <= new_dx <= 14.0:
                    score += 6.0  # Comfortable high-accuracy PvP firing distance
                # Slight preference for moderate forces (safer against ±1.5 force charging jitter)
                score -= 0.08 * max(0.0, force - 60.0)
                score -= 0.15 * max(0.0, fly_dist_u - 16.0)

                if score >= min_improvement_score and (best_plan is None or score > best_plan.score):
                    best_plan = FlightEscapePlan(
                        target_facing=f_name,
                        target_angle_deg=int(ang),
                        target_force=round(float(force), 1),
                        land_xy_orig=(round(lx, 1), round(ly, 1)),
                        land_xy_norm=land_norm,
                        unlocks_clean_attack=bool(unlocks_clean),
                        post_land_angle_deg=post_ang,
                        score=round(float(score), 2),
                        reason="落地解锁无障碍直击" if unlocks_clean else f"深坑爬高 +{climb_u:.1f}距脱困",
                    )

    return best_plan
