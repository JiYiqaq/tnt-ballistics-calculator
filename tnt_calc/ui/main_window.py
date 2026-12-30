# -*- coding: utf-8 -*-
"""Ultra-compact side-dock main window with real-time passive screen recognition."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QCursor, QDesktopServices, QGuiApplication, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..adb_driver import AdbFrameGrabber
from ..ballistic_ai import read_angle_dial_state
from ..hud_detectors import (
    TALL_MINIMAP_ROI,
    BattleInfoRow,
    InWorldHpBar,
    detect_active_turn_team_from_top_bar,
    detect_angle_dial_facing,
    detect_battle_chat_open,
    detect_battle_info_rows,
    detect_inworld_hp_bars_both,
    detect_room_matching_countdown,
    detect_settlement_or_popup,
    detect_turn_countdown,
    summarize_battle_info_alive_counts,
)
from ..feedback_bundle import (
    FeedbackBundleResult,
    FeedbackExportCancelled,
    export_feedback_bundle,
    reveal_file_in_explorer,
)
from ..input_observer import GameInputObserver
from ..match_recorder import (
    DEFAULT_MAX_KEYFRAMES_PER_MATCH,
    DEFAULT_MAX_MATCH_DURATION_S,
    DEFAULT_MAX_SESSION_DURATION_S,
    DEFAULT_MAX_SESSION_SCREENS,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_MAX_TOTAL_LOG_MB,
    DEFAULT_UNIFIED_MAX_MATCHES,
    MatchRecorder,
    estimate_power_bar_state,
)
from ..physics import (
    PhysicsParams,
    ShotSolution,
    recommend_shots,
    solve_force_for_angle,
)
from ..profiles import (
    AppConfig,
    ServerProfile,
    get_app_dir,
    is_dev_unlimited_recording,
    is_pure_release_build,
)
from ..version import APP_DISPLAY_NAME, APP_VERSION
from ..vision import (
    MINIMAP_ROI,
    PASS_ROI,
    SCENE_BATTLE,
    SCENE_LABELS,
    SCENE_LOADING,
    SCENE_LOBBY,
    SCENE_ROOM,
    SCENE_UNKNOWN,
    WIND_ROI,
    FrameDetection,
    MinimapTerrainCache,
    ObstructionResult,
    SceneClassification,
    SceneTracker,
    TemporalSmoother,
    TierRecommendation,
    analyze_rois,
    apply_inworld_hp_fusion,
    check_trajectory_obstruction,
    classify_game_scene,
    classify_rois_scene,
    detect_magenta_box,
    populate_detection_terrain,
    reassign_team_on_detection,
    recommend_tiered_shots,
)
from ..window_tracker import (
    TrackedWindow,
    Win32ScreenCapturer,
    auto_discover_game_window,
    qt_logical_to_physical_rect,
    query_tracked_physical_rect,
    query_tracked_rect,
)
if TYPE_CHECKING:
    from .auto_farm_dialog import AutoFarmPanel
    from .battle_ai_panel import BattleAiPanel
from .canvas import BattlefieldCanvas
from .hotkeys import GlobalHotkeyManager, VK_F2, VK_F3, VK_F4
from .live_hud import LiveHudOverlay
from .live_preview import InlineMinimapCard, LiveMonitorPreview
from .region_picker import RegionSelectorOverlay
from .settings_dialog import SettingsDialog


@dataclass
class _LiveWorkRequest:
    """Immutable capture & vision job handed from GUI thread to the background live worker."""

    mode: str  # "adb" | "desktop" | "probe_windows"
    phys_rect: Optional[Tuple[int, int, int, int]] = None
    logical_region: Optional[Tuple[int, int, int, int]] = None
    src_tag: str = "实时"
    adb_frame_u8: Optional[np.ndarray] = None
    adb_seq: int = -1
    probe_candidates: List[Tuple[TrackedWindow, Tuple[int, int, int, int]]] = field(default_factory=list)
    units_per_screen: float = 12.0
    self_team: str = "blue"
    enemy_index: int = 0
    fallback_box_w: Optional[float] = None
    in_battle_hint: bool = False
    auto_team_confidence: int = 0
    inworld_tick_counter: int = 0
    cached_inworld_bars: Tuple[Optional[InWorldHpBar], Optional[InWorldHpBar]] = (None, None)
    battle_info_tick_counter: int = 0
    cached_battle_rows: List[BattleInfoRow] = field(default_factory=list)
    dial_tick_counter: int = 0
    cached_dial_state: Optional[
        Tuple[Optional[int], Optional[float], Optional[float], Optional[float], float]
    ] = None
    active_turn_hint: bool = True


@dataclass
class _LiveWorkResult:
    """Precomputed vision & HUD analysis bundle produced off-GUI-thread for O(1) main-thread commit."""

    kind: str  # "frame" | "discovered" | "no_frame"
    discovered_window: Optional[TrackedWindow] = None
    logical_region: Optional[Tuple[int, int, int, int]] = None
    src_tag: str = "实时"
    adb_seq: int = -1
    viewport_aspect: float = 16.0 / 9.0
    full_u8: Optional[np.ndarray] = None
    mm_rgb: Optional[np.ndarray] = None
    wind_rgb: Optional[np.ndarray] = None
    pass_rgb: Optional[np.ndarray] = None
    game_small: Optional[np.ndarray] = None
    raw_scene_cls: Optional[SceneClassification] = None
    is_matching: bool = False
    settle_kind: str = "none"
    battle_rows: List[BattleInfoRow] = field(default_factory=list)
    alive_counts: Optional[Tuple[int, int]] = None
    top_bar_team: Optional[str] = None
    dial_facing: Optional[int] = None
    dial_angle_deg: Optional[float] = None
    dial_sector_min: Optional[float] = None
    dial_sector_max: Optional[float] = None
    dial_conf: float = 0.0
    cd_active: bool = False
    chat_open: bool = False
    power_fill: float = 0.0
    power_mark: Optional[float] = None
    iw_blue: Optional[InWorldHpBar] = None
    iw_red: Optional[InWorldHpBar] = None
    new_inworld_counter: int = 0
    new_cached_inworld: Tuple[Optional[InWorldHpBar], Optional[InWorldHpBar]] = (None, None)
    new_battle_info_counter: int = 0
    new_cached_battle_rows: List[BattleInfoRow] = field(default_factory=list)
    new_dial_counter: int = 0
    new_cached_dial_state: Optional[
        Tuple[Optional[int], Optional[float], Optional[float], Optional[float], float]
    ] = None
    raw_det: Optional[FrameDetection] = None
    frame_ms: float = 0.0


def _compute_live_vision_bundle(
    *,
    mm_rgb: np.ndarray,
    wind_rgb: np.ndarray,
    pass_rgb: Optional[np.ndarray],
    game_small: Optional[np.ndarray],
    full_u8: Optional[np.ndarray],
    viewport_aspect: Optional[float],
    units_per_screen: float,
    self_team: str,
    enemy_index: int,
    fallback_box_w: Optional[float],
    in_battle_hint: bool,
    auto_team_confidence: int,
    inworld_tick_counter: int,
    cached_inworld_bars: Tuple[Optional[InWorldHpBar], Optional[InWorldHpBar]],
    battle_info_tick_counter: int = 0,
    cached_battle_rows: Optional[List[BattleInfoRow]] = None,
    dial_tick_counter: int = 0,
    cached_dial_state: Optional[
        Tuple[Optional[int], Optional[float], Optional[float], Optional[float], float]
    ] = None,
    active_turn_hint: bool = True,
    terrain_cache: Optional[MinimapTerrainCache] = None,
    tall_terrain_cache: Optional[MinimapTerrainCache] = None,
    src_tag: str = "实时",
    logical_region: Optional[Tuple[int, int, int, int]] = None,
    adb_seq: int = -1,
) -> _LiveWorkResult:
    """Thread-safe pure NumPy/ONNX vision pipeline (runs off GUI thread during live mode)."""
    t_ana0 = time.perf_counter()
    cached_rows_list = list(cached_battle_rows) if cached_battle_rows else []
    res = _LiveWorkResult(
        kind="frame",
        logical_region=logical_region,
        src_tag=src_tag,
        adb_seq=adb_seq,
        viewport_aspect=float(viewport_aspect) if viewport_aspect is not None else (16.0 / 9.0),
        full_u8=full_u8,
        mm_rgb=mm_rgb,
        wind_rgb=wind_rgb,
        pass_rgb=pass_rgb,
        game_small=game_small,
        new_inworld_counter=inworld_tick_counter,
        new_cached_inworld=cached_inworld_bars,
        new_battle_info_counter=battle_info_tick_counter,
        new_cached_battle_rows=cached_rows_list,
        new_dial_counter=dial_tick_counter,
        new_cached_dial_state=cached_dial_state,
    )

    # ---- Step 1: Full-Screen Scene Gate ----
    raw_scene_cls: Optional[SceneClassification] = None
    if game_small is not None:
        raw_scene_cls = classify_game_scene(game_small, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
        if full_u8 is not None:
            res.is_matching = detect_room_matching_countdown(full_u8)[0]
            if res.is_matching:
                raw_scene_cls = SceneClassification(
                    scene=SCENE_ROOM,
                    confidence=0.96,
                    battle_score=raw_scene_cls.battle_score,
                    battle_hits=raw_scene_cls.battle_hits,
                    room_score=max(2.6, raw_scene_cls.room_score),
                    loading_score=raw_scene_cls.loading_score,
                    cues={**raw_scene_cls.cues, "room_matching": 1.0},
                    full_screen=True,
                )
            else:
                res.settle_kind, _ = detect_settlement_or_popup(full_u8, raw_scene_cls.scene)
        res.raw_scene_cls = raw_scene_cls

        # Skip heavy minimap/ONNX/HUD battle extraction when clearly outside battle!
        will_force_exit = (
            in_battle_hint
            and raw_scene_cls.scene != SCENE_BATTLE
            and res.settle_kind in ("score_table", "card_flip")
        )
        if (not in_battle_hint and raw_scene_cls.scene != SCENE_BATTLE) or will_force_exit:
            res.frame_ms = (time.perf_counter() - t_ana0) * 1000.0
            return res

    # ---- Step 2: Battle Vision Pipeline ----
    if full_u8 is not None:
        # Top team alive-count rows change slowly (death animations take seconds): refresh every 4th frame.
        need_fresh_rows = (not cached_rows_list) or (battle_info_tick_counter % 4 == 0)
        res.new_battle_info_counter = battle_info_tick_counter + 1
        if need_fresh_rows:
            res.battle_rows = detect_battle_info_rows(full_u8)
            res.new_cached_battle_rows = res.battle_rows
        else:
            res.battle_rows = cached_rows_list
            res.new_cached_battle_rows = cached_rows_list
        res.alive_counts = summarize_battle_info_alive_counts(res.battle_rows)
        res.top_bar_team = detect_active_turn_team_from_top_bar(full_u8)
        res.power_fill, res.power_mark = estimate_power_bar_state(full_u8)

        # Angle dial OCR (~8 ms/frame): full-rate whenever active/charging/uncertain, half-rate during
        # confirmed idle enemy turns (reusing previous dial state; any change wakes full-rate immediately).
        need_fresh_dial = (
            active_turn_hint
            or res.power_fill >= 2.0
            or (res.top_bar_team is not None and res.top_bar_team == self_team)
            or cached_dial_state is None
            or (dial_tick_counter % 2 == 0)
        )
        res.new_dial_counter = dial_tick_counter + 1
        if need_fresh_dial:
            dial_st = read_angle_dial_state(full_u8)
            res.dial_conf = dial_st.confidence
            if dial_st.facing == "right":
                res.dial_facing = 1
            elif dial_st.facing == "left":
                res.dial_facing = -1
            else:
                dial_str = detect_angle_dial_facing(full_u8)
                if dial_str == "right":
                    res.dial_facing = 1
                elif dial_str == "left":
                    res.dial_facing = -1
            if dial_st.angle_deg is not None and dial_st.confidence >= 0.65:
                res.dial_angle_deg = dial_st.angle_deg
            if (
                dial_st.sector_min_deg is not None
                and dial_st.sector_max_deg is not None
                and (dial_st.sector_max_deg - dial_st.sector_min_deg) >= 6.0
            ):
                res.dial_sector_min = dial_st.sector_min_deg
                res.dial_sector_max = dial_st.sector_max_deg
            res.new_cached_dial_state = (
                res.dial_facing,
                res.dial_angle_deg,
                res.dial_sector_min,
                res.dial_sector_max,
                res.dial_conf,
            )
        else:
            res.dial_facing, res.dial_angle_deg, res.dial_sector_min, res.dial_sector_max, res.dial_conf = (
                cached_dial_state
            )
            res.new_cached_dial_state = cached_dial_state
        res.cd_active, _, _, _ = detect_turn_countdown(full_u8)
        res.chat_open = detect_battle_chat_open(full_u8)

    raw_det = analyze_rois(
        mm_rgb,
        wind_rgb,
        units_per_screen=units_per_screen,
        self_team=self_team,
        enemy_index=enemy_index,
        fallback_box_w=fallback_box_w,
        viewport_aspect=viewport_aspect,
        pass_rgb=pass_rgb,
        scene_cls=raw_scene_cls,
        roi_h_frac=MINIMAP_ROI[3] - MINIMAP_ROI[1],
        alive_counts=res.alive_counts,
        terrain_cache=terrain_cache,
    )

    mm_h_std = mm_rgb.shape[0]
    maybe_tall_cropped = (
        raw_det.box_rect is None
        or (
            (raw_det.self_dot is None or raw_det.enemy_dot is None)
            and (raw_det.minimap_bounds is None or raw_det.minimap_bounds[3] >= mm_h_std - 10)
        )
    )
    if full_u8 is not None and maybe_tall_cropped:
        # Two-stage tall-minimap probe: run lightweight box+dot scan first (`skip_terrain=True`),
        # and only pay for tall-crop ONNX/terrain reconstruction when tall actually outscores std!
        Hf, Wf, _ = full_u8.shape
        mm_tall = full_u8[
            int(Hf * TALL_MINIMAP_ROI[1]) : int(Hf * TALL_MINIMAP_ROI[3]),
            int(Wf * TALL_MINIMAP_ROI[0]) : int(Wf * TALL_MINIMAP_ROI[2]),
        ].astype(np.float32) * (1.0 / 255.0)
        det_tall = analyze_rois(
            mm_tall,
            wind_rgb,
            units_per_screen=units_per_screen,
            self_team=self_team,
            enemy_index=enemy_index,
            fallback_box_w=fallback_box_w,
            viewport_aspect=viewport_aspect,
            pass_rgb=pass_rgb,
            scene_cls=raw_scene_cls,
            roi_h_frac=TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
            alive_counts=res.alive_counts,
            terrain_cache=tall_terrain_cache,
            skip_terrain=True,
        )
        std_sc = (
            (2 if raw_det.box_rect is not None else 0)
            + (1 if raw_det.self_dot is not None else 0)
            + (1 if raw_det.enemy_dot is not None else 0)
        )
        tall_sc = (
            (2 if det_tall.box_rect is not None else 0)
            + (1 if det_tall.self_dot is not None else 0)
            + (1 if det_tall.enemy_dot is not None else 0)
        )
        if tall_sc > std_sc:
            populate_detection_terrain(det_tall, mm_tall, terrain_cache=tall_terrain_cache)
            det_tall.used_tall_minimap = True
            raw_det = det_tall
            res.mm_rgb = mm_tall

    if full_u8 is not None:
        want_inworld = (
            raw_det.box_rect is None
            or raw_det.self_dot is None
            or raw_det.enemy_dot is None
            or (raw_det.dx is not None and raw_det.dx <= 13.5)
            or (res.alive_counts is None and (len(raw_det.blue_dots) > 1 or len(raw_det.red_dots) > 1))
            or (auto_team_confidence < 2 and not res.battle_rows and res.top_bar_team is None)
        )
        if want_inworld:
            need_fresh_iw = (
                (inworld_tick_counter % 2 == 0)
                or raw_det.self_dot is None
                or raw_det.enemy_dot is None
                or raw_det.box_rect is None
            )
            res.new_inworld_counter = inworld_tick_counter + 1
            if need_fresh_iw:
                iw_blue, iw_red = detect_inworld_hp_bars_both(full_u8)
                res.new_cached_inworld = (iw_blue, iw_red)
            else:
                iw_blue, iw_red = cached_inworld_bars
            res.iw_blue, res.iw_red = iw_blue, iw_red
            apply_inworld_hp_fusion(
                raw_det,
                inworld_blue=iw_blue,
                inworld_red=iw_red,
                self_team=self_team,
                enemy_index=enemy_index,
                units_per_screen=units_per_screen,
                alive_counts=res.alive_counts,
            )
        else:
            res.new_cached_inworld = (None, None)

    raw_det.dial_facing = res.dial_facing
    raw_det.dial_angle_deg = res.dial_angle_deg
    raw_det.dial_sector_min = res.dial_sector_min
    raw_det.dial_sector_max = res.dial_sector_max
    raw_det.dial_confidence = res.dial_conf
    raw_det.turn_countdown_active = res.cd_active if full_u8 is not None else None
    raw_det.chat_open = res.chat_open
    raw_det.battle_info_rows_count = len(res.battle_rows)
    raw_det.power_fill = res.power_fill
    raw_det.power_mark = res.power_mark

    res.raw_det = raw_det
    res.frame_ms = (time.perf_counter() - t_ana0) * 1000.0
    return res


class _FeedbackExportWorker(QThread):
    """Background worker for non-blocking feedback `.zip` generation with live progress & cancel."""

    # Use float for byte counters so archives >2GB never overflow 32-bit Qt C++ int signals
    progressChanged = Signal(int, int, float, float, str)
    succeeded = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        *,
        flush_fn: Optional[Callable[[], None]],
        logs_root,
        output_dir,
        config: AppConfig,
        active_mode: str,
        ui_console_logs: Dict[str, str],
        live_frame_u8: Optional[np.ndarray],
        extra_meta: Dict[str, object],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._flush_fn = flush_fn
        self._logs_root = logs_root
        self._output_dir = output_dir
        self._config = config
        self._active_mode = active_mode
        self._ui_console_logs = ui_console_logs
        self._live_frame_u8 = live_frame_u8
        self._extra_meta = extra_meta
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._flush_fn is not None:
                try:
                    self._flush_fn()
                except Exception:
                    pass
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return
            res = export_feedback_bundle(
                logs_root=self._logs_root,
                output_dir=self._output_dir,
                config=self._config,
                active_mode=self._active_mode,
                ui_console_logs=self._ui_console_logs,
                live_frame_u8=self._live_frame_u8,
                extra_meta=self._extra_meta,
                progress_cb=lambda df, tf, db, tb, lbl: self.progressChanged.emit(
                    int(df), int(tf), float(db), float(tb), str(lbl)
                ),
                cancel_check=self._cancel_event.is_set,
            )
            self.succeeded.emit(res)
        except FeedbackExportCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Compact mini calculator (~370x575) with real-time minimap + wind auto-recognition."""

    UNIFIED_WIDTH = 1040
    UNIFIED_HEIGHT = 720
    COMPACT_WIDTH = 1040
    FARM_WIDTH = 1040
    FARM_HEIGHT = 720
    EXPANDED_WIDTH = 1040
    DEFAULT_HEIGHT = 720

    HOTKEY_TOGGLE_LIVE = 1001
    HOTKEY_SELECT_REGION = 1002
    HOTKEY_TOGGLE_FARM = 1003

    # Adaptive live cadence tiers (balances instant battle responsiveness with minimal idle CPU)
    _LIVE_INTERVAL_BATTLE_ACTIVE_S: float = 0.13   # ~7.7 FPS: own turn, charging, recent input, or unlocking
    _LIVE_INTERVAL_BATTLE_WAIT_S: float = 0.26     # ~3.8 FPS: confirmed idle enemy turn with stable target lock
    _LIVE_INTERVAL_PREBATTLE_S: float = 0.26       # ~3.8 FPS: matching / VS loading right before battle entry
    _LIVE_INTERVAL_IDLE_S: float = 0.40            #  2.5 FPS: lobby / room / settlement / card flip
    _USER_WAKE_HOLD_S: float = 2.5                 # full-speed hold window after user input or dial movement
    _BATTLE_ENTRY_BOOST_S: float = 3.0             # full-speed lock-on window right after entering battle
    _INPUT_POLL_BATTLE_MS: int = 25                # 40 Hz passive input observation in battle
    _INPUT_POLL_IDLE_MS: int = 100                 # 10 Hz passive input observation outside battle

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_DISPLAY_NAME} v{APP_VERSION}")
        self.resize(self.UNIFIED_WIDTH, self.UNIFIED_HEIGHT)
        self.setMinimumSize(920, 640)

        self._config = AppConfig.load()
        self._active_profile = self._config.get_profile(self._config.active_profile)
        self._params = PhysicsParams(**self._active_profile.params.to_dict())

        # Core combat state
        self._dx: float = 10.0
        self._dy: float = 0.0
        self._facing: int = 1        # +1 enemy right, -1 enemy left
        self._wind_dir: int = 0      # -1 left, 0 none, +1 right
        self._wind_mag: float = 0.0
        self._custom_angle: float = 65.0
        self._strategy_mode: str = "custom"  # "high" | "half" | "custom"
        self._table_solutions: List[ShotSolution] = []
        self._active_solution: Optional[ShotSolution] = None

        # Live screen recognition state
        self._live_active: bool = False
        self._auto_start_after_region: bool = False
        self._tracked_window: Optional[TrackedWindow] = None
        self._rediscover_countdown: int = 0
        self._no_box_ticks: int = 0
        self._last_valid_ts: float = 0.0
        self._last_box_seen_ts: float = 0.0
        self._last_battle_cue_ts: float = 0.0
        self._last_hud_locked: bool = False
        self._last_hud_fresh: bool = False
        self._last_hud_status: str = "◐ 搜窗中"
        self._last_hud_wait_detail: str = "等待进入\n战斗画面..."
        self._last_capture_region: Optional[Tuple[int, int, int, int]] = None
        self._auto_team_confirmed: bool = False
        self._auto_team_confidence: int = 0  # 0=none, 1=minimap/hp_xor, 2=top_bar_gold, 3=battle_info_queue
        self._manual_team_override: bool = False
        self._team_vote_team: Optional[str] = None
        self._team_vote_tier: int = 0
        self._team_vote_count: int = 0
        self._top_bar_vote_team: Optional[str] = None
        self._top_bar_vote_count: int = 0
        self._pass_first_seen_ts: float = 0.0
        self._match_first_battle_ts: float = 0.0
        self._enemy_index: int = 0
        self._enemy_count: int = 0
        self._smoother = TemporalSmoother()
        self._scene_tracker = SceneTracker()
        self._current_scene: str = SCENE_UNKNOWN
        self._current_sub_scene: str = ""
        self._settlement_exit_streak: int = 0
        self._dial_facing: Optional[int] = None
        self._dial_angle_deg: Optional[float] = None
        self._dial_sector_min: Optional[float] = None
        self._dial_sector_max: Optional[float] = None
        self._dial_sector_hist: Deque[Tuple[float, float]] = deque(maxlen=3)
        self._live_dial_solution: Optional[ShotSolution] = None
        self._live_dial_obstruction: Optional[ObstructionResult] = None
        self._live_charging: bool = False
        self._turn_countdown_active: bool = False
        self._chat_open: bool = False
        self._saved_farm_size: Tuple[int, int] = (self.FARM_WIDTH, self.FARM_HEIGHT)
        self._inworld_tick_counter: int = 0
        self._cached_inworld_bars: Tuple[Optional[InWorldHpBar], Optional[InWorldHpBar]] = (None, None)
        self._pre_shot_snapshot: Optional[Tuple[float, float, float, float, float, bool]] = None
        self._last_fired_shot: Optional[Tuple[float, float, float, float, float]] = None
        self._last_shot_feedback: str = ""
        self._last_seen_power_mark: Optional[float] = None
        self._last_charging_ts: float = 0.0
        self._last_shot_fb_ts: float = -999.0
        self._adb_grabber: Optional[AdbFrameGrabber] = None
        self._last_adb_seq: int = -1
        self._adb_device_label: str = ""
        self._pure_release: bool = is_pure_release_build()
        self._dev_unlimited: bool = is_dev_unlimited_recording()
        self._feedback_worker: Optional[_FeedbackExportWorker] = None
        self._feedback_progress_dlg: Optional[QProgressDialog] = None
        self._recorder = MatchRecorder(
            base_dir=get_app_dir() / "battle_logs",
            enabled=(False if self._pure_release else self._config.record_matches),
            max_matches=(None if self._dev_unlimited else DEFAULT_UNIFIED_MAX_MATCHES),
            max_sessions=(None if self._dev_unlimited else DEFAULT_MAX_SESSIONS),
            max_session_duration_s=(None if self._dev_unlimited else DEFAULT_MAX_SESSION_DURATION_S),
            max_session_screens=(None if self._dev_unlimited else DEFAULT_MAX_SESSION_SCREENS),
            max_match_duration_s=(None if self._dev_unlimited else DEFAULT_MAX_MATCH_DURATION_S),
            max_keyframes_per_match=(0 if self._dev_unlimited else DEFAULT_MAX_KEYFRAMES_PER_MATCH),
            max_total_mb=(None if self._dev_unlimited else DEFAULT_MAX_TOTAL_LOG_MB),
        )
        self._last_live_frame: Optional[Tuple[np.ndarray, np.ndarray, FrameDetection]] = None
        self._last_raw_frame: Optional[Tuple[np.ndarray, np.ndarray, FrameDetection]] = None
        self._last_full_u8: Optional[np.ndarray] = None
        self._table_obstructions: List[ObstructionResult] = []
        self._active_obstruction: Optional[ObstructionResult] = None
        self._tiered_recs: List[TierRecommendation] = []
        self._suggested_clear_angle: Optional[float] = None
        self._inline_map_enabled: bool = True

        # HUD display stabilizer: snappy 0.45s dwell + deadband + 2-frame tier debounce
        self._hud_min_dwell_s: float = 0.45
        self._hud_last_commit_ts: float = 0.0
        self._hud_disp_locked: bool = False
        self._hud_disp_fresh: bool = False
        self._hud_disp_scene: str = SCENE_UNKNOWN
        self._hud_disp_dx: float = 0.0
        self._hud_disp_dy: float = 0.0
        self._hud_disp_we: float = 0.0
        self._hud_disp_facing: int = 1
        self._hud_disp_dial_facing: Optional[int] = None
        self._hud_disp_my_turn: bool = False
        self._hud_disp_shot_note: str = ""
        self._hud_disp_live_dial_note: str = ""
        self._hud_disp_live_dial_blocked: bool = False
        self._hud_disp_charging: bool = False
        self._hud_disp_sub_scene: str = ""
        self._hud_disp_enemy_idx: int = 0
        self._hud_disp_enemy_cnt: int = 0
        self._hud_disp_recs: List[TierRecommendation] = []
        self._hud_tier_cand: Optional[Tuple[str, ...]] = None
        self._hud_tier_streak: int = 0

        # Background off-GUI-thread live capture & vision worker + cross-frame terrain caches
        self._live_terrain_cache = MinimapTerrainCache(max_reuse_frames=6)
        self._live_tall_terrain_cache = MinimapTerrainCache(max_reuse_frames=6)
        self._live_worker_lock = threading.Lock()
        self._live_worker_wake = threading.Event()
        self._live_worker_stop = threading.Event()
        self._live_worker_thread: Optional[threading.Thread] = None
        self._live_pending_req: Optional[_LiveWorkRequest] = None
        self._live_in_flight: bool = False
        self._live_result_slot: Optional[_LiveWorkResult] = None
        self._live_last_dispatch_ts: float = 0.0
        self._live_target_interval_s: float = self._LIVE_INTERVAL_BATTLE_ACTIVE_S
        self._live_discover_next_ts: float = 0.0
        self._last_top_bar_team: Optional[str] = None
        self._last_user_activity_ts: float = 0.0
        self._battle_entered_ts: float = 0.0
        self._battle_info_tick_counter: int = 0
        self._cached_battle_rows: List[BattleInfoRow] = []
        self._dial_tick_counter: int = 0
        self._cached_dial_state: Optional[
            Tuple[Optional[int], Optional[float], Optional[float], Optional[float], float]
        ] = None

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(35)  # lightweight 35 ms UI drain & dispatch cadence (<3 ms GUI work)
        self._live_timer.timeout.connect(self._on_live_timer_tick)

        self._input_observer = GameInputObserver(
            cursor_logical_fn=lambda: (int(QCursor.pos().x()), int(QCursor.pos().y())),
        )
        self._input_timer = QTimer(self)
        self._input_timer.setInterval(25)  # 40 Hz passive viewport-scoped click/key observation
        self._input_timer.timeout.connect(self._on_input_poll)
        self._last_input_snap_ts: float = 0.0
        self._last_pass_visible: Optional[bool] = None

        self._region_picker: Optional[RegionSelectorOverlay] = None
        self._settings_dlg: Optional[SettingsDialog] = None
        self._farm_scanned_once: bool = False
        self._battle_scanned_once: bool = False
        self._live_hud = LiveHudOverlay()
        self._live_hud.stopRequested.connect(self._stop_live_capture)
        self._live_hud.expandRequested.connect(self._expand_from_mini_hud)
        self._live_hud.teamToggleRequested.connect(self._toggle_self_team)
        self._live_hud.nextEnemyRequested.connect(self._cycle_enemy_target)
        self._live_hud.positionMoved.connect(self._on_hud_position_moved)
        self._live_hud.set_team(self._config.self_team)
        self._updating_ui: bool = False
        self._canvas_open: bool = False

        # Non-intrusive Windows global hotkeys (F2 = toggle live, F3 = select game region)
        self._hotkeys = GlobalHotkeyManager()
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self._hotkeys)

        self._build_ui()
        self._bind_shortcuts()
        self._sync_global_hotkeys()
        self._apply_always_on_top(self._config.always_on_top)
        self._recalculate()
        self.canvas.set_relative_target(self._dx, self._dy, self._facing)
        self._sync_canvas()

    # ---- UI Construction ----

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # ---- Left Navigation Sidebar (辅助 / 挂机 + bottom 设置 / 置顶) ----
        nav_rail = QFrame()
        nav_rail.setObjectName("NavRail")
        nav_rail.setFixedWidth(68)
        nav_lay = QVBoxLayout(nav_rail)
        nav_lay.setContentsMargins(0, 12, 0, 12)
        nav_lay.setSpacing(6)

        self.btn_nav_assist = QPushButton("🎯\n辅助")
        self.btn_nav_assist.setObjectName("NavBtn")
        self.btn_nav_assist.setCheckable(True)
        self.btn_nav_assist.setChecked(True)
        self.btn_nav_assist.setToolTip("弹道轨迹实时辅助计算器 (F2 / F3)")

        self.btn_nav_battle = QPushButton("⚔\n对战")
        self.btn_nav_battle.setObjectName("NavBtn")
        self.btn_nav_battle.setCheckable(True)
        self.btn_nav_battle.setToolTip("AI 主动对战 · 智能越障与 +2 连发破掩体全力争胜（不查背包、不换差装）(F4)")

        self.btn_nav_farm = QPushButton("🤖\n挂机")
        self.btn_nav_farm.setObjectName("NavBtn")
        self.btn_nav_farm.setCheckable(True)
        self.btn_nav_farm.setToolTip("日常配额与签到本全自动挂机（神枪手 + 血杯自伤速刷）(F4)")

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_group.addButton(self.btn_nav_assist, 0)
        self._nav_group.addButton(self.btn_nav_battle, 1)
        self._nav_group.addButton(self.btn_nav_farm, 2)
        self.btn_nav_assist.clicked.connect(lambda: self._switch_mode("assist"))
        self.btn_nav_battle.clicked.connect(lambda: self._switch_mode("battle"))
        self.btn_nav_farm.clicked.connect(lambda: self._switch_mode("farm"))

        nav_lay.addWidget(self.btn_nav_assist)
        nav_lay.addWidget(self.btn_nav_battle)
        nav_lay.addWidget(self.btn_nav_farm)
        nav_lay.addStretch(1)

        self.btn_feedback = QPushButton("📝\n反馈")
        self.btn_feedback.setObjectName("NavUtilBtn")
        self.btn_feedback.setToolTip(
            "遇到异常、卡住或识别不准时，一键在桌面生成脱敏问题反馈包（自动附带版本号与最近对局，绝不含账号密码）"
        )
        self.btn_feedback.clicked.connect(lambda: self.export_feedback_report(show_dialog=True))

        self.btn_settings = QPushButton("⚙\n设置")
        self.btn_settings.setObjectName("NavUtilBtn")
        self.btn_settings.setToolTip("切换物理档位、武器限角、热键、对局记录与画面采集源")
        self.btn_settings.clicked.connect(self._open_settings)

        self.btn_topmost = QPushButton("📌\n置顶")
        self.btn_topmost.setObjectName("NavUtilBtn")
        self.btn_topmost.setCheckable(True)
        self.btn_topmost.setChecked(self._config.always_on_top)
        self.btn_topmost.setToolTip("窗口始终悬浮在游戏/模拟器最前")
        self.btn_topmost.toggled.connect(self._on_topmost_toggled)

        nav_lay.addWidget(self.btn_feedback)
        nav_lay.addWidget(self.btn_settings)
        nav_lay.addWidget(self.btn_topmost)
        shell.addWidget(nav_rail, 0)

        # ---- Main Stacked Workspace (Page 0: 辅助, Page 1: 挂机) ----
        self.mode_stack = QStackedWidget()
        shell.addWidget(self.mode_stack, 1)

        assist_page = QWidget()
        root = QHBoxLayout(assist_page)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        # ---- Left Column (~416px spacious controls) ----
        calc_col = QWidget()
        calc_col.setMinimumWidth(392)
        calc_col.setMaximumWidth(446)
        lay = QVBoxLayout(calc_col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(9)

        # 0. Slim top bar
        top_bar = QHBoxLayout()
        top_bar.setSpacing(5)
        self.lbl_profile_short = QLabel("")
        self.lbl_profile_short.setStyleSheet("color: #64748b; font-size: 11.5px; font-weight: 600;")
        top_bar.addWidget(self.lbl_profile_short, 1)
        lay.addLayout(top_bar)

        # 1. Primary Real-Time Control Row
        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_live = QPushButton("▶ 开始实时识别 (F2)")
        self.btn_live.setObjectName("PrimaryBtn")
        self.btn_live.setToolTip("自动识别模拟器/游戏窗口并实时计算（免框选、窗口移动自动跟随）")
        self.btn_live.clicked.connect(self.toggle_live_capture)

        self.btn_bind_region = QPushButton("手动框选 (F3)")
        self.btn_bind_region.setObjectName("AccentBtn")
        self.btn_bind_region.setToolTip("备用功能：仅在无法自动识别的特殊网页/分屏窗口时手动框选画面")
        self.btn_bind_region.clicked.connect(lambda: self._start_region_select(auto_start=False))

        act_row.addWidget(self.btn_live, 3)
        act_row.addWidget(self.btn_bind_region, 2)
        lay.addLayout(act_row)

        # 1b. Slim Live Status + Team & Enemy-Target Strip
        status_row = QHBoxLayout()
        status_row.setSpacing(5)
        self.lbl_live_status = QLabel("")
        self.lbl_live_status.setStyleSheet("color: #64748b; font-size: 11px;")
        status_row.addWidget(self.lbl_live_status, 1)

        self.btn_team = QPushButton("蓝=我")
        self.btn_team.setObjectName("MiniBtn")
        self.btn_team.setToolTip("点击切换我方小地图圆点颜色（蓝队 / 红队）")
        self.btn_team.clicked.connect(self._toggle_self_team)
        self._refresh_team_button()

        self.btn_next_enemy = QPushButton("切敌")
        self.btn_next_enemy.setObjectName("MiniBtn")
        self.btn_next_enemy.setToolTip("多人对战存在多个红/蓝敌方点时，点击切换锁定目标")
        self.btn_next_enemy.clicked.connect(self._cycle_enemy_target)
        self.btn_next_enemy.setVisible(False)

        self.btn_auto_mode = QPushButton("切自动")
        self.btn_auto_mode.setObjectName("MiniBtn")
        self.btn_auto_mode.setToolTip("退出手动框选 / ADB 模式，恢复自动识别并实时跟随游戏/模拟器窗口")
        self.btn_auto_mode.clicked.connect(self._switch_to_auto_capture)
        self.btn_auto_mode.setVisible(self._config.capture_mode != "auto")

        self.btn_shrink_hud = QPushButton("缩浮窗")
        self.btn_shrink_hud.setObjectName("MiniBtn")
        self.btn_shrink_hud.setToolTip("缩小为迷你悬浮条，仅显示角度与力度不挡游戏")
        self.btn_shrink_hud.clicked.connect(self._enter_mini_hud)
        self.btn_shrink_hud.setVisible(False)

        self.btn_inline_map = QPushButton("小图")
        self.btn_inline_map.setObjectName("MiniBtn")
        self.btn_inline_map.setCheckable(True)
        self.btn_inline_map.setChecked(True)
        self.btn_inline_map.setToolTip("显示/隐藏主窗内的实时小地图弹道避障预览")
        self.btn_inline_map.toggled.connect(self._on_inline_map_toggled)

        status_row.addWidget(self.btn_shrink_hud)
        status_row.addWidget(self.btn_auto_mode)
        status_row.addWidget(self.btn_team)
        status_row.addWidget(self.btn_next_enemy)
        status_row.addWidget(self.btn_inline_map)
        lay.addLayout(status_row)

        # 2. Compact Inputs Card: Distance / Height / Facing + Single-Row Wind
        inp_card = QFrame()
        inp_card.setObjectName("Card")
        inp_lay = QVBoxLayout(inp_card)
        inp_lay.setContentsMargins(9, 7, 9, 7)
        inp_lay.setSpacing(6)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(5)
        pos_row.addWidget(QLabel("距"))
        self.sp_dx = QDoubleSpinBox()
        self.sp_dx.setRange(0.1, 45.0)
        self.sp_dx.setDecimals(2)
        self.sp_dx.setSingleStep(0.5)
        self.sp_dx.setValue(self._dx)
        self.sp_dx.setToolTip("水平屏距（开启实时识别后自动刷新，也可手动微调）")
        self.sp_dx.valueChanged.connect(self._on_numeric_target_changed)
        pos_row.addWidget(self.sp_dx, 1)

        pos_row.addWidget(QLabel("高"))
        self.sp_dy = QDoubleSpinBox()
        self.sp_dy.setRange(-25.0, 25.0)
        self.sp_dy.setDecimals(2)
        self.sp_dy.setSingleStep(0.5)
        self.sp_dy.setValue(self._dy)
        self.sp_dy.setToolTip("高度差：正数=敌在上方(打高)，负数=敌在下方(打低)")
        self.sp_dy.valueChanged.connect(self._on_numeric_target_changed)
        pos_row.addWidget(self.sp_dy, 1)

        self.btn_facing = QPushButton("向右 →")
        self.btn_facing.setObjectName("MiniBtn")
        self.btn_facing.setFixedWidth(62)
        self.btn_facing.setToolTip("敌方相对方向（实时识别时自动更新，也可手动点切）")
        self.btn_facing.clicked.connect(self._toggle_facing)
        pos_row.addWidget(self.btn_facing)
        inp_lay.addLayout(pos_row)

        wind_row = QHBoxLayout()
        wind_row.setSpacing(4)
        wind_row.addWidget(QLabel("风"))

        self.btn_w_left = QPushButton("←")
        self.btn_w_zero = QPushButton("0")
        self.btn_w_right = QPushButton("→")
        for b in (self.btn_w_left, self.btn_w_zero, self.btn_w_right):
            b.setCheckable(True)
            b.setObjectName("ChipBtn")
            b.setFixedWidth(32)
        self.btn_w_zero.setChecked(True)
        self.btn_w_left.clicked.connect(lambda: self._set_wind_dir(-1))
        self.btn_w_zero.clicked.connect(lambda: self._set_wind_dir(0))
        self.btn_w_right.clicked.connect(lambda: self._set_wind_dir(1))

        self.sp_wind_mag = QDoubleSpinBox()
        self.sp_wind_mag.setRange(0.0, 12.0)
        self.sp_wind_mag.setDecimals(1)
        self.sp_wind_mag.setSingleStep(0.1)
        self.sp_wind_mag.setValue(0.0)
        self.sp_wind_mag.setFixedWidth(64)
        self.sp_wind_mag.valueChanged.connect(self._on_wind_mag_changed)

        self.lbl_wind_badge = QLabel("无风")
        self.lbl_wind_badge.setObjectName("WindBadgeZero")
        self.lbl_wind_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        wind_row.addWidget(self.btn_w_left)
        wind_row.addWidget(self.btn_w_zero)
        wind_row.addWidget(self.btn_w_right)
        wind_row.addWidget(self.sp_wind_mag)
        wind_row.addWidget(self.lbl_wind_badge, 1)
        inp_lay.addLayout(wind_row)
        lay.addWidget(inp_card)

        # 3. Hero Output Card
        hero = QFrame()
        hero.setObjectName("HeroCard")
        hero_lay = QVBoxLayout(hero)
        hero_lay.setContentsMargins(12, 7, 12, 7)
        hero_lay.setSpacing(2)

        h_top = QHBoxLayout()
        h_top.setSpacing(6)
        self.lbl_hero_title = QLabel("65° 经典")
        self.lbl_hero_title.setStyleSheet("color: #1d4ed8; font-weight: 700; font-size: 13px;")
        self.lbl_obs_clear = QLabel("✓ 畅通")
        self.lbl_obs_clear.setObjectName("ClearBadge")
        self.lbl_obs_clear.setVisible(False)
        self.btn_avoid_obstacle = QPushButton("⚠ 挡路")
        self.btn_avoid_obstacle.setObjectName("AvoidBtn")
        self.btn_avoid_obstacle.setToolTip("当前角度会被建筑物/地形挡住，点击一键切换到无遮挡角度")
        self.btn_avoid_obstacle.clicked.connect(self._apply_avoidance_angle)
        self.btn_avoid_obstacle.setVisible(False)
        self.lbl_hero_dir = QLabel("向右发射 →")
        self.lbl_hero_dir.setStyleSheet("color: #047857; font-weight: 600; font-size: 12px;")
        h_top.addWidget(self.lbl_hero_title)
        h_top.addWidget(self.lbl_obs_clear)
        h_top.addWidget(self.btn_avoid_obstacle)
        h_top.addStretch()
        h_top.addWidget(self.lbl_hero_dir)
        hero_lay.addLayout(h_top)

        h_mid = QHBoxLayout()
        h_mid.setSpacing(18)
        c1 = QVBoxLayout()
        c1.setSpacing(0)
        l1 = QLabel("角度")
        l1.setObjectName("HeroSub")
        self.lbl_hero_angle = QLabel("65.0°")
        self.lbl_hero_angle.setObjectName("HeroAngle")
        c1.addWidget(l1)
        c1.addWidget(self.lbl_hero_angle)

        c2 = QVBoxLayout()
        c2.setSpacing(0)
        l2 = QLabel("力度")
        l2.setObjectName("HeroSub")
        self.lbl_hero_force = QLabel("55.0")
        self.lbl_hero_force.setObjectName("HeroForce")
        c2.addWidget(l2)
        c2.addWidget(self.lbl_hero_force)

        h_mid.addLayout(c1)
        h_mid.addLayout(c2)
        h_mid.addStretch()
        hero_lay.addLayout(h_mid)

        dial_row = QHBoxLayout()
        dial_row.setSpacing(6)
        self.lbl_hero_dial = QLabel("")
        self.lbl_hero_dial.setStyleSheet(
            "background-color: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; "
            "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 700;"
        )
        self.lbl_hero_dial.setVisible(False)
        self.btn_sync_dial = QPushButton("同步现角")
        self.btn_sync_dial.setObjectName("MiniBtn")
        self.btn_sync_dial.setToolTip("将下方角度滑块同步为游戏内实时角盘角度")
        self.btn_sync_dial.clicked.connect(self._sync_angle_to_live_dial)
        self.btn_sync_dial.setVisible(False)
        dial_row.addWidget(self.lbl_hero_dial, 1)
        dial_row.addWidget(self.btn_sync_dial, 0)
        hero_lay.addLayout(dial_row)

        self.lbl_hero_shot_fb = QLabel("")
        self.lbl_hero_shot_fb.setStyleSheet("color: #0369a1; font-size: 10.5px; font-weight: 600;")
        self.lbl_hero_shot_fb.setVisible(False)
        hero_lay.addWidget(self.lbl_hero_shot_fb)
        lay.addWidget(hero)

        # 3b. Compact Inline Live Minimap + Trajectory Overlay Card (auto-shown when live frame locked)
        self.inline_minimap = InlineMinimapCard()
        self.inline_minimap.maskToggled.connect(lambda _: self._refresh_live_previews())
        self.inline_minimap.setVisible(False)
        lay.addWidget(self.inline_minimap)

        # 4. Compact Angle Slider + 5 Playstyle Chips
        ang_card = QFrame()
        ang_card.setObjectName("Card")
        ang_lay = QVBoxLayout(ang_card)
        ang_lay.setContentsMargins(9, 6, 9, 6)
        ang_lay.setSpacing(5)

        sl_row = QHBoxLayout()
        sl_row.setSpacing(6)
        sl_row.addWidget(QLabel("角度"))
        self.sl_angle = QSlider(Qt.Orientation.Horizontal)
        self.sl_angle.setRange(10, 880)
        self.sl_angle.setValue(650)
        self.sl_angle.valueChanged.connect(self._on_angle_slider_changed)

        self.sp_angle = QDoubleSpinBox()
        self.sp_angle.setRange(1.0, 88.0)
        self.sp_angle.setDecimals(1)
        self.sp_angle.setSingleStep(1.0)
        self.sp_angle.setSuffix("°")
        self.sp_angle.setValue(65.0)
        self.sp_angle.setFixedWidth(74)
        self.sp_angle.valueChanged.connect(self._on_angle_spin_changed)

        sl_row.addWidget(self.sl_angle, 1)
        sl_row.addWidget(self.sp_angle)
        ang_lay.addLayout(sl_row)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(4)
        for txt, val in (("20°", 20.0), ("37°", 37.0), ("50°", 50.0), ("65°", 65.0)):
            b = QPushButton(txt)
            b.setObjectName("ChipBtn")
            b.clicked.connect(lambda _=False, a=val: self._pick_quick_angle(a))
            chip_row.addWidget(b, 1)
        btn_high = QPushButton("高抛")
        btn_high.setObjectName("ChipBtn")
        btn_high.clicked.connect(self._select_high_throw)
        chip_row.addWidget(btn_high, 1)
        ang_lay.addLayout(chip_row)
        lay.addWidget(ang_card)

        # 5. Clean 4-Column Recommended Playstyles Table (all 6 rows visible + obstruction status)
        self.tbl_solutions = QTableWidget(0, 4)
        self.tbl_solutions.setHorizontalHeaderLabels(["常用打法（点击切换）", "角度", "力度", "路径"])
        self.tbl_solutions.verticalHeader().setVisible(False)
        self.tbl_solutions.verticalHeader().setDefaultSectionSize(28)
        self.tbl_solutions.setAlternatingRowColors(True)
        self.tbl_solutions.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_solutions.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl_solutions.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_solutions.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_solutions.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.tbl_solutions.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_solutions.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl_solutions.setColumnWidth(1, 58)
        self.tbl_solutions.setColumnWidth(2, 56)
        self.tbl_solutions.setColumnWidth(3, 46)
        self.tbl_solutions.cellClicked.connect(self._on_solution_row_selected)
        lay.addWidget(self.tbl_solutions, 1)

        root.addWidget(calc_col, 0)

        # ---- Optional Collapsible Drawer: Live CV Preview + Trajectory Canvas ----
        self.canvas_drawer = QWidget()
        drawer_lay = QVBoxLayout(self.canvas_drawer)
        drawer_lay.setContentsMargins(0, 0, 0, 0)
        drawer_lay.setSpacing(6)

        self.live_preview = LiveMonitorPreview()
        drawer_lay.addWidget(self.live_preview)

        c_bar = QHBoxLayout()
        c_bar.setSpacing(5)
        btn_paste = QPushButton("粘贴截图 (Ctrl+V)")
        btn_paste.setObjectName("MiniBtn")
        btn_paste.clicked.connect(self._paste_screenshot)
        btn_img = QPushButton("导入图片")
        btn_img.setObjectName("MiniBtn")
        btn_img.clicked.connect(self._open_image_file)
        btn_ruler = QPushButton("图上拉1屏尺")
        btn_ruler.setObjectName("MiniBtn")
        btn_ruler.clicked.connect(self._start_canvas_ruler)
        btn_clear = QPushButton("清空底图")
        btn_clear.setObjectName("MiniBtn")
        btn_clear.clicked.connect(self._clear_backdrop)
        c_bar.addWidget(btn_paste)
        c_bar.addWidget(btn_img)
        c_bar.addWidget(btn_ruler)
        c_bar.addWidget(btn_clear)
        c_bar.addStretch()
        drawer_lay.addLayout(c_bar)

        self.canvas = BattlefieldCanvas()
        self.canvas.setMinimumSize(460, 340)
        self.canvas.geometryChanged.connect(self._on_canvas_geometry_changed)
        self.canvas.scaleCalibrated.connect(self._on_canvas_scale_calibrated)
        drawer_lay.addWidget(self.canvas, 1)

        self._canvas_open = True
        self.canvas_drawer.setVisible(True)
        root.addWidget(self.canvas_drawer, 1)

        self.mode_stack.addWidget(assist_page)

        # Lazy-loaded shared stores & automation panels (`🤖 挂机` / `⚔ 对战`):
        # deferring panel construction until first tab switch or property access cuts cold startup ~4x!
        self._shared_registry = None
        self._shared_vault = None
        self._farm_panel: Optional[AutoFarmPanel] = None
        self._battle_panel: Optional[BattleAiPanel] = None

        self._farm_page_host = QWidget()
        farm_lay = QVBoxLayout(self._farm_page_host)
        farm_lay.setContentsMargins(14, 12, 14, 12)
        farm_lay.setSpacing(10)
        self.mode_stack.addWidget(self._farm_page_host)

        self._battle_page_host = QWidget()
        battle_lay = QVBoxLayout(self._battle_page_host)
        battle_lay.setContentsMargins(14, 12, 14, 12)
        battle_lay.setSpacing(10)
        self.mode_stack.addWidget(self._battle_page_host)
        self.mode_stack.setCurrentIndex(0)

        self._refresh_profile_badge()
        self._refresh_live_status_idle()

    def _ensure_shared_automation_stores(self) -> None:
        if self._shared_registry is None or self._shared_vault is None:
            from ..account_vault import AccountVault
            from ..server_registry import ServerRegistry

            if self._shared_registry is None:
                self._shared_registry = ServerRegistry.load()
            if self._shared_vault is None:
                self._shared_vault = AccountVault.load()

    @property
    def farm_panel(self) -> "AutoFarmPanel":
        if self._farm_panel is None:
            from .auto_farm_dialog import AutoFarmPanel

            self._ensure_shared_automation_stores()
            panel = AutoFarmPanel(
                self._config,
                self._farm_page_host,
                registry=self._shared_registry,
                vault=self._shared_vault,
                can_start_check=lambda: (
                    (False, "当前【⚔ 对战】模式正在运行，请先停止 AI 对战后再启动日常挂机。")
                    if (self._battle_panel is not None and self._battle_panel.is_running)
                    else (True, "")
                ),
            )
            panel.runningChanged.connect(self._on_farm_running_changed)
            lay = self._farm_page_host.layout()
            if lay is not None:
                lay.addWidget(panel)
            self._farm_panel = panel
        return self._farm_panel

    @property
    def battle_panel(self) -> "BattleAiPanel":
        if self._battle_panel is None:
            from .battle_ai_panel import BattleAiPanel

            self._ensure_shared_automation_stores()
            panel = BattleAiPanel(
                self._config,
                self._battle_page_host,
                registry=self._shared_registry,
                vault=self._shared_vault,
                can_start_check=lambda: (
                    (False, "当前【🤖 挂机】模式正在运行，请先停止日常挂机后再启动 AI 对战。")
                    if (self._farm_panel is not None and self._farm_panel.is_farming)
                    else (True, "")
                ),
            )
            panel.runningChanged.connect(self._on_battle_running_changed)
            lay = self._battle_page_host.layout()
            if lay is not None:
                lay.addWidget(panel)
            self._battle_panel = panel
        return self._battle_panel

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("F2"), self, activated=self.toggle_live_capture)
        QShortcut(QKeySequence("F2"), self._live_hud, activated=self.toggle_live_capture)
        QShortcut(QKeySequence("F3"), self, activated=lambda: self._start_region_select(auto_start=False))
        QShortcut(QKeySequence("F3"), self._live_hud, activated=lambda: self._start_region_select(auto_start=False))
        QShortcut(QKeySequence("F4"), self, activated=self._on_farm_hotkey)
        QShortcut(QKeySequence("F4"), self._live_hud, activated=self._on_farm_hotkey)
        QShortcut(QKeySequence.StandardKey.Paste, self, activated=self._paste_screenshot)

    def _sync_global_hotkeys(self) -> None:
        self._hotkeys.unregister_all()
        if self._config.global_hotkeys:
            self._hotkeys.register(self.HOTKEY_TOGGLE_LIVE, VK_F2, self.toggle_live_capture)
            self._hotkeys.register(
                self.HOTKEY_SELECT_REGION, VK_F3, lambda: self._start_region_select(auto_start=False)
            )
            self._hotkeys.register(self.HOTKEY_TOGGLE_FARM, VK_F4, self._on_farm_hotkey)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._feedback_worker is not None and self._feedback_worker.isRunning():
            self._feedback_worker.request_cancel()
            self._feedback_worker.wait(3000)
        if self._battle_panel is not None:
            self._battle_panel.shutdown()
        if self._farm_panel is not None:
            self._farm_panel.shutdown()
        self._stop_live_worker()
        self._stop_adb_grabber()
        self._input_timer.stop()
        self._input_observer.stop()
        self._live_timer.stop()
        self._recorder.close(reason="app_closed")
        self._hotkeys.unregister_all()
        self._live_hud.close()
        super().closeEvent(event)

    def _start_live_worker(self) -> None:
        if self._live_worker_thread is not None and self._live_worker_thread.is_alive():
            return
        self._live_worker_stop.clear()
        self._live_worker_wake.clear()
        with self._live_worker_lock:
            self._live_pending_req = None
            self._live_in_flight = False
            self._live_result_slot = None
        self._live_worker_thread = threading.Thread(
            target=self._live_worker_loop,
            name="tnt-live-vision-worker",
            daemon=True,
        )
        self._live_worker_thread.start()

    def _stop_live_worker(self, timeout: float = 2.0) -> None:
        self._live_worker_stop.set()
        self._live_worker_wake.set()
        t = self._live_worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._live_worker_thread = None
        with self._live_worker_lock:
            self._live_pending_req = None
            self._live_in_flight = False
            self._live_result_slot = None

    def _live_worker_loop(self) -> None:
        """Background daemon worker running desktop BitBlt capture + NumPy/ONNX vision off the GUI thread."""
        capturer = Win32ScreenCapturer() if sys.platform == "win32" else None
        try:
            while not self._live_worker_stop.is_set():
                self._live_worker_wake.wait(0.25)
                self._live_worker_wake.clear()
                if self._live_worker_stop.is_set():
                    break
                with self._live_worker_lock:
                    req = self._live_pending_req
                    self._live_pending_req = None
                if req is None:
                    continue

                res: Optional[_LiveWorkResult] = None
                try:
                    if req.mode == "probe_windows":
                        found_win: Optional[TrackedWindow] = None
                        if capturer is not None:
                            for cand, p_rect in req.probe_candidates:
                                if self._live_worker_stop.is_set():
                                    break
                                probe_u8 = capturer.grab_physical(*p_rect)
                                if probe_u8 is None or probe_u8.shape[0] < 60 or probe_u8.shape[1] < 100:
                                    continue
                                pH, pW, _ = probe_u8.shape
                                p_step = max(1, int(round(pH / 225.0)))
                                p_small = probe_u8[::p_step, ::p_step, :].astype(np.float32) * (1.0 / 255.0)
                                p_mm = probe_u8[
                                    int(pH * MINIMAP_ROI[1]) : int(pH * MINIMAP_ROI[3]),
                                    int(pW * MINIMAP_ROI[0]) : int(pW * MINIMAP_ROI[2]),
                                ].astype(np.float32) * (1.0 / 255.0)
                                p_wd = probe_u8[
                                    int(pH * WIND_ROI[1]) : int(pH * WIND_ROI[3]),
                                    int(pW * WIND_ROI[0]) : int(pW * WIND_ROI[2]),
                                ].astype(np.float32) * (1.0 / 255.0)
                                p_sc = classify_game_scene(p_small, mm_rgb=p_mm, wind_rgb=p_wd)
                                if p_sc.scene in (SCENE_BATTLE, SCENE_ROOM) or detect_magenta_box(p_mm) is not None:
                                    found_win = cand
                                    break
                        res = _LiveWorkResult(kind="discovered", discovered_window=found_win)
                    else:
                        game_u8: Optional[np.ndarray] = None
                        if req.mode == "adb":
                            game_u8 = req.adb_frame_u8
                        elif req.mode == "desktop" and capturer is not None and req.phys_rect is not None:
                            game_u8 = capturer.grab_physical(*req.phys_rect)

                        if game_u8 is None or game_u8.ndim != 3 or game_u8.shape[0] < 60 or game_u8.shape[1] < 100:
                            res = _LiveWorkResult(
                                kind="no_frame",
                                logical_region=req.logical_region,
                                src_tag=req.src_tag,
                                adb_seq=req.adb_seq,
                            )
                        else:
                            H, W, _ = game_u8.shape
                            mm_rgb = game_u8[
                                int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
                                int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
                            ].astype(np.float32) * (1.0 / 255.0)
                            wind_rgb = game_u8[
                                int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
                                int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
                            ].astype(np.float32) * (1.0 / 255.0)
                            pass_rgb = game_u8[
                                int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
                                int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
                            ].astype(np.float32) * (1.0 / 255.0)
                            step = max(1, int(round(H / 225.0)))
                            game_small = game_u8[::step, ::step, :].astype(np.float32) * (1.0 / 255.0)
                            va = (
                                float(req.logical_region[2]) / max(1.0, float(req.logical_region[3]))
                                if req.logical_region is not None
                                else (float(W) / max(1.0, float(H)))
                            )
                            res = _compute_live_vision_bundle(
                                mm_rgb=mm_rgb,
                                wind_rgb=wind_rgb,
                                pass_rgb=pass_rgb,
                                game_small=game_small,
                                full_u8=game_u8,
                                viewport_aspect=va,
                                units_per_screen=req.units_per_screen,
                                self_team=req.self_team,
                                enemy_index=req.enemy_index,
                                fallback_box_w=req.fallback_box_w,
                                in_battle_hint=req.in_battle_hint,
                                auto_team_confidence=req.auto_team_confidence,
                                inworld_tick_counter=req.inworld_tick_counter,
                                cached_inworld_bars=req.cached_inworld_bars,
                                battle_info_tick_counter=req.battle_info_tick_counter,
                                cached_battle_rows=req.cached_battle_rows,
                                dial_tick_counter=req.dial_tick_counter,
                                cached_dial_state=req.cached_dial_state,
                                active_turn_hint=req.active_turn_hint,
                                terrain_cache=self._live_terrain_cache,
                                tall_terrain_cache=self._live_tall_terrain_cache,
                                src_tag=req.src_tag,
                                logical_region=req.logical_region,
                                adb_seq=req.adb_seq,
                            )
                except Exception:
                    res = _LiveWorkResult(kind="no_frame", logical_region=req.logical_region, src_tag=req.src_tag)
                finally:
                    with self._live_worker_lock:
                        if res is not None and not self._live_worker_stop.is_set():
                            self._live_result_slot = res
                        self._live_in_flight = False
        finally:
            if capturer is not None:
                capturer.close()

    def _start_adb_grabber(self) -> None:
        self._stop_adb_grabber()
        self._last_adb_seq = -1
        self._adb_device_label = ""
        eff_iv, _ = self._compute_effective_live_cadence(time.monotonic())
        self._adb_grabber = AdbFrameGrabber(
            adb_path=self._config.farm_adb_path,
            serial=self._config.farm_device_serial,
            poll_interval_s=eff_iv,
        )
        self._adb_grabber.start()

    def _compute_effective_live_cadence(self, now: float) -> Tuple[float, bool]:
        """Compute `(target_interval_s, active_turn_hint)` for adaptive CPU throttling with instant wake.

        Returns full 7.7 FPS (`0.13 s`) during own turn, charging, initial battle lock-on, uncertain turn
        ownership, unlocked targets, or within 2.5 s of any user input/dial adjustment; steps down cleanly
        to ~3.8 FPS (`0.26 s`) during confirmed idle enemy turns or VS loading, and 2.5 FPS (`0.40 s`)
        in lobby/room/settlement screens.
        """
        if not self._scene_tracker.in_battle:
            if self._current_scene == SCENE_UNKNOWN:
                return (self._LIVE_INTERVAL_BATTLE_ACTIVE_S, True)
            if self._current_sub_scene in ("matching", "vs_loading") or self._current_scene == SCENE_LOADING:
                return (self._LIVE_INTERVAL_PREBATTLE_S, True)
            return (self._LIVE_INTERVAL_IDLE_S, False)

        just_entered = self._battle_entered_ts <= 0.0 or (now - self._battle_entered_ts) < self._BATTLE_ENTRY_BOOST_S
        recent_activity = self._last_user_activity_ts > 0.0 and (now - self._last_user_activity_ts) < self._USER_WAKE_HOLD_S
        own_turn = (
            self._last_pass_visible is True
            or self._turn_countdown_active
            or (self._last_top_bar_team is not None and self._last_top_bar_team == self._config.self_team)
        )
        turn_unknown = (self._last_pass_visible is None) and (self._last_top_bar_team is None)
        if just_entered or self._live_charging or own_turn or turn_unknown or recent_activity or (not self._last_hud_fresh):
            return (self._LIVE_INTERVAL_BATTLE_ACTIVE_S, True)
        return (self._LIVE_INTERVAL_BATTLE_WAIT_S, False)

    def _sync_adaptive_cadence(self, now: Optional[float] = None) -> Tuple[float, bool]:
        """Apply current adaptive cadence to live dispatcher, ADB frame grabber, and passive input timer."""
        ts = time.monotonic() if now is None else now
        eff_iv, active_hint = self._compute_effective_live_cadence(ts)
        self._live_target_interval_s = eff_iv
        if self._adb_grabber is not None:
            self._adb_grabber.set_poll_interval(eff_iv)
        want_input_ms = self._INPUT_POLL_BATTLE_MS if self._scene_tracker.in_battle else self._INPUT_POLL_IDLE_MS
        if self._input_timer.interval() != want_input_ms:
            self._input_timer.setInterval(want_input_ms)
        return (eff_iv, active_hint)

    def _notify_user_live_activity(self, now: Optional[float] = None) -> None:
        """Instantly wake live recognition & ADB grabber back to full 7.7 FPS on user interaction."""
        ts = time.monotonic() if now is None else now
        self._last_user_activity_ts = ts
        if self._live_active:
            self._sync_adaptive_cadence(ts)

    def _stop_adb_grabber(self) -> None:
        if self._adb_grabber is not None:
            self._adb_grabber.stop(timeout=2.0)
            self._adb_grabber = None
        self._last_adb_seq = -1

    # ---- Live Real-Time Screen Recognition ----

    def toggle_live_capture(self) -> None:
        if self._live_active:
            self._stop_live_capture()
        else:
            if self._config.capture_mode == "manual" and not self._config.game_region:
                self._config.capture_mode = "auto"
                self.btn_auto_mode.setVisible(False)
            self._start_live_capture()

    def _start_live_capture(self) -> None:
        self._live_active = True
        self._smoother.reset()
        self._scene_tracker.reset()
        self._live_terrain_cache.reset()
        self._live_tall_terrain_cache.reset()
        self._live_last_dispatch_ts = 0.0
        self._live_discover_next_ts = 0.0
        self._current_scene = SCENE_UNKNOWN
        self._current_sub_scene = ""
        self._settlement_exit_streak = 0
        self._dial_facing = None
        self._turn_countdown_active = False
        self._chat_open = False
        self._inworld_tick_counter = 0
        self._cached_inworld_bars = (None, None)
        self._last_top_bar_team = None
        self._last_user_activity_ts = 0.0
        self._battle_entered_ts = 0.0
        self._battle_info_tick_counter = 0
        self._cached_battle_rows = []
        self._dial_tick_counter = 0
        self._cached_dial_state = None
        self._rediscover_countdown = 0
        self._sync_adaptive_cadence()
        self._no_box_ticks = 0
        self._last_valid_ts = 0.0
        self._last_box_seen_ts = 0.0
        self._last_battle_cue_ts = 0.0
        self._reset_match_team_state()
        self._reset_hud_display_cache()
        self._last_hud_locked = False
        self._last_hud_fresh = False
        self._last_hud_status = "◐ ADB连接中" if self._config.capture_mode == "adb" else "◐ 搜窗中"
        self._last_hud_wait_detail = "连接模拟器\nADB帧缓冲..." if self._config.capture_mode == "adb" else "等待进入\n战斗画面..."
        self.btn_live.setText("■ 停止识别 (F2)")
        self.btn_live.setObjectName("AccentBtn")
        self.btn_live.style().unpolish(self.btn_live)
        self.btn_live.style().polish(self.btn_live)
        self.btn_shrink_hud.setVisible(True)
        if self._config.capture_mode == "adb":
            self._start_adb_grabber()
        else:
            self._stop_adb_grabber()
        init_region = (
            tuple(self._config.game_region)
            if (self._config.capture_mode == "manual" and self._config.game_region)
            else (self._tracked_window.rect if self._tracked_window is not None else None)
        )
        init_label = (
            "ADB原生帧"
            if self._config.capture_mode == "adb"
            else (
                self._tracked_window.label
                if self._config.capture_mode == "auto" and self._tracked_window is not None
                else ("手动框" if self._config.capture_mode == "manual" else "自动寻窗")
            )
        )
        self._recorder.begin_session(
            window_label=init_label,
            region=init_region,
            profile_name=self._active_profile.name,
            params=self._params,
            extra={
                "capture_mode": self._config.capture_mode,
                "angle_bounds": [self._config.angle_min, self._config.angle_max],
                "self_team_init": self._config.self_team,
            },
        )
        self._start_live_worker()
        self._live_timer.start()
        self._last_input_snap_ts = 0.0
        self._last_pass_visible = None
        if self._recorder.enabled:
            self._input_observer.start()
            self._input_timer.start()
        self._on_live_timer_tick()
        if self._config.auto_mini_hud:
            self._enter_mini_hud()

    def _stop_live_capture(self) -> None:
        self._live_active = False
        self._live_timer.stop()
        self._stop_live_worker()
        self._live_terrain_cache.reset()
        self._live_tall_terrain_cache.reset()
        self._stop_adb_grabber()
        self._input_timer.stop()
        self._input_observer.stop()
        self._recorder.end_match(reason="stopped")
        self._recorder.end_session(reason="stopped")
        self.btn_live.setText("▶ 开始实时识别 (F2)")
        self.btn_live.setObjectName("PrimaryBtn")
        self.btn_live.style().unpolish(self.btn_live)
        self.btn_live.style().polish(self.btn_live)
        self.btn_shrink_hud.setVisible(False)
        if self._live_hud.isVisible():
            self._expand_from_mini_hud()
        self._refresh_live_status_idle()

    def _place_mini_hud(self) -> None:
        """Restore saved HUD position or smartly dock OUTSIDE the left/right edge of the game window."""
        screen = QGuiApplication.primaryScreen()
        s_geo = screen.availableGeometry() if screen is not None else None
        if self._config.hud_pos and len(self._config.hud_pos) == 2:
            hx, hy = int(self._config.hud_pos[0]), int(self._config.hud_pos[1])
            on_any = any(
                sc.availableGeometry().contains(hx + 20, hy + 20) for sc in QGuiApplication.screens()
            )
            if on_any:
                self._live_hud.move(hx, hy)
                return

        hw, hh = self._live_hud.width(), self._live_hud.height()
        reg = (
            tuple(self._config.game_region)
            if self._config.capture_mode == "manual" and self._config.game_region
            else (self._tracked_window.rect if self._tracked_window is not None else None)
        )
        if reg is not None and s_geo is not None:
            gx, gy, gw, gh = reg
            # Prefer docking cleanly OUTSIDE the left or right edge of the emulator so zero game pixels are covered
            space_left = gx - s_geo.left()
            space_right = s_geo.right() - (gx + gw)
            hy = gy + max(16, (gh - hh) // 4)
            if space_left >= hw + 6 and space_left >= space_right:
                hx = gx - hw - 8
            elif space_right >= hw + 6:
                hx = gx + gw + 8
            elif space_left >= hw:
                hx = s_geo.left() + 2
            else:
                hx = s_geo.right() - hw - 4
        elif s_geo is not None:
            hx = s_geo.left() + 8
            hy = s_geo.top() + 80
        else:
            hx, hy = 8, 80

        if s_geo is not None:
            hx = max(s_geo.left() + 2, min(hx, s_geo.right() - hw - 2))
            hy = max(s_geo.top() + 4, min(hy, s_geo.bottom() - hh - 4))
        self._live_hud.move(hx, hy)

    def _enter_mini_hud(self) -> None:
        self._place_mini_hud()
        self._sync_mini_hud(force=True)
        self._live_hud.show()
        self._live_hud.raise_()
        self.hide()

    def _expand_from_mini_hud(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self._live_hud.hide()
        if self._inline_map_enabled and self._last_live_frame is not None and not self.inline_minimap.isVisible():
            self.inline_minimap.setVisible(True)
        self._recalculate(keep_custom=True)
        if self._canvas_open:
            self.canvas.set_relative_target(self._dx, self._dy, self._facing)
            self._sync_canvas()

    def _on_hud_position_moved(self, hx: int, hy: int) -> None:
        self._config.hud_pos = [hx, hy]
        self._config.save()

    def _reset_hud_display_cache(self) -> None:
        self._hud_last_commit_ts = 0.0
        self._hud_disp_locked = False
        self._hud_disp_fresh = False
        self._hud_disp_scene = SCENE_UNKNOWN
        self._hud_disp_sub_scene = ""
        self._hud_disp_dial_facing = None
        self._hud_disp_my_turn = False
        self._hud_disp_shot_note = ""
        self._hud_disp_live_dial_note = ""
        self._hud_disp_live_dial_blocked = False
        self._hud_disp_charging = False
        self._hud_disp_recs = []
        self._hud_tier_cand = None
        self._hud_tier_streak = 0

    def _active_dial_sector(self) -> Tuple[Optional[float], Optional[float]]:
        """Return smoothed live weapon red sector `[min_deg, max_deg]` ONLY when facing matches target."""
        if (
            self._dial_facing in (-1, 1)
            and self._dial_facing == self._facing
            and self._dial_sector_min is not None
            and self._dial_sector_max is not None
            and (self._dial_sector_max - self._dial_sector_min) >= 6.0
        ):
            return (self._dial_sector_min, self._dial_sector_max)
        return (None, None)

    def _format_hud_live_dial_note(self) -> Tuple[str, bool]:
        """Build compact current-angle readout for the slim 114px floating HUD."""
        if self._live_charging:
            if self._live_dial_solution is not None:
                return (
                    f"⚡锁定 {self._live_dial_solution.angle_deg:.0f}°→{self._live_dial_solution.force:.1f}",
                    bool(self._live_dial_obstruction is not None and self._live_dial_obstruction.blocked),
                )
            return ("⚡蓄力锁定", False)
        if self._dial_angle_deg is None or self._dial_facing != self._facing:
            return ("", False)
        if self._live_dial_solution is None:
            if self._dial_angle_deg > 2.0:
                return (f"现{round(self._dial_angle_deg):.0f}° 超100力", True)
            return ("", False)
        obs = self._live_dial_obstruction
        if obs is not None and obs.blocked:
            tag = "越" if obs.out_of_bounds else f"挡{obs.solid_distance_units:.1f}"
            return (f"现{self._live_dial_solution.angle_deg:.0f}°→{self._live_dial_solution.force:.1f} {tag}", True)
        return (f"现{self._live_dial_solution.angle_deg:.0f}°→{self._live_dial_solution.force:.1f} ✓", False)

    def _sync_mini_hud(self, force: bool = False) -> None:
        if not self._live_active:
            return
        now = time.monotonic()
        we = self._effective_wind()
        e_idx = self._enemy_index % max(1, self._enemy_count)
        e_cnt = self._enemy_count
        my_turn = bool(self._last_pass_visible is True)
        live_dial_note, live_dial_blocked = self._format_hud_live_dial_note()

        if not self._last_hud_locked or not self._tiered_recs:
            self._reset_hud_display_cache()
            self._hud_disp_scene = self._current_scene
            self._hud_disp_sub_scene = self._current_sub_scene
            w_short = "无风" if abs(we) < 0.05 else (f"顺+{we:.1f}" if we > 0 else f"逆{we:.1f}")
            self._live_hud.update_hud(
                locked=self._last_hud_locked,
                fresh=self._last_hud_fresh,
                status_text=self._last_hud_status,
                dx=self._dx,
                dy=self._dy,
                wind_text=w_short,
                wind_eff=we,
                facing=self._facing,
                recommendations=[],
                enemy_index=e_idx,
                enemy_count=e_cnt,
                wait_detail=self._last_hud_wait_detail,
                scene=self._current_scene,
                dial_facing=self._dial_facing,
                my_turn=False,
                last_shot_note="",
                sub_scene=self._current_sub_scene,
                live_dial_note="",
                live_dial_blocked=False,
                charging=False,
            )
            return

        # Charging-period recommendation freeze: while holding Space (`power_fill >= 2.0`), lock displayed
        # tier cards so transient pet/particle flickers NEVER jump angle/force mid-charge!
        if (
            self._live_charging
            and not force
            and self._hud_disp_locked
            and self._hud_disp_recs
            and abs(we - self._hud_disp_we) < 0.05
        ):
            if not self._hud_disp_charging or live_dial_note != self._hud_disp_live_dial_note:
                self._hud_disp_charging = True
                self._hud_disp_live_dial_note = live_dial_note
                self._hud_disp_live_dial_blocked = live_dial_blocked
                w_short = (
                    "无风"
                    if abs(self._hud_disp_we) < 0.05
                    else (f"顺+{self._hud_disp_we:.1f}" if self._hud_disp_we > 0 else f"逆{self._hud_disp_we:.1f}")
                )
                self._live_hud.update_hud(
                    locked=True,
                    fresh=self._hud_disp_fresh,
                    status_text=self._last_hud_status,
                    dx=self._hud_disp_dx,
                    dy=self._hud_disp_dy,
                    wind_text=w_short,
                    wind_eff=self._hud_disp_we,
                    facing=self._hud_disp_facing,
                    recommendations=self._hud_disp_recs,
                    enemy_index=self._hud_disp_enemy_idx,
                    enemy_count=self._hud_disp_enemy_cnt,
                    wait_detail=self._last_hud_wait_detail,
                    scene=self._hud_disp_scene,
                    dial_facing=self._hud_disp_dial_facing,
                    my_turn=self._hud_disp_my_turn,
                    last_shot_note=self._hud_disp_shot_note,
                    sub_scene=self._hud_disp_sub_scene,
                    live_dial_note=live_dial_note,
                    live_dial_blocked=live_dial_blocked,
                    charging=True,
                )
            return

        recs = list(self._tiered_recs)
        tier_sig = tuple((r.tier_name, r.obstruction.blocked, r.is_dig_fallback, r.out_of_sector) for r in recs)
        prev_sig = tuple((r.tier_name, r.obstruction.blocked, r.is_dig_fallback, r.out_of_sector) for r in self._hud_disp_recs)

        major_change = (
            force
            or not self._hud_disp_locked
            or not self._hud_disp_recs
            or self._hud_disp_scene != self._current_scene
            or self._hud_disp_sub_scene != self._current_sub_scene
            or self._hud_disp_facing != self._facing
            or self._hud_disp_dial_facing != self._dial_facing
            or self._hud_disp_my_turn != my_turn
            or self._hud_disp_shot_note != self._last_shot_feedback
            or self._hud_disp_live_dial_note != live_dial_note
            or self._hud_disp_charging != self._live_charging
            or self._hud_disp_enemy_idx != e_idx
            or self._hud_disp_enemy_cnt != e_cnt
            or abs(we - self._hud_disp_we) >= 0.05
            or abs(self._dx - self._hud_disp_dx) >= 0.45
            or abs(self._dy - self._hud_disp_dy) >= 0.45
        )

        if not major_change:
            if tier_sig != prev_sig:
                if tier_sig == self._hud_tier_cand:
                    self._hud_tier_streak += 1
                else:
                    self._hud_tier_cand = tier_sig
                    self._hud_tier_streak = 1
                if self._hud_tier_streak < 2:
                    return
            else:
                self._hud_tier_cand = tier_sig
                self._hud_tier_streak = 2
                # Micro-jitter deadband: tiny <0.16 距 sub-pixel dot wobble (even across a 1° rounding edge)
                # never flickers the HUD numbers!
                if (
                    abs(self._dx - self._hud_disp_dx) < 0.16
                    and abs(self._dy - self._hud_disp_dy) < 0.16
                ):
                    return

            if (now - self._hud_last_commit_ts) < self._hud_min_dwell_s:
                return

        self._hud_last_commit_ts = now
        self._hud_disp_locked = True
        self._hud_disp_fresh = self._last_hud_fresh
        self._hud_disp_scene = self._current_scene
        self._hud_disp_sub_scene = self._current_sub_scene
        self._hud_disp_dx = self._dx
        self._hud_disp_dy = self._dy
        self._hud_disp_we = we
        self._hud_disp_facing = self._facing
        self._hud_disp_dial_facing = self._dial_facing
        self._hud_disp_my_turn = my_turn
        self._hud_disp_shot_note = self._last_shot_feedback
        self._hud_disp_live_dial_note = live_dial_note
        self._hud_disp_live_dial_blocked = live_dial_blocked
        self._hud_disp_charging = self._live_charging
        self._hud_disp_enemy_idx = e_idx
        self._hud_disp_enemy_cnt = e_cnt
        self._hud_disp_recs = recs
        self._hud_tier_cand = tier_sig
        self._hud_tier_streak = 2

        w_short = "无风" if abs(we) < 0.05 else (f"顺+{we:.1f}" if we > 0 else f"逆{we:.1f}")
        self._live_hud.update_hud(
            locked=True,
            fresh=self._last_hud_fresh,
            status_text=self._last_hud_status,
            dx=self._dx,
            dy=self._dy,
            wind_text=w_short,
            wind_eff=we,
            facing=self._facing,
            recommendations=recs,
            enemy_index=e_idx,
            enemy_count=e_cnt,
            wait_detail=self._last_hud_wait_detail,
            scene=self._current_scene,
            dial_facing=self._dial_facing,
            my_turn=my_turn,
            last_shot_note=self._last_shot_feedback,
            sub_scene=self._current_sub_scene,
            live_dial_note=live_dial_note,
            live_dial_blocked=live_dial_blocked,
            charging=self._live_charging,
        )

    def _switch_to_auto_capture(self) -> None:
        self._config.capture_mode = "auto"
        self._config.save()
        self._stop_adb_grabber()
        self._tracked_window = None
        self._rediscover_countdown = 0
        self.btn_auto_mode.setVisible(False)
        self._recorder.record_app_event("capture_mode_changed", {"mode": "auto"})
        self._sync_settings_dialog()
        if self._live_active:
            self._smoother.reset()
            self._on_live_tick()
        else:
            self._refresh_live_status_idle()

    def _refresh_live_status_idle(self) -> None:
        if self._config.capture_mode == "adb":
            dev_s = self._config.farm_device_serial or "自动探测在线模拟器"
            self.lbl_live_status.setText(f"○ ADB原生只读 ({dev_s} · 按 F2 开始)")
            self.lbl_live_status.setStyleSheet("color: #047857; font-size: 11px; font-weight: 600;")
            return
        if self._config.capture_mode == "manual" and self._config.game_region:
            _, _, gw, gh = self._config.game_region
            self.lbl_live_status.setText(f"○ 手动框选 {gw}×{gh}（按 F2 开始）")
            self.lbl_live_status.setStyleSheet("color: #64748b; font-size: 11px;")
            return
        # Fast non-intrusive check for already-open emulator/TNT window (<1 ms)
        win = auto_discover_game_window(visual_probe=None)
        if win is not None:
            self._tracked_window = win
            _, _, gw, gh = win.rect
            self.lbl_live_status.setText(f"○ 自动锁定：{win.label} {gw}×{gh}（按 F2 开始）")
            self.lbl_live_status.setStyleSheet("color: #0369a1; font-size: 11px; font-weight: 600;")
        else:
            self.lbl_live_status.setText("○ 自动模式就绪（进游戏直接按 F2，免框选）")
            self.lbl_live_status.setStyleSheet("color: #64748b; font-size: 11px;")

    def _start_region_select(self, auto_start: bool = False) -> None:
        if self._region_picker is not None:
            return
        was_live = self._live_active
        if was_live:
            self._stop_live_capture()
        self._auto_start_after_region = auto_start or was_live
        self._live_hud.hide()
        self.hide()
        QTimer.singleShot(200, self._launch_region_picker_after_hide)

    def _launch_region_picker_after_hide(self) -> None:
        pix, geo = RegionSelectorOverlay.capture_current_screen()
        self._region_picker = RegionSelectorOverlay(pix, geo)
        self._region_picker.regionSelected.connect(self._on_region_selected)
        self._region_picker.cancelled.connect(self._on_region_cancelled)
        self._region_picker.destroyed.connect(self._clear_region_picker)
        self._region_picker.show()
        self._region_picker.raise_()
        self._region_picker.activateWindow()

    def _clear_region_picker(self) -> None:
        self._region_picker = None

    def _on_region_selected(self, gx: int, gy: int, gw: int, gh: int) -> None:
        self._config.capture_mode = "manual"
        self._config.game_region = [gx, gy, gw, gh]
        self._config.save()
        self.btn_auto_mode.setVisible(True)
        self._recorder.record_app_event("capture_mode_changed", {"mode": "manual", "region": [gx, gy, gw, gh]})
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self._sync_settings_dialog()
        if self._auto_start_after_region:
            self._start_live_capture()
        else:
            self._refresh_live_status_idle()

    def _on_region_cancelled(self) -> None:
        self.showNormal()
        self.raise_()
        self._refresh_live_status_idle()

    def _reset_match_team_state(self) -> None:
        self._auto_team_confirmed = False
        self._auto_team_confidence = 0
        self._manual_team_override = False
        self._team_vote_team = None
        self._team_vote_tier = 0
        self._team_vote_count = 0
        self._top_bar_vote_team = None
        self._top_bar_vote_count = 0
        self._pass_first_seen_ts = 0.0
        self._match_first_battle_ts = 0.0
        self._settlement_exit_streak = 0
        self._dial_facing = None
        self._dial_angle_deg = None
        self._dial_sector_min = None
        self._dial_sector_max = None
        self._dial_sector_hist.clear()
        self._live_dial_solution = None
        self._live_dial_obstruction = None
        self._live_charging = False
        self._turn_countdown_active = False
        self._chat_open = False
        self._inworld_tick_counter = 0
        self._cached_inworld_bars = (None, None)
        self._pre_shot_snapshot = None
        self._last_shot_feedback = ""
        self._last_seen_power_mark = None
        self._last_charging_ts = 0.0
        self._last_shot_fb_ts = -999.0
        self._reset_hud_display_cache()
        if hasattr(self, "lbl_hero_dial"):
            self.lbl_hero_dial.setVisible(False)
        if hasattr(self, "btn_sync_dial"):
            self.btn_sync_dial.setVisible(False)
        if hasattr(self, "lbl_hero_shot_fb"):
            self.lbl_hero_shot_fb.setVisible(False)
        if hasattr(self, "btn_team"):
            self._refresh_team_button()

    def _toggle_self_team(self) -> None:
        prev_team = self._config.self_team
        self._config.self_team = "red" if prev_team == "blue" else "blue"
        self._config.save()
        # Respect explicit user override for the rest of the current match (auto resumes next match)
        self._manual_team_override = self._live_active
        self._notify_user_live_activity()
        self._auto_team_confirmed = False
        self._auto_team_confidence = 0
        self._team_vote_team = None
        self._team_vote_count = 0
        self._top_bar_vote_team = None
        self._top_bar_vote_count = 0
        self._recorder.record_manual_override(
            from_team=prev_team,
            to_team=self._config.self_team,
            last_frame=self._last_raw_frame,
            region=self._last_capture_region,
            recs=self._tiered_recs,
            full_u8=self._last_full_u8,
        )
        self._refresh_team_button()
        self._smoother.reset()
        self._live_terrain_cache.reset()
        self._live_tall_terrain_cache.reset()
        self._reset_hud_display_cache()
        if self._live_active:
            self._on_live_tick()

    def _refresh_team_button(self) -> None:
        auto_tag = "·自" if self._auto_team_confirmed and not self._manual_team_override else ""
        if self._config.self_team == "blue":
            self.btn_team.setText(f"蓝=我{auto_tag}")
            self.btn_team.setStyleSheet(
                "background-color: #eff6ff; color: #1d4ed8; border-color: #3b82f6; "
                "padding: 3px 7px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.btn_team.setText(f"红=我{auto_tag}")
            self.btn_team.setStyleSheet(
                "background-color: #fff1f2; color: #be123c; border-color: #f43f5e; "
                "padding: 3px 7px; font-size: 11px; font-weight: 600;"
            )
        if hasattr(self, "_live_hud"):
            self._live_hud.set_team(
                self._config.self_team,
                auto_confirmed=(self._auto_team_confirmed and not self._manual_team_override),
            )

    def _apply_auto_team_lock(
        self,
        cand: str,
        confidence: int,
        raw_det: FrameDetection,
        *,
        inworld_blue: Optional[InWorldHpBar] = None,
        inworld_red: Optional[InWorldHpBar] = None,
    ) -> None:
        self._auto_team_confirmed = True
        self._auto_team_confidence = max(self._auto_team_confidence, confidence)
        if cand != self._config.self_team:
            self._config.self_team = cand
            # Flush previous inverted dot/distance histories immediately so zero stale lag remains
            self._smoother.reset_dots()
            self._reset_hud_display_cache()
            reassign_team_on_detection(raw_det, cand, self._enemy_index, self._params.units_per_screen)
            # Re-bind dual in-world HP bar geometry if both bars were detected on this frame
            iw_self = inworld_blue if cand == "blue" else inworld_red
            iw_enemy = inworld_red if cand == "blue" else inworld_blue
            raw_det.inworld_self_norm = (iw_self.body_rx, iw_self.body_ry) if iw_self else None
            raw_det.inworld_enemy_norm = (iw_enemy.body_rx, iw_enemy.body_ry) if iw_enemy else None
            if iw_self is not None and iw_enemy is not None and raw_det.inworld_fusion_source == "inworld_both":
                va = (
                    raw_det.viewport_aspect
                    if (raw_det.viewport_aspect is not None and 1.1 <= raw_det.viewport_aspect <= 2.6)
                    else (16.0 / 9.0)
                )
                raw_det.dx = abs(iw_enemy.body_rx - iw_self.body_rx) * max(1.0, self._params.units_per_screen)
                raw_det.dy = (iw_self.body_ry - iw_enemy.body_ry) * (max(1.0, self._params.units_per_screen) / va)
                raw_det.facing = 1 if (iw_enemy.body_rx >= iw_self.body_rx) else -1
        self._refresh_team_button()

    def _maybe_update_auto_team(
        self,
        raw_det: FrameDetection,
        now: float,
        *,
        battle_rows: Optional[List[BattleInfoRow]] = None,
        top_bar_team: Optional[str] = None,
        inworld_blue: Optional[InWorldHpBar] = None,
        inworld_red: Optional[InWorldHpBar] = None,
        cd_active: bool = False,
    ) -> None:
        """Determine blue/red team with a strict upward-only 3-tier confidence hierarchy.

        Confidence tiers (migrated from battle-proven auto-farm):
        - Tier 3 (100% authoritative, overrides weak early guesses): BattleInfo action-queue `rows[0]`
          on our turn (`PASS` visible). Completely immune to camera panning & close-range overlap!
        - Tier 2 (high confidence, works even with BattleInfo collapsed & immune to camera panning):
          Top HUD active-turn golden avatar border (left=blue, right=red), usable on BOTH our turn
          and enemy turn!
        - Tier 1 (fallback): In-world HP bar XOR at turn start, or legacy minimap PASS+box inference.
        User manual override always takes precedence for the remainder of the current match.
        """
        if self._manual_team_override or self._auto_team_confidence >= 3:
            return
        if self._match_first_battle_ts <= 0.0 and (
            raw_det.box_rect is not None or bool(battle_rows) or top_bar_team is not None
        ):
            self._match_first_battle_ts = now
        if raw_det.pass_visible is True:
            if self._pass_first_seen_ts <= 0.0:
                self._pass_first_seen_ts = now
        elif raw_det.pass_visible is False:
            self._pass_first_seen_ts = 0.0

        # ---- Tier 3: BattleInfo action-queue top row (authoritative on our turn!) ----
        if (
            raw_det.pass_visible is True
            and battle_rows
            and (len(battle_rows) >= 2 or (len(battle_rows) == 1 and battle_rows[0].ry <= 0.21))
        ):
            queue_team = battle_rows[0].team
            raw_det.inferred_team = queue_team
            raw_det.inferred_team_tier = 3
            self._apply_auto_team_lock(
                queue_team, 3, raw_det, inworld_blue=inworld_blue, inworld_red=inworld_red
            )
            return

        # ---- Tier 2: Top HUD golden active-turn avatar border (immune to camera pan & collapsed panel!) ----
        if self._auto_team_confidence < 2 and top_bar_team in ("blue", "red"):
            top_cand: Optional[str] = None
            need_top = 2
            if raw_det.pass_visible is True:
                top_cand = top_bar_team
                need_top = 1 if cd_active else 2
            elif raw_det.pass_visible is False:
                if self._match_first_battle_ts <= 0.0 or (now - self._match_first_battle_ts) >= 2.0:
                    top_cand = "red" if top_bar_team == "blue" else "blue"
                    need_top = 3
            if top_cand is not None:
                if top_cand == self._top_bar_vote_team:
                    self._top_bar_vote_count += 1
                else:
                    self._top_bar_vote_team = top_cand
                    self._top_bar_vote_count = 1
                if self._top_bar_vote_count >= need_top:
                    raw_det.inferred_team = top_cand
                    raw_det.inferred_team_tier = 2
                    self._apply_auto_team_lock(
                        top_cand, 2, raw_det, inworld_blue=inworld_blue, inworld_red=inworld_red
                    )
                    return

        # Once Tier 1 is already locked, never flip sideways to another Tier-1 guess; only Tier 2/3 can refine!
        if self._auto_team_confirmed or self._auto_team_confidence >= 1:
            return

        # ---- Tier 1a: In-world HP bar XOR at turn start (camera centered on our character) ----
        if (
            raw_det.pass_visible is True
            and self._pass_first_seen_ts > 0.0
            and (now - self._pass_first_seen_ts) <= 1.8
            and ((inworld_blue is not None) != (inworld_red is not None))
        ):
            hp_cand = "blue" if inworld_blue is not None else "red"
            if hp_cand == self._team_vote_team and self._team_vote_tier >= 2:
                self._team_vote_count += 1
            else:
                self._team_vote_team = hp_cand
                self._team_vote_tier = 2
                self._team_vote_count = 1
            if self._team_vote_count >= 2:
                self._apply_auto_team_lock(
                    hp_cand, 1, raw_det, inworld_blue=inworld_blue, inworld_red=inworld_red
                )
                return

        # ---- Tier 1b: Legacy minimap PASS + viewport box inference (ROI-only fallback) ----
        cand = raw_det.inferred_team
        tier = raw_det.inferred_team_tier
        if cand is None or tier <= 0:
            return
        if tier == 2 and self._pass_first_seen_ts > 0.0:
            if (now - self._pass_first_seen_ts) > 2.5:
                return
        if tier == 1 and self._match_first_battle_ts > 0.0:
            if (now - self._match_first_battle_ts) < 3.2:
                return

        if cand == self._team_vote_team and tier >= self._team_vote_tier:
            self._team_vote_count += 1
            self._team_vote_tier = max(self._team_vote_tier, tier)
        else:
            self._team_vote_team = cand
            self._team_vote_tier = tier
            self._team_vote_count = 1

        need_frames = 2 if tier >= 2 else 6
        if self._team_vote_count < need_frames:
            return

        self._apply_auto_team_lock(
            cand, 1, raw_det, inworld_blue=inworld_blue, inworld_red=inworld_red
        )

    def _cycle_enemy_target(self) -> None:
        self._enemy_index += 1
        self._notify_user_live_activity()
        self._smoother._dx_hist.clear()
        self._smoother._dy_hist.clear()
        self._reset_hud_display_cache()
        self._recorder.record_app_event(
            "enemy_cycle", {"enemy_index": self._enemy_index, "enemy_count": self._enemy_count}
        )
        if self._live_active:
            self._on_live_tick()

    @staticmethod
    def _grab_viewport_u8(gx: int, gy: int, gw: int, gh: int) -> Optional[np.ndarray]:
        """Single-shot read-only capture of the entire game viewport as RGB uint8 (H, W, 3)."""
        if gw < 32 or gh < 32:
            return None
        screen = QGuiApplication.screenAt(QPoint(gx + gw // 2, gy + gh // 2)) or QGuiApplication.primaryScreen()
        if screen is None:
            return None
        geo = screen.geometry()
        pix = screen.grabWindow(0, gx - geo.x(), gy - geo.y(), gw, gh)
        if pix.isNull():
            return None
        img = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
        w, h, bpl = img.width(), img.height(), img.bytesPerLine()
        return np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()

    def _probe_rect_has_minimap(self, rect: Tuple[int, int, int, int]) -> bool:
        gx, gy, gw, gh = rect
        game_u8 = self._grab_viewport_u8(gx, gy, gw, gh)
        if game_u8 is None:
            return False
        H, W, _ = game_u8.shape
        step = max(1, int(round(H / 225.0)))
        small = game_u8[::step, ::step, :].astype(np.float32) / 255.0
        mm_rgb = game_u8[
            int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
            int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
        ].astype(np.float32) / 255.0
        wind_rgb = game_u8[
            int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
            int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
        ].astype(np.float32) / 255.0
        sc = classify_game_scene(small, mm_rgb=mm_rgb, wind_rgb=wind_rgb)
        if sc.scene in (SCENE_BATTLE, SCENE_ROOM):
            return True
        return detect_magenta_box(mm_rgb) is not None

    def _resolve_active_region(self) -> Optional[Tuple[int, int, int, int]]:
        if self._config.capture_mode == "manual" and self._config.game_region:
            gx, gy, gw, gh = self._config.game_region
            return (gx, gy, gw, gh)

        # Stay firmly locked onto a valid known emulator/TNT window (priority >= 50) even in lobby!
        # Never wander off onto unrelated desktop windows between matches.
        if self._tracked_window is not None:
            live_rect = query_tracked_rect(self._tracked_window)
            if live_rect is not None:
                if self._tracked_window.priority >= 50 or self._no_box_ticks < 16:
                    return live_rect
            else:
                self._tracked_window = None
                self._rediscover_countdown = 0

        if self._rediscover_countdown <= 0:
            found = auto_discover_game_window(visual_probe=self._probe_rect_has_minimap)
            if found is not None:
                self._tracked_window = found
                self._no_box_ticks = 0
                self._rediscover_countdown = 10
                return found.rect
            self._rediscover_countdown = 10
        else:
            self._rediscover_countdown -= 1

        if self._tracked_window is not None:
            return query_tracked_rect(self._tracked_window)
        return None

    def _on_input_poll(self) -> None:
        """Passively observe mouse clicks and gameplay keys strictly inside the tracked game viewport."""
        if not self._live_active or not self._recorder.enabled or not self._recorder.is_recording_session:
            return
        region = self._last_capture_region
        if region is None:
            return
        tracked_hwnd = (
            self._tracked_window.hwnd
            if (self._config.capture_mode == "auto" and self._tracked_window is not None)
            else None
        )
        now = time.monotonic()
        events = self._input_observer.poll(region=region, tracked_hwnd=tracked_hwnd, now=now)
        if not events:
            return
        self._notify_user_live_activity(now)

        in_battle = self._current_scene == SCENE_BATTLE
        for ev in events:
            snap_u8: Optional[np.ndarray] = None
            if (now - self._last_input_snap_ts) >= 0.10:
                snap_u8 = self._grab_viewport_u8(*region)
                if snap_u8 is not None:
                    self._last_input_snap_ts = now
                    self._last_full_u8 = snap_u8
            self._recorder.record_input_event(
                input_type=ev.input_type,
                now=ev.timestamp,
                button=ev.button,
                key=ev.key,
                rx=ev.rx,
                ry=ev.ry,
                end_rx=ev.end_rx,
                end_ry=ev.end_ry,
                hold_ms=ev.hold_ms,
                drag_dist=ev.drag_dist,
                scene=self._current_scene,
                in_battle=in_battle,
                pass_visible=self._last_pass_visible if in_battle else None,
                full_u8=snap_u8,
                region=region,
            )

    def _on_live_timer_tick(self) -> None:
        """Non-blocking 35 ms GUI-thread tick: drains completed background frames and dispatches next job."""
        if not self._live_active:
            return

        # 1. Drain any completed precomputed vision result (<3-5 ms on main GUI thread!)
        with self._live_worker_lock:
            done_res = self._live_result_slot
            self._live_result_slot = None
            in_flight = self._live_in_flight

        if done_res is not None:
            if done_res.kind == "discovered":
                if done_res.discovered_window is not None:
                    self._tracked_window = done_res.discovered_window
                    self._no_box_ticks = 0
                else:
                    self._handle_no_window_tick()
            elif done_res.kind == "frame" and done_res.mm_rgb is not None and done_res.wind_rgb is not None:
                if done_res.adb_seq >= 0:
                    self._last_adb_seq = done_res.adb_seq
                if done_res.logical_region is not None:
                    self._last_capture_region = done_res.logical_region
                if done_res.full_u8 is not None:
                    self._last_full_u8 = done_res.full_u8
                self._inworld_tick_counter = done_res.new_inworld_counter
                self._cached_inworld_bars = done_res.new_cached_inworld
                self._battle_info_tick_counter = done_res.new_battle_info_counter
                self._cached_battle_rows = done_res.new_cached_battle_rows
                self._dial_tick_counter = done_res.new_dial_counter
                self._cached_dial_state = done_res.new_cached_dial_state
                self._commit_live_vision_bundle(done_res)

        # 2. Dispatch next background capture/vision job if worker is idle and cadence elapsed
        now = time.monotonic()
        eff_iv, active_turn_hint = self._sync_adaptive_cadence(now)
        if in_flight or (now - self._live_last_dispatch_ts) < eff_iv:
            return

        # Fallback to synchronous tick on non-Windows desktop mode (no Win32 BitBlt)
        if self._config.capture_mode != "adb" and sys.platform != "win32":
            self._live_last_dispatch_ts = now
            self._on_live_tick()
            return

        if self._live_worker_thread is None or not self._live_worker_thread.is_alive():
            self._start_live_worker()

        fb_w = (
            self._smoother.last_box_w
            if (self._last_battle_cue_ts > 0.0 and now - self._last_battle_cue_ts < 6.0)
            else None
        )

        if self._config.capture_mode == "adb":
            if self._adb_grabber is None:
                self._start_adb_grabber()
            assert self._adb_grabber is not None
            game_u8, seq, dev_label, adb_status = self._adb_grabber.latest_frame()
            if dev_label:
                self._adb_device_label = dev_label
            if game_u8 is None:
                if self._last_valid_ts <= 0.0 or (now - self._last_valid_ts) >= 4.5:
                    self._last_hud_locked = False
                    self._last_hud_fresh = False
                    self._last_hud_status = "◐ ADB连接中"
                    self._last_hud_wait_detail = "等待模拟器\nADB连接..."
                else:
                    self._last_hud_fresh = False
                self.lbl_live_status.setText(f"◐ ADB原生 | {adb_status}")
                self.lbl_live_status.setStyleSheet("color: #b45309; font-size: 11px; font-weight: 600;")
                self._sync_mini_hud()
                self._live_last_dispatch_ts = now
                return
            if seq == self._last_adb_seq:
                return
            H, W, _ = game_u8.shape
            if H < 60 or W < 100:
                return
            req = _LiveWorkRequest(
                mode="adb",
                logical_region=(0, 0, W, H),
                src_tag="ADB原生",
                adb_frame_u8=game_u8,
                adb_seq=seq,
                units_per_screen=self._params.units_per_screen,
                self_team=self._config.self_team,
                enemy_index=self._enemy_index,
                fallback_box_w=fb_w,
                in_battle_hint=self._scene_tracker.in_battle,
                auto_team_confidence=self._auto_team_confidence,
                inworld_tick_counter=self._inworld_tick_counter,
                cached_inworld_bars=self._cached_inworld_bars,
                battle_info_tick_counter=self._battle_info_tick_counter,
                cached_battle_rows=list(self._cached_battle_rows),
                dial_tick_counter=self._dial_tick_counter,
                cached_dial_state=self._cached_dial_state,
                active_turn_hint=active_turn_hint,
            )
        else:
            # Desktop auto / manual mode: resolve window geometry in <0.1 ms on main thread, capture off-thread!
            logical_reg: Optional[Tuple[int, int, int, int]] = None
            phys_rect: Optional[Tuple[int, int, int, int]] = None
            src_tag = "实时"
            if self._config.capture_mode == "manual" and self._config.game_region:
                gx, gy, gw, gh = self._config.game_region
                logical_reg = (gx, gy, gw, gh)
                phys_rect = qt_logical_to_physical_rect(gx, gy, gw, gh)
                src_tag = "手动框"
            else:
                if self._tracked_window is not None:
                    live_rect = query_tracked_rect(self._tracked_window)
                    if live_rect is not None and (self._tracked_window.priority >= 50 or self._no_box_ticks < 16):
                        logical_reg = live_rect
                        phys_rect = query_tracked_physical_rect(self._tracked_window) or qt_logical_to_physical_rect(*live_rect)
                        src_tag = self._tracked_window.label
                    else:
                        self._tracked_window = None
                        self._live_discover_next_ts = 0.0

                if logical_reg is None:
                    if now >= self._live_discover_next_ts:
                        self._live_discover_next_ts = now + 1.5
                        # Fast Tier-1 signature discovery (<1.5 ms on main thread, 100% Qt-thread-safe!)
                        fast_win = auto_discover_game_window(visual_probe=None)
                        if fast_win is not None:
                            self._tracked_window = fast_win
                            self._no_box_ticks = 0
                            logical_reg = fast_win.rect
                            phys_rect = query_tracked_physical_rect(fast_win) or qt_logical_to_physical_rect(*fast_win.rect)
                            src_tag = fast_win.label
                        else:
                            # Tier-2 generic window visual probe off-thread (never blocks GUI!)
                            from ..window_tracker import list_candidate_windows

                            probe_list: List[Tuple[TrackedWindow, Tuple[int, int, int, int]]] = []
                            for cand in list_candidate_windows():
                                pr = query_tracked_physical_rect(cand) or qt_logical_to_physical_rect(*cand.rect)
                                probe_list.append((cand, pr))
                            if probe_list:
                                req = _LiveWorkRequest(mode="probe_windows", probe_candidates=probe_list)
                                with self._live_worker_lock:
                                    self._live_pending_req = req
                                    self._live_in_flight = True
                                self._live_last_dispatch_ts = now
                                self._live_worker_wake.set()
                            else:
                                self._handle_no_window_tick()
                                self._live_last_dispatch_ts = now
                            return
                    else:
                        self._handle_no_window_tick()
                        self._live_last_dispatch_ts = now
                    return

            if logical_reg is None or phys_rect is None:
                self._handle_no_window_tick()
                self._live_last_dispatch_ts = now
                return

            req = _LiveWorkRequest(
                mode="desktop",
                phys_rect=phys_rect,
                logical_region=logical_reg,
                src_tag=src_tag,
                units_per_screen=self._params.units_per_screen,
                self_team=self._config.self_team,
                enemy_index=self._enemy_index,
                fallback_box_w=fb_w,
                in_battle_hint=self._scene_tracker.in_battle,
                auto_team_confidence=self._auto_team_confidence,
                inworld_tick_counter=self._inworld_tick_counter,
                cached_inworld_bars=self._cached_inworld_bars,
                battle_info_tick_counter=self._battle_info_tick_counter,
                cached_battle_rows=list(self._cached_battle_rows),
                dial_tick_counter=self._dial_tick_counter,
                cached_dial_state=self._cached_dial_state,
                active_turn_hint=active_turn_hint,
            )

        with self._live_worker_lock:
            self._live_pending_req = req
            self._live_in_flight = True
        self._live_last_dispatch_ts = now
        self._live_worker_wake.set()

    def _handle_no_window_tick(self) -> None:
        now = time.monotonic()
        self._last_capture_region = None
        if self._last_valid_ts <= 0.0 or (now - self._last_valid_ts) >= 4.5:
            self._last_hud_locked = False
            self._last_hud_fresh = False
            self._last_hud_status = "◐ 搜窗中"
            self._last_hud_wait_detail = "未发现模拟器\n或游戏窗口"
        else:
            self._last_hud_fresh = False
        self.lbl_live_status.setText("◐ 自动搜索游戏/模拟器窗口中...")
        self.lbl_live_status.setStyleSheet("color: #b45309; font-size: 11px; font-weight: 600;")
        self._recorder.record_no_window_tick(now=now, hud_status=self._last_hud_status)
        self._sync_mini_hud()

    def _on_live_tick(self) -> None:
        if not self._live_active:
            return

        if self._config.capture_mode == "adb":
            if self._adb_grabber is None:
                self._start_adb_grabber()
            assert self._adb_grabber is not None
            game_u8, seq, dev_label, adb_status = self._adb_grabber.latest_frame()
            if dev_label:
                self._adb_device_label = dev_label
            if game_u8 is None:
                now = time.monotonic()
                if self._last_valid_ts <= 0.0 or (now - self._last_valid_ts) >= 4.5:
                    self._last_hud_locked = False
                    self._last_hud_fresh = False
                    self._last_hud_status = "◐ ADB连接中"
                    self._last_hud_wait_detail = "等待模拟器\nADB连接..."
                else:
                    self._last_hud_fresh = False
                self.lbl_live_status.setText(f"◐ ADB原生 | {adb_status}")
                self.lbl_live_status.setStyleSheet("color: #b45309; font-size: 11px; font-weight: 600;")
                self._sync_mini_hud()
                return
            if seq == self._last_adb_seq:
                return
            self._last_adb_seq = seq
            H, W, _ = game_u8.shape
            if H < 60 or W < 100:
                return
            self._last_capture_region = (0, 0, W, H)
            self._last_full_u8 = game_u8
            gw, gh = W, H
        else:
            region = self._resolve_active_region()
            self._last_capture_region = region
            if region is None:
                now = time.monotonic()
                if self._last_valid_ts <= 0.0 or (now - self._last_valid_ts) >= 4.5:
                    self._last_hud_locked = False
                    self._last_hud_fresh = False
                    self._last_hud_status = "◐ 搜窗中"
                    self._last_hud_wait_detail = "未发现模拟器\n或游戏窗口"
                else:
                    self._last_hud_fresh = False
                self.lbl_live_status.setText("◐ 自动搜索游戏/模拟器窗口中...")
                self.lbl_live_status.setStyleSheet("color: #b45309; font-size: 11px; font-weight: 600;")
                self._recorder.record_no_window_tick(now=now, hud_status=self._last_hud_status)
                self._sync_mini_hud()
                return

            gx, gy, gw, gh = region
            game_u8 = self._grab_viewport_u8(gx, gy, gw, gh)
            if game_u8 is None:
                return
            H, W, _ = game_u8.shape
            if H < 60 or W < 100:
                return
            self._last_full_u8 = game_u8

        # Slice crisp full-resolution ROIs from the single captured game frame (zero extra screen grabs!)
        mm_rgb = game_u8[
            int(H * MINIMAP_ROI[1]) : int(H * MINIMAP_ROI[3]),
            int(W * MINIMAP_ROI[0]) : int(W * MINIMAP_ROI[2]),
        ].astype(np.float32) / 255.0
        wind_rgb = game_u8[
            int(H * WIND_ROI[1]) : int(H * WIND_ROI[3]),
            int(W * WIND_ROI[0]) : int(W * WIND_ROI[2]),
        ].astype(np.float32) / 255.0
        # Always slice PASS ROI throughout the match for continuous turn/shot-launch telemetry & lossless replay
        pass_rgb = game_u8[
            int(H * PASS_ROI[1]) : int(H * PASS_ROI[3]),
            int(W * PASS_ROI[0]) : int(W * PASS_ROI[2]),
        ].astype(np.float32) / 255.0

        # Lightweight ~225x400 full-screen slice (<0.5 ms) for full-frame scene classification (战斗中/房间中/加载中/大厅)
        step = max(1, int(round(H / 225.0)))
        game_small = game_u8[::step, ::step, :].astype(np.float32) / 255.0

        self.apply_live_rois(
            mm_rgb,
            wind_rgb,
            viewport_aspect=gw / max(1.0, float(gh)),
            pass_rgb=pass_rgb,
            game_rgb=game_small,
            full_u8=game_u8,
        )

    def _update_shot_power_feedback(
        self,
        now: float,
        *,
        effective_lock: bool,
        pass_visible: Optional[bool],
        prev_pass_visible: Optional[bool],
        power_fill: float,
        power_mark: Optional[float],
    ) -> None:
        """Track live power-bar mark strictly after shot release using the actual live dial angle when available."""
        if power_fill >= 1.8:
            self._last_charging_ts = now

        # Capture pre-shot aiming snapshot whenever we are locked during our turn (preferring exact live dial angle!)
        if effective_lock and (pass_visible is True or power_fill >= 1.8):
            we = self._effective_wind()
            exact_dial = False
            if self._live_dial_solution is not None and self._dial_facing == self._facing:
                ref_ang = self._live_dial_solution.angle_deg
                ref_force = self._live_dial_solution.force
                exact_dial = True
            elif self._active_solution is not None:
                ref_ang = self._active_solution.angle_deg
                ref_force = self._active_solution.force
            elif self._tiered_recs:
                best_rec = next((r for r in self._tiered_recs if not r.obstruction.blocked), self._tiered_recs[0])
                ref_ang = best_rec.solution.angle_deg
                ref_force = best_rec.solution.force
            else:
                ref_ang = self._custom_angle
                ref_force = 55.0
            self._pre_shot_snapshot = (self._dx, self._dy, we, ref_ang, ref_force, exact_dial)

        # Never trigger shot feedback while still holding the fire button (`power_fill >= 1.5`)!
        if power_mark is None or power_fill >= 1.5:
            return

        mark_changed = (
            self._last_seen_power_mark is None
            or abs(power_mark - self._last_seen_power_mark) >= 0.4
        )
        was_charging = self._last_charging_ts > 0.0 and (now - self._last_charging_ts) <= 3.0 and power_fill < 1.0
        just_released = (
            was_charging
            or (prev_pass_visible is True and pass_visible is False and power_fill < 1.0)
        )
        near_my_turn = (pass_visible is True) or (prev_pass_visible is True) or was_charging
        cooldown_ok = (now - self._last_shot_fb_ts) >= 2.0

        should_report = (
            just_released and (mark_changed or (was_charging and cooldown_ok))
        ) or (
            near_my_turn
            and cooldown_ok
            and self._last_seen_power_mark is not None
            and abs(power_mark - self._last_seen_power_mark) >= 1.8
            and self._pre_shot_snapshot is not None
        )
        if should_report:
            self._last_seen_power_mark = power_mark
            self._last_shot_fb_ts = now
            self._last_charging_ts = 0.0
            snap = self._pre_shot_snapshot
            if snap is not None:
                sdx, sdy, swe, sang, sforce, exact_dial = snap
                # Only fall back to closest-force tier when we did NOT have the exact live dial angle
                if not exact_dial and self._tiered_recs and (self._live_hud.isVisible() or not self.isVisible()):
                    nearest = min(self._tiered_recs, key=lambda r: abs(r.solution.force - power_mark))
                    sang = nearest.solution.angle_deg
                    sforce = nearest.solution.force
                self._last_fired_shot = (sdx, sdy, swe, sang, power_mark)
                diff = power_mark - sforce
                sign_d = f"+{diff:.1f}" if diff > 0.05 else (f"{diff:.1f}" if diff < -0.05 else "±0")
                self._last_shot_feedback = f"上发 {power_mark:.1f} (差{sign_d})"
                if hasattr(self, "lbl_hero_shot_fb"):
                    ang_note = f"{sang:.0f}°应" if exact_dial else "推荐"
                    self.lbl_hero_shot_fb.setText(
                        f"上次实发 {power_mark:.1f} 力 · {ang_note} {sforce:.1f}（差 {sign_d}）"
                    )
                    self.lbl_hero_shot_fb.setVisible(True)
        elif self._last_seen_power_mark is None:
            self._last_seen_power_mark = power_mark

    def apply_live_rois(
        self,
        mm_rgb: np.ndarray,
        wind_rgb: np.ndarray,
        viewport_aspect: Optional[float] = None,
        pass_rgb: Optional[np.ndarray] = None,
        game_rgb: Optional[np.ndarray] = None,
        full_u8: Optional[np.ndarray] = None,
    ) -> None:
        """Process captured full-screen scene & minimap/wind RGB arrays and update UI live (also testable offline)."""
        now = time.monotonic()
        if self._config.capture_mode == "adb":
            src_tag = "ADB原生"
        elif self._config.capture_mode == "auto" and self._tracked_window is not None:
            src_tag = self._tracked_window.label
        elif self._config.capture_mode == "manual":
            src_tag = "手动框"
        else:
            src_tag = "实时"

        fb_w = (
            self._smoother.last_box_w
            if (self._last_battle_cue_ts > 0.0 and now - self._last_battle_cue_ts < 6.0)
            else None
        )
        bundle = _compute_live_vision_bundle(
            mm_rgb=mm_rgb,
            wind_rgb=wind_rgb,
            pass_rgb=pass_rgb,
            game_small=game_rgb,
            full_u8=full_u8,
            viewport_aspect=viewport_aspect,
            units_per_screen=self._params.units_per_screen,
            self_team=self._config.self_team,
            enemy_index=self._enemy_index,
            fallback_box_w=fb_w,
            in_battle_hint=self._scene_tracker.in_battle,
            auto_team_confidence=self._auto_team_confidence,
            inworld_tick_counter=self._inworld_tick_counter,
            cached_inworld_bars=self._cached_inworld_bars,
            terrain_cache=None,
            tall_terrain_cache=None,
            src_tag=src_tag,
            logical_region=self._last_capture_region,
        )
        self._inworld_tick_counter = bundle.new_inworld_counter
        self._cached_inworld_bars = bundle.new_cached_inworld
        self._commit_live_vision_bundle(bundle)

    def _commit_live_vision_bundle(self, bundle: _LiveWorkResult) -> None:
        """Commit a precomputed `_LiveWorkResult` onto Qt UI state (runs strictly on the main GUI thread)."""
        now = time.monotonic()
        src_tag = bundle.src_tag
        mm_rgb = bundle.mm_rgb
        wind_rgb = bundle.wind_rgb
        pass_rgb = bundle.pass_rgb
        game_rgb = bundle.game_small
        full_u8 = bundle.full_u8
        viewport_aspect = bundle.viewport_aspect
        raw_scene_cls = bundle.raw_scene_cls
        frame_ms = bundle.frame_ms
        if mm_rgb is None or wind_rgb is None:
            return

        # ---- Step 1: Full-Screen Scene Gate (战斗中 / 房间中 / 匹配排队 / VS加载 / 赛后结算 / 翻牌 / 大厅) ----
        was_in_battle = self._scene_tracker.in_battle
        sub_scene = ""
        if game_rgb is not None and raw_scene_cls is not None:
            is_matching = bundle.is_matching
            settle_kind = bundle.settle_kind
            if is_matching:
                sub_scene = "matching"

            if (
                self._scene_tracker.in_battle
                and raw_scene_cls.scene != SCENE_BATTLE
                and settle_kind in ("score_table", "card_flip")
            ):
                self._settlement_exit_streak += 1
                stable_scene, in_battle, just_exited = self._scene_tracker.force_exit_battle(SCENE_LOBBY, now)
                sub_scene = settle_kind
            else:
                self._settlement_exit_streak = 0
                if not self._scene_tracker.in_battle and settle_kind == "vs_loading":
                    raw_scene_cls = SceneClassification(
                        scene=SCENE_LOADING,
                        confidence=0.95,
                        battle_score=raw_scene_cls.battle_score,
                        battle_hits=raw_scene_cls.battle_hits,
                        room_score=raw_scene_cls.room_score,
                        loading_score=max(2.4, raw_scene_cls.loading_score),
                        cues={**raw_scene_cls.cues, "vs_loading": 1.0},
                        full_screen=True,
                    )
                    sub_scene = "vs_loading"
                elif not self._scene_tracker.in_battle and settle_kind in ("score_table", "card_flip"):
                    sub_scene = settle_kind
                stable_scene, in_battle, just_exited = self._scene_tracker.update(raw_scene_cls, now)
                if not in_battle and settle_kind == "vs_loading":
                    stable_scene = SCENE_LOADING
                    sub_scene = "vs_loading"

            self._current_scene = stable_scene
            self._current_sub_scene = sub_scene if not in_battle else ""
            if in_battle and not was_in_battle:
                self._battle_entered_ts = now
                self._battle_info_tick_counter = 0
                self._cached_battle_rows = []
                self._dial_tick_counter = 0
                self._cached_dial_state = None
            if just_exited:
                exit_reason = f"{sub_scene or stable_scene}_return"
                self._recorder.end_match(reason=exit_reason, now=now)
                self._smoother.reset()
                self._live_terrain_cache.reset()
                self._live_tall_terrain_cache.reset()
                self._last_valid_ts = 0.0
                self._last_box_seen_ts = 0.0
                self._last_battle_cue_ts = 0.0
                self._battle_entered_ts = 0.0
                self._last_top_bar_team = None
                self._battle_info_tick_counter = 0
                self._cached_battle_rows = []
                self._dial_tick_counter = 0
                self._cached_dial_state = None
                self._reset_match_team_state()

            if not in_battle:
                self._sync_adaptive_cadence(now)
                self._no_box_ticks += 1
                self._last_hud_locked = False
                self._last_hud_fresh = False
                self._last_pass_visible = None
                self._dial_facing = None
                self._dial_angle_deg = None
                self._dial_sector_min = None
                self._dial_sector_max = None
                self._dial_sector_hist.clear()
                self._live_dial_solution = None
                self._live_dial_obstruction = None
                self._live_charging = False
                self._enemy_count = 0
                if sub_scene == "matching":
                    self._last_hud_status = "◐ 匹配中"
                    self._last_hud_wait_detail = "匹配排队中\n即将进入战斗"
                    main_msg = f"◐ {src_tag} | 当前：匹配排队中（等待进场）"
                    main_col = "#b45309"
                elif sub_scene == "vs_loading":
                    self._last_hud_status = "◐ VS加载"
                    self._last_hud_wait_detail = "匹配成功\n对手加载中..."
                    main_msg = f"◐ {src_tag} | 当前：VS 对手加载中..."
                    main_col = "#b45309"
                elif sub_scene == "score_table":
                    self._last_hud_status = "◐ 结算中"
                    self._last_hud_wait_detail = "本局已结束\n经验结算中"
                    main_msg = f"○ {src_tag} | 当前：赛后经验结算中"
                    main_col = "#0369a1"
                elif sub_scene == "card_flip":
                    self._last_hud_status = "◐ 翻牌中"
                    self._last_hud_wait_detail = "本局已结束\n奖励翻牌中"
                    main_msg = f"○ {src_tag} | 当前：选择奖励翻牌中"
                    main_col = "#0369a1"
                elif stable_scene == SCENE_ROOM:
                    self._last_hud_status = "◐ 房间中"
                    self._last_hud_wait_detail = "当前在房间\n开局自动识别"
                    main_msg = f"○ {src_tag} | 当前：房间中（开局自动识别）"
                    main_col = "#0369a1"
                elif stable_scene == SCENE_LOADING:
                    self._last_hud_status = "◐ 加载中"
                    self._last_hud_wait_detail = "匹配/加载中\n即将进入战斗"
                    main_msg = f"◐ {src_tag} | 当前：匹配/加载中..."
                    main_col = "#b45309"
                else:
                    self._last_hud_status = "◐ 非战斗"
                    self._last_hud_wait_detail = "当前非战斗\n进战斗自动识别"
                    main_msg = f"○ {src_tag} | 当前：大厅/非战斗（进战斗自动识别）"
                    main_col = "#64748b"

                scene_det = FrameDetection(
                    viewport_aspect=viewport_aspect,
                    scene=stable_scene,
                    scene_confidence=raw_scene_cls.confidence,
                    scene_cues=dict(raw_scene_cls.cues),
                    sub_scene=sub_scene,
                )
                self._last_raw_frame = (mm_rgb, wind_rgb, scene_det)
                self.lbl_live_status.setText(main_msg)
                self.lbl_live_status.setStyleSheet(f"color: {main_col}; font-size: 11px; font-weight: 600;")
                self._sync_mini_hud()
                if self._live_active or self._recorder.is_recording_session:
                    self._recorder.record_non_battle_frame(
                        now=now,
                        scene=stable_scene,
                        scene_cls=raw_scene_cls,
                        full_u8=full_u8,
                        game_small=game_rgb,
                        hud_status=self._last_hud_status,
                        window_label=src_tag,
                        region=self._last_capture_region,
                        profile_name=self._active_profile.name,
                        params=self._params,
                        just_exited_battle=just_exited,
                        frame_ms=frame_ms,
                    )
                return

        # ---- Step 2: Battle Vision Commit ----
        raw_det = bundle.raw_det
        if raw_det is None:
            return
        battle_rows = bundle.battle_rows
        top_bar_team = bundle.top_bar_team
        dial_facing = bundle.dial_facing
        dial_angle_deg = bundle.dial_angle_deg
        dial_sector_min = bundle.dial_sector_min
        dial_sector_max = bundle.dial_sector_max
        cd_active = bundle.cd_active
        chat_open = bundle.chat_open
        power_fill = bundle.power_fill
        power_mark = bundle.power_mark
        iw_blue = bundle.iw_blue
        iw_red = bundle.iw_red

        # ROI-only fallback gate (when caller invoked apply_live_rois without full-screen game_rgb):
        # still cleanly block room/loading screens using ROI bezel + wind + room/loading cues!
        if game_rgb is None:
            roi_scene = classify_rois_scene(
                mm_rgb,
                wind_rgb,
                box_rect=raw_det.box_rect,
                bounds=raw_det.minimap_bounds,
                bezel_quality=raw_det.bezel_quality,
                wind_rect=raw_det.wind_arrow_rect,
                wind_conf=raw_det.wind_conf,
            )
            stable_scene, in_battle, just_exited = self._scene_tracker.update(roi_scene, now)
            self._current_scene = stable_scene
            if in_battle and not was_in_battle:
                self._battle_entered_ts = now
                self._battle_info_tick_counter = 0
                self._cached_battle_rows = []
                self._dial_tick_counter = 0
                self._cached_dial_state = None
            if just_exited:
                self._recorder.end_match(reason=f"{stable_scene}_return", now=now)
                self._smoother.reset()
                self._last_valid_ts = 0.0
                self._last_box_seen_ts = 0.0
                self._last_battle_cue_ts = 0.0
                self._battle_entered_ts = 0.0
                self._last_top_bar_team = None
                self._battle_info_tick_counter = 0
                self._cached_battle_rows = []
                self._dial_tick_counter = 0
                self._cached_dial_state = None
                self._reset_match_team_state()
            if not in_battle and stable_scene in (SCENE_ROOM, SCENE_LOADING):
                self._sync_adaptive_cadence(now)
                self._last_hud_locked = False
                self._last_hud_fresh = False
                self._last_hud_status = "◐ 房间中" if stable_scene == SCENE_ROOM else "◐ 加载中"
                self._last_hud_wait_detail = (
                    "当前在房间\n开局自动识别" if stable_scene == SCENE_ROOM else "匹配/加载中\n即将进入战斗"
                )
                self._last_raw_frame = (mm_rgb, wind_rgb, raw_det)
                self.lbl_live_status.setText(f"○ {src_tag} | 当前：{SCENE_LABELS.get(stable_scene, '非战斗')}")
                self.lbl_live_status.setStyleSheet("color: #0369a1; font-size: 11px; font-weight: 600;")
                self._sync_mini_hud()
                if self._live_active or self._recorder.is_recording_session:
                    self._recorder.record_non_battle_frame(
                        now=now,
                        scene=stable_scene,
                        scene_cls=roi_scene,
                        full_u8=full_u8,
                        game_small=None,
                        hud_status=self._last_hud_status,
                        window_label=src_tag,
                        region=self._last_capture_region,
                        profile_name=self._active_profile.name,
                        params=self._params,
                        just_exited_battle=just_exited,
                        frame_ms=frame_ms,
                    )
                return

        # Auto-detect whether player is blue or red team in this match (zero manual switching needed!)
        prev_pass_visible = self._last_pass_visible
        self._last_pass_visible = raw_det.pass_visible
        prev_dial_facing = self._dial_facing
        prev_dial_angle = self._dial_angle_deg
        prev_sec = (self._dial_sector_min, self._dial_sector_max)
        self._dial_facing = dial_facing
        self._dial_angle_deg = dial_angle_deg
        if dial_facing != prev_dial_facing:
            self._dial_sector_hist.clear()
            self._dial_sector_min = None
            self._dial_sector_max = None
        if dial_sector_min is not None and dial_sector_max is not None:
            self._dial_sector_hist.append((dial_sector_min, dial_sector_max))
            self._dial_sector_min = round(float(np.median([s[0] for s in self._dial_sector_hist])), 1)
            self._dial_sector_max = round(float(np.median([s[1] for s in self._dial_sector_hist])), 1)
        elif dial_facing is None:
            self._dial_sector_hist.clear()
            self._dial_sector_min = None
            self._dial_sector_max = None
        self._live_charging = bool(power_fill >= 2.0)
        self._turn_countdown_active = cd_active
        self._chat_open = chat_open
        self._last_top_bar_team = top_bar_team
        # Instant wake to full 7.7 FPS on any turn signal, charging start, or manual aim adjustment
        if (
            self._live_charging
            or raw_det.pass_visible is True
            or (prev_dial_facing is not None and dial_facing is not None and dial_facing != prev_dial_facing)
            or (
                prev_dial_angle is not None
                and dial_angle_deg is not None
                and abs(dial_angle_deg - prev_dial_angle) >= 0.8
            )
        ):
            self._last_user_activity_ts = now
        self._maybe_update_auto_team(
            raw_det,
            now,
            battle_rows=battle_rows,
            top_bar_team=top_bar_team,
            inworld_blue=iw_blue,
            inworld_red=iw_red,
            cd_active=cd_active,
        )

        has_both_raw_dots = (raw_det.self_dot is not None and raw_det.enemy_dot is not None) or (
            raw_det.inworld_fusion_source == "inworld_both" and raw_det.dx is not None
        )
        if raw_det.box_rect is not None:
            self._last_box_seen_ts = now
            self._last_battle_cue_ts = now
            self._no_box_ticks = 0
        elif has_both_raw_dots and self._smoother.last_box_w is not None:
            # Both player dots are still live on minimap -> still in battle, do NOT wipe scale!
            self._last_battle_cue_ts = now
            self._no_box_ticks += 1
        elif raw_scene_cls is not None and raw_scene_cls.scene == SCENE_BATTLE and self._last_battle_cue_ts > 0.0:
            # Full-screen scene STILL actively shows battle HUD (e.g. super animation hiding minimap box) -> keep match alive!
            self._last_battle_cue_ts = now
            self._no_box_ticks += 1
        else:
            self._no_box_ticks += 1
            # In full-screen mode (game_rgb provided), Step 1 SceneTracker owns match exit;
            # never wipe team lock mid-match during a long cutscene while still in battle!
            if game_rgb is None and self._last_battle_cue_ts > 0.0 and (now - self._last_battle_cue_ts) >= 5.5:
                self._recorder.end_match(reason="lobby_return", now=now)
                self._smoother.reset()
                self._last_valid_ts = 0.0
                self._last_box_seen_ts = 0.0
                self._last_battle_cue_ts = 0.0
                self._reset_match_team_state()

        det = self._smoother.update(raw_det, units_per_screen=self._params.units_per_screen)
        self._last_raw_frame = (mm_rgb, wind_rgb, det)
        # Only overwrite cached live frame when in battle (or no frame yet) so preview stays useful
        if det.box_rect is not None or (det.self_dot is not None and det.enemy_dot is not None) or self._last_live_frame is None:
            self._last_live_frame = (mm_rgb, wind_rgb, det)

        # Auto-show inline minimap trajectory strip only when main window is visible
        if self._inline_map_enabled and self.isVisible() and not self.inline_minimap.isVisible():
            self.inline_minimap.setVisible(True)

        if det.enemy_count > 0:
            self._enemy_count = det.enemy_count
            self.btn_next_enemy.setVisible(det.enemy_count > 1)
            if det.enemy_count > 1:
                self.btn_next_enemy.setText(f"切敌 {det.enemy_index + 1}/{det.enemy_count}")

        changed = False
        self._updating_ui = True
        if det.dx is not None and det.dy is not None and det.facing is not None:
            self._dx = max(0.1, min(45.0, det.dx))
            self._dy = max(-25.0, min(25.0, det.dy))
            self._facing = det.facing
            self.sp_dx.setValue(self._dx)
            self.sp_dy.setValue(self._dy)
            self.btn_facing.setText("向右 →" if self._facing > 0 else "← 向左")
            if self.isVisible() and self._canvas_open:
                self.canvas.set_relative_target(self._dx, self._dy, self._facing)
            changed = True

        # Only accept wind updates while in an active battle frame (prevents lobby yellow buttons polluting wind)
        in_battle_recently = self._last_battle_cue_ts > 0.0 and (now - self._last_battle_cue_ts) < 5.0
        if in_battle_recently and det.wind_dir is not None and det.wind_mag is not None:
            self._wind_dir = det.wind_dir
            self._wind_mag = round(det.wind_mag, 1)
            self.sp_wind_mag.setValue(self._wind_mag)
            self.btn_w_left.setChecked(self._wind_dir < 0)
            self.btn_w_zero.setChecked(self._wind_dir == 0)
            self.btn_w_right.setChecked(self._wind_dir > 0)
            changed = True
        self._updating_ui = False

        # Anti-flicker hold: brief 1-2 frame occlusions (projectiles, turn banners, dot blink)
        # hold the last valid angle & force for up to 4.5s instead of flashing back to "--"
        fresh_lock = (det.dx is not None and det.box_width is not None) or (
            det.dx is not None and det.inworld_fusion_source == "inworld_both"
        )
        if fresh_lock:
            self._last_valid_ts = now
        holding_lock = (not fresh_lock) and self._last_valid_ts > 0.0 and (now - self._last_valid_ts) < 4.5
        effective_lock = fresh_lock or holding_lock

        parts: List[str] = ["战斗中"]
        if det.inworld_fusion_source == "inworld_both":
            parts.append("同屏精测")
        elif det.inworld_fusion_source == "inworld_hybrid":
            parts.append("血条融合")
        elif det.box_width is not None:
            parts.append(f"框{det.box_width:.0f}px")
        elif holding_lock:
            parts.append("防抖保持")
        else:
            parts.append("寻视野框中")
        if det.self_dot and det.enemy_dot:
            parts.append("已锁双点")
        elif det.inworld_fusion_source == "inworld_both":
            parts.append("双血条直锁")
        elif holding_lock:
            parts.append("保持点位")
        elif det.self_dot or det.enemy_dot:
            parts.append("缺1方点")
        elif det.box_width is not None:
            parts.append("搜索点位中")
        if det.used_tall_minimap:
            parts.append("高图")
        if det.border_dot_rescued:
            parts.append("贴框补点")
        if in_battle_recently and det.wind_dir is not None and det.wind_mag is not None:
            wtxt = "无风" if det.wind_dir == 0 else (f"→{det.wind_mag:.1f}" if det.wind_dir > 0 else f"←{det.wind_mag:.1f}")
            parts.append(wtxt)
        if chat_open:
            parts.append("聊天中")

        dot = "●" if fresh_lock else "◐"
        self.lbl_live_status.setText(f"{dot} {src_tag} | " + " · ".join(parts))
        self.lbl_live_status.setStyleSheet(
            f"color: {'#047857' if fresh_lock else '#b45309'}; font-size: 11px; font-weight: 600;"
        )

        self._last_hud_locked = effective_lock
        self._last_hud_fresh = fresh_lock
        if effective_lock:
            self._last_hud_status = f"{dot} {self._dx:.1f}距"
            self._last_hud_wait_detail = ""
        elif det.box_width is not None:
            if det.self_dot is None and det.enemy_dot is None:
                self._last_hud_status = "◐ 缺敌我点"
                self._last_hud_wait_detail = "已见小地图\n未识到蓝/红点"
            elif det.self_dot is None:
                self._last_hud_status = "◐ 缺我方点"
                self._last_hud_wait_detail = "缺我方圆点\n点左上切蓝/红"
            elif det.enemy_dot is None:
                self._last_hud_status = "◐ 缺敌方点"
                self._last_hud_wait_detail = "缺敌方圆点\n点左上切蓝/红"
            else:
                self._last_hud_status = "◐ 锁定中"
                self._last_hud_wait_detail = "正在锁定\n敌我位置..."
        elif det.self_dot is not None and det.enemy_dot is not None:
            self._last_hud_status = "◐ 寻视野框"
            self._last_hud_wait_detail = "已识到圆点\n等待视野框定位"
        else:
            self._last_hud_status = "◐ 战斗定位"
            self._last_hud_wait_detail = "战斗中\n定位小地图..."

        dial_changed = (
            (self._dial_facing != prev_dial_facing)
            or (
                (self._dial_angle_deg is None) != (prev_dial_angle is None)
                or (
                    self._dial_angle_deg is not None
                    and prev_dial_angle is not None
                    and abs(self._dial_angle_deg - prev_dial_angle) >= 0.6
                )
            )
            or (self._dial_sector_min, self._dial_sector_max) != prev_sec
        )
        if changed or (effective_lock and dial_changed):
            self._recalculate(keep_custom=True)
        else:
            if self.isVisible():
                self._refresh_live_previews()
                self._update_hero_card(self._active_solution)
            self._sync_mini_hud()

        if full_u8 is not None:
            self._update_shot_power_feedback(
                now,
                effective_lock=effective_lock,
                pass_visible=raw_det.pass_visible,
                prev_pass_visible=prev_pass_visible,
                power_fill=power_fill,
                power_mark=power_mark,
            )
            self._sync_mini_hud()

        team_src = (
            "manual"
            if self._manual_team_override
            else (f"auto{max(2, self._auto_team_confidence)}" if self._auto_team_confirmed else "auto1")
        )
        self._recorder.record_frame(
            now=now,
            mm_rgb=mm_rgb,
            wind_rgb=wind_rgb,
            pass_rgb=pass_rgb,
            raw_det=raw_det,
            smooth_det=det,
            recs=self._tiered_recs if effective_lock else [],
            self_team=self._config.self_team,
            team_src=team_src,
            hud_status=self._last_hud_status,
            window_label=src_tag,
            region=self._last_capture_region,
            profile_name=self._active_profile.name,
            params=self._params,
            frame_ms=frame_ms,
            in_battle=(self._current_scene == SCENE_BATTLE),
            scene_rgb=game_rgb,
            full_u8=full_u8,
        )
        self._sync_adaptive_cadence(now)

    def _on_inline_map_toggled(self, checked: bool) -> None:
        self._inline_map_enabled = checked
        show = checked and self._last_live_frame is not None
        self.inline_minimap.setVisible(show)
        if show:
            self._refresh_live_previews()

    def _apply_avoidance_angle(self) -> None:
        if self._suggested_clear_angle is not None:
            self._pick_quick_angle(self._suggested_clear_angle)

    def _refresh_live_previews(self) -> None:
        if self._last_live_frame is None:
            return
        mm_rgb, wind_rgb, det = self._last_live_frame
        show_mask = self.inline_minimap.btn_show_mask.isChecked()
        if self.inline_minimap.isVisible():
            self.inline_minimap.update_minimap(
                mm_rgb,
                det,
                active_obs=self._active_obstruction,
                other_obs=self._table_obstructions,
            )
        if self._canvas_open:
            self.live_preview.update_preview(
                mm_rgb,
                wind_rgb,
                det,
                active_obs=self._active_obstruction,
                other_obs=self._table_obstructions,
                show_mask=show_mask,
            )

    # ---- Mode Switching & Dialogs ----

    def _switch_mode(self, mode: str) -> None:
        if mode in ("battle", "battle_ai"):
            self.btn_nav_battle.setChecked(True)
            self.mode_stack.setCurrentIndex(2)
            self.battle_panel.sync_shared_state()
            if not self._battle_scanned_once:
                self._battle_scanned_once = True
                self.battle_panel.refresh_emulators_async()
        elif mode == "farm":
            self.btn_nav_farm.setChecked(True)
            self.mode_stack.setCurrentIndex(1)
            if not self.farm_panel.is_farming:
                self.farm_panel._refresh_server_combo()
                self.farm_panel._refresh_account_combo()
            if not self._farm_scanned_once:
                self._farm_scanned_once = True
                self.farm_panel.refresh_emulators_async()
        else:
            self.btn_nav_assist.setChecked(True)
            self.mode_stack.setCurrentIndex(0)

    def _on_battle_running_changed(self, running: bool) -> None:
        self.btn_nav_battle.setText("🟢\n对战" if running else "⚔\n对战")

    def _on_farm_running_changed(self, running: bool) -> None:
        self.btn_nav_farm.setText("🟢\n挂机" if running else "🤖\n挂机")

    def _on_farm_hotkey(self) -> None:
        if self._battle_panel is not None and self._battle_panel.is_running:
            self._battle_panel.stop_combat("全局热键 F4 急停")
            return
        if self._farm_panel is not None and self._farm_panel.is_farming:
            self._farm_panel.stop_farming("全局热键 F4 急停")
            return
        if self.mode_stack.currentIndex() == 2:
            self.battle_panel.start_combat()
            return
        self._switch_mode("farm")
        self.farm_panel.start_farming()

    def _open_settings(self) -> None:
        if self._settings_dlg is None:
            self._settings_dlg = SettingsDialog(self, pure_release=self._pure_release)
            self._settings_dlg.profileSelected.connect(self._on_profile_selected)
            self._settings_dlg.unitsPerScreenChanged.connect(self._on_ups_changed)
            self._settings_dlg.angleBoundsChanged.connect(self._on_angle_bounds_changed)
            self._settings_dlg.globalHotkeyToggled.connect(self._on_global_hotkey_toggled)
            self._settings_dlg.autoMiniHudToggled.connect(self._on_auto_mini_hud_toggled)
            self._settings_dlg.recordMatchesToggled.connect(self._on_record_matches_toggled)
            self._settings_dlg.captureModeChanged.connect(self._on_capture_mode_changed)
            self._settings_dlg.adbDeviceSelected.connect(self._on_adb_device_selected)
            self._settings_dlg.openLogsRequested.connect(self._open_battle_logs_dir)
            self._settings_dlg.exportFeedbackRequested.connect(
                lambda: self.export_feedback_report(show_dialog=True)
            )
        self._sync_settings_dialog()
        self._settings_dlg.exec()

    def _sync_settings_dialog(self) -> None:
        if self._settings_dlg is not None:
            active_reg = (
                self._config.game_region
                if self._config.capture_mode == "manual"
                else (list(self._tracked_window.rect) if self._tracked_window is not None else None)
            )
            if self._config.capture_mode == "adb":
                src_name = f"ADB 原生帧缓冲（{self._adb_device_label or self._config.farm_device_serial or '自动探测'}）"
            elif self._config.capture_mode == "auto" and self._tracked_window is not None:
                src_name = f"自动跟随：{self._tracked_window.label}"
            elif self._config.capture_mode == "auto":
                src_name = "自动寻窗（待发现游戏窗口）"
            else:
                src_name = "手动框选"
            self._settings_dlg.sync_state(
                params=self._params,
                profile_names=[p.name for p in self._config.profiles],
                active_name=self._active_profile.name,
                angle_min=self._config.angle_min,
                angle_max=self._config.angle_max,
                screen_px=self._config.calibrated_screen_px,
                global_hotkey=self._config.global_hotkeys,
                game_region=active_reg,
                capture_source=src_name,
                auto_mini_hud=self._config.auto_mini_hud,
                record_matches=(False if self._pure_release else self._config.record_matches),
                capture_mode=self._config.capture_mode,
                adb_path=self._config.farm_adb_path,
                adb_serial=self._config.farm_device_serial,
            )

    def _refresh_profile_badge(self) -> None:
        short = self._active_profile.name.split("·")[0].strip()
        ups = int(round(self._params.units_per_screen))
        self.lbl_profile_short.setText(f"{short} · 1屏={ups}距")

    # ---- Settings Callbacks ----

    def _on_profile_selected(self, name: str) -> None:
        self._active_profile = self._config.get_profile(name)
        self._config.active_profile = self._active_profile.name
        self._params = PhysicsParams(**self._active_profile.params.to_dict())
        self._config.save()
        self._refresh_profile_badge()
        self.canvas.update_screen_px_scale(self._config.calibrated_screen_px)
        self._sync_settings_dialog()
        self._recorder.record_app_event(
            "profile_selected", {"profile": self._active_profile.name, "params": self._params.to_dict()}
        )
        self._recalculate()

    def _on_ups_changed(self, ups: float) -> None:
        self._params.units_per_screen = ups
        self._active_profile.params.units_per_screen = ups
        self._config.save()
        self._refresh_profile_badge()
        self.canvas.update_screen_px_scale(self._config.calibrated_screen_px)
        self._sync_settings_dialog()
        self._recorder.record_app_event("units_per_screen_changed", {"units_per_screen": ups})
        self._recalculate()

    def _on_angle_bounds_changed(self, lo: float, hi: float) -> None:
        self._config.angle_min = lo
        self._config.angle_max = hi
        self._config.save()
        self._recorder.record_app_event("angle_bounds_changed", {"angle_min": lo, "angle_max": hi})
        self._recalculate()

    def _on_global_hotkey_toggled(self, enabled: bool) -> None:
        self._config.global_hotkeys = enabled
        self._config.save()
        self._sync_global_hotkeys()

    def _on_auto_mini_hud_toggled(self, enabled: bool) -> None:
        self._config.auto_mini_hud = enabled
        self._config.save()

    def _on_capture_mode_changed(self, mode: str) -> None:
        if mode not in ("auto", "manual", "adb"):
            return
        self._config.capture_mode = mode
        self._config.save()
        self.btn_auto_mode.setVisible(mode != "auto")
        self._recorder.record_app_event("capture_mode_changed", {"mode": mode})
        if mode == "adb":
            if self._live_active:
                self._smoother.reset()
                self._start_adb_grabber()
            else:
                self._refresh_live_status_idle()
        elif mode == "auto":
            self._stop_adb_grabber()
            self._tracked_window = None
            self._rediscover_countdown = 0
            if self._live_active:
                self._smoother.reset()
                self._on_live_tick()
            else:
                self._refresh_live_status_idle()
        else:
            self._stop_adb_grabber()
            if not self._config.game_region and self._settings_dlg is not None:
                self._settings_dlg.accept()
                self._start_region_select(auto_start=self._live_active)
            elif not self._live_active:
                self._refresh_live_status_idle()
        self._sync_settings_dialog()

    def _on_adb_device_selected(self, adb_path: str, serial: str) -> None:
        if adb_path:
            self._config.farm_adb_path = adb_path
        self._config.farm_device_serial = serial
        self._config.save()
        if self._live_active and self._config.capture_mode == "adb":
            self._start_adb_grabber()
        elif not self._live_active and self._config.capture_mode == "adb":
            self._refresh_live_status_idle()
        self._sync_settings_dialog()

    def _on_record_matches_toggled(self, enabled: bool) -> None:
        if self._pure_release:
            self._recorder.set_enabled(False)
            return
        self._config.record_matches = enabled
        self._config.save()
        self._recorder.set_enabled(enabled)
        if self._live_active:
            if enabled:
                if not self._recorder.is_recording_session:
                    src_label = (
                        self._tracked_window.label
                        if self._config.capture_mode == "auto" and self._tracked_window is not None
                        else ("手动框" if self._config.capture_mode == "manual" else "自动寻窗")
                    )
                    self._recorder.begin_session(
                        window_label=src_label,
                        region=self._last_capture_region,
                        profile_name=self._active_profile.name,
                        params=self._params,
                    )
                self._input_observer.start()
                self._input_timer.start()
            else:
                self._input_timer.stop()
                self._input_observer.stop()

    def _open_battle_logs_dir(self) -> None:
        if self._pure_release:
            return
        self._recorder.base_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._recorder.base_dir)))

    def export_feedback_report(
        self,
        *,
        output_dir=None,
        show_dialog: bool = True,
    ) -> Optional[FeedbackBundleResult]:
        """Export a privacy-safe desktop `.zip` containing version, sanitized settings, and recent rolling logs.

        When `show_dialog=True` (interactive UI click), runs on a background thread with a live progress
        dialog & cancel button so the main window never freezes. When `show_dialog=False`, runs synchronously
        and returns `FeedbackBundleResult` directly.
        """
        idx = self.mode_stack.currentIndex() if hasattr(self, "mode_stack") else 0
        mode_name = {0: "assist", 1: "battle", 2: "farm"}.get(idx, "assist")

        console_logs: Dict[str, str] = {}
        live_snap: Optional[np.ndarray] = None
        if self._battle_panel is not None:
            console_logs["⚔ 对战日志"] = self._battle_panel.txt_log.toPlainText()
            if mode_name == "battle" and getattr(self._battle_panel, "_last_preview_frame_u8", None) is not None:
                live_snap = self._battle_panel._last_preview_frame_u8
        if self._farm_panel is not None:
            console_logs["🤖 挂机日志"] = self._farm_panel.txt_log.toPlainText()
            if mode_name == "farm" and getattr(self._farm_panel, "_last_preview_frame_u8", None) is not None:
                live_snap = self._farm_panel._last_preview_frame_u8
        if live_snap is None and self._last_full_u8 is not None:
            live_snap = self._last_full_u8
        live_snap_copy = np.ascontiguousarray(live_snap, dtype=np.uint8).copy() if live_snap is not None else None

        extra_meta: Dict[str, object] = {
            "live_active": bool(self._live_active),
            "hud_status": self._last_hud_status,
            "tracked_window": self._tracked_window.label if self._tracked_window is not None else "",
        }

        if not show_dialog:
            try:
                self._recorder._worker.flush(timeout=1.0)
            except Exception:
                pass
            return export_feedback_bundle(
                logs_root=self._recorder.base_dir,
                output_dir=output_dir,
                config=self._config,
                active_mode=mode_name,
                ui_console_logs=console_logs,
                live_frame_u8=live_snap_copy,
                extra_meta=extra_meta,
            )

        # Guard against double-starting while an export is already running
        if self._feedback_worker is not None and self._feedback_worker.isRunning():
            if self._feedback_progress_dlg is not None:
                self._feedback_progress_dlg.raise_()
                self._feedback_progress_dlg.activateWindow()
            return None

        if hasattr(self, "btn_feedback"):
            self.btn_feedback.setEnabled(False)

        dlg = QProgressDialog("正在扫描本地对局记录与日志，请稍候...", "取消", 0, 0, self)
        dlg.setWindowTitle("正在生成问题反馈包")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumWidth(420)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        self._feedback_progress_dlg = dlg

        worker = _FeedbackExportWorker(
            flush_fn=lambda: self._recorder._worker.flush(timeout=1.5),
            logs_root=self._recorder.base_dir,
            output_dir=output_dir,
            config=self._config,
            active_mode=mode_name,
            ui_console_logs=console_logs,
            live_frame_u8=live_snap_copy,
            extra_meta=extra_meta,
            parent=self,
        )
        self._feedback_worker = worker

        def _on_cancel_clicked() -> None:
            worker.request_cancel()
            dlg.setLabelText("正在取消并清理临时文件，请稍候...")
            dlg.setCancelButtonText("取消中...")
            # Disable cancel button to prevent repeated clicks
            for btn in dlg.findChildren(QPushButton):
                btn.setEnabled(False)

        def _on_progress(done_f: int, total_f: int, done_b: float, total_b: float, _label: str) -> None:
            if total_f <= 0:
                return
            if dlg.maximum() != 100:
                dlg.setRange(0, 100)
            if total_b > 0:
                pct = max(0, min(100, int(round(done_b * 100.0 / total_b))))
            else:
                pct = max(0, min(100, int(round(done_f * 100.0 / max(1, total_f)))))
            done_mb = done_b / (1024.0 * 1024.0)
            total_mb = total_b / (1024.0 * 1024.0)
            dlg.setValue(pct)
            dlg.setLabelText(
                f"正在打包诊断数据：{done_f} / {total_f} 个文件\n"
                f"已处理：{done_mb:.1f} / {total_mb:.1f} MB（{pct}%）"
            )

        def _cleanup_ui() -> None:
            if hasattr(self, "btn_feedback"):
                self.btn_feedback.setEnabled(True)
            if self._feedback_progress_dlg is dlg:
                self._feedback_progress_dlg = None
            dlg.close()
            dlg.deleteLater()

        def _on_succeeded(res: FeedbackBundleResult) -> None:
            _cleanup_ui()
            reveal_file_in_explorer(res.zip_path)
            size_mb = res.size_bytes / (1024.0 * 1024.0)
            size_txt = f"{size_mb:.2f} MB" if size_mb >= 0.1 else f"{max(1, res.size_bytes // 1024)} KB"
            total_m = res.matches_count + res.auto_matches_count
            QMessageBox.information(
                self,
                "已生成问题反馈包",
                f"已完整打包最近对局记录与诊断日志（软件版本 v{res.app_version} · 大小 {size_txt}）：\n\n"
                f"{res.zip_path}\n\n"
                f"• 包含：{total_m} 局对局（辅助 {res.matches_count} 局 · 对战/挂机 {res.auto_matches_count} 局）"
                f"· 辅助会话 {res.sessions_count} 次\n"
                "✓ 除账号密码等隐私信息外全部保留导出\n"
                "✓ 已为你定位到该压缩包，直接发给作者即可快速定位修复！",
            )

        def _on_cancelled() -> None:
            _cleanup_ui()
            QMessageBox.information(
                self,
                "已取消导出",
                "已取消反馈包生成，并自动清理了未完成的临时文件。",
            )

        def _on_failed(err_msg: str) -> None:
            _cleanup_ui()
            QMessageBox.warning(
                self,
                "反馈包导出失败",
                f"生成诊断反馈包时发生异常：\n\n{err_msg}",
            )

        def _on_finished() -> None:
            if self._feedback_worker is worker:
                self._feedback_worker = None
            worker.deleteLater()

        dlg.canceled.connect(_on_cancel_clicked)
        worker.progressChanged.connect(_on_progress)
        worker.succeeded.connect(_on_succeeded)
        worker.cancelled.connect(_on_cancelled)
        worker.failed.connect(_on_failed)
        worker.finished.connect(_on_finished)

        dlg.show()
        worker.start()
        return None

    def _on_topmost_toggled(self, checked: bool) -> None:
        self._config.always_on_top = checked
        self._config.save()
        self._apply_always_on_top(checked)

    def _apply_always_on_top(self, checked: bool) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
        if was_visible:
            self.show()

    # ---- Optional Manual Canvas Actions ----

    def _paste_screenshot(self) -> None:
        pix = QGuiApplication.clipboard().pixmap()
        if pix.isNull():
            QMessageBox.information(self, "剪贴板无图片", "剪贴板里没有图片。")
            return
        self.canvas.set_backdrop_image(pix, self._config.calibrated_screen_px)

    def _open_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择游戏截图", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return
        pix = QPixmap(path)
        if not pix.isNull():
            self.canvas.set_backdrop_image(pix, self._config.calibrated_screen_px)

    def _start_canvas_ruler(self) -> None:
        if not self.canvas.has_backdrop():
            QMessageBox.information(self, "提示", "请先粘贴或导入一张截图，再在图上拉 1 屏尺。")
            return
        self.canvas.set_mode(BattlefieldCanvas.MODE_RULER)

    def _clear_backdrop(self) -> None:
        self.canvas.clear_backdrop()
        self.canvas.set_mode(BattlefieldCanvas.MODE_AUTO)
        self.canvas.set_relative_target(self._dx, self._dy, self._facing)
        self._sync_canvas()

    def _on_canvas_geometry_changed(self, dx_abs: float, dy: float, facing: int) -> None:
        self._updating_ui = True
        self._dx = max(0.1, dx_abs)
        self._dy = dy
        self._facing = facing
        self.sp_dx.setValue(self._dx)
        self.sp_dy.setValue(self._dy)
        self.btn_facing.setText("向右 →" if facing > 0 else "← 向左")
        self._updating_ui = False
        self._recalculate()

    def _on_canvas_scale_calibrated(self, px_per_screen: float) -> None:
        self._config.calibrated_screen_px = px_per_screen
        self._config.save()
        self._sync_settings_dialog()

    # ---- Combat Inputs ----

    def _on_numeric_target_changed(self) -> None:
        if self._updating_ui:
            return
        self._dx = self.sp_dx.value()
        self._dy = self.sp_dy.value()
        self.canvas.set_relative_target(self._dx, self._dy, self._facing)
        self._recalculate()

    def _toggle_facing(self) -> None:
        self._set_facing(-self._facing)

    def _set_facing(self, facing: int) -> None:
        self._facing = 1 if facing >= 0 else -1
        self.btn_facing.setText("向右 →" if self._facing > 0 else "← 向左")
        self.canvas.set_relative_target(self._dx, self._dy, self._facing)
        self._recalculate()

    def _set_wind_dir(self, d: int) -> None:
        self._wind_dir = d
        self.btn_w_left.setChecked(d < 0)
        self.btn_w_zero.setChecked(d == 0)
        self.btn_w_right.setChecked(d > 0)
        if d == 0:
            self._updating_ui = True
            self.sp_wind_mag.setValue(0.0)
            self._wind_mag = 0.0
            self._updating_ui = False
        elif self._wind_mag <= 0.0:
            self._updating_ui = True
            self.sp_wind_mag.setValue(1.0)
            self._wind_mag = 1.0
            self._updating_ui = False
        self._recalculate()

    def _on_wind_mag_changed(self, val: float) -> None:
        if self._updating_ui:
            return
        self._wind_mag = val
        if val <= 1e-6:
            self._wind_dir = 0
            self.btn_w_left.setChecked(False)
            self.btn_w_zero.setChecked(True)
            self.btn_w_right.setChecked(False)
        elif self._wind_dir == 0:
            self._wind_dir = 1
            self.btn_w_right.setChecked(True)
            self.btn_w_zero.setChecked(False)
        self._recalculate()

    def _effective_wind(self) -> float:
        return (self._wind_dir * self._wind_mag) * self._facing

    def _on_angle_slider_changed(self, val: int) -> None:
        if self._updating_ui:
            return
        self._strategy_mode = "custom"
        self._updating_ui = True
        self._custom_angle = val / 10.0
        self.sp_angle.setValue(self._custom_angle)
        self._updating_ui = False
        self._recalculate(keep_custom=True)

    def _on_angle_spin_changed(self, val: float) -> None:
        if self._updating_ui:
            return
        self._strategy_mode = "custom"
        self._updating_ui = True
        self._custom_angle = val
        self.sl_angle.setValue(int(round(val * 10)))
        self._updating_ui = False
        self._recalculate(keep_custom=True)

    def _pick_quick_angle(self, ang: float) -> None:
        self._strategy_mode = "custom"
        self._custom_angle = ang
        self._updating_ui = True
        self.sp_angle.setValue(ang)
        self.sl_angle.setValue(int(round(ang * 10)))
        self._updating_ui = False
        self._recalculate(keep_custom=True)

    def _select_high_throw(self) -> None:
        self._strategy_mode = "high"
        for r, sol in enumerate(self._table_solutions):
            if sol.tag == "高抛":
                self._on_solution_row_selected(r, 0)
                return
        self._recalculate(keep_custom=True)

    def _select_half_throw(self) -> None:
        self._strategy_mode = "half"
        for r, sol in enumerate(self._table_solutions):
            if sol.tag == "半抛":
                self._on_solution_row_selected(r, 0)
                return
        self._recalculate(keep_custom=True)

    def _sync_angle_to_live_dial(self) -> None:
        if self._dial_angle_deg is not None and 1.0 <= self._dial_angle_deg <= 88.0:
            self._pick_quick_angle(round(self._dial_angle_deg, 1))

    # ---- Solver & Display ----

    def _update_live_dial_solution(
        self,
        wind_eff: float,
        live_det: Optional[FrameDetection],
        has_terrain: bool,
    ) -> None:
        self._live_dial_solution = None
        self._live_dial_obstruction = None
        if (
            self._dial_angle_deg is None
            or self._dial_facing != self._facing
            or self._dial_angle_deg <= 2.0
            or self._dial_angle_deg >= 89.5
        ):
            return
        ang_q = float(round(self._dial_angle_deg))
        sol = solve_force_for_angle(
            self._dx,
            self._dy,
            wind_eff,
            ang_q,
            self._params,
            max_force=100.0,
            label=f"现角 {ang_q:.0f}°",
        )
        self._live_dial_solution = sol
        if sol is not None and has_terrain and live_det is not None:
            self._live_dial_obstruction = check_trajectory_obstruction(
                live_det, sol, self._dx, self._dy, wind_eff, self._params
            )

    def _recalculate(self, keep_custom: bool = True) -> None:
        wind_eff = self._effective_wind()
        live_det = self._last_live_frame[2] if self._last_live_frame is not None else None
        has_terrain = (
            live_det is not None
            and live_det.terrain_mask is not None
            and live_det.self_dot is not None
            and live_det.enemy_dot is not None
            and live_det.box_width is not None
        )
        sec_lo, sec_hi = self._active_dial_sector()
        self._update_live_dial_solution(wind_eff, live_det, has_terrain)

        # Ultra-fast path when in vertical mini HUD mode: compute ONLY the 3-tier recommendations
        if self._live_hud.isVisible() and not self.isVisible():
            self._tiered_recs = recommend_tiered_shots(
                dx=self._dx,
                dy=self._dy,
                wind_eff=wind_eff,
                angle_min=self._config.angle_min,
                angle_max=self._config.angle_max,
                params=self._params,
                det=live_det if has_terrain else None,
                sector_min=sec_lo,
                sector_max=sec_hi,
            )
            self._sync_mini_hud()
            return

        if abs(wind_eff) < 0.05:
            wb_txt, wb_obj = "无风", "WindBadgeZero"
        elif wind_eff > 0:
            wb_txt, wb_obj = f"顺风 +{wind_eff:.1f}", "WindBadgeTail"
        else:
            wb_txt, wb_obj = f"逆风 {wind_eff:.1f}", "WindBadgeHead"
        if self.lbl_wind_badge.text() != wb_txt:
            self.lbl_wind_badge.setText(wb_txt)
        if self.lbl_wind_badge.objectName() != wb_obj:
            self.lbl_wind_badge.setObjectName(wb_obj)
            self.lbl_wind_badge.style().unpolish(self.lbl_wind_badge)
            self.lbl_wind_badge.style().polish(self.lbl_wind_badge)

        self._table_solutions = recommend_shots(
            dx=self._dx,
            dy=self._dy,
            wind_eff=wind_eff,
            angle_min=self._config.angle_min,
            angle_max=self._config.angle_max,
            params=self._params,
            custom_angle=None,
        )[:6]

        self._table_obstructions = []
        if has_terrain and live_det is not None:
            for sol in self._table_solutions:
                self._table_obstructions.append(
                    check_trajectory_obstruction(live_det, sol, self._dx, self._dy, wind_eff, self._params)
                )

        easiest_tbl_row = -1
        if self._table_obstructions and all(o.blocked for o in self._table_obstructions):
            easiest_tbl_row = min(
                range(len(self._table_obstructions)),
                key=lambda i: (500.0 if self._table_obstructions[i].out_of_bounds else 0.0)
                + self._table_obstructions[i].solid_distance_units,
            )

        self.tbl_solutions.setRowCount(len(self._table_solutions))
        matched_row = -1
        for r, sol in enumerate(self._table_solutions):
            if r < len(self._table_obstructions):
                obs = self._table_obstructions[r]
                if not obs.blocked:
                    path_txt = "✓通"
                elif r == easiest_tbl_row:
                    path_txt = "★易穿" if obs.out_of_bounds else f"★易穿{obs.solid_distance_units:.1f}"
                elif obs.out_of_bounds:
                    path_txt = "越界"
                else:
                    path_txt = f"挡{obs.solid_distance_units:.1f}"
            else:
                path_txt = "--"
            row_oos = (
                sec_lo is not None
                and sec_hi is not None
                and not ((sec_lo - 0.5) <= sol.angle_deg <= (sec_hi + 0.5))
            )
            if row_oos:
                path_txt = "超角" if path_txt in ("--", "✓通") else f"超·{path_txt}"
            cells = [sol.label, f"{sol.angle_deg:.1f}°", f"{sol.force:.1f}", path_txt]
            for c, txt in enumerate(cells):
                item = self.tbl_solutions.item(r, c)
                if item is None:
                    item = QTableWidgetItem(txt)
                    if c > 0:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.tbl_solutions.setItem(r, c, item)
                elif item.text() != txt:
                    item.setText(txt)
                if c == 1:
                    item.setForeground(QColor("#64748b" if row_oos else "#0369a1"))
                elif c == 2:
                    item.setForeground(QColor("#9a3412" if row_oos else "#c2410c"))
                elif c == 3:
                    if txt.startswith("超"):
                        item.setForeground(QColor("#64748b"))
                    elif txt.startswith("★"):
                        item.setForeground(QColor("#b45309"))
                    elif txt.startswith("挡") or txt == "越界":
                        item.setForeground(QColor("#be123c"))
                    elif txt == "✓通":
                        item.setForeground(QColor("#047857"))
                    else:
                        item.setForeground(QColor("#64748b"))
            if abs(sol.angle_deg - self._custom_angle) < 0.06:
                matched_row = r

        # Auto-track dynamic strategies (高抛/半抛) when selected as active mode
        if self._strategy_mode in ("high", "half"):
            want_tag = "高抛" if self._strategy_mode == "high" else "半抛"
            dyn_idx = next((i for i, s in enumerate(self._table_solutions) if s.tag == want_tag), -1)
            if dyn_idx >= 0:
                matched_row = dyn_idx
                self._active_solution = self._table_solutions[dyn_idx]
                self._custom_angle = self._active_solution.angle_deg
                self._updating_ui = True
                self.sp_angle.setValue(self._custom_angle)
                self.sl_angle.setValue(int(round(self._custom_angle * 10)))
                self._updating_ui = False
            else:
                self._active_solution = None
        elif keep_custom:
            custom_sol = solve_force_for_angle(
                self._dx,
                self._dy,
                wind_eff,
                self._custom_angle,
                self._params,
                max_force=100.0,
                label=self._table_solutions[matched_row].label if matched_row >= 0 else f"指定 {self._custom_angle:.1f}°",
            )
            self._active_solution = custom_sol
        elif self._table_solutions:
            self._active_solution = self._table_solutions[0]
            matched_row = 0

        if matched_row >= 0:
            self.tbl_solutions.selectRow(matched_row)
        else:
            self.tbl_solutions.clearSelection()

        self._tiered_recs = recommend_tiered_shots(
            dx=self._dx,
            dy=self._dy,
            wind_eff=wind_eff,
            angle_min=self._config.angle_min,
            angle_max=self._config.angle_max,
            params=self._params,
            det=live_det if has_terrain else None,
            sector_min=sec_lo,
            sector_max=sec_hi,
        )

        self._update_active_obstruction(wind_eff)
        self._update_hero_card(self._active_solution)
        if self.isVisible():
            self._refresh_live_previews()
            if self._canvas_open:
                self._sync_canvas()
        self._sync_mini_hud()

    def _update_active_obstruction(self, wind_eff: float) -> None:
        self._active_obstruction = None
        self._suggested_clear_angle = None
        if self._last_live_frame is None or self._active_solution is None:
            return
        det = self._last_live_frame[2]
        if det.terrain_mask is None or det.self_dot is None or det.enemy_dot is None or det.box_width is None:
            return
        obs = check_trajectory_obstruction(det, self._active_solution, self._dx, self._dy, wind_eff, self._params)
        self._active_obstruction = obs
        if obs.blocked:
            # Find nearest clear preset strategy first
            clear_cands = [
                sol for sol, o in zip(self._table_solutions, self._table_obstructions) if not o.blocked
            ]
            if clear_cands:
                best = min(clear_cands, key=lambda s: abs(s.angle_deg - self._active_solution.angle_deg))
                self._suggested_clear_angle = best.angle_deg
            else:
                # Scan angle range (preferring higher arcs to clear buildings)
                lo = max(1, int(round(self._config.angle_min)))
                hi = min(89, int(round(self._config.angle_max)))
                for ang in range(hi, lo - 1, -2):
                    sol = solve_force_for_angle(self._dx, self._dy, wind_eff, float(ang), self._params)
                    if sol is not None:
                        o2 = check_trajectory_obstruction(det, sol, self._dx, self._dy, wind_eff, self._params)
                        if not o2.blocked:
                            self._suggested_clear_angle = float(ang)
                            break

    def _on_solution_row_selected(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._table_solutions):
            sol = self._table_solutions[row]
            self._strategy_mode = "high" if sol.tag == "高抛" else ("half" if sol.tag == "半抛" else "custom")
            self._active_solution = sol
            self._custom_angle = sol.angle_deg
            self._updating_ui = True
            self.sp_angle.setValue(sol.angle_deg)
            self.sl_angle.setValue(int(round(sol.angle_deg * 10)))
            self._updating_ui = False
            self.tbl_solutions.selectRow(row)
            self._update_active_obstruction(self._effective_wind())
            self._update_hero_card(sol)
            self._refresh_live_previews()
            self._sync_mini_hud()
            self._sync_canvas()

    def _update_hero_card(self, sol: Optional[ShotSolution]) -> None:
        facing_mismatch = self._dial_facing in (-1, 1) and self._facing in (-1, 1) and self._dial_facing != self._facing
        if facing_mismatch:
            self.lbl_hero_dir.setText("⚠ 需向右转身 →" if self._facing > 0 else "← 需向左转身 ⚠")
            self.lbl_hero_dir.setStyleSheet("color: #c2410c; font-weight: 700; font-size: 12px;")
        else:
            self.lbl_hero_dir.setText("向右发射 →" if self._facing > 0 else "← 向左发射")
            self.lbl_hero_dir.setStyleSheet("color: #047857; font-weight: 600; font-size: 12px;")
        if hasattr(self, "lbl_hero_dial"):
            sec_lo, sec_hi = self._active_dial_sector()
            sec_txt = f" · 红区 {sec_lo:.0f}°~{sec_hi:.0f}°" if (sec_lo is not None and sec_hi is not None) else ""
            if facing_mismatch and self._dial_angle_deg is not None:
                self.lbl_hero_dial.setText(
                    f"角盘 {self._dial_angle_deg:.0f}° · 朝向相反，请先转身"
                )
                self.lbl_hero_dial.setStyleSheet(
                    "background-color: #fff7ed; color: #c2410c; border: 1px solid #fdba74; "
                    "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 700;"
                )
                self.lbl_hero_dial.setVisible(True)
                self.btn_sync_dial.setVisible(False)
            elif self._live_dial_solution is not None and self._dial_facing == self._facing:
                d_obs = self._live_dial_obstruction
                if d_obs is not None and d_obs.blocked:
                    d_tag = "越界" if d_obs.out_of_bounds else f"⚠挡{d_obs.solid_distance_units:.1f}"
                    self.lbl_hero_dial.setStyleSheet(
                        "background-color: #fff1f2; color: #be123c; border: 1px solid #fecdd3; "
                        "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 700;"
                    )
                else:
                    d_tag = "✓通"
                    self.lbl_hero_dial.setStyleSheet(
                        "background-color: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; "
                        "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 700;"
                    )
                self.lbl_hero_dial.setText(
                    f"现角 {self._live_dial_solution.angle_deg:.0f}° → {self._live_dial_solution.force:.1f}力 {d_tag}{sec_txt}"
                )
                self.lbl_hero_dial.setVisible(True)
                self.btn_sync_dial.setVisible(True)
            elif self._dial_angle_deg is not None and self._dial_facing == self._facing:
                self.lbl_hero_dial.setText(f"现角 {self._dial_angle_deg:.0f}° · 100力内不可达{sec_txt}")
                self.lbl_hero_dial.setStyleSheet(
                    "background-color: #f8fafc; color: #475569; border: 1px solid #cbd5e1; "
                    "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600;"
                )
                self.lbl_hero_dial.setVisible(True)
                self.btn_sync_dial.setVisible(False)
            else:
                self.lbl_hero_dial.setVisible(False)
                self.btn_sync_dial.setVisible(False)

        if sol is None:
            self.lbl_hero_title.setText("100 力内不可达")
            self.lbl_hero_angle.setText(f"{self._custom_angle:.1f}°")
            self.lbl_hero_force.setText("--")
            self.lbl_obs_clear.setVisible(False)
            self.btn_avoid_obstacle.setVisible(False)
            return
        self.lbl_hero_title.setText(sol.label)
        self.lbl_hero_angle.setText(f"{sol.angle_deg:.1f}°")
        self.lbl_hero_force.setText(f"{sol.force:.1f}")

        if self._active_obstruction is None:
            self.lbl_obs_clear.setVisible(False)
            self.btn_avoid_obstacle.setVisible(False)
        elif self._active_obstruction.blocked:
            self.lbl_obs_clear.setVisible(False)
            if self._suggested_clear_angle is not None:
                self.btn_avoid_obstacle.setText(f"⚠ 挡路 · 切 {self._suggested_clear_angle:.0f}°")
                self.btn_avoid_obstacle.setEnabled(True)
            else:
                dig_rec = next((r for r in self._tiered_recs if r.is_dig_fallback), None)
                if dig_rec is not None:
                    self._suggested_clear_angle = dig_rec.solution.angle_deg
                    self.btn_avoid_obstacle.setText(f"★ 易穿 {dig_rec.solution.angle_deg:.0f}°")
                    self.btn_avoid_obstacle.setEnabled(True)
                else:
                    self.btn_avoid_obstacle.setText("⚠ 路径受阻")
                    self.btn_avoid_obstacle.setEnabled(False)
            self.btn_avoid_obstacle.setVisible(True)
        else:
            self.btn_avoid_obstacle.setVisible(False)
            self.lbl_obs_clear.setVisible(True)

    def _sync_canvas(self) -> None:
        all_sols = list(self._table_solutions)
        sel_idx = 0
        if self._active_solution is not None:
            found = next(
                (i for i, s in enumerate(all_sols) if abs(s.angle_deg - self._active_solution.angle_deg) < 0.06),
                -1,
            )
            if found >= 0:
                sel_idx = found
            else:
                all_sols.insert(0, self._active_solution)
                sel_idx = 0
        self.canvas.set_params_and_solutions(self._params, self._effective_wind(), all_sols, sel_idx)
