# -*- coding: utf-8 -*-
"""Dedicated Active PvP Combat AI Console (`⚔ 对战` — 全力争胜 · 智能越障与连发破掩体).

Separated cleanly from `🤖 挂机` (Daily AFK Quota/Sign-in Farming):
- Goal is 100% WINNING PvP / 1v1 matches (`为了赢`).
- NEVER opens `我的背包`, NEVER equips `禁忌血杯` (self-harm) or low-stat drop gear (`探索镜片` / `蔚蓝之星`).
- Works immediately whether started mid-battle (instant takeover) or in a waiting room.
- Prioritizes `+2 连发` bunker-busting when obstacles block direct lines of sight, or high-lob obstacle
  bypassing (`高抛越障`) when reachable inside the weapon's live slope-adjusted red sector.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..adb_driver import AdbDevice, AdbDriver, discover_adb_executable
from ..auto_farm import AutoFarmConfig, AutoFarmStats, SniperAutoFarmer
from ..profiles import AppConfig, get_app_dir, is_dev_unlimited_recording, is_pure_release_build
from .ui_mailbox import UiMailbox


def _section_title(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        "color: #0f172a; font-size: 13px; font-weight: 700; "
        "border-left: 3px solid #dc2626; padding-left: 7px;"
    )
    return lbl


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("color: #334155; font-size: 12px; font-weight: 600;")
    return lbl


class BattleAiPanel(QWidget):
    """Top-level Active PvP Combat AI workspace (`⚔ 对战`)."""

    runningChanged = Signal(bool)

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        *,
        can_start_check: Optional[Callable[[], Tuple[bool, str]]] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._can_start_check = can_start_check
        self._adb_path_str: str = config.farm_adb_path or (discover_adb_executable() or "")
        self._farmer: Optional[SniperAutoFarmer] = None
        self._last_stats = AutoFarmStats()
        self._refreshing_devices = False
        self._pure_release: bool = is_pure_release_build()
        self._dev_unlimited: bool = is_dev_unlimited_recording()
        self._debug_dir: Optional[Path] = (
            None if self._pure_release else (get_app_dir() / "battle_logs" / "auto_farm")
        )
        self._last_preview_frame_u8: Optional[np.ndarray] = None
        self._mailbox = UiMailbox(max_preview_h=360, max_logs=400)

        self._build_ui()
        self._load_from_config()

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._refresh_elapsed_label)

        self._ui_poll_timer = QTimer(self)
        self._ui_poll_timer.setInterval(80)
        self._ui_poll_timer.timeout.connect(self._drain_ui_events)
        self._ui_poll_timer.start()

    @property
    def is_running(self) -> bool:
        return self._farmer is not None and self._farmer.is_running

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        # =====================================================================
        # Top Action Bar: Functional Match Scope Controls + Start/Stop Action
        # =====================================================================
        header_card = QFrame()
        header_card.setObjectName("Card")
        hbar = QHBoxLayout(header_card)
        hbar.setContentsMargins(14, 10, 14, 10)
        hbar.setSpacing(12)

        self.sp_max_matches = QSpinBox()
        self.sp_max_matches.setRange(0, 999)
        self.sp_max_matches.setSpecialValueText("持续连战")
        self.sp_max_matches.setSuffix(" 局")
        self.sp_max_matches.setMinimumSize(102, 32)
        self.sp_max_matches.setToolTip("默认 1 局（打完当前对战自动停止）；设为 0 可在房间内连续自动匹配对战")

        self.chk_auto_start_room = QCheckBox("在房间自动点【开始游戏】")
        self.chk_auto_start_room.setChecked(True)
        self.chk_auto_start_room.setStyleSheet("font-size: 12px; font-weight: 600;")

        hbar.addWidget(_field_label("连战局数"))
        hbar.addWidget(self.sp_max_matches)
        hbar.addWidget(self.chk_auto_start_room)
        hbar.addStretch(1)

        self.btn_toggle = QPushButton("⚔ 开始 AI 自动对战 (F4)")
        self.btn_toggle.setObjectName("PrimaryBtn")
        self.btn_toggle.setMinimumSize(224, 38)
        self.btn_toggle.setStyleSheet("font-size: 13px; font-weight: 700; padding: 6px 18px;")
        self.btn_toggle.clicked.connect(self.toggle_combat)

        self.btn_open_dbg = QPushButton("对战截图")
        self.btn_open_dbg.setObjectName("MiniBtn")
        self.btn_open_dbg.setMinimumHeight(38)
        self.btn_open_dbg.setStyleSheet("font-size: 12px; font-weight: 600; padding: 6px 14px;")
        self.btn_open_dbg.setToolTip("打开对战诊断截图与出招日志目录")
        self.btn_open_dbg.clicked.connect(self._open_debug_dir)

        hbar.addWidget(self.btn_toggle)
        self.btn_open_dbg.setVisible(False)
        outer.addWidget(header_card)

        # =====================================================================
        # Two-Column Workspace (Left: Device & Tactical Controls, Right: Monitor)
        # =====================================================================
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        left_col = QWidget()
        left_col.setMinimumWidth(456)
        left_col.setMaximumWidth(516)
        left_lay = QVBoxLayout(left_col)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(12)

        # ---- Card 1: ADB Emulator Target ----
        dev_card = QFrame()
        dev_card.setObjectName("Card")
        dev_lay = QVBoxLayout(dev_card)
        dev_lay.setContentsMargins(16, 14, 16, 14)
        dev_lay.setSpacing(10)
        dev_lay.addWidget(_section_title("模拟器连接"))

        dev_row = QHBoxLayout()
        dev_row.setSpacing(8)
        self.cb_device = QComboBox()
        self.cb_device.setMinimumHeight(30)
        self.btn_refresh_dev = QPushButton("刷新设备")
        self.btn_refresh_dev.setObjectName("MiniBtn")
        self.btn_refresh_dev.setMinimumHeight(30)
        self.btn_refresh_dev.clicked.connect(self.refresh_devices_async)

        self.btn_browse_adb = QPushButton("指定ADB")
        self.btn_browse_adb.setObjectName("MiniBtn")
        self.btn_browse_adb.setMinimumHeight(30)
        self.btn_browse_adb.clicked.connect(self._browse_adb)

        dev_row.addWidget(_field_label("模拟器"))
        dev_row.addWidget(self.cb_device, 1)
        dev_row.addWidget(self.btn_refresh_dev)
        dev_row.addWidget(self.btn_browse_adb)
        dev_lay.addLayout(dev_row)

        self.lbl_adb_status = QLabel("点击【刷新设备】或直接按上方【开始 AI 自动对战】自动连接在线模拟器")
        self.lbl_adb_status.setWordWrap(True)
        self.lbl_adb_status.setStyleSheet(
            "background-color: #f8fafc; color: #334155; border: 1px solid #cbd5e1; "
            "border-radius: 6px; padding: 7px 10px; font-size: 11.5px;"
        )
        dev_lay.addWidget(self.lbl_adb_status)

        left_lay.addWidget(dev_card)

        # ---- Card 2: Weapon Sector, Slope Walk & Stamina Combo Strategy ----
        tac_card = QFrame()
        tac_card.setObjectName("Card")
        tac_lay = QVBoxLayout(tac_card)
        tac_lay.setContentsMargins(16, 14, 16, 14)
        tac_lay.setSpacing(12)
        tac_lay.addWidget(_section_title("武器角度、斜坡走位与体力连招策略"))

        tac_row = QHBoxLayout()
        tac_row.setSpacing(8)
        self.cb_tactic = QComboBox()
        self.cb_tactic.setMinimumHeight(30)
        self.cb_tactic.addItem(
            "智能越障 + 破掩体（优先武器允许角越障，厚障双+2强穿）",
            "smart_siege",
        )
        self.cb_tactic.addItem(
            "高抛吊射优先（武器扇区内高仰角灌顶 + 满体力连招）",
            "high_lob",
        )
        tac_row.addWidget(_field_label("弹道策略"))
        tac_row.addWidget(self.cb_tactic, 1)
        tac_lay.addLayout(tac_row)

        self.chk_slope_walk = QCheckBox("武器允许角度受限或被挡时，自动左右走位找斜坡拓展角度")
        self.chk_slope_walk.setChecked(True)
        self.chk_slope_walk.setStyleSheet("font-size: 12px; font-weight: 600;")

        self.chk_use_props = QCheckBox("直击优先双 +43% 增伤，被掩体挡住再自动切换 +2 / 双 +2 破掩体")
        self.chk_use_props.setChecked(True)
        self.chk_use_props.setStyleSheet("font-size: 12px; font-weight: 600;")

        self.chk_use_ult = QCheckBox("怒气满（必杀键冒金火）直接释放大招（不叠道具省体力）")
        self.chk_use_ult.setChecked(True)
        self.chk_use_ult.setStyleSheet("font-size: 12px; font-weight: 600;")

        tac_lay.addWidget(self.chk_slope_walk)
        tac_lay.addWidget(self.chk_use_props)
        tac_lay.addWidget(self.chk_use_ult)

        misc_row = QHBoxLayout()
        misc_row.setSpacing(12)
        self.chk_popups = QCheckBox("自动关结算弹窗")
        self.chk_popups.setChecked(True)
        self.chk_quick_flip = QCheckBox("赛后翻牌加速")
        self.chk_quick_flip.setChecked(True)
        self.chk_debug_save = QCheckBox("保存诊断截图")
        self.chk_debug_save.setChecked(not self._pure_release)
        for chk in (self.chk_popups, self.chk_quick_flip):
            chk.setStyleSheet("font-size: 11.5px;")
            misc_row.addWidget(chk)
        self.chk_debug_save.setStyleSheet("font-size: 11.5px;")
        self.chk_debug_save.setVisible(False)
        misc_row.addStretch(1)
        tac_lay.addLayout(misc_row)
        tac_lay.addStretch(1)

        left_lay.addWidget(tac_card, 1)
        body.addWidget(left_col, 0)

        # ---------------------------------------------------------------------
        # RIGHT COLUMN: Live Tactical Combat Preview & Rolling Decision Log
        # ---------------------------------------------------------------------
        right_col = QWidget()
        right_lay = QVBoxLayout(right_col)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        stat_card = QFrame()
        stat_card.setObjectName("Card")
        stat_lay = QVBoxLayout(stat_card)
        stat_lay.setContentsMargins(14, 12, 14, 12)
        stat_lay.setSpacing(8)

        st_top = QHBoxLayout()
        self.lbl_state = QLabel("● 待命中")
        self.lbl_state.setStyleSheet("color: #64748b; font-size: 14px; font-weight: 700;")
        self.lbl_elapsed = QLabel("00:00")
        self.lbl_elapsed.setStyleSheet(
            "background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; "
            "border-radius: 5px; padding: 2px 8px; font-size: 12px; font-family: Consolas; font-weight: 700;"
        )
        st_top.addWidget(self.lbl_state, 1)
        st_top.addWidget(self.lbl_elapsed)
        stat_lay.addLayout(st_top)

        self.lbl_detail = QLabel("在房间或战斗中点击右上角【开始 AI 自动对战 (F4)】，AI 将自动解算风力地形并使用连发爆发争胜。")
        self.lbl_detail.setStyleSheet("color: #334155; font-size: 12px;")
        self.lbl_detail.setWordWrap(True)
        stat_lay.addWidget(self.lbl_detail)

        self.lbl_counters = QLabel("已完成 0 局  ·  真弹道强攻 0 次  ·  关弹窗 0  ·  最近实测红标力度 --")
        self.lbl_counters.setStyleSheet(
            "background-color: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; "
            "border-radius: 6px; padding: 5px 10px; font-size: 11.5px; font-weight: 700;"
        )
        stat_lay.addWidget(self.lbl_counters)

        self.lbl_preview = QLabel("实战画面监控（实时显示角度盘闭环调角、障碍物判定与出招画面）")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(400, 236)
        self.lbl_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.lbl_preview.setStyleSheet(
            "background: #0f172a; border: 1px solid #334155; border-radius: 8px; "
            "color: #94a3b8; font-size: 12px;"
        )
        stat_lay.addWidget(self.lbl_preview, 1)
        right_lay.addWidget(stat_card, 3)

        log_card = QFrame()
        log_card.setObjectName("Card")
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(14, 10, 14, 12)
        log_lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        log_hdr.addWidget(_section_title("实时弹道解算与连招日志"))
        log_hdr.addStretch(1)
        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.setObjectName("MiniBtn")
        btn_clear_log.clicked.connect(lambda: self.txt_log.clear())
        log_hdr.addWidget(btn_clear_log)
        log_lay.addLayout(log_hdr)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMinimumHeight(145)
        self.txt_log.setMaximumBlockCount(400)
        self.txt_log.setPlaceholderText("每回合将在此实时输出：敌我屏距/高差/风效、掩体越障/破障判定、+2连发连招与红标蓄力反馈...")
        self.txt_log.setStyleSheet(
            "background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px; "
            "color: #1e293b; font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11.5px;"
        )
        log_lay.addWidget(self.txt_log, 1)
        right_lay.addWidget(log_card, 2)

        body.addWidget(right_col, 1)
        outer.addLayout(body, 1)

    def _selected_serial(self) -> str:
        idx = self.cb_device.currentIndex()
        if idx >= 0:
            data = self.cb_device.itemData(idx)
            if isinstance(data, str):
                return data.strip()
        return ""

    def _load_from_config(self) -> None:
        self._adb_path_str = self._config.farm_adb_path or (discover_adb_executable() or "")
        self.cb_device.clear()
        if self._config.farm_device_serial:
            self.cb_device.addItem(self._config.farm_device_serial, self._config.farm_device_serial)
        else:
            self.cb_device.addItem("自动探测在线模拟器...", "")

        t_idx = self.cb_tactic.findData(self._config.pvp_tactic)
        if t_idx >= 0:
            self.cb_tactic.setCurrentIndex(t_idx)
        self.chk_slope_walk.setChecked(self._config.pvp_allow_slope_walk)
        self.chk_use_props.setChecked(self._config.pvp_use_props)
        self.chk_use_ult.setChecked(self._config.pvp_use_ult)
        self.sp_max_matches.setValue(self._config.pvp_max_matches)
        self.chk_auto_start_room.setChecked(self._config.pvp_auto_start_room)
        self.chk_quick_flip.setChecked(self._config.pvp_quick_flip)
        self.chk_popups.setChecked(self._config.pvp_auto_popups)

    def _save_to_config(self) -> None:
        if self._adb_path_str.strip():
            self._config.farm_adb_path = self._adb_path_str.strip()
        sel_ser = self._selected_serial()
        if sel_ser:
            self._config.farm_device_serial = sel_ser
        self._config.pvp_tactic = str(self.cb_tactic.currentData() or "smart_siege")
        self._config.pvp_allow_slope_walk = bool(self.chk_slope_walk.isChecked())
        self._config.pvp_use_props = bool(self.chk_use_props.isChecked())
        self._config.pvp_use_ult = bool(self.chk_use_ult.isChecked())
        self._config.pvp_max_matches = int(self.sp_max_matches.value())
        self._config.pvp_auto_start_room = bool(self.chk_auto_start_room.isChecked())
        self._config.pvp_quick_flip = bool(self.chk_quick_flip.isChecked())
        self._config.pvp_auto_popups = bool(self.chk_popups.isChecked())
        self._config.save()

    def build_combat_config(self) -> AutoFarmConfig:
        self._save_to_config()
        prof_params = self._config.get_profile(self._config.active_profile).params
        return AutoFarmConfig(
            adb_path=self._adb_path_str.strip(),
            device_serial=self._selected_serial(),
            combat_mode="ballistic_ai",
            ballistic_tactic=str(self.cb_tactic.currentData() or "smart_siege"),
            ballistic_allow_slope_walk=bool(self.chk_slope_walk.isChecked()),
            ballistic_all_in_props=bool(self.chk_use_props.isChecked()),
            ballistic_use_ultimate=bool(self.chk_use_ult.isChecked()),
            auto_start_in_room=bool(self.chk_auto_start_room.isChecked()),
            physics_params=prof_params,
            max_matches=int(self.sp_max_matches.value()),
            auto_dismiss_popups=bool(self.chk_popups.isChecked()),
            quick_flip_card=bool(self.chk_quick_flip.isChecked()),
            save_debug_screens=(False if self._pure_release else bool(self.chk_debug_save.isChecked())),
            fallback_team=self._config.self_team,
            units_per_screen=prof_params.units_per_screen,
        )

    def _browse_adb(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模拟器自带 adb.exe",
            self._adb_path_str or "C:\\",
            "ADB 可执行文件 (adb.exe HD-Adb.exe nox_adb.exe);;所有文件 (*.*)",
        )
        if path:
            self._adb_path_str = path
            self._save_to_config()
            self.refresh_devices_async()

    def refresh_devices_async(self) -> None:
        if self._refreshing_devices:
            return
        self._refreshing_devices = True
        self.btn_refresh_dev.setEnabled(False)
        self.lbl_adb_status.setText("◐ 正在扫描在线模拟器 ADB 设备...")
        self.lbl_adb_status.setStyleSheet(
            "background-color: #fffbeb; color: #b45309; border: 1px solid #fde68a; "
            "border-radius: 6px; padding: 7px 10px; font-size: 11.5px;"
        )
        pref = self._adb_path_str.strip()

        def _worker() -> None:
            drv = AdbDriver(adb_path=pref)
            resolved = drv.ensure_adb_path() or ""
            devs = drv.list_devices(auto_connect=True) if resolved else []
            for d in devs:
                drv.serial = d.serial
                w, h = drv.query_wm_size()
                d.width, d.height = w, h
            err = "" if devs else (drv.last_error or "未检测到运行中的模拟器")
            self._mailbox.post_event("devices", (devs, resolved, err))

        threading.Thread(target=_worker, name="tnt-pvp-adb-scan", daemon=True).start()

    def _on_devices_loaded(self, devs: List[AdbDevice], resolved_adb: str, err: str) -> None:
        self._refreshing_devices = False
        self.btn_refresh_dev.setEnabled(True)
        if resolved_adb and not self._adb_path_str.strip():
            self._adb_path_str = resolved_adb
        prev = self._selected_serial() or self._config.farm_device_serial
        self.cb_device.clear()
        if devs:
            sel_idx = 0
            for i, d in enumerate(devs):
                self.cb_device.addItem(d.display_label, d.serial)
                if prev and d.serial == prev:
                    sel_idx = i
            self.cb_device.setCurrentIndex(sel_idx)
            adb_short = Path(resolved_adb).parent.name + "\\" + Path(resolved_adb).name if resolved_adb else "adb"
            self.lbl_adb_status.setText(f"✓ 已就绪 {len(devs)} 台在线模拟器 · {adb_short}")
            self.lbl_adb_status.setStyleSheet(
                "background-color: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; "
                "border-radius: 6px; padding: 7px 10px; font-size: 11.5px; font-weight: 600;"
            )
        else:
            self.cb_device.addItem("未检测到在线模拟器", "")
            self.cb_device.setCurrentIndex(0)
            self.lbl_adb_status.setText(f"○ {err}")
            self.lbl_adb_status.setStyleSheet(
                "background-color: #fef2f2; color: #dc2626; border: 1px solid #fecaca; "
                "border-radius: 6px; padding: 7px 10px; font-size: 11.5px;"
            )

    def toggle_combat(self) -> None:
        if self.is_running:
            self.stop_combat("用户点击/按 F4 停止 AI 对战")
        else:
            self.start_combat()

    def start_combat(self) -> bool:
        if self.is_running:
            return False
        if self._can_start_check is not None:
            allowed, msg = self._can_start_check()
            if not allowed:
                QMessageBox.warning(self, "已有任务运行中", msg)
                return False

        cfg = self.build_combat_config()
        self._lock_running_ui(True)
        self._append_log("⚔ 启动【AI 主动对战 · 全力争胜】模式（不查背包、保留当前最强主力装备）...")
        self._farmer = SniperAutoFarmer(
            cfg,
            debug_dir=self._debug_dir,
            on_log=self._mailbox.post_log,
            on_stats=self._mailbox.post_stats,
            on_frame=self._mailbox.post_frame,
            on_stopped=self._mailbox.post_stopped,
        )
        ok = self._farmer.start()
        if ok:
            self._elapsed_timer.start()
            self.runningChanged.emit(True)
        else:
            self._lock_running_ui(False)
        return ok

    def _drain_ui_events(self) -> None:
        logs, stats, frame_pair, stopped, events = self._mailbox.drain()
        for line in logs:
            self._append_log(line)
        if stats is not None:
            self._apply_stats(stats)
        if frame_pair is not None:
            self._update_preview(frame_pair[0], frame_pair[1])
        for kind, payload in events:
            if kind == "devices":
                self._on_devices_loaded(*payload)
        for reason in stopped:
            self._on_worker_stopped(reason)

    def stop_combat(self, reason: str = "用户停止") -> None:
        if self._farmer is not None and self._farmer.is_running:
            self._farmer.stop(reason)

    def shutdown(self) -> None:
        self._ui_poll_timer.stop()
        self._elapsed_timer.stop()
        if self._farmer is not None and self._farmer.is_running:
            self._farmer.stop("软件关闭")
            self._farmer.join(timeout=3.0)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._ui_poll_timer.stop()
        self._elapsed_timer.stop()
        super().closeEvent(event)

    def _lock_running_ui(self, locked: bool) -> None:
        for w in (
            self.cb_device,
            self.btn_refresh_dev,
            self.btn_browse_adb,
            self.sp_max_matches,
            self.chk_auto_start_room,
            self.cb_tactic,
            self.chk_slope_walk,
            self.chk_use_props,
            self.chk_use_ult,
            self.chk_popups,
            self.chk_quick_flip,
            self.chk_debug_save,
        ):
            w.setEnabled(not locked)

        if locked:
            self.btn_toggle.setText("■ 急停 AI 对战 (F4)")
            self.btn_toggle.setObjectName("DangerBtn")
        else:
            self.btn_toggle.setText("⚔ 开始 AI 自动对战 (F4)")
            self.btn_toggle.setObjectName("PrimaryBtn")
        self.btn_toggle.style().unpolish(self.btn_toggle)
        self.btn_toggle.style().polish(self.btn_toggle)

    def _on_worker_stopped(self, reason: str) -> None:
        self._elapsed_timer.stop()
        self._lock_running_ui(False)
        if reason:
            self.lbl_detail.setText(reason)
        self.runningChanged.emit(False)

    def _append_log(self, line: str) -> None:
        self.txt_log.appendPlainText(line)
        if self._debug_dir is None:
            return
        try:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            log_path = self._debug_dir / "auto_farm.log"
            if log_path.exists() and log_path.stat().st_size > 2_097_152:
                tail = log_path.read_bytes()[-1_048_576:]
                nl = tail.find(b"\n")
                log_path.write_bytes(tail[nl + 1 :] if nl >= 0 else tail)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line.rstrip("\r\n") + "\n")
        except Exception:
            pass

    def _apply_stats(self, st: AutoFarmStats) -> None:
        self._last_stats = st
        col = {
            "IDLE": "#64748b",
            "ERROR": "#dc2626",
            "PAUSED": "#d97706",
            "DONE": "#059669",
        }.get(st.state, "#dc2626")
        self.lbl_state.setText(f"● {st.state_label}")
        self.lbl_state.setStyleSheet(f"color: {col}; font-size: 14px; font-weight: 700;")
        if st.detail:
            self.lbl_detail.setText(st.detail)
        pm_s = f"{st.last_power_mark:.1f}" if st.last_power_mark is not None else "--"
        self.lbl_counters.setText(
            f"已完成 {st.matches_completed} 局  ·  真弹道强攻 {st.ballistic_shots} 次  ·  "
            f"关弹窗 {st.popups_dismissed}  ·  最近实测红标力度 {pm_s}"
        )
        self._refresh_elapsed_label()

    def _refresh_elapsed_label(self) -> None:
        sec = int(self._last_stats.elapsed_s())
        mm, ss = divmod(sec, 60)
        hh, mm = divmod(mm, 60)
        self.lbl_elapsed.setText(f"{hh:02d}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}")

    def _update_preview(self, frame_u8: np.ndarray, target_norm: Optional[Tuple[float, float]]) -> None:
        if frame_u8 is None or frame_u8.ndim != 3:
            return
        self._last_preview_frame_u8 = frame_u8
        h, w, _ = frame_u8.shape
        arr = np.ascontiguousarray(frame_u8, dtype=np.uint8)
        raw = arr.tobytes()
        qi = QImage(raw, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        scaled = qi.scaled(
            max(240, self.lbl_preview.width() - 8),
            max(135, self.lbl_preview.height() - 8),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        if target_norm is not None:
            tx = int(round(target_norm[0] * scaled.width()))
            ty = int(round(target_norm[1] * scaled.height()))
            pa = QPainter(scaled)
            pa.setRenderHint(QPainter.RenderHint.Antialiasing)
            pa.setPen(QPen(QColor("#ef4444"), 2))
            pa.drawEllipse(tx - 11, ty - 11, 22, 22)
            pa.drawLine(tx - 16, ty, tx + 16, ty)
            pa.drawLine(tx, ty - 16, tx, ty + 16)
            pa.end()
        self.lbl_preview.setPixmap(QPixmap.fromImage(scaled))

    def _open_debug_dir(self) -> None:
        if self._debug_dir is None:
            return
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._debug_dir)))
