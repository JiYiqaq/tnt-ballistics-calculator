# -*- coding: utf-8 -*-
"""Clean single-page Settings dialog for TNT Ballistics Calculator."""

from __future__ import annotations

import threading
from typing import List, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..adb_driver import AdbDevice, AdbDriver
from ..physics import PhysicsParams
from ..profiles import is_dev_unlimited_recording, is_pure_release_build
from ..version import APP_VERSION


class SettingsDialog(QDialog):
    """Houses non-combat settings so the main calculator stays ultra-clean."""

    profileSelected = Signal(str)
    unitsPerScreenChanged = Signal(float)
    angleBoundsChanged = Signal(float, float)
    globalHotkeyToggled = Signal(bool)
    autoMiniHudToggled = Signal(bool)
    recordMatchesToggled = Signal(bool)
    captureModeChanged = Signal(str)
    adbDeviceSelected = Signal(str, str)  # (adb_path, serial)
    openLogsRequested = Signal()
    exportFeedbackRequested = Signal()

    _adbDevicesLoaded = Signal(list, str, str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        pure_release: Optional[bool] = None,
    ) -> None:
        super().__init__(parent)
        self._pure_release = is_pure_release_build() if pure_release is None else bool(pure_release)
        self._dev_unlimited = is_dev_unlimited_recording()
        self.setWindowTitle(f"设置 · v{APP_VERSION}")
        self.resize(700, 445)
        self.setMinimumSize(640, 410)
        self._updating = False
        self._adb_path = ""
        self._adb_scanning = False
        self._adbDevicesLoaded.connect(self._on_adb_devices_loaded)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        box = QGroupBox("基础与采集设置")
        form = QFormLayout(box)
        form.setSpacing(10)

        self.cb_profile = QComboBox()
        self.cb_profile.currentTextChanged.connect(self._on_profile_changed)
        form.addRow("当前物理档位:", self.cb_profile)

        self.cb_ups = QComboBox()
        self.cb_ups.addItems(["12 距 / 屏（默认，腾讯 TNT 标准）", "10 距 / 屏（10 格习惯）", "20 距 / 屏（半抛细格）"])
        self.cb_ups.currentIndexChanged.connect(self._on_ups_changed)
        form.addRow("一屏距离划分:", self.cb_ups)

        ang_row = QHBoxLayout()
        self.sp_ang_min = QSpinBox()
        self.sp_ang_min.setRange(1, 80)
        self.sp_ang_min.setSuffix("°")
        self.sp_ang_min.valueChanged.connect(self._on_bounds_changed)
        self.sp_ang_max = QSpinBox()
        self.sp_ang_max.setRange(10, 89)
        self.sp_ang_max.setSuffix("°")
        self.sp_ang_max.valueChanged.connect(self._on_bounds_changed)
        ang_row.addWidget(self.sp_ang_min)
        ang_row.addWidget(QLabel("至"))
        ang_row.addWidget(self.sp_ang_max)
        ang_row.addStretch()
        form.addRow("武器可调角度范围:", ang_row)

        self.chk_global_hk = QCheckBox("启用全局热键（F2 开关实时识别、F3 手动框选、F4 启停/急停挂机）")
        self.chk_global_hk.toggled.connect(self.globalHotkeyToggled.emit)
        form.addRow("快捷键:", self.chk_global_hk)

        self.chk_auto_mini_hud = QCheckBox("开启实时识别时自动缩小为迷你浮窗（仅显示角度与力度，不挡游戏画面）")
        self.chk_auto_mini_hud.toggled.connect(self.autoMiniHudToggled.emit)
        form.addRow("迷你浮窗:", self.chk_auto_mini_hud)

        rec_label = (
            "全量自动采集画面、点击/按键与对局数据（开发者无限模式）"
            if self._dev_unlimited
            else "后台完整记录最近 100 局对局与 10 次辅助会话（超限自动删最早）"
        )
        self.chk_record_matches = QCheckBox(rec_label)
        self.chk_record_matches.toggled.connect(self.recordMatchesToggled.emit)
        self.btn_export_feedback = QPushButton("导出反馈包")
        self.btn_export_feedback.setObjectName("MiniBtn")
        self.btn_export_feedback.setToolTip("一键在桌面生成脱敏问题反馈压缩包（含版本号与最近对局，绝不含账号密码）")
        self.btn_export_feedback.clicked.connect(self.exportFeedbackRequested.emit)
        self.btn_open_logs = QPushButton("打开记录目录")
        self.btn_open_logs.setObjectName("MiniBtn")
        self.btn_open_logs.clicked.connect(self.openLogsRequested.emit)
        if not self._pure_release:
            log_row = QHBoxLayout()
            log_row.addWidget(self.chk_record_matches, 1)
            log_row.addWidget(self.btn_export_feedback)
            self.btn_open_logs.setVisible(False)
            form.addRow("诊断与反馈:", log_row)
        else:
            self.chk_record_matches.setChecked(False)
            self.chk_record_matches.setVisible(False)
            self.btn_open_logs.setVisible(False)
            self.btn_export_feedback.setVisible(False)

        self.lbl_scale_info = QLabel("")
        self.lbl_scale_info.setStyleSheet("color: #475569;")
        form.addRow("当前监控区:", self.lbl_scale_info)

        cap_row = QHBoxLayout()
        self.cb_capture_mode = QComboBox()
        self.cb_capture_mode.addItem("自动寻窗（推荐通用）", "auto")
        self.cb_capture_mode.addItem("ADB 原生帧缓冲（只读·无按键浮层·防遮挡）", "adb")
        self.cb_capture_mode.addItem("手动框选 (F3)", "manual")
        self.cb_capture_mode.currentIndexChanged.connect(self._on_capture_mode_changed)

        self.cb_adb_dev = QComboBox()
        self.cb_adb_dev.setMinimumWidth(180)
        self.cb_adb_dev.addItem("自动连接首个在线模拟器", "")
        self.cb_adb_dev.currentIndexChanged.connect(self._on_adb_dev_changed)

        self.btn_refresh_adb = QPushButton("探测 ADB")
        self.btn_refresh_adb.setObjectName("MiniBtn")
        self.btn_refresh_adb.setToolTip("扫描在线雷电/MuMu等模拟器的只读 ADB 帧缓冲设备")
        self.btn_refresh_adb.clicked.connect(self._refresh_adb_devices_async)

        cap_row.addWidget(self.cb_capture_mode, 2)
        cap_row.addWidget(self.cb_adb_dev, 2)
        cap_row.addWidget(self.btn_refresh_adb)
        form.addRow("画面采集源:", cap_row)

        lay.addWidget(box)

        tip = QLabel(
            "零配置实时自动计算说明：\n"
            "1. 默认【自动寻窗】打开雷电/MuMu/蓝叠/夜神/逍遥等模拟器或游戏窗口后，直接按 F2 即可自动锁窗跟随。\n"
            "2. 若使用雷电/MuMu模拟器且担心按键映射浮层、DPI 缩放模糊或窗口被局部遮挡，可切换为【ADB 原生帧缓冲】——纯只读抓帧（不发送任何点击/按键），画面 1:1 零干扰。\n"
            "3. 系统会在对局中自动按战斗信息首行与顶部头像框锁定红/蓝阵营，支持主画面血条高精度近距融合、朝向转身提醒及实发力度误差反馈。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(
            "background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 11px; color: #1e3a8a;"
        )
        lay.addWidget(tip)
        lay.addStretch()

        bot = QHBoxLayout()
        bot.addStretch()
        btn_close = QPushButton("关闭")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        bot.addWidget(btn_close)
        lay.addLayout(bot)

    def sync_state(
        self,
        params: PhysicsParams,
        profile_names: List[str],
        active_name: str,
        angle_min: float,
        angle_max: float,
        screen_px: float,
        global_hotkey: bool,
        game_region: Optional[List[int]] = None,
        capture_source: str = "自动寻窗",
        auto_mini_hud: bool = True,
        record_matches: bool = True,
        capture_mode: str = "auto",
        adb_path: str = "",
        adb_serial: str = "",
    ) -> None:
        self._updating = True
        self._adb_path = adb_path
        self.cb_profile.clear()
        for nm in profile_names:
            self.cb_profile.addItem(nm)
        idx = self.cb_profile.findText(active_name)
        if idx >= 0:
            self.cb_profile.setCurrentIndex(idx)

        ups = round(params.units_per_screen)
        self.cb_ups.setCurrentIndex(0 if ups == 12 else (1 if ups <= 10 else 2))
        self.sp_ang_min.setValue(int(angle_min))
        self.sp_ang_max.setValue(int(angle_max))
        self.chk_global_hk.setChecked(global_hotkey)
        self.chk_auto_mini_hud.setChecked(auto_mini_hud)
        self.chk_record_matches.setChecked(False if self._pure_release else record_matches)

        cm_idx = self.cb_capture_mode.findData(capture_mode if capture_mode in ("auto", "adb", "manual") else "auto")
        if cm_idx >= 0:
            self.cb_capture_mode.setCurrentIndex(cm_idx)
        is_adb = capture_mode == "adb"
        self.cb_adb_dev.setEnabled(is_adb)
        self.btn_refresh_adb.setEnabled(is_adb)
        if adb_serial and self.cb_adb_dev.findData(adb_serial) < 0:
            self.cb_adb_dev.addItem(adb_serial, adb_serial)
        dev_idx = self.cb_adb_dev.findData(adb_serial)
        if dev_idx >= 0:
            self.cb_adb_dev.setCurrentIndex(dev_idx)

        reg_txt = (
            f"{capture_source} ({game_region[2]}×{game_region[3]} @ {game_region[0]},{game_region[1]})"
            if game_region
            else f"{capture_source}"
        )
        self.lbl_scale_info.setText(f"{reg_txt} | 1屏={params.units_per_screen:g}距 | 风力 k_w={params.wind_accel:.5f}")
        self._updating = False

    def _on_profile_changed(self, name: str) -> None:
        if not self._updating and name:
            self.profileSelected.emit(name)

    def _on_ups_changed(self, idx: int) -> None:
        if not self._updating:
            self.unitsPerScreenChanged.emit((12.0, 10.0, 20.0)[idx])

    def _on_bounds_changed(self) -> None:
        if self._updating:
            return
        lo, hi = self.sp_ang_min.value(), self.sp_ang_max.value()
        if lo < hi:
            self.angleBoundsChanged.emit(float(lo), float(hi))

    def _on_capture_mode_changed(self, idx: int) -> None:
        mode = self.cb_capture_mode.itemData(idx)
        is_adb = mode == "adb"
        self.cb_adb_dev.setEnabled(is_adb)
        self.btn_refresh_adb.setEnabled(is_adb)
        if not self._updating and isinstance(mode, str):
            self.captureModeChanged.emit(mode)
            if is_adb and self.cb_adb_dev.count() <= 1:
                self._refresh_adb_devices_async()

    def _on_adb_dev_changed(self, idx: int) -> None:
        if self._updating:
            return
        serial = self.cb_adb_dev.itemData(idx)
        if isinstance(serial, str):
            self.adbDeviceSelected.emit(self._adb_path, serial)

    def _refresh_adb_devices_async(self) -> None:
        if self._adb_scanning:
            return
        self._adb_scanning = True
        self.btn_refresh_adb.setEnabled(False)
        self.btn_refresh_adb.setText("探测中...")
        pref = self._adb_path

        def _worker() -> None:
            drv = AdbDriver(adb_path=pref)
            resolved = drv.ensure_adb_path() or ""
            devs = drv.list_devices(auto_connect=True) if resolved else []
            for d in devs:
                drv.serial = d.serial
                w, h = drv.query_wm_size()
                d.width, d.height = w, h
            err = "" if devs else (drv.last_error or "未检测到在线模拟器")
            self._adbDevicesLoaded.emit(devs, resolved, err)

        threading.Thread(target=_worker, name="tnt-settings-adb-scan", daemon=True).start()

    def _on_adb_devices_loaded(self, devs: List[AdbDevice], resolved_adb: str, err: str) -> None:
        self._adb_scanning = False
        self.btn_refresh_adb.setText("探测 ADB")
        self.btn_refresh_adb.setEnabled(self.cb_capture_mode.currentData() == "adb")
        if resolved_adb and not self._adb_path:
            self._adb_path = resolved_adb
        prev = self.cb_adb_dev.currentData()
        self._updating = True
        self.cb_adb_dev.clear()
        self.cb_adb_dev.addItem("自动连接首个在线模拟器", "")
        sel_idx = 0
        for d in devs:
            self.cb_adb_dev.addItem(d.display_label, d.serial)
            if prev and d.serial == prev:
                sel_idx = self.cb_adb_dev.count() - 1
        if devs and sel_idx == 0 and not prev:
            sel_idx = 1
        self.cb_adb_dev.setCurrentIndex(sel_idx)
        self._updating = False
        chosen = self.cb_adb_dev.currentData()
        if isinstance(chosen, str):
            self.adbDeviceSelected.emit(self._adb_path, chosen)
