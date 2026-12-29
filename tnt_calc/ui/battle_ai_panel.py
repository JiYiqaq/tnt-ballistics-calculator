# -*- coding: utf-8 -*-
"""Dedicated Full-Lifecycle Active PvP Combat AI Console (`⚔ 对战` — 零启动全自动 · 智能越障与破障连招).

Combines full-lifecycle emulator automation (`TaskOrchestrator`) with the True Ballistic PvP AI:
- Works straight from desktop with ZERO emulator open (cold-boot LDPlayer -> launch & auto-login ->
  enter Arena Hall & create 1v1 room -> click Start Game -> fight with True Ballistic AI ->
  crash/disconnect self-healing watchdog -> optional post-finish cleanup).
- If the emulator is already running inside a room or live battle, seamlessly takes over without restarting.
- Goal is 100% WINNING PvP matches: NEVER opens `我的背包`, NEVER equips `禁忌血杯` or low-stat drop gear.
- Shares `ServerRegistry` and `AccountVault` with `🤖 挂机` so saved accounts & server configs sync automatically.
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
    QFrame,
    QGridLayout,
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

from ..account_vault import AccountVault
from ..adb_driver import discover_adb_executable
from ..auto_farm import AutoFarmConfig, AutoFarmStats
from ..emulator_manager import EmulatorInstance, EmulatorManager
from ..profiles import AppConfig, get_app_dir, is_dev_unlimited_recording, is_pure_release_build
from ..server_registry import ServerRegistry
from ..task_orchestrator import AutomationJob, AutomationPipelineConfig, TaskOrchestrator
from .automation_dialogs import AccountVaultDialog, ServerRegistryDialog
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
    """Top-level Full-Lifecycle Active PvP Combat AI workspace (`⚔ 对战`)."""

    runningChanged = Signal(bool)

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        *,
        registry: Optional[ServerRegistry] = None,
        vault: Optional[AccountVault] = None,
        can_start_check: Optional[Callable[[], Tuple[bool, str]]] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._can_start_check = can_start_check
        self._registry = registry or ServerRegistry.load()
        self._vault = vault or AccountVault.load()
        self._adb_path_str: str = config.farm_adb_path or (discover_adb_executable() or "")
        self._orchestrator: Optional[TaskOrchestrator] = None
        self._last_stats = AutoFarmStats()
        self._cached_instances: List[EmulatorInstance] = []
        self._last_unregistered_pkgs: List[str] = []
        self._scanning_pkgs: bool = False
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
        return self._orchestrator is not None and self._orchestrator.is_running

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        # =====================================================================
        # Top Action Bar: Match Scope Controls + One-Click Full-Auto PvP Button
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

        self.btn_toggle = QPushButton("⚔ 一键全自动 AI 对战 (F4)")
        self.btn_toggle.setObjectName("PrimaryBtn")
        self.btn_toggle.setMinimumSize(236, 38)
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
        # Two-Column Workspace (Left: Full-Auto Env + Pipeline + Tactics, Right: Monitor)
        # =====================================================================
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        left_col = QWidget()
        left_col.setMinimumWidth(456)
        left_col.setMaximumWidth(516)
        left_lay = QVBoxLayout(left_col)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(10)

        # ---- Card 1: Target Emulator, Private Server & Account (Shared with AFK) ----
        env_card = QFrame()
        env_card.setObjectName("Card")
        env_lay = QVBoxLayout(env_card)
        env_lay.setContentsMargins(16, 13, 16, 13)
        env_lay.setSpacing(10)
        env_lay.addWidget(_section_title("目标模拟器、私服与登录账号"))

        sel_grid = QGridLayout()
        sel_grid.setHorizontalSpacing(8)
        sel_grid.setVerticalSpacing(8)

        self.cb_emulator = QComboBox()
        self.cb_emulator.setMinimumHeight(30)
        self.cb_emulator.currentIndexChanged.connect(self._on_instance_changed)
        self.btn_refresh_emu = QPushButton("刷新实例")
        self.btn_refresh_emu.setObjectName("MiniBtn")
        self.btn_refresh_emu.setMinimumHeight(30)
        self.btn_refresh_emu.clicked.connect(self.refresh_emulators_async)

        sel_grid.addWidget(_field_label("模拟器"), 0, 0)
        sel_grid.addWidget(self.cb_emulator, 0, 1)
        sel_grid.addWidget(self.btn_refresh_emu, 0, 2)

        self.cb_server = QComboBox()
        self.cb_server.setMinimumHeight(30)
        self.cb_server.currentIndexChanged.connect(self._on_server_changed)

        srv_btns = QHBoxLayout()
        srv_btns.setSpacing(6)
        self.btn_scan_srv = QPushButton("扫描")
        self.btn_scan_srv.setObjectName("MiniBtn")
        self.btn_scan_srv.setMinimumHeight(30)
        self.btn_scan_srv.setToolTip("扫描模拟器内已安装的 TNT 私服客户端（未开机也可自动拉起扫描）")
        self.btn_scan_srv.clicked.connect(self.scan_emulator_servers_async)
        self.btn_manage_srv = QPushButton("新服/规则")
        self.btn_manage_srv.setObjectName("MiniBtn")
        self.btn_manage_srv.setMinimumHeight(30)
        self.btn_manage_srv.setToolTip("查看或新增私服客户端配置（与挂机页共享）")
        self.btn_manage_srv.clicked.connect(self._open_server_dialog)
        srv_btns.addWidget(self.btn_scan_srv)
        srv_btns.addWidget(self.btn_manage_srv)

        sel_grid.addWidget(_field_label("游戏服"), 1, 0)
        sel_grid.addWidget(self.cb_server, 1, 1)
        sel_grid.addLayout(srv_btns, 1, 2)

        self.cb_account = QComboBox()
        self.cb_account.setMinimumHeight(30)
        self.btn_manage_acc = QPushButton("账号密码库")
        self.btn_manage_acc.setObjectName("MiniBtn")
        self.btn_manage_acc.setMinimumHeight(30)
        self.btn_manage_acc.setToolTip("管理各私服的加密账号密码（与挂机页共享，无需重复录入）")
        self.btn_manage_acc.clicked.connect(self._open_account_dialog)

        sel_grid.addWidget(_field_label("登录号"), 2, 0)
        sel_grid.addWidget(self.cb_account, 2, 1)
        sel_grid.addWidget(self.btn_manage_acc, 2, 2)
        sel_grid.setColumnStretch(1, 1)
        env_lay.addLayout(sel_grid)
        left_lay.addWidget(env_card)

        # ---- Card 2: Full-Lifecycle Auto Boot / Login / Room Pipeline ----
        pipe_card = QFrame()
        pipe_card.setObjectName("Card")
        pipe_lay = QVBoxLayout(pipe_card)
        pipe_lay.setContentsMargins(16, 13, 16, 13)
        pipe_lay.setSpacing(10)
        pipe_lay.addWidget(_section_title("零启动全自动进房流程（不查背包、保留当前装备）"))

        sw_grid = QGridLayout()
        sw_grid.setHorizontalSpacing(14)
        sw_grid.setVerticalSpacing(8)

        self.chk_auto_boot = QCheckBox("自动冷启动模拟器")
        self.chk_auto_boot.setToolTip("未启动模拟器时自动冷启动雷电模拟器并等待 ADB 就绪；已开机则直接秒连")
        self.chk_auto_login = QCheckBox("自动拉起并填号登录")
        self.chk_auto_login.setToolTip("自动启动私服并填入加密账号密码进入游戏；已在房间或战斗中则零重启直接接管")
        self.chk_auto_room = QCheckBox("自动进大厅建 1v1 房")
        self.chk_auto_room.setToolTip("从主城自动进游戏大厅 -> 竞技模式 -> 创建 1v1 随机匹配房；已在房内自动跳过")
        self.chk_watchdog = QCheckBox("闪退 / 断线自愈续战")
        self.chk_watchdog.setToolTip("遇到闪退回桌面或无法连接服务器时自动重启重登并重进房间继续对战")

        for chk in (self.chk_auto_boot, self.chk_auto_login, self.chk_auto_room, self.chk_watchdog):
            chk.setStyleSheet("font-size: 12px;")

        sw_grid.addWidget(self.chk_auto_boot, 0, 0)
        sw_grid.addWidget(self.chk_auto_login, 0, 1)
        sw_grid.addWidget(self.chk_auto_room, 1, 0)
        sw_grid.addWidget(self.chk_watchdog, 1, 1)
        pipe_lay.addLayout(sw_grid)

        post_row = QHBoxLayout()
        post_row.setSpacing(8)
        self.cb_post_action = QComboBox()
        self.cb_post_action.setMinimumHeight(28)
        self.cb_post_action.addItem("打完后：留在当前房间待机", "none")
        self.cb_post_action.addItem("打完后：自动关闭游戏客户端", "close_app")
        self.cb_post_action.addItem("打完后：自动关闭模拟器（释放内存与显卡）", "quit_emulator")
        post_row.addWidget(_field_label("收工动作"))
        post_row.addWidget(self.cb_post_action, 1)
        pipe_lay.addLayout(post_row)
        left_lay.addWidget(pipe_card)

        # ---- Card 3: Weapon Sector, Slope Walk & Stamina / Ultimate Strategy ----
        tac_card = QFrame()
        tac_card.setObjectName("Card")
        tac_lay = QVBoxLayout(tac_card)
        tac_lay.setContentsMargins(16, 12, 16, 12)
        tac_lay.setSpacing(9)
        tac_lay.addWidget(_section_title("武器角度、斜坡走位与大招/体力连招策略"))

        tac_row = QHBoxLayout()
        tac_row.setSpacing(8)
        self.cb_tactic = QComboBox()
        self.cb_tactic.setMinimumHeight(28)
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

        self.chk_flight_escape = QCheckBox("遇不可破坏障碍/死角卡位时，自动用【飞行】安全换位（1回合冷却）")
        self.chk_flight_escape.setChecked(True)
        self.chk_flight_escape.setToolTip(
            "使用 Q7 实测无风飞行物理公式校验厚实防坠崖落点，仅在落地能绕开障碍或解锁直击时起飞"
        )
        self.chk_flight_escape.setStyleSheet("font-size: 12px; font-weight: 600;")

        self.chk_use_props = QCheckBox("直击优先双 +43% 增伤，被掩体挡住自动切换 +2 / 双 +2 破掩体")
        self.chk_use_props.setChecked(True)
        self.chk_use_props.setStyleSheet("font-size: 12px; font-weight: 600;")

        self.chk_use_ult = QCheckBox("怒气满自动释放大招（有障碍物先用 22 打通，无障再放）")
        self.chk_use_ult.setChecked(True)
        self.chk_use_ult.setStyleSheet("font-size: 12px; font-weight: 600;")

        self.chk_ult_pierce = QCheckBox("当前武器大招可穿墙/无视地形（怒气满遇障碍也直接放大招）")
        self.chk_ult_pierce.setChecked(False)
        self.chk_ult_pierce.setToolTip("仅在装备了穿墙/天空轰炸/无视障碍类大招武器时勾选；普通炮弹武器请勿勾选")
        self.chk_ult_pierce.setStyleSheet("font-size: 12px;")

        tac_lay.addWidget(self.chk_slope_walk)
        tac_lay.addWidget(self.chk_flight_escape)
        tac_lay.addWidget(self.chk_use_props)
        tac_lay.addWidget(self.chk_use_ult)
        tac_lay.addWidget(self.chk_ult_pierce)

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

        self.lbl_detail = QLabel(
            "未启动模拟器也可直接按 F4 或点右上角【一键全自动 AI 对战】，自动开机、登录、建 1v1 房并全程真弹道争胜。"
        )
        self.lbl_detail.setStyleSheet("color: #334155; font-size: 12px;")
        self.lbl_detail.setWordWrap(True)
        stat_lay.addWidget(self.lbl_detail)

        self.lbl_counters = QLabel("已完成 0 局  ·  真弹道强攻 0 次  ·  关弹窗 0  ·  最近实测红标力度 --")
        self.lbl_counters.setStyleSheet(
            "background-color: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; "
            "border-radius: 6px; padding: 5px 10px; font-size: 11.5px; font-weight: 700;"
        )
        stat_lay.addWidget(self.lbl_counters)

        self.lbl_preview = QLabel("实战画面监控（实时显示冷启动登录、建房、角度盘闭环调角与破障出招画面）")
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
        log_hdr.addWidget(_section_title("实时弹道解算与全自动对战日志"))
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
        self.txt_log.setPlaceholderText("实时输出：模拟器冷启动、账号登录、进大厅建 1v1 房、敌我屏距/高差/风效、22 破障与大招出招反馈...")
        self.txt_log.setStyleSheet(
            "background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px; "
            "color: #1e293b; font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11.5px;"
        )
        log_lay.addWidget(self.txt_log, 1)
        right_lay.addWidget(log_card, 2)

        body.addWidget(right_col, 1)
        outer.addLayout(body, 1)

    def _selected_emulator_index(self) -> int:
        data = self.cb_emulator.currentData()
        return int(data) if isinstance(data, int) else 0

    def _selected_server_id(self) -> str:
        data = self.cb_server.currentData()
        return str(data).strip() if isinstance(data, str) else ""

    def _selected_account_id(self) -> str:
        data = self.cb_account.currentData()
        return str(data).strip() if isinstance(data, str) else ""

    def _populate_emulator_combo(self, instances: List[EmulatorInstance], preferred_index: int = 0) -> None:
        self.cb_emulator.blockSignals(True)
        self.cb_emulator.clear()
        if instances:
            sel = 0
            for i, inst in enumerate(instances):
                self.cb_emulator.addItem(inst.display_label, inst.index)
                if inst.index == preferred_index:
                    sel = i
            self.cb_emulator.setCurrentIndex(sel)
        else:
            self.cb_emulator.addItem(f"[{preferred_index}] 默认模拟器实例", preferred_index)
        self.cb_emulator.blockSignals(False)

    def _refresh_server_combo(self, preferred_server_id: str = "") -> None:
        prev = preferred_server_id or self._selected_server_id()
        inst_key = f"ldplayer:{self._selected_emulator_index()}"
        installed_ids = {s.server_id for s in self._registry.installed_servers_for_instance(inst_key)}

        self.cb_server.blockSignals(True)
        self.cb_server.clear()
        sel = 0
        for i, srv in enumerate(self._registry.list_servers()):
            badge = "✓已装 · " if srv.server_id in installed_ids else ""
            self.cb_server.addItem(f"{badge}{srv.name}", srv.server_id)
            if prev and srv.server_id == prev:
                sel = i
        if self.cb_server.count() > 0:
            self.cb_server.setCurrentIndex(sel)
        self.cb_server.blockSignals(False)

    def _refresh_account_combo(self, preferred_account_id: str = "") -> None:
        prev = preferred_account_id or self._selected_account_id()
        sid = self._selected_server_id()
        self.cb_account.blockSignals(True)
        self.cb_account.clear()
        accs = self._vault.list_accounts(sid)
        if accs:
            sel = 0
            for i, acc in enumerate(accs):
                done = self._vault.completed_today(sid, acc.username)
                self.cb_account.addItem(f"{acc.display_label}  ·  今日已打 {done} 局", acc.account_id)
                if prev and acc.account_id == prev:
                    sel = i
            self.cb_account.setCurrentIndex(sel)
        else:
            self.cb_account.addItem("未录入账号（点右侧【账号密码库】添加）", "")
        self.cb_account.blockSignals(False)

    def sync_shared_state(self) -> None:
        """Refresh shared server/account combos when switching tabs so edits from `🤖 挂机` sync live."""
        if self.is_running:
            return
        self._refresh_server_combo()
        self._refresh_account_combo()

    def _on_instance_changed(self) -> None:
        self._refresh_server_combo()

    def _on_server_changed(self) -> None:
        self._refresh_account_combo()

    def _load_from_config(self) -> None:
        self._adb_path_str = self._config.farm_adb_path or (discover_adb_executable() or "")
        # Avoid synchronous `ldconsole.exe` subprocess on GUI construction; async scan fills live list.
        self._cached_instances = []
        self._populate_emulator_combo([], preferred_index=self._config.pvp_emulator_index)
        self._refresh_server_combo(preferred_server_id=self._config.pvp_server_id)
        self._refresh_account_combo(preferred_account_id=self._config.pvp_account_id or self._config.auto_account_id)

        self.chk_auto_boot.setChecked(self._config.pvp_auto_boot)
        self.chk_auto_login.setChecked(self._config.pvp_auto_login)
        self.chk_auto_room.setChecked(self._config.pvp_auto_room)
        self.chk_watchdog.setChecked(self._config.pvp_watchdog)
        p_idx = self.cb_post_action.findData(self._config.pvp_post_action)
        if p_idx >= 0:
            self.cb_post_action.setCurrentIndex(p_idx)

        t_idx = self.cb_tactic.findData(self._config.pvp_tactic)
        if t_idx >= 0:
            self.cb_tactic.setCurrentIndex(t_idx)
        self.chk_slope_walk.setChecked(self._config.pvp_allow_slope_walk)
        self.chk_flight_escape.setChecked(self._config.pvp_allow_flight_escape)
        self.chk_use_props.setChecked(self._config.pvp_use_props)
        self.chk_use_ult.setChecked(self._config.pvp_use_ult)
        self.chk_ult_pierce.setChecked(self._config.pvp_ult_pierces_terrain)
        self.sp_max_matches.setValue(self._config.pvp_max_matches)
        self.chk_auto_start_room.setChecked(self._config.pvp_auto_start_room)
        self.chk_quick_flip.setChecked(self._config.pvp_quick_flip)
        self.chk_popups.setChecked(self._config.pvp_auto_popups)

    def _save_to_config(self) -> None:
        if self._adb_path_str.strip():
            self._config.farm_adb_path = self._adb_path_str.strip()
        self._config.pvp_emulator_index = self._selected_emulator_index()
        self._config.pvp_server_id = self._selected_server_id() or "qseven"
        self._config.pvp_account_id = self._selected_account_id()
        self._config.pvp_auto_boot = bool(self.chk_auto_boot.isChecked())
        self._config.pvp_auto_login = bool(self.chk_auto_login.isChecked())
        self._config.pvp_auto_room = bool(self.chk_auto_room.isChecked())
        self._config.pvp_watchdog = bool(self.chk_watchdog.isChecked())
        self._config.pvp_post_action = str(self.cb_post_action.currentData() or "none")
        self._config.pvp_tactic = str(self.cb_tactic.currentData() or "smart_siege")
        self._config.pvp_allow_slope_walk = bool(self.chk_slope_walk.isChecked())
        self._config.pvp_allow_flight_escape = bool(self.chk_flight_escape.isChecked())
        self._config.pvp_use_props = bool(self.chk_use_props.isChecked())
        self._config.pvp_use_ult = bool(self.chk_use_ult.isChecked())
        self._config.pvp_ult_pierces_terrain = bool(self.chk_ult_pierce.isChecked())
        self._config.pvp_max_matches = int(self.sp_max_matches.value())
        self._config.pvp_auto_start_room = bool(self.chk_auto_start_room.isChecked())
        self._config.pvp_quick_flip = bool(self.chk_quick_flip.isChecked())
        self._config.pvp_auto_popups = bool(self.chk_popups.isChecked())
        self._config.save()

    def build_combat_config(self) -> AutoFarmConfig:
        """Build standalone `AutoFarmConfig` snapshot reflecting current PvP tactical controls."""
        self._save_to_config()
        prof_params = self._config.get_profile(self._config.active_profile).params
        return AutoFarmConfig(
            adb_path=self._adb_path_str.strip(),
            device_serial=self._config.farm_device_serial,
            combat_mode="ballistic_ai",
            ballistic_tactic=str(self.cb_tactic.currentData() or "smart_siege"),
            ballistic_allow_slope_walk=bool(self.chk_slope_walk.isChecked()),
            ballistic_allow_flight_escape=bool(self.chk_flight_escape.isChecked()),
            ballistic_all_in_props=bool(self.chk_use_props.isChecked()),
            ballistic_use_ultimate=bool(self.chk_use_ult.isChecked()),
            ballistic_ult_pierces_terrain=bool(self.chk_ult_pierce.isChecked()),
            auto_start_in_room=bool(self.chk_auto_start_room.isChecked()),
            power_ms_per_force=float(self._config.pvp_power_ms_per_force),
            power_offset_ms=float(self._config.pvp_power_offset_ms),
            physics_params=prof_params,
            max_matches=int(self.sp_max_matches.value()),
            auto_dismiss_popups=bool(self.chk_popups.isChecked()),
            quick_flip_card=bool(self.chk_quick_flip.isChecked()),
            save_debug_screens=(False if self._pure_release else bool(self.chk_debug_save.isChecked())),
            fallback_team=self._config.self_team,
            units_per_screen=prof_params.units_per_screen,
        )

    def build_pipeline_config(self) -> AutomationPipelineConfig:
        """Build full-lifecycle `AutomationPipelineConfig` for zero-start PvP orchestration (NEVER swaps bag gear!)."""
        self._save_to_config()
        prof_params = self._config.get_profile(self._config.active_profile).params
        return AutomationPipelineConfig(
            auto_boot_emulator=bool(self.chk_auto_boot.isChecked()),
            auto_launch_and_login=bool(self.chk_auto_login.isChecked()),
            auto_daily_signin=False,
            verify_and_equip_loadout=False,
            stop_if_loadout_missing=False,
            auto_enter_hall_create_room=bool(self.chk_auto_room.isChecked()),
            run_sniper_farm=True,
            watchdog_auto_heal=bool(self.chk_watchdog.isChecked()),
            respect_daily_quota=False,
            post_finish_action=str(self.cb_post_action.currentData() or "none"),
            concurrent_multi_instance=False,
            adb_path=self._adb_path_str.strip(),
            combat_mode="ballistic_ai",
            ballistic_tactic=str(self.cb_tactic.currentData() or "smart_siege"),
            ballistic_allow_slope_walk=bool(self.chk_slope_walk.isChecked()),
            ballistic_allow_flight_escape=bool(self.chk_flight_escape.isChecked()),
            ballistic_all_in_props=bool(self.chk_use_props.isChecked()),
            ballistic_use_ultimate=bool(self.chk_use_ult.isChecked()),
            ballistic_ult_pierces_terrain=bool(self.chk_ult_pierce.isChecked()),
            auto_start_in_room=bool(self.chk_auto_start_room.isChecked()),
            power_ms_per_force=float(self._config.pvp_power_ms_per_force),
            power_offset_ms=float(self._config.pvp_power_offset_ms),
            physics_params=prof_params,
            manual_max_matches=int(self.sp_max_matches.value()),
            auto_dismiss_popups=bool(self.chk_popups.isChecked()),
            quick_flip_card=bool(self.chk_quick_flip.isChecked()),
            save_debug_screens=(False if self._pure_release else bool(self.chk_debug_save.isChecked())),
            fallback_team=self._config.self_team,
        )

    def build_single_pipeline_job(self) -> Tuple[AutomationPipelineConfig, Optional[AutomationJob]]:
        pipe_cfg = self.build_pipeline_config()
        sid = self._selected_server_id()
        if not sid:
            return (pipe_cfg, None)
        job = AutomationJob(
            emulator_index=self._selected_emulator_index(),
            server_id=sid,
            account_id=self._selected_account_id(),
        )
        return (pipe_cfg, job)

    # ---- Async Emulator & Package Scanning ----
    def refresh_emulators_async(self) -> None:
        self.btn_refresh_emu.setEnabled(False)
        adb_p = self._adb_path_str

        def _worker() -> None:
            mgr = EmulatorManager(adb_path=adb_p)
            insts = mgr.list_instances()
            err = "" if insts else mgr.last_error
            self._mailbox.post_event("instances", (insts, err))

        threading.Thread(target=_worker, name="tnt-pvp-emu-list", daemon=True).start()

    def refresh_devices_async(self) -> None:
        """Backward-compatible alias used by `MainWindow` tab switch hook."""
        self.refresh_emulators_async()

    def _on_instances_loaded(self, insts: List[EmulatorInstance], err: str) -> None:
        self.btn_refresh_emu.setEnabled(True)
        self._cached_instances = insts
        self._populate_emulator_combo(insts, preferred_index=self._selected_emulator_index())
        if err:
            self._append_log(f"[扫描] {err}")
        else:
            self._append_log(f"[扫描] 检测到 {len(insts)} 个雷电模拟器实例")

    def scan_emulator_servers_async(self) -> None:
        if self._scanning_pkgs:
            return
        self._scanning_pkgs = True
        self.btn_scan_srv.setEnabled(False)
        emu_idx = self._selected_emulator_index()
        auto_boot = self.chk_auto_boot.isChecked()
        adb_p = self._adb_path_str
        self._append_log(f"[扫描] 正在扫描模拟器实例 [{emu_idx}] 已安装的私服客户端...")

        def _worker() -> None:
            mgr = EmulatorManager(adb_path=adb_p)
            inst = mgr.get_instance(emu_idx)
            drv = mgr.bind_driver_for_instance(inst) if (inst is not None and inst.is_running) else None
            if drv is None and auto_boot:
                drv = mgr.ensure_instance_ready(
                    emu_idx,
                    on_progress=lambda m: self._mailbox.post_log(f"[扫描] {m}"),
                )
            if drv is None:
                self._mailbox.post_event(
                    "scan",
                    (
                        f"ldplayer:{emu_idx}",
                        [],
                        [],
                        mgr.last_error or "模拟器未启动（勾选【自动冷启动模拟器】可自动开机扫描）",
                    ),
                )
                return
            installed, unreg = self._registry.scan_emulator_instance(drv, f"ldplayer:{emu_idx}")
            self._mailbox.post_event("scan", (f"ldplayer:{emu_idx}", installed, unreg, ""))

        threading.Thread(target=_worker, name="tnt-pvp-pkg-scan", daemon=True).start()

    def _on_scan_finished(self, _inst_key: str, installed: list, unreg: list, err: str) -> None:
        self._scanning_pkgs = False
        self.btn_scan_srv.setEnabled(True)
        if err:
            self._append_log(f"[扫描] ⚠ {err}")
            return
        self._last_unregistered_pkgs = list(unreg)
        self._refresh_server_combo()
        names = "、".join(s.name for s in installed) if installed else "无已知私服"
        extra = f"（另发现 {len(unreg)} 个未登记应用，可点【新服/规则】一键绑定）" if unreg else ""
        self._append_log(f"[扫描] ✓ 已装私服：{names}{extra}")

    def _open_account_dialog(self) -> None:
        dlg = AccountVaultDialog(
            self._registry,
            self._vault,
            initial_server_id=self._selected_server_id(),
            parent=self,
        )
        dlg.exec()
        self._refresh_account_combo()

    def _open_server_dialog(self) -> None:
        dlg = ServerRegistryDialog(
            self._registry,
            unregistered_packages=self._last_unregistered_pkgs,
            parent=self,
        )
        dlg.exec()
        self._refresh_server_combo()
        self._refresh_account_combo()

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

        pipe_cfg, job = self.build_single_pipeline_job()
        if job is None:
            QMessageBox.warning(self, "提示", "请先选择一个目标私服。")
            return False
        if pipe_cfg.auto_launch_and_login and not job.account_id:
            ans = QMessageBox.question(
                self,
                "未选择保存的账号",
                "当前私服尚未在【账号密码库】中选择账号。\n\n"
                "• 点击【Yes】：打开账号密码库录入账号密码（推荐，支持零启动自动登录与断线重连）\n"
                "• 点击【No】：直接继续（适用于已手动登录或在房间/战斗中直接接管）",
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._open_account_dialog()
                pipe_cfg, job = self.build_single_pipeline_job()
                if job is None or not job.account_id:
                    return False

        self._lock_running_ui(True)
        self._append_log("⚔ 启动【一键全自动 AI 对战】（冷启动/自动登录/建 1v1 房，不查背包、保留当前装备）...")
        self._orchestrator = TaskOrchestrator(
            registry=self._registry,
            vault=self._vault,
            pipeline_config=pipe_cfg,
            debug_dir=self._debug_dir,
            on_log=self._mailbox.post_log,
            on_stats=self._mailbox.post_stats,
            on_frame=self._mailbox.post_frame,
            on_ledger_updated=lambda: self._mailbox.post_event("ledger"),
            on_stopped=self._mailbox.post_stopped,
        )
        ok = self._orchestrator.start([job])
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
            if kind == "instances":
                self._on_instances_loaded(*payload)
            elif kind == "scan":
                self._on_scan_finished(*payload)
            elif kind == "ledger":
                self._refresh_account_combo()
        for reason in stopped:
            self._on_worker_stopped(reason)

    def stop_combat(self, reason: str = "用户停止") -> None:
        if self._orchestrator is not None and self._orchestrator.is_running:
            self._orchestrator.stop(reason)

    def shutdown(self) -> None:
        self._ui_poll_timer.stop()
        self._elapsed_timer.stop()
        if self._orchestrator is not None and self._orchestrator.is_running:
            self._orchestrator.stop("软件关闭")
            self._orchestrator.join(timeout=3.5)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._ui_poll_timer.stop()
        self._elapsed_timer.stop()
        super().closeEvent(event)

    def _lock_running_ui(self, locked: bool) -> None:
        for w in (
            self.cb_emulator,
            self.btn_refresh_emu,
            self.cb_server,
            self.btn_scan_srv,
            self.btn_manage_srv,
            self.cb_account,
            self.btn_manage_acc,
            self.chk_auto_boot,
            self.chk_auto_login,
            self.chk_auto_room,
            self.chk_watchdog,
            self.cb_post_action,
            self.sp_max_matches,
            self.chk_auto_start_room,
            self.cb_tactic,
            self.chk_slope_walk,
            self.chk_flight_escape,
            self.chk_use_props,
            self.chk_use_ult,
            self.chk_ult_pierce,
            self.chk_popups,
            self.chk_quick_flip,
            self.chk_debug_save,
        ):
            w.setEnabled(not locked)

        if locked:
            self.btn_toggle.setText("■ 急停 AI 对战 (F4)")
            self.btn_toggle.setObjectName("DangerBtn")
        else:
            self.btn_toggle.setText("⚔ 一键全自动 AI 对战 (F4)")
            self.btn_toggle.setObjectName("PrimaryBtn")
        self.btn_toggle.style().unpolish(self.btn_toggle)
        self.btn_toggle.style().polish(self.btn_toggle)

    def _on_worker_stopped(self, reason: str) -> None:
        self._elapsed_timer.stop()
        self._lock_running_ui(False)
        self._refresh_account_combo()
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
            "CRASHED": "#dc2626",
            "DISCONNECTED": "#d97706",
            "DONE": "#059669",
        }.get(st.state, "#dc2626")
        self.lbl_state.setText(f"● {st.state_label}")
        self.lbl_state.setStyleSheet(f"color: {col}; font-size: 14px; font-weight: 700;")
        if st.detail:
            self.lbl_detail.setText(st.detail)
        pm_s = f"{st.last_power_mark:.1f}" if st.last_power_mark is not None else "--"
        hit_s = f"（命中 {st.ballistic_hits}/{st.ballistic_evaluated}）" if st.ballistic_evaluated > 0 else ""
        fly_s = f"  ·  飞行换位 {st.flight_escapes}" if st.flight_escapes > 0 else ""
        self.lbl_counters.setText(
            f"已完成 {st.matches_completed} 局  ·  强攻 {st.ballistic_shots} 次{hit_s}{fly_s}  ·  "
            f"关弹窗 {st.popups_dismissed}  ·  红标力度 {pm_s}"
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
