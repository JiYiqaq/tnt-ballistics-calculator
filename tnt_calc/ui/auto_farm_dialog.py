# -*- coding: utf-8 -*-
"""Spacious Two-Column Widescreen Full-Lifecycle Automation Auto-Farm Console.

Layout architecture (optimized for ~1040×720 widescreen comfort):
- Top Action Toolbar:
  * Left: `多开 / 轮刷队列`
  * Right: Primary start/stop button (`● 一键全自动挂机 (F4)`), `诊断截图`
- Left Column (Configuration & Strategy Cards):
  * Card 1: Target Emulator, Private Server & Account selector
            with wrapped full-text equipment/quota summary box (zero clipping).
  * Card 2: Selectable Automation Pipeline Feature Switches (2×3 spacious grid + sign-in + post-finish action).
  * Card 3: Daily AFK Combat & Turn Strategy Parameters (Sniper + Chalice Self-Damage + popup/flip/debug options).
- Right Column (Live Monitor & Rolling Console):
  * Card 4: Live State Banner + Metric Badges + Large 16:9 Real-Time Framebuffer Preview.
  * Card 5: Multi-line Rolling Execution Log with one-click Clear button.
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
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..account_vault import AccountVault
from ..adb_driver import discover_adb_executable
from ..auto_farm import AutoFarmStats
from ..emulator_manager import EmulatorInstance, EmulatorManager
from ..loadout_inspector import LoadoutInspector
from ..profiles import AppConfig, get_app_dir, is_dev_unlimited_recording, is_pure_release_build
from ..server_registry import ServerRegistry
from ..task_orchestrator import AutomationJob, AutomationPipelineConfig, TaskOrchestrator
from .automation_dialogs import AccountVaultDialog, BatchQueueDialog, ServerRegistryDialog
from .ui_mailbox import UiMailbox


def _section_title(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        "color: #0f172a; font-size: 13px; font-weight: 700; "
        "border-left: 3.5px solid #2563eb; padding-left: 8px;"
    )
    return lbl


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("color: #334155; font-size: 12px; font-weight: 600;")
    return lbl


class AutoFarmPanel(QWidget):
    """Spacious widescreen unified Full-Lifecycle Daily AFK console."""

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
        self._pure_release: bool = is_pure_release_build()
        self._dev_unlimited: bool = is_dev_unlimited_recording()
        self._debug_dir: Optional[Path] = (
            None if self._pure_release else (get_app_dir() / "battle_logs" / "auto_farm")
        )
        self._last_preview_frame_u8: Optional[np.ndarray] = None

        self._orchestrator: Optional[TaskOrchestrator] = None
        self._scanning_pkgs: bool = False
        self._adb_path_str: str = ""
        self._last_stats = AutoFarmStats()
        self._cached_instances: List[EmulatorInstance] = []
        self._last_unregistered_pkgs: List[str] = []
        self._mailbox = UiMailbox(max_preview_h=360, max_logs=400)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._refresh_elapsed_label)

        self._ui_poll_timer = QTimer(self)
        self._ui_poll_timer.setInterval(80)
        self._ui_poll_timer.timeout.connect(self._drain_ui_events)
        self._ui_poll_timer.start()

        self._build_ui()
        self._load_from_config()

    @property
    def is_farming(self) -> bool:
        return self._orchestrator is not None and self._orchestrator.is_running

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        # =====================================================================
        # Top Action Toolbar Card (Batch Queue on Left, Primary Actions Right)
        # =====================================================================
        header_card = QFrame()
        header_card.setObjectName("Card")
        hbar = QHBoxLayout(header_card)
        hbar.setContentsMargins(14, 10, 14, 10)
        hbar.setSpacing(10)

        self.btn_batch = QPushButton("多开 / 轮刷队列")
        self.btn_batch.setObjectName("MiniBtn")
        self.btn_batch.setMinimumHeight(38)
        self.btn_batch.setStyleSheet("font-size: 12px; font-weight: 600; padding: 6px 14px;")
        self.btn_batch.setToolTip("配置多账号顺序切号轮刷或多个模拟器实例同时并发挂机")
        self.btn_batch.clicked.connect(self._open_batch_dialog)

        self.btn_toggle = QPushButton("● 一键全自动挂机 (F4)")
        self.btn_toggle.setObjectName("PrimaryBtn")
        self.btn_toggle.setMinimumSize(224, 38)
        self.btn_toggle.setStyleSheet("font-size: 13px; font-weight: 700; padding: 6px 18px;")
        self.btn_toggle.clicked.connect(self.toggle_farming)

        self.btn_open_dbg = QPushButton("诊断截图")
        self.btn_open_dbg.setObjectName("MiniBtn")
        self.btn_open_dbg.setMinimumHeight(38)
        self.btn_open_dbg.setStyleSheet("font-size: 12px; font-weight: 600; padding: 6px 14px;")
        self.btn_open_dbg.setToolTip("打开挂机锁敌与异常弹窗诊断截图目录")
        self.btn_open_dbg.clicked.connect(self._open_debug_dir)

        hbar.addWidget(self.btn_batch)
        hbar.addStretch(1)
        hbar.addWidget(self.btn_toggle)
        self.btn_open_dbg.setVisible(False)
        outer.addWidget(header_card)

        # =====================================================================
        # Two-Column Body Workspace (Left: Settings/Pipeline, Right: Monitor/Log)
        # =====================================================================
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        # ---------------------------------------------------------------------
        # LEFT COLUMN (~456-516px): Target Env + Pipeline Switches + Combat Options
        # ---------------------------------------------------------------------
        left_col = QWidget()
        left_col.setMinimumWidth(456)
        left_col.setMaximumWidth(516)
        left_lay = QVBoxLayout(left_col)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(10)

        # Card 1: Target Emulator / Private Server / Account
        env_card = QFrame()
        env_card.setObjectName("Card")
        env_lay = QVBoxLayout(env_card)
        env_lay.setContentsMargins(16, 14, 16, 14)
        env_lay.setSpacing(11)
        env_lay.addWidget(_section_title("目标模拟器、私服与登录账号"))

        sel_grid = QGridLayout()
        sel_grid.setHorizontalSpacing(8)
        sel_grid.setVerticalSpacing(9)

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
        self.btn_manage_srv.setToolTip("查看分服必检装备（镜片/蔚蓝之星）或扩展未来新私服")
        self.btn_manage_srv.clicked.connect(self._open_server_dialog)
        srv_btns.addWidget(self.btn_scan_srv)
        srv_btns.addWidget(self.btn_manage_srv)

        sel_grid.addWidget(_field_label("游戏服"), 1, 0)
        sel_grid.addWidget(self.cb_server, 1, 1)
        sel_grid.addLayout(srv_btns, 1, 2)

        self.cb_account = QComboBox()
        self.cb_account.setMinimumHeight(30)
        self.cb_account.currentIndexChanged.connect(lambda _idx: self._sync_match_limit_ui())
        self.btn_manage_acc = QPushButton("账号密码库")
        self.btn_manage_acc.setObjectName("MiniBtn")
        self.btn_manage_acc.setMinimumHeight(30)
        self.btn_manage_acc.setToolTip("管理各私服的加密账号密码与每日已刷进度")
        self.btn_manage_acc.clicked.connect(self._open_account_dialog)

        sel_grid.addWidget(_field_label("登录号"), 2, 0)
        sel_grid.addWidget(self.cb_account, 2, 1)
        sel_grid.addWidget(self.btn_manage_acc, 2, 2)
        sel_grid.setColumnStretch(1, 1)
        env_lay.addLayout(sel_grid)

        self.lbl_server_rule_hint = QLabel("")
        self.lbl_server_rule_hint.setWordWrap(True)
        self.lbl_server_rule_hint.setStyleSheet(
            "background-color: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; "
            "border-radius: 6px; padding: 7px 10px; font-size: 11.5px; font-weight: 600;"
        )
        env_lay.addWidget(self.lbl_server_rule_hint)
        left_lay.addWidget(env_card)

        # Card 2: Selectable Pipeline Module Switches (Spacious 2x3 grid)
        pipe_card = QFrame()
        pipe_card.setObjectName("Card")
        pipe_lay = QVBoxLayout(pipe_card)
        pipe_lay.setContentsMargins(16, 14, 16, 14)
        pipe_lay.setSpacing(11)
        pipe_lay.addWidget(_section_title("自动化流程模块（可自由勾选组合）"))

        sw_grid = QGridLayout()
        sw_grid.setHorizontalSpacing(16)
        sw_grid.setVerticalSpacing(9)

        self.chk_auto_boot = QCheckBox("自动冷启动模拟器")
        self.chk_auto_boot.setToolTip("实例未启动时自动冷启动雷电模拟器并等待 ADB 就绪")
        self.chk_auto_login = QCheckBox("自动拉起并填号登录")
        self.chk_auto_login.setToolTip("自动启动目标私服并填入所选账号与加密密码进入主城")
        self.chk_verify_loadout = QCheckBox("战前核对并换挂机装")
        self.chk_verify_loadout.setToolTip(
            "进主城后自动开背包：脱下头部/上身/下身/戒指/翅膀/项链及多余五官/面饰（降血提速），"
            "仅穿戴禁忌血杯、手持武器与镜片/蔚蓝之星"
        )
        self.chk_auto_room = QCheckBox("自动进大厅建 1v1 房")
        self.chk_auto_room.setToolTip("从主城自动进游戏大厅 -> 竞技模式 -> 创建 1v1 随机匹配房")
        self.chk_watchdog = QCheckBox("闪退 / 断线自愈续刷")
        self.chk_watchdog.setToolTip("遇到闪退回桌面或无法连接服务器时自动重启重登并续刷剩余局数")
        self.chk_respect_quota = QCheckBox("刷满每日配额自动停")
        self.chk_respect_quota.setToolTip("刷满该私服每日奖励上限（如 15 局）自动退回主城或执行下方收工动作")
        self.chk_respect_quota.toggled.connect(lambda _checked: self._sync_match_limit_ui())

        self.chk_daily_signin = QCheckBox("签到本自动双签（登录进城一签 + 满配额回主页二签）")
        self.chk_daily_signin.setToolTip(
            "进入主城后先打开【签到本】完成首次签到；刷满每日 15 局配额后自动点【回主城】退回主页再领一次满 8 局签到奖励"
        )

        for chk in (
            self.chk_auto_boot,
            self.chk_auto_login,
            self.chk_verify_loadout,
            self.chk_auto_room,
            self.chk_watchdog,
            self.chk_respect_quota,
            self.chk_daily_signin,
        ):
            chk.setStyleSheet("font-size: 12px;")

        sw_grid.addWidget(self.chk_auto_boot, 0, 0)
        sw_grid.addWidget(self.chk_auto_login, 0, 1)
        sw_grid.addWidget(self.chk_verify_loadout, 1, 0)
        sw_grid.addWidget(self.chk_auto_room, 1, 1)
        sw_grid.addWidget(self.chk_watchdog, 2, 0)
        sw_grid.addWidget(self.chk_respect_quota, 2, 1)
        sw_grid.addWidget(self.chk_daily_signin, 3, 0, 1, 2)
        pipe_lay.addLayout(sw_grid)

        post_row = QHBoxLayout()
        post_row.setSpacing(8)
        self.cb_post_action = QComboBox()
        self.cb_post_action.setMinimumHeight(30)
        self.cb_post_action.addItem("完成后：退回主城待机（多号则切下一账号）", "none")
        self.cb_post_action.addItem("完成后：回城二签后继续进房挂机（按续刷局数/无限）", "continue_farming")
        self.cb_post_action.addItem("完成后：自动关闭游戏客户端", "close_app")
        self.cb_post_action.addItem("完成后：自动关闭模拟器（释放内存与显卡）", "quit_emulator")
        self.cb_post_action.currentIndexChanged.connect(lambda _idx: self._sync_match_limit_ui())
        post_row.addWidget(_field_label("收工动作"))
        post_row.addWidget(self.cb_post_action, 1)
        pipe_lay.addLayout(post_row)

        left_lay.addWidget(pipe_card)

        # Card 3: Daily AFK Routine Turn & Settlement Strategy (optional Sniper + selectable self-damage / 2+3 dig-bury / PASS)
        opt_card = QFrame()
        opt_card.setObjectName("Card")
        opt_lay = QVBoxLayout(opt_card)
        opt_lay.setContentsMargins(16, 11, 16, 11)
        opt_lay.setSpacing(8)
        opt_lay.addWidget(_section_title("日常挂机回合与结算策略"))

        strat_row = QHBoxLayout()
        strat_row.setContentsMargins(0, 0, 0, 0)
        strat_row.setSpacing(8)

        self.chk_use_sniper = QCheckBox("用神枪手")
        self.chk_use_sniper.setChecked(True)
        self.chk_use_sniper.setStyleSheet("font-size: 12px; font-weight: 600;")
        self.chk_use_sniper.setToolTip(
            "勾选：神枪手就绪时优先锁敌；取消勾选：跳过神枪手步骤（适合无手持类武器或无神枪手技能的账号）"
        )
        self.chk_use_sniper.toggled.connect(lambda _c: self._on_afk_strategy_changed())

        self.cb_afk_action = QComboBox()
        self.cb_afk_action.setMinimumHeight(28)
        self.cb_afk_action.addItem("增伤自杀（血杯 +43% 扣血）", "self_damage")
        self.cb_afk_action.addItem("2+3 技能挖坑自埋（+2 + ×3 砸脚下）", "dig_bury")
        self.cb_afk_action.addItem("直接按 PASS 跳过回合", "pass_turn")
        self.cb_afk_action.setToolTip(
            "选择非神枪手回合（或关闭神枪手后每回合）的执行方式：增伤自杀、2+3 技能脚下挖坑埋自己、或直接点 PASS 跳过"
        )
        self.cb_afk_action.currentIndexChanged.connect(lambda _idx: self._on_afk_strategy_changed())

        strat_row.addWidget(self.chk_use_sniper)
        strat_row.addWidget(_field_label("回合策略"))
        strat_row.addWidget(self.cb_afk_action, 1)
        opt_lay.addLayout(strat_row)

        sn_lay = QHBoxLayout()
        sn_lay.setContentsMargins(0, 0, 0, 0)
        sn_lay.setSpacing(6)

        self.sp_buff_taps = QSpinBox()
        self.sp_buff_taps.setRange(1, 3)
        self.sp_buff_taps.setSuffix(" 次")
        self.sp_buff_taps.setMinimumHeight(28)
        self.sp_buff_taps.setToolTip("冷却回合点击第1格(+43%)增伤技能次数，默认2次加速自伤")

        self.sp_hold_ms = QSpinBox()
        self.sp_hold_ms.setRange(25, 220)
        self.sp_hold_ms.setSingleStep(5)
        self.sp_hold_ms.setSuffix(" ms")
        self.sp_hold_ms.setMinimumHeight(28)
        self.sp_hold_ms.setToolTip("短按右下角开火键时长，控制自伤力度≤5（默认 65ms）")

        self.sp_move_ms = QSpinBox()
        self.sp_move_ms.setRange(0, 800)
        self.sp_move_ms.setSingleStep(20)
        self.sp_move_ms.setSpecialValueText("关闭")
        self.sp_move_ms.setSuffix(" ms")
        self.sp_move_ms.setMinimumHeight(28)
        self.sp_move_ms.setToolTip("冷却自伤开火前轻按左/右微移，确保漂浮建筑上炮弹命中自身")

        sn_lay.addWidget(_field_label("增伤"))
        sn_lay.addWidget(self.sp_buff_taps, 1)
        sn_lay.addWidget(_field_label("按住"))
        sn_lay.addWidget(self.sp_hold_ms, 1)
        sn_lay.addWidget(_field_label("微移"))
        sn_lay.addWidget(self.sp_move_ms, 1)
        opt_lay.addLayout(sn_lay)

        self.sp_max_matches = QSpinBox()
        self.sp_max_matches.setRange(0, 999)
        self.sp_max_matches.setSpecialValueText("无限循环")
        self.sp_max_matches.setSuffix(" 局")
        self.sp_max_matches.setMinimumHeight(28)
        self.sp_max_matches.setToolTip("取消勾选【刷满每日配额自动停】或收工选择【二签后继续挂机】时的目标局数（0 为无限循环）")

        self.lbl_quota_takeover = QLabel("共 15 局 (按配额)")
        self.lbl_quota_takeover.setMinimumHeight(28)
        self.lbl_quota_takeover.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.lbl_quota_takeover.setStyleSheet(
            "background-color: #f1f5f9; color: #0369a1; border: 1px solid #cbd5e1; "
            "border-radius: 6px; padding: 0 7px; font-size: 11px; font-weight: 700;"
        )
        self.lbl_quota_takeover.setToolTip(
            "当前已勾选【刷满每日配额自动停】，目标局数由上方私服/账号每日配额自动接管（不走无限循环）。\n"
            "取消勾选【刷满每日配额自动停】即可手动设定局数。"
        )

        self.matches_stack = QStackedWidget()
        self.matches_stack.setFixedHeight(28)
        self.matches_stack.addWidget(self.sp_max_matches)
        self.matches_stack.addWidget(self.lbl_quota_takeover)

        self.lbl_matches_field = _field_label("目标局数")

        btm_row = QHBoxLayout()
        btm_row.setSpacing(8)
        btm_row.addWidget(self.lbl_matches_field)
        btm_row.addWidget(self.matches_stack, 1)

        self.chk_popups = QCheckBox("关弹窗")
        self.chk_popups.setToolTip("自动关闭赛后结算/任务确认弹窗")
        self.chk_quick_flip = QCheckBox("翻牌加速")
        self.chk_quick_flip.setToolTip("赛后自动点击一次下排奖励牌加速返房")
        self.chk_debug_save = QCheckBox("存诊断图")
        self.chk_debug_save.setToolTip("保存关键锁敌与异常弹窗截图便于排查")
        self.chk_debug_save.setChecked(not self._pure_release)
        for c in (self.chk_popups, self.chk_quick_flip):
            c.setStyleSheet("font-size: 11.5px;")
            btm_row.addWidget(c)
        self.chk_debug_save.setStyleSheet("font-size: 11.5px;")
        self.chk_debug_save.setVisible(False)
        opt_lay.addLayout(btm_row)
        opt_lay.addStretch(1)

        left_lay.addWidget(opt_card, 1)
        body.addWidget(left_col, 0)

        # ---------------------------------------------------------------------
        # RIGHT COLUMN (Stretches cleanly): Live Monitor Preview + Big Log Area
        # ---------------------------------------------------------------------
        right_col = QWidget()
        right_lay = QVBoxLayout(right_col)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        # Card 4: Live Telemetry & Spacious 16:9 Screen Preview
        stat_card = QFrame()
        stat_card.setObjectName("Card")
        stat_lay = QVBoxLayout(stat_card)
        stat_lay.setContentsMargins(14, 12, 14, 12)
        stat_lay.setSpacing(8)

        st_top = QHBoxLayout()
        self.lbl_state = QLabel("● 已停止")
        self.lbl_state.setStyleSheet("color: #64748b; font-size: 14px; font-weight: 700;")
        self.lbl_elapsed = QLabel("00:00")
        self.lbl_elapsed.setStyleSheet(
            "background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; "
            "border-radius: 5px; padding: 2px 8px; font-size: 12px; font-family: Consolas; font-weight: 700;"
        )
        st_top.addWidget(self.lbl_state, 1)
        st_top.addWidget(self.lbl_elapsed)
        stat_lay.addLayout(st_top)

        self.lbl_detail = QLabel("选好私服与账号后，按 F4 或点右上角【一键全自动挂机】即可从零启动并完成挂机。")
        self.lbl_detail.setStyleSheet("color: #334155; font-size: 12px;")
        self.lbl_detail.setWordWrap(True)
        stat_lay.addWidget(self.lbl_detail)

        self.lbl_counters = QLabel("已完成 0 局  ·  神枪手 0  ·  冷却自伤 0  ·  关弹窗 0  ·  自伤力度 --")
        self.lbl_counters.setStyleSheet(
            "background-color: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; "
            "border-radius: 6px; padding: 5px 10px; font-size: 11.5px; font-weight: 700;"
        )
        stat_lay.addWidget(self.lbl_counters)

        self.lbl_preview = QLabel("后台实时画面监控（运行中实时展示登录、背包换装与绿色锁敌准星）")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(400, 236)
        self.lbl_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.lbl_preview.setStyleSheet(
            "background: #0f172a; border: 1px solid #334155; border-radius: 8px; "
            "color: #94a3b8; font-size: 12px;"
        )
        stat_lay.addWidget(self.lbl_preview, 1)
        right_lay.addWidget(stat_card, 3)

        # Card 5: Spacious Multi-Line Rolling Execution Log
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(14, 10, 14, 12)
        log_lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        log_hdr.addWidget(_section_title("实时执行日志"))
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
        self.txt_log.setPlaceholderText("运行日志将在此处实时滚动（包含模拟器冷启动、账号登录、背包三项巡检、建房与战斗回合详情）...")
        self.txt_log.setStyleSheet(
            "background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px; "
            "color: #1e293b; font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11.5px;"
        )
        log_lay.addWidget(self.txt_log, 1)
        right_lay.addWidget(log_card, 2)

        body.addWidget(right_col, 1)
        outer.addLayout(body, 1)

    def _sync_match_limit_ui(self) -> None:
        """Keep the match-count field visually consistent with `刷满每日配额自动停` & `收工动作`."""
        if not hasattr(self, "matches_stack"):
            return
        quota_active = self.chk_respect_quota.isChecked()
        is_continue = str(self.cb_post_action.currentData() or "none") == "continue_farming"
        if quota_active and not is_continue:
            self.lbl_matches_field.setText("配额局数")
            srv = self._registry.get_server(self._selected_server_id())
            default_q = srv.daily_match_quota if srv is not None else 15
            acc = self._vault.get_account(self._selected_account_id())
            if acc is not None and srv is not None:
                rem = self._vault.remaining_matches(srv.server_id, acc.username, default_quota=default_q)
                if rem > 0:
                    self.lbl_quota_takeover.setText(f"剩 {rem} 局 (按配额)")
                else:
                    self.lbl_quota_takeover.setText(f"今日已满 ({default_q}局)")
            else:
                self.lbl_quota_takeover.setText(f"共 {default_q} 局 (按配额)")
            self.matches_stack.setCurrentIndex(1)
        elif quota_active and is_continue:
            self.lbl_matches_field.setText("续刷局数")
            self.matches_stack.setCurrentIndex(0)
        else:
            self.lbl_matches_field.setText("手动局数")
            self.matches_stack.setCurrentIndex(0)

    def _load_from_config(self) -> None:
        self._adb_path_str = self._config.farm_adb_path or (discover_adb_executable() or "")
        # Populate saved emulator index immediately without blocking GUI on `ldconsole.exe list2`;
        # real live instance status is populated asynchronously by `refresh_emulators_async()`.
        self._cached_instances = []
        self._populate_emulator_combo([], preferred_index=self._config.auto_emulator_index)

        self._refresh_server_combo(preferred_server_id=self._config.auto_server_id)
        self._refresh_account_combo(preferred_account_id=self._config.auto_account_id)

        self.chk_auto_boot.setChecked(self._config.auto_boot_emulator)
        self.chk_auto_login.setChecked(self._config.auto_launch_login)
        self.chk_daily_signin.setChecked(self._config.auto_daily_signin)
        self.chk_verify_loadout.setChecked(self._config.auto_verify_loadout)
        self.chk_auto_room.setChecked(self._config.auto_enter_room)
        self.chk_watchdog.setChecked(self._config.auto_watchdog)
        self.chk_respect_quota.setChecked(self._config.auto_respect_quota)
        p_idx = self.cb_post_action.findData(self._config.auto_post_action)
        if p_idx >= 0:
            self.cb_post_action.setCurrentIndex(p_idx)

        self._config.farm_combat_mode = "sniper_farm"
        self._config.auto_mode = "full"

        self.chk_use_sniper.setChecked(self._config.farm_use_sniper)
        act_idx = self.cb_afk_action.findData(self._config.farm_afk_turn_action)
        if act_idx >= 0:
            self.cb_afk_action.setCurrentIndex(act_idx)

        self.sp_buff_taps.setValue(self._config.farm_self_buff_taps)
        self.sp_move_ms.setValue(self._config.farm_self_move_ms)
        self.sp_hold_ms.setValue(self._config.farm_self_fire_hold_ms)
        self.sp_max_matches.setValue(self._config.farm_max_matches)
        self.chk_popups.setChecked(self._config.farm_auto_popups)
        self.chk_quick_flip.setChecked(self._config.farm_quick_flip)

        self._sync_afk_action_ui()
        self._update_server_rule_banner()
        self._sync_match_limit_ui()

    def _save_to_config(self) -> None:
        self._config.farm_adb_path = self._adb_path_str.strip()
        self._config.farm_combat_mode = "sniper_farm"
        self._config.farm_use_sniper = bool(self.chk_use_sniper.isChecked())
        self._config.farm_afk_turn_action = self._selected_afk_turn_action()
        self._config.farm_self_buff_taps = int(self.sp_buff_taps.value())
        self._config.farm_self_move_ms = int(self.sp_move_ms.value())
        self._config.farm_self_fire_hold_ms = int(self.sp_hold_ms.value())
        self._config.farm_max_matches = int(self.sp_max_matches.value())
        self._config.farm_auto_popups = bool(self.chk_popups.isChecked())
        self._config.farm_quick_flip = bool(self.chk_quick_flip.isChecked())

        self._config.auto_mode = "full"
        self._config.auto_emulator_index = self._selected_emulator_index()
        self._config.auto_server_id = self._selected_server_id()
        self._config.auto_account_id = self._selected_account_id()
        self._config.auto_boot_emulator = bool(self.chk_auto_boot.isChecked())
        self._config.auto_launch_login = bool(self.chk_auto_login.isChecked())
        self._config.auto_daily_signin = bool(self.chk_daily_signin.isChecked())
        self._config.auto_verify_loadout = bool(self.chk_verify_loadout.isChecked())
        self._config.auto_enter_room = bool(self.chk_auto_room.isChecked())
        self._config.auto_watchdog = bool(self.chk_watchdog.isChecked())
        self._config.auto_respect_quota = bool(self.chk_respect_quota.isChecked())
        self._config.auto_post_action = str(self.cb_post_action.currentData() or "none")
        self._config.save()

    def _selected_emulator_index(self) -> int:
        data = self.cb_emulator.currentData()
        return int(data) if isinstance(data, int) else 0

    def _selected_server_id(self) -> str:
        data = self.cb_server.currentData()
        return str(data).strip() if isinstance(data, str) else ""

    def _selected_account_id(self) -> str:
        data = self.cb_account.currentData()
        return str(data).strip() if isinstance(data, str) else ""

    def _selected_afk_turn_action(self) -> str:
        data = self.cb_afk_action.currentData() if hasattr(self, "cb_afk_action") else "self_damage"
        val = str(data or "self_damage")
        return val if val in ("self_damage", "dig_bury", "pass_turn") else "self_damage"

    def _sync_afk_action_ui(self) -> None:
        act = self._selected_afk_turn_action()
        self.sp_buff_taps.setEnabled(act == "self_damage")
        self.sp_hold_ms.setEnabled(act in ("self_damage", "dig_bury"))
        self.sp_move_ms.setEnabled(act == "self_damage")

    def _on_afk_strategy_changed(self) -> None:
        if not self.is_farming:
            self._sync_afk_action_ui()
        self._update_server_rule_banner()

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
        self._update_server_rule_banner()

    def _update_server_rule_banner(self) -> None:
        srv = self._registry.get_server(self._selected_server_id())
        if srv is None:
            self.lbl_server_rule_hint.setText("请选择目标私服")
            return
        use_sniper = bool(self.chk_use_sniper.isChecked()) if hasattr(self, "chk_use_sniper") else True
        afk_act = self._selected_afk_turn_action()
        eff_rules = LoadoutInspector.effective_rules_for_combat_mode(
            srv.required_equipments,
            "sniper_farm",
            use_sniper_skill=use_sniper,
            afk_turn_action=afk_act,
        )
        eq_names = [r.label.split("（")[0] for r in eff_rules]
        eq_str = " + ".join(eq_names) if eq_names else "仅脱多余装扮（无必检武器/宝物）"
        quota_str = srv.drop_summary or f"每日 {srv.daily_match_quota} 局"
        self.lbl_server_rule_hint.setText(f"战前自动核对：{eq_str}\n对局产出目标：{quota_str}")

    def _refresh_account_combo(self, preferred_account_id: str = "") -> None:
        prev = preferred_account_id or self._selected_account_id()
        sid = self._selected_server_id()
        srv = self._registry.get_server(sid)
        default_q = srv.daily_match_quota if srv else 15

        self.cb_account.blockSignals(True)
        self.cb_account.clear()
        accs = self._vault.list_accounts(sid)
        if accs:
            sel = 0
            for i, acc in enumerate(accs):
                q = self._vault.target_quota_for(sid, acc.username, default_quota=default_q)
                done = self._vault.completed_today(sid, acc.username)
                s_done = self._vault.signin_stage_today(sid, acc.username)
                self.cb_account.addItem(
                    f"{acc.display_label}  ·  今日 {done}/{q} 局 · 签到 {s_done}/2",
                    acc.account_id,
                )
                if prev and acc.account_id == prev:
                    sel = i
            self.cb_account.setCurrentIndex(sel)
        else:
            self.cb_account.addItem("未录入账号（点右侧【账号密码库】添加）", "")
        self.cb_account.blockSignals(False)
        self._sync_match_limit_ui()

    def _on_instance_changed(self) -> None:
        self._refresh_server_combo()

    def _on_server_changed(self) -> None:
        self._update_server_rule_banner()
        self._refresh_account_combo()

    # ---- Async Emulator & Package Scanning ----
    def refresh_emulators_async(self) -> None:
        self.btn_refresh_emu.setEnabled(False)
        adb_p = self._adb_path_str

        def _worker() -> None:
            mgr = EmulatorManager(adb_path=adb_p)
            insts = mgr.list_instances()
            err = "" if insts else mgr.last_error
            self._mailbox.post_event("instances", (insts, err))

        threading.Thread(target=_worker, name="tnt-emu-list", daemon=True).start()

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

        threading.Thread(target=_worker, name="tnt-pkg-scan", daemon=True).start()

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

    # ---- Management Dialog Openers ----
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

    def _open_batch_dialog(self) -> None:
        if self.is_farming:
            return
        dlg = BatchQueueDialog(
            self._registry,
            self._vault,
            instances=self._cached_instances,
            concurrent_default=self._config.auto_concurrent_multi,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.start_requested:
            jobs = dlg.collect_jobs()
            self._config.auto_concurrent_multi = dlg.chk_concurrent.isChecked()
            self._save_to_config()
            if jobs:
                self.start_full_orchestration(jobs)

    # ---- Config Builders & Execution Entry Points ----
    def build_pipeline_config(self) -> AutomationPipelineConfig:
        self._save_to_config()
        prof_params = self._config.get_profile(self._config.active_profile).params
        return AutomationPipelineConfig(
            auto_boot_emulator=bool(self.chk_auto_boot.isChecked()),
            auto_launch_and_login=bool(self.chk_auto_login.isChecked()),
            auto_daily_signin=bool(self.chk_daily_signin.isChecked()),
            verify_and_equip_loadout=bool(self.chk_verify_loadout.isChecked()),
            stop_if_loadout_missing=bool(self._config.auto_stop_missing_loadout),
            auto_enter_hall_create_room=bool(self.chk_auto_room.isChecked()),
            run_sniper_farm=True,
            watchdog_auto_heal=bool(self.chk_watchdog.isChecked()),
            respect_daily_quota=bool(self.chk_respect_quota.isChecked()),
            post_finish_action=str(self.cb_post_action.currentData() or "none"),
            concurrent_multi_instance=bool(self._config.auto_concurrent_multi),
            adb_path=self._adb_path_str.strip(),
            combat_mode="sniper_farm",
            use_sniper_skill=bool(self.chk_use_sniper.isChecked()),
            afk_turn_action=self._selected_afk_turn_action(),
            physics_params=prof_params,
            self_buff_taps=int(self.sp_buff_taps.value()),
            self_move_hold_ms=int(self.sp_move_ms.value()),
            self_fire_hold_ms=int(self.sp_hold_ms.value()),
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

    def toggle_farming(self) -> None:
        if self.is_farming:
            self.stop_farming("用户点击/按 F4 急停")
        else:
            self.start_farming()

    def start_farming(self) -> bool:
        if self.is_farming:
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
                "• 点击【Yes】：打开账号密码库录入账号密码（推荐，支持断线重登与自动切号）\n"
                "• 点击【No】：仅拉起客户端并复用模拟器当前已登录界面继续流程",
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._open_account_dialog()
                _, job = self.build_single_pipeline_job()
                if job is None or not job.account_id:
                    return False
        return self.start_full_orchestration([job])

    def start_full_orchestration(self, jobs: List[AutomationJob]) -> bool:
        if self.is_farming or not jobs:
            return False
        if self._can_start_check is not None:
            allowed, msg = self._can_start_check()
            if not allowed:
                QMessageBox.warning(self, "已有任务运行中", msg)
                return False
        pipe_cfg = self.build_pipeline_config()
        self._lock_running_ui(True)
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
        ok = self._orchestrator.start(jobs)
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

    def stop_farming(self, reason: str = "用户停止") -> None:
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
            self.btn_batch,
            self.cb_emulator,
            self.btn_refresh_emu,
            self.cb_server,
            self.btn_scan_srv,
            self.btn_manage_srv,
            self.cb_account,
            self.btn_manage_acc,
            self.chk_auto_boot,
            self.chk_auto_login,
            self.chk_verify_loadout,
            self.chk_auto_room,
            self.chk_watchdog,
            self.chk_respect_quota,
            self.chk_daily_signin,
            self.cb_post_action,
            self.chk_use_sniper,
            self.cb_afk_action,
            self.sp_buff_taps,
            self.sp_move_ms,
            self.sp_hold_ms,
            self.sp_max_matches,
            self.chk_popups,
            self.chk_quick_flip,
            self.chk_debug_save,
        ):
            w.setEnabled(not locked)
        if not locked:
            self._sync_afk_action_ui()

        if locked:
            self.btn_toggle.setText("■ 急停挂机 (F4)")
            self.btn_toggle.setObjectName("DangerBtn")
        else:
            self.btn_toggle.setText("● 一键全自动挂机 (F4)")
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
        }.get(st.state, "#059669")
        self.lbl_state.setText(f"● {st.state_label}")
        self.lbl_state.setStyleSheet(f"color: {col}; font-size: 14px; font-weight: 700;")
        if st.detail:
            self.lbl_detail.setText(st.detail)
        pm_s = f"{st.last_power_mark:.1f}" if st.last_power_mark is not None else "--"
        extra_pass = f"  ·  PASS跳过 {st.pass_turns}" if st.pass_turns > 0 else ""
        self.lbl_counters.setText(
            f"已完成 {st.matches_completed} 局  ·  神枪手 {st.sniper_shots}  ·  "
            f"自伤/挖坑 {st.self_shots}{extra_pass}  ·  关弹窗 {st.popups_dismissed}  ·  力度 {pm_s}"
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
            pa.setPen(QPen(QColor("#22c55e"), 2))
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


class AutoFarmDialog(QDialog):
    """Backward-compatible dialog wrapper around `AutoFarmPanel`."""

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("智能全自动挂机主控台")
        self.resize(940, 680)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        self.panel = AutoFarmPanel(config, self)
        lay.addWidget(self.panel, 1)
        self.sp_buff_taps = self.panel.sp_buff_taps
        self.sp_hold_ms = self.panel.sp_hold_ms
        self.sp_max_matches = self.panel.sp_max_matches

    @property
    def is_farming(self) -> bool:
        return self.panel.is_farming

    def shutdown(self) -> None:
        self.panel.shutdown()
