# -*- coding: utf-8 -*-
"""Ultra-slim vertical frameless mini HUD (~114x292) showing all reachable tiered shot cards.

No manual angle-switching buttons: always displays all reachable tiers (高抛 / 半抛 / 低抛)
with clear path status (✓通 vs 挡 X.X), and highlights the easiest-to-dig-through shot (★易穿)
when obstructed.
"""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..vision import TierRecommendation


class _TierShotCard(QFrame):
    """Compact 2-line recommendation card for one shot tier inside the vertical HUD."""

    _TIER_COLORS = {
        "高抛": ("#7e22ce", "#faf5ff", "#9333ea"),
        "半抛": ("#047857", "#ecfdf5", "#10b981"),
        "低抛": ("#0369a1", "#f0f9ff", "#0284c7"),
        "最易打穿": ("#be123c", "#fff1f2", "#f43f5e"),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("TierCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.setSpacing(1)

        top = QHBoxLayout()
        top.setSpacing(2)
        self.lbl_tier = QLabel("高抛")
        self.lbl_note = QLabel("✓通")
        self.lbl_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.lbl_tier)
        top.addStretch()
        top.addWidget(self.lbl_note)
        lay.addLayout(top)

        bot = QHBoxLayout()
        bot.setSpacing(4)
        self.lbl_angle = QLabel("74°")
        self.lbl_angle.setStyleSheet(
            "background: transparent; color: #0369a1; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
            "font-size: 18px; font-weight: 700;"
        )
        self.lbl_force = QLabel("96.0")
        self.lbl_force.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_force.setStyleSheet(
            "background: transparent; color: #c2410c; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
            "font-size: 18px; font-weight: 700;"
        )
        bot.addWidget(self.lbl_angle)
        bot.addStretch()
        bot.addWidget(self.lbl_force)
        lay.addLayout(bot)

    def set_recommendation(
        self,
        rec: TierRecommendation,
        *,
        is_easiest_blocked: bool = False,
    ) -> None:
        fg, _bg, border = self._TIER_COLORS.get(rec.tier_name, ("#1d4ed8", "#eff6ff", "#2563eb"))
        thick = rec.obstruction.solid_distance_units
        oob = rec.obstruction.out_of_bounds

        if rec.out_of_sector:
            # Angle lies outside the weapon's live slope-tilted red reachable sector -> subtle muted dashed card
            self.setStyleSheet(
                "QFrame#TierCard { background-color: #f8fafc; "
                "border: 1px dashed #94a3b8; border-left: 3px solid #94a3b8; border-radius: 7px; }"
            )
            self.lbl_tier.setText(rec.tier_name)
            self.lbl_tier.setStyleSheet(
                "background: transparent; color: #64748b; font-size: 11px; font-weight: 700;"
            )
            note = "超角·挡" if rec.obstruction.blocked else "超角"
            self.lbl_note.setText(note)
            self.lbl_note.setStyleSheet(
                "background: transparent; color: #94a3b8; font-size: 9px; font-weight: 700;"
            )
            self.lbl_angle.setStyleSheet(
                "background: transparent; color: #64748b; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 17px; font-weight: 700;"
            )
            self.lbl_force.setStyleSheet(
                "background: transparent; color: #9a3412; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 17px; font-weight: 700;"
            )
        elif rec.is_dig_fallback:
            # All tiers obstructed -> highlight the single easiest-to-dig-through tier!
            self.setStyleSheet(
                "QFrame#TierCard { background-color: #ffe4e6; "
                "border: 1.4px solid #e11d48; border-left: 3.5px solid #d97706; border-radius: 7px; }"
            )
            self.lbl_tier.setText(rec.tier_name)
            self.lbl_tier.setStyleSheet(
                "background: transparent; color: #9f1239; font-size: 11px; font-weight: 700;"
            )
            note = "★易穿" if (oob or thick >= 40.0) else f"★易穿{thick:.1f}"
            self.lbl_note.setText(note)
            self.lbl_note.setStyleSheet(
                "background: transparent; color: #b45309; font-size: 9px; font-weight: 700;"
            )
            self.lbl_angle.setStyleSheet(
                "background: transparent; color: #0369a1; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
            self.lbl_force.setStyleSheet(
                "background: transparent; color: #c2410c; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
        elif rec.obstruction.blocked and is_easiest_blocked:
            # Mixed mode (some tiers clear, 2+ tiers blocked): badge the thinnest blocked tier
            self.setStyleSheet(
                "QFrame#TierCard { background-color: #fffbeb; "
                "border: 1px solid #f59e0b; border-left: 3px solid #d97706; border-radius: 7px; }"
            )
            self.lbl_tier.setText(rec.tier_name)
            self.lbl_tier.setStyleSheet(
                "background: transparent; color: #92400e; font-size: 11px; font-weight: 700;"
            )
            note = "越界" if oob else (f"易穿{thick:.1f}" if thick < 40.0 else "易穿")
            self.lbl_note.setText(note)
            self.lbl_note.setStyleSheet(
                "background: transparent; color: #b45309; font-size: 9px; font-weight: 700;"
            )
            self.lbl_angle.setStyleSheet(
                "background: transparent; color: #0369a1; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
            self.lbl_force.setStyleSheet(
                "background: transparent; color: #c2410c; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
        elif rec.obstruction.blocked:
            # Standard obstructed tier: still shown with exact angle/force & obstacle thickness
            self.setStyleSheet(
                "QFrame#TierCard { background-color: #fff1f2; "
                "border: 1px solid #fecdd3; border-left: 3px solid #f43f5e; border-radius: 7px; }"
            )
            self.lbl_tier.setText(rec.tier_name)
            self.lbl_tier.setStyleSheet(
                "background: transparent; color: #be123c; font-size: 11px; font-weight: 700;"
            )
            note = "越界" if oob else (f"挡{thick:.1f}" if thick < 40.0 else "受阻")
            self.lbl_note.setText(note)
            self.lbl_note.setStyleSheet(
                "background: transparent; color: #c2410c; font-size: 9px; font-weight: 600;"
            )
            self.lbl_angle.setStyleSheet(
                "background: transparent; color: #0369a1; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
            self.lbl_force.setStyleSheet(
                "background: transparent; color: #c2410c; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
        else:
            # Clear unobstructed shot
            self.setStyleSheet(
                f"QFrame#TierCard {{ background-color: #f8fafc; "
                f"border: 1px solid #d8e1ec; border-left: 3px solid {border}; border-radius: 7px; }}"
            )
            self.lbl_tier.setText(rec.tier_name)
            self.lbl_tier.setStyleSheet(
                f"background: transparent; color: {fg}; font-size: 11px; font-weight: 700;"
            )
            self.lbl_note.setText("✓通")
            self.lbl_note.setStyleSheet(
                "background: transparent; color: #047857; font-size: 9px; font-weight: 700;"
            )
            self.lbl_angle.setStyleSheet(
                "background: transparent; color: #0369a1; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )
            self.lbl_force.setStyleSheet(
                "background: transparent; color: #c2410c; font-family: 'Consolas', 'Microsoft YaHei UI', monospace;"
                "font-size: 18px; font-weight: 700;"
            )

        self.lbl_angle.setText(f"{rec.solution.angle_deg:.0f}°")
        self.lbl_force.setText(f"{rec.solution.force:.1f}")


class LiveHudOverlay(QWidget):
    """Razor-slim vertical (~114x292) floating sidebar docked outside the emulator viewport.

    Always displays all reachable shot tiers (高抛 / 半抛 / 低抛) with obstacle status
    (✓通 vs 挡 X.X) and highlights the easiest-to-dig-through shot (★易穿) when blocked.
    """

    stopRequested = Signal()
    expandRequested = Signal()
    teamToggleRequested = Signal()
    nextEnemyRequested = Signal()
    positionMoved = Signal(int, int)

    HUD_WIDTH = 114
    HUD_HEIGHT = 292

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("TNT 迷你浮窗")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self.HUD_WIDTH, self.HUD_HEIGHT)

        self._drag_offset: Optional[QPoint] = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)

        self.card = QFrame()
        self.card.setObjectName("HudCard")
        self._set_dig_border(False)
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(3)

        # 1. Top micro control bar: [蓝/红] [展开] [■]
        top = QHBoxLayout()
        top.setSpacing(3)

        self.btn_team = QPushButton("蓝")
        self.btn_team.setFixedSize(22, 18)
        self.btn_team.setToolTip("点击切换我方队伍颜色（蓝/红）")
        self.btn_team.clicked.connect(self.teamToggleRequested.emit)
        self.set_team("blue")

        btn_expand = QPushButton("展开")
        btn_expand.setFixedHeight(18)
        btn_expand.setToolTip("展开完整主窗口（保持实时识别）")
        btn_expand.setStyleSheet(self._micro_btn_css("#334155", "#cbd5e1"))
        btn_expand.clicked.connect(self.expandRequested.emit)

        btn_stop = QPushButton("■")
        btn_stop.setFixedSize(22, 18)
        btn_stop.setToolTip("停止实时识别并返回主窗口 (F2)")
        btn_stop.setStyleSheet(self._micro_btn_css("#be123c", "#fda4af", bg="#fff1f2", hover_bg="#ffe4e6"))
        btn_stop.clicked.connect(self.stopRequested.emit)

        top.addWidget(self.btn_team)
        top.addWidget(btn_expand, 1)
        top.addWidget(btn_stop)
        lay.addLayout(top)

        # 2. Telemetry summary: Distance + Elevation (高/低) & Direction + Wind
        self.lbl_dist_elev = QLabel("◐ 搜窗中")
        self.lbl_dist_elev.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_dist_elev.setStyleSheet(
            "background: transparent; color: #b45309; font-size: 10px; font-weight: 700;"
        )
        lay.addWidget(self.lbl_dist_elev)

        self.lbl_wind_dir = QLabel("等待进战斗")
        self.lbl_wind_dir.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_wind_dir.setStyleSheet(
            "background: transparent; color: #64748b; font-size: 10px; font-weight: 600;"
        )
        lay.addWidget(self.lbl_wind_dir)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: #e2e8f0; border: none;")
        lay.addWidget(sep)

        # 3. Waiting placeholder (visible only before battle lock)
        self.lbl_waiting = QLabel("等待进入\n战斗画面...")
        self.lbl_waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_waiting.setStyleSheet(
            "background: transparent; color: #64748b; font-size: 12px; font-weight: 600; padding: 28px 0;"
        )
        lay.addWidget(self.lbl_waiting)

        # 4. Up to 3 tiered shot cards (高抛 / 半抛 / 低抛; blocked tiers auto-hidden; all-blocked -> 最易打穿)
        self._tier_cards: List[_TierShotCard] = [_TierShotCard() for _ in range(3)]
        for c in self._tier_cards:
            c.setVisible(False)
            lay.addWidget(c)

        # 5. Subtle note when some tiers were filtered out due to obstacles / sector bounds
        self.lbl_filter_hint = QLabel("")
        self.lbl_filter_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_filter_hint.setStyleSheet(
            "background: transparent; color: #64748b; font-size: 9px;"
        )
        self.lbl_filter_hint.setVisible(False)
        lay.addWidget(self.lbl_filter_hint)

        # 5a. Live current-angle direct force strip (e.g. "现77°→97.0 ✓" or "⚡蓄力锁定")
        self.lbl_live_dial = QLabel("")
        self.lbl_live_dial.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_live_dial.setStyleSheet(
            "background-color: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; "
            "border-radius: 5px; padding: 1px 3px; font-size: 9.5px; font-weight: 700;"
        )
        self.lbl_live_dial.setVisible(False)
        lay.addWidget(self.lbl_live_dial)

        # 5b. Compact last-shot measured power feedback (e.g. "上发 63.5 差-0.5")
        self.lbl_shot_feedback = QLabel("")
        self.lbl_shot_feedback.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_shot_feedback.setStyleSheet(
            "background: transparent; color: #0369a1; font-size: 9px; font-weight: 600;"
        )
        self.lbl_shot_feedback.setVisible(False)
        lay.addWidget(self.lbl_shot_feedback)

        lay.addStretch(1)

        # 6. Optional multiplayer enemy switcher
        self.btn_enemy = QPushButton("切敌 1/2")
        self.btn_enemy.setFixedHeight(19)
        self.btn_enemy.setToolTip("多人局切换锁定敌方目标")
        self.btn_enemy.setStyleSheet(self._micro_btn_css("#c2410c", "#fdba74", bg="#fff7ed", hover_bg="#ffedd5"))
        self.btn_enemy.clicked.connect(self.nextEnemyRequested.emit)
        self.btn_enemy.setVisible(False)
        lay.addWidget(self.btn_enemy)

        outer.addWidget(self.card)

    @staticmethod
    def _micro_btn_css(
        fg: str,
        border: str,
        bg: str = "#f1f5f9",
        hover_bg: str = "#e2e8f0",
    ) -> str:
        return (
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border};"
            "border-radius: 4px; padding: 0px 3px; font-size: 10px; font-weight: 600; min-width: 0px; }"
            f"QPushButton:hover {{ background-color: {hover_bg}; color: #0f172a; }}"
        )

    def _set_dig_border(self, all_blocked: bool, my_turn: bool = False) -> None:
        if all_blocked:
            border = "#f43f5e"
        elif my_turn:
            border = "#10b981"
        else:
            border = "#2563eb"
        self.card.setStyleSheet(
            f"QFrame#HudCard {{ background-color: rgba(255, 255, 255, 244); "
            f"border: 1.5px solid {border}; border-radius: 10px; }}"
        )

    # ---- Drag anywhere on HUD ----

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            pos = self.pos()
            self.positionMoved.emit(pos.x(), pos.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ---- Live State Sync ----

    def set_team(self, self_team: str, auto_confirmed: bool = False) -> None:
        mode_note = "本局已锁定，不会再自动切换" if auto_confirmed else "开局识别中"
        if self_team == "blue":
            self.btn_team.setText("蓝")
            self.btn_team.setStyleSheet(self._micro_btn_css("#1d4ed8", "#3b82f6", bg="#eff6ff", hover_bg="#dbeafe"))
            self.btn_team.setToolTip(f"我方阵营：蓝队（{mode_note}，点击可手动切红）")
        else:
            self.btn_team.setText("红")
            self.btn_team.setStyleSheet(self._micro_btn_css("#be123c", "#f43f5e", bg="#fff1f2", hover_bg="#ffe4e6"))
            self.btn_team.setToolTip(f"我方阵营：红队（{mode_note}，点击可手动切蓝）")

    def visible_tier_names(self) -> List[str]:
        return [c.lbl_tier.text() for c in self._tier_cards if c.isVisible()]

    def update_hud(
        self,
        *,
        locked: bool,
        fresh: bool,
        status_text: str,
        dx: float,
        dy: float,
        wind_text: str,
        wind_eff: float,
        facing: int,
        recommendations: List[TierRecommendation],
        enemy_index: int,
        enemy_count: int,
        wait_detail: str = "",
        scene: str = "unknown",
        dial_facing: Optional[int] = None,
        my_turn: bool = False,
        last_shot_note: str = "",
        sub_scene: str = "",
        live_dial_note: str = "",
        live_dial_blocked: bool = False,
        charging: bool = False,
    ) -> None:
        self.btn_enemy.setVisible(locked and enemy_count > 1)
        if locked and enemy_count > 1:
            self.btn_enemy.setText(f"切敌 {enemy_index + 1}/{enemy_count}")

        if not locked or not recommendations:
            self._set_dig_border(False, my_turn=False)
            self.lbl_dist_elev.setText(status_text)
            if sub_scene == "matching":
                top_col = "#b45309"
                sub_txt = "房间·匹配排队"
                sub_col = "#d97706"
            elif sub_scene == "vs_loading":
                top_col = "#b45309"
                sub_txt = "对战·VS加载中"
                sub_col = "#d97706"
            elif sub_scene == "score_table":
                top_col = "#0369a1"
                sub_txt = "赛后·经验结算"
                sub_col = "#2563eb"
            elif sub_scene == "card_flip":
                top_col = "#0369a1"
                sub_txt = "赛后·翻牌奖励"
                sub_col = "#2563eb"
            elif scene == "room":
                top_col = "#0369a1"
                sub_txt = "全屏判态·房间"
                sub_col = "#2563eb"
            elif scene == "loading":
                top_col = "#b45309"
                sub_txt = "全屏判态·加载"
                sub_col = "#d97706"
            elif scene == "lobby":
                top_col = "#475569"
                sub_txt = "全屏判态·非战"
                sub_col = "#64748b"
            elif scene == "battle":
                top_col = "#b45309"
                sub_txt = "战斗中·定位中"
                sub_col = "#64748b"
            else:
                top_col = "#b45309"
                sub_txt = "自动跟随中"
                sub_col = "#64748b"
            self.lbl_dist_elev.setStyleSheet(
                f"background: transparent; color: {top_col}; font-size: 10px; font-weight: 700;"
            )
            self.lbl_wind_dir.setText(sub_txt)
            self.lbl_wind_dir.setStyleSheet(
                f"background: transparent; color: {sub_col}; font-size: 10px;"
            )
            if not locked:
                self.lbl_waiting.setText(wait_detail or "等待进入\n战斗画面...")
            else:
                self.lbl_waiting.setText("100力内\n暂无可行解")
            self.lbl_waiting.setVisible(True)
            for c in self._tier_cards:
                c.setVisible(False)
            self.lbl_filter_hint.setVisible(False)
            self.lbl_live_dial.setVisible(False)
            self.lbl_shot_feedback.setVisible(False)
            return

        self.lbl_waiting.setVisible(False)
        dot = "●" if fresh else "◐"
        if abs(dy) < 0.25:
            elev_txt = "平"
        elif dy > 0:
            elev_txt = f"高{dy:.1f}"
        else:
            elev_txt = f"低{abs(dy):.1f}"
        self.lbl_dist_elev.setText(f"{dot} {dx:.1f}距·{elev_txt}")
        self.lbl_dist_elev.setStyleSheet(
            f"background: transparent; color: {'#047857' if fresh else '#b45309'}; "
            "font-size: 10px; font-weight: 700;"
        )

        # Highlight explicit turn-around warning when character's actual muzzle facing opposes target!
        facing_mismatch = dial_facing in (-1, 1) and facing in (-1, 1) and dial_facing != facing
        if facing_mismatch:
            dir_txt = "⚠转右→" if facing > 0 else "←转左⚠"
            w_col = "#c2410c"
            w_weight = "700"
        else:
            dir_txt = "右→" if facing > 0 else "←左"
            w_col = "#047857" if wind_eff > 0.05 else ("#be123c" if wind_eff < -0.05 else "#475569")
            w_weight = "600"
        self.lbl_wind_dir.setText(f"{dir_txt} · {wind_text}")
        self.lbl_wind_dir.setStyleSheet(
            f"background: transparent; color: {w_col}; font-size: 10px; font-weight: {w_weight};"
        )

        all_blocked = all(r.obstruction.blocked for r in recommendations) or any(
            r.is_dig_fallback for r in recommendations
        )
        blocked_indices = [i for i, r in enumerate(recommendations) if r.obstruction.blocked]
        easiest_blocked_idx: Optional[int] = None
        if not all_blocked and len(blocked_indices) >= 2:
            easiest_blocked_idx = min(
                blocked_indices,
                key=lambda i: (
                    500.0 if recommendations[i].obstruction.out_of_bounds else 0.0
                )
                + recommendations[i].obstruction.solid_distance_units,
            )

        self._set_dig_border(all_blocked, my_turn=my_turn)

        for idx, card in enumerate(self._tier_cards):
            if idx < len(recommendations):
                card.set_recommendation(
                    recommendations[idx],
                    is_easiest_blocked=(idx == easiest_blocked_idx),
                )
                card.setVisible(True)
            else:
                card.setVisible(False)

        any_out_of_sector = any(r.out_of_sector for r in recommendations)
        if all_blocked:
            self.lbl_filter_hint.setText("全受阻 · ★最易打穿")
            self.lbl_filter_hint.setStyleSheet(
                "background: transparent; color: #be123c; font-size: 9px; font-weight: 700;"
            )
            self.lbl_filter_hint.setVisible(True)
        elif blocked_indices:
            self.lbl_filter_hint.setText("✓直达 · 橙挡供参考")
            self.lbl_filter_hint.setStyleSheet(
                "background: transparent; color: #b45309; font-size: 9px; font-weight: 600;"
            )
            self.lbl_filter_hint.setVisible(True)
        elif any_out_of_sector:
            self.lbl_filter_hint.setText("虚线超出当前红区")
            self.lbl_filter_hint.setStyleSheet(
                "background: transparent; color: #64748b; font-size: 9px; font-weight: 600;"
            )
            self.lbl_filter_hint.setVisible(True)
        else:
            self.lbl_filter_hint.setVisible(False)

        if live_dial_note:
            self.lbl_live_dial.setText(live_dial_note)
            if charging:
                self.lbl_live_dial.setStyleSheet(
                    "background-color: #fef3c7; color: #b45309; border: 1px solid #f59e0b; "
                    "border-radius: 5px; padding: 1px 3px; font-size: 9.5px; font-weight: 700;"
                )
            elif live_dial_blocked:
                self.lbl_live_dial.setStyleSheet(
                    "background-color: #fff1f2; color: #be123c; border: 1px solid #fda4af; "
                    "border-radius: 5px; padding: 1px 3px; font-size: 9.5px; font-weight: 700;"
                )
            else:
                self.lbl_live_dial.setStyleSheet(
                    "background-color: #ecfdf5; color: #047857; border: 1px solid #6ee7b7; "
                    "border-radius: 5px; padding: 1px 3px; font-size: 9.5px; font-weight: 700;"
                )
            self.lbl_live_dial.setVisible(True)
        else:
            self.lbl_live_dial.setVisible(False)

        if last_shot_note:
            self.lbl_shot_feedback.setText(last_shot_note)
            self.lbl_shot_feedback.setVisible(True)
        else:
            self.lbl_shot_feedback.setVisible(False)
