# -*- coding: utf-8 -*-
"""Compact light daylight Qt stylesheet & vector indicator style for mini side-dock calculator."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle

from ..profiles import get_resource_path


class LightVectorStyle(QProxyStyle):
    """Fusion-based light style drawing crisp vector chevrons and rounded checkboxes under QSS."""

    def __init__(self) -> None:
        super().__init__("Fusion")

    def drawPrimitive(self, element, option, painter: QPainter, widget=None) -> None:  # noqa: N802
        if element in (
            QStyle.PrimitiveElement.PE_IndicatorSpinUp,
            QStyle.PrimitiveElement.PE_IndicatorSpinDown,
            QStyle.PrimitiveElement.PE_IndicatorArrowDown,
        ):
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            col = QColor("#475569") if enabled else QColor("#94a3b8")
            r = QRectF(option.rect)
            cx, cy = r.center().x(), r.center().y()
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(col))
            if element == QStyle.PrimitiveElement.PE_IndicatorSpinUp:
                poly = QPolygonF([
                    QPointF(cx, cy - 2.3),
                    QPointF(cx - 3.6, cy + 2.0),
                    QPointF(cx + 3.6, cy + 2.0),
                ])
            elif element == QStyle.PrimitiveElement.PE_IndicatorSpinDown:
                poly = QPolygonF([
                    QPointF(cx, cy + 2.3),
                    QPointF(cx - 3.6, cy - 2.0),
                    QPointF(cx + 3.6, cy - 2.0),
                ])
            else:
                poly = QPolygonF([
                    QPointF(cx, cy + 2.8),
                    QPointF(cx - 4.2, cy - 2.2),
                    QPointF(cx + 4.2, cy - 2.2),
                ])
            painter.drawPolygon(poly)
            painter.restore()
            return

        if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            checked = bool(option.state & QStyle.StateFlag.State_On)
            hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
            r = QRectF(option.rect).adjusted(1.0, 1.0, -1.0, -1.0)
            side = min(r.width(), r.height())
            box = QRectF(r.center().x() - side * 0.5, r.center().y() - side * 0.5, side, side)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if checked:
                fill = QColor("#2563eb") if enabled else QColor("#93c5fd")
                border = QColor("#1d4ed8") if enabled else QColor("#93c5fd")
                painter.setBrush(QBrush(fill))
                painter.setPen(QPen(border, 1.2))
                painter.drawRoundedRect(box, 3.0, 3.0)
                chk = QPainterPath()
                chk.moveTo(box.left() + side * 0.22, box.top() + side * 0.53)
                chk.lineTo(box.left() + side * 0.43, box.top() + side * 0.74)
                chk.lineTo(box.left() + side * 0.79, box.top() + side * 0.29)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#ffffff"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPath(chk)
            else:
                fill = QColor("#ffffff") if enabled else QColor("#f1f5f9")
                border = QColor("#2563eb") if (enabled and hover) else (QColor("#94a3b8") if enabled else QColor("#cbd5e1"))
                painter.setBrush(QBrush(fill))
                painter.setPen(QPen(border, 1.2))
                painter.drawRoundedRect(box, 3.0, 3.0)
            painter.restore()
            return

        super().drawPrimitive(element, option, painter, widget)


def _build_arrow_icon_qss() -> str:
    """Resolve crisp 2x anti-aliased chevron PNG icons for spinboxes & comboboxes."""
    up = get_resource_path("assets/ui/chevron_up.png")
    dn = get_resource_path("assets/ui/chevron_down.png")
    up_d = get_resource_path("assets/ui/chevron_up_disabled.png")
    dn_d = get_resource_path("assets/ui/chevron_down_disabled.png")
    if not (up.exists() and dn.exists()):
        return ""
    u = up.resolve().as_posix()
    d = dn.resolve().as_posix()
    ud = (up_d if up_d.exists() else up).resolve().as_posix()
    dd = (dn_d if dn_d.exists() else dn).resolve().as_posix()
    return f"""
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
    image: url("{u}");
    width: 10px;
    height: 10px;
}}

QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
    image: url("{d}");
    width: 10px;
    height: 10px;
}}

QDoubleSpinBox::up-arrow:disabled, QSpinBox::up-arrow:disabled {{
    image: url("{ud}");
}}

QDoubleSpinBox::down-arrow:disabled, QSpinBox::down-arrow:disabled {{
    image: url("{dd}");
}}

QComboBox::down-arrow {{
    image: url("{d}");
    width: 12px;
    height: 12px;
}}

QComboBox::down-arrow:disabled {{
    image: url("{dd}");
}}
"""


def get_app_stylesheet() -> str:
    return APP_STYLESHEET + _build_arrow_icon_qss()


def apply_light_theme(app: QApplication) -> None:
    """Apply the unified Daylight Slate & Cobalt light theme to a QApplication."""
    app.setStyle(LightVectorStyle())
    if hasattr(app.styleHints(), "setColorScheme") and hasattr(Qt, "ColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyleSheet(get_app_stylesheet())


APP_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #f4f6f9;
    color: #0f172a;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
}

QTabWidget::pane {
    border: 1px solid #d8e1ec;
    background-color: #f4f6f9;
    border-radius: 6px;
}

QTabBar::tab {
    background-color: #e9eef5;
    color: #475569;
    border: 1px solid #d8e1ec;
    border-bottom: none;
    padding: 6px 14px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #2563eb;
    border-color: #2563eb;
    color: #ffffff;
}

QTabBar::tab:hover:!selected {
    background-color: #dde6f2;
    color: #0f172a;
}

QGroupBox {
    background-color: #ffffff;
    border: 1px solid #d8e1ec;
    border-radius: 8px;
    margin-top: 10px;
    padding: 8px 10px 8px 10px;
    font-weight: 600;
    color: #1e293b;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #1d4ed8;
}

QFrame#Card {
    background-color: #ffffff;
    border: 1px solid #d8e1ec;
    border-radius: 8px;
}

QFrame#HeroCard {
    background-color: #eff6ff;
    border: 1.5px solid #3b82f6;
    border-radius: 10px;
}

QFrame#HeroCard QLabel, QFrame#Card QLabel, QFrame#Card QCheckBox,
QGroupBox QLabel, QGroupBox QCheckBox {
    background-color: transparent;
}

QFrame#HeroCard QLabel#ClearBadge {
    background-color: #ecfdf5;
    color: #047857;
    border: 1px solid #10b981;
    border-radius: 5px;
    padding: 1px 6px;
    font-weight: 600;
    font-size: 11px;
}

QFrame#HeroCard QPushButton#AvoidBtn {
    background-color: #ffe4e6;
    color: #be123c;
    border: 1px solid #f43f5e;
    border-radius: 5px;
    padding: 1px 7px;
    font-weight: 700;
    font-size: 11px;
}

QFrame#HeroCard QPushButton#AvoidBtn:hover {
    background-color: #e11d48;
    border-color: #be123c;
    color: #ffffff;
}

QLabel#HeroAngle {
    color: #0369a1;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 28px;
    font-weight: 700;
}

QLabel#HeroForce {
    color: #c2410c;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 28px;
    font-weight: 700;
}

QLabel#HeroSub {
    color: #475569;
    font-size: 11px;
}

QLabel#WindBadgeTail {
    background-color: #ecfdf5;
    color: #047857;
    border: 1px solid #10b981;
    border-radius: 5px;
    padding: 2px 6px;
    font-weight: 600;
    font-size: 11px;
}

QLabel#WindBadgeHead {
    background-color: #fff1f2;
    color: #be123c;
    border: 1px solid #f43f5e;
    border-radius: 5px;
    padding: 2px 6px;
    font-weight: 600;
    font-size: 11px;
}

QLabel#WindBadgeZero {
    background-color: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 2px 6px;
    font-weight: 600;
    font-size: 11px;
}

QPushButton {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 9px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #f1f5f9;
    border-color: #94a3b8;
}

QPushButton:pressed {
    background-color: #e2e8f0;
}

QPushButton:checked {
    background-color: #2563eb;
    border-color: #1d4ed8;
    color: #ffffff;
}

QPushButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border-color: #e2e8f0;
}

QPushButton#PrimaryBtn {
    background-color: #2563eb;
    border: 1px solid #1d4ed8;
    color: #ffffff;
    font-weight: 600;
    padding: 6px 10px;
}

QPushButton#PrimaryBtn:hover {
    background-color: #1d4ed8;
}

QPushButton#PrimaryBtn:pressed {
    background-color: #1e40af;
}

QPushButton#AccentBtn {
    background-color: #0d9488;
    border: 1px solid #0f766e;
    color: #ffffff;
    font-weight: 600;
    padding: 6px 10px;
}

QPushButton#AccentBtn:hover {
    background-color: #0f766e;
}

QPushButton#DangerBtn {
    background-color: #dc2626;
    border: 1px solid #b91c1c;
    color: #ffffff;
    font-weight: 700;
    padding: 6px 10px;
}

QPushButton#DangerBtn:hover {
    background-color: #b91c1c;
    border-color: #991b1b;
}

QFrame#NavRail {
    background-color: #e9eef5;
    border-right: 1px solid #d4dde9;
}

QPushButton#NavBtn {
    background-color: transparent;
    color: #475569;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 0px;
    padding: 12px 4px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#NavBtn:hover {
    background-color: #dde6f2;
    color: #0f172a;
}

QPushButton#NavBtn:checked {
    background-color: #dbeafe;
    color: #1d4ed8;
    border-left: 3px solid #2563eb;
    font-weight: 700;
}

QPushButton#NavUtilBtn {
    background-color: transparent;
    color: #475569;
    border: none;
    border-radius: 6px;
    padding: 8px 4px;
    margin: 2px 5px;
    font-size: 11px;
    font-weight: 600;
}

QPushButton#NavUtilBtn:hover {
    background-color: #dde6f2;
    color: #0f172a;
}

QPushButton#NavUtilBtn:checked {
    background-color: #2563eb;
    color: #ffffff;
}

QPushButton#MiniBtn {
    padding: 3px 7px;
    font-size: 11px;
}

QPushButton#ChipBtn {
    padding: 3px 4px;
    font-size: 12px;
    min-width: 0px;
}

QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px 5px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border-color: #2563eb;
}

QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border-color: #e2e8f0;
}

QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button {
    width: 16px;
    background-color: #f1f5f9;
    border-left: 1px solid #cbd5e1;
}

QDoubleSpinBox::up-button, QSpinBox::up-button {
    border-top-right-radius: 4px;
    border-bottom: 1px solid #e2e8f0;
}

QDoubleSpinBox::down-button, QSpinBox::down-button {
    border-bottom-right-radius: 4px;
}

QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover,
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #e2e8f0;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #e2e8f0;
    background-color: #f8fafc;
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}

QComboBox::drop-down:hover {
    background-color: #e2e8f0;
}

QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    selection-background-color: #dbeafe;
    selection-color: #1d4ed8;
    border: 1px solid #cbd5e1;
    outline: none;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #cbd5e1;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #2563eb;
    border: 1px solid #1d4ed8;
    width: 15px;
    margin: -5px 0;
    border-radius: 7px;
}

QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    gridline-color: #e2e8f0;
    border: 1px solid #d8e1ec;
    border-radius: 6px;
    color: #0f172a;
    selection-background-color: #dbeafe;
    selection-color: #0f172a;
}

QHeaderView::section {
    background-color: #f1f5f9;
    color: #475569;
    padding: 4px 4px;
    border: none;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #cbd5e1;
    font-weight: 600;
    font-size: 11px;
}

QTableCornerButton::section {
    background-color: #f1f5f9;
    border: none;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #cbd5e1;
}

QCheckBox {
    spacing: 6px;
    color: #1e293b;
}

QPlainTextEdit {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
}

QToolTip {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px 6px;
}

QScrollBar:vertical {
    background: #f1f5f9;
    width: 8px;
    margin: 0;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: #cbd5e1;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background: #f1f5f9;
    height: 8px;
    margin: 0;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background: #cbd5e1;
    min-width: 24px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal:hover {
    background: #94a3b8;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
"""
