# -*- coding: utf-8 -*-
"""One-drag fullscreen game viewport selector with live Minimap & Wind ROI alignment guides."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from ..vision import MINIMAP_ROI, WIND_ROI


class RegionSelectorOverlay(QWidget):
    """Drag one rectangle over the game battle area; shows real-time minimap & wind guide boxes."""

    # Emits global screen logical rect (x, y, w, h)
    regionSelected = Signal(int, int, int, int)
    cancelled = Signal()

    def __init__(
        self,
        screenshot: QPixmap,
        screen_geometry: QRect,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._screenshot = screenshot
        self._screen_geo = screen_geometry
        self._p1: Optional[QPointF] = None
        self._p2: Optional[QPointF] = None
        self._dragging = False
        self.setGeometry(screen_geometry)

    @classmethod
    def capture_current_screen(cls) -> tuple[QPixmap, QRect]:
        cursor_pos = QCursor.pos()
        screen = QGuiApplication.screenAt(cursor_pos) or QGuiApplication.primaryScreen()
        assert screen is not None
        return screen.grabWindow(0), screen.geometry()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            self.close()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()
            self.close()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._p1 = event.position()
            self._p2 = event.position()
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._p2 = event.position()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        if self._p1 is None or self._p2 is None:
            return
        x1 = int(min(self._p1.x(), self._p2.x()))
        y1 = int(min(self._p1.y(), self._p2.y()))
        w = int(abs(self._p2.x() - self._p1.x()))
        h = int(abs(self._p2.y() - self._p1.y()))
        if w < 160 or h < 100:
            self._p1 = None
            self._p2 = None
            self.update()
            return
        gx = self._screen_geo.x() + x1
        gy = self._screen_geo.y() + y1
        self.regionSelected.emit(gx, gy, w, h)
        self.close()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.drawPixmap(self.rect(), self._screenshot)
        p.fillRect(self.rect(), QColor(8, 15, 30, 105))

        if self._p1 is not None and self._p2 is not None:
            r = QRectF(self._p1, self._p2).normalized()
            # Show un-dimmed game preview inside selection
            dpr = self._screenshot.devicePixelRatio() or 1.0
            src = QRect(
                int(r.left() * dpr),
                int(r.top() * dpr),
                int(r.width() * dpr),
                int(r.height() * dpr),
            )
            p.drawPixmap(r.toRect(), self._screenshot, src)

            # Outer game viewport border
            p.setPen(QPen(QColor("#38bdf8"), 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)

            # Live preview of auto-detected Minimap & Wind sub-regions inside the dragged box!
            if r.width() >= 120 and r.height() >= 80:
                mm_r = QRectF(
                    r.left() + r.width() * MINIMAP_ROI[0],
                    r.top() + r.height() * MINIMAP_ROI[1],
                    r.width() * (MINIMAP_ROI[2] - MINIMAP_ROI[0]),
                    r.height() * (MINIMAP_ROI[3] - MINIMAP_ROI[1]),
                )
                w_r = QRectF(
                    r.left() + r.width() * WIND_ROI[0],
                    r.top() + r.height() * WIND_ROI[1],
                    r.width() * (WIND_ROI[2] - WIND_ROI[0]),
                    r.height() * (WIND_ROI[3] - WIND_ROI[1]),
                )
                p.setPen(QPen(QColor("#e879f9"), 1.8, Qt.PenStyle.DashLine))
                p.drawRect(mm_r)
                p.setPen(QPen(QColor("#fbbf24"), 1.8, Qt.PenStyle.DashLine))
                p.drawRect(w_r)

                p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
                p.setPen(QColor("#f0abfc"))
                p.drawText(mm_r.adjusted(4, 2, 0, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "小地图识别区")
                p.setPen(QColor("#fde68a"))
                p.drawText(w_r.adjusted(0, 2, 0, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, "风标识别区")

        banner = QRectF(self.width() * 0.5 - 350, 18, 700, 44)
        p.setBrush(QBrush(QColor(255, 255, 255, 242)))
        p.setPen(QPen(QColor("#2563eb"), 1.5))
        p.drawRoundedRect(banner, 10, 10)
        p.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        p.setPen(QColor("#0f172a"))
        p.drawText(
            banner,
            Qt.AlignmentFlag.AlignCenter,
            "按住左键框选【游戏战斗画面区域】（让紫虚线盖住小地图、黄虚线盖住顶部风标） | 右键/Esc 取消",
        )
        p.end()
