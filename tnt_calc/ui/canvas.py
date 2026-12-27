# -*- coding: utf-8 -*-
"""Interactive 2D battlefield canvas supporting point picking, screenshot backdrop, and parabola overlay."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from ..physics import PhysicsParams, ShotSolution, sample_trajectory


class BattlefieldCanvas(QWidget):
    """Interactive canvas where users pick/drag self & enemy points and view live trajectories.

    Supports two seamless representations:
    1. Pure coordinate grid mode (world units = 屏距)
    2. Static screenshot backdrop mode (image pixel coordinates mapped via `px_per_unit`)
    """

    # Emitted when user clicks/drags points or calibrates scale:
    # (dx_abs, dy, facing) where facing=+1 means shooting right, -1 means shooting left
    geometryChanged = Signal(float, float, int)
    # Emitted when user recalibrates 1-screen width on a loaded image
    scaleCalibrated = Signal(float)

    MODE_AUTO = "auto"      # 左键我方/拖近点，右键敌方
    MODE_SELF = "self"      # 左键固定选我方
    MODE_ENEMY = "enemy"    # 左键固定选敌方
    MODE_RULER = "ruler"    # 拖动标定 1 屏宽度（截图模式下）

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setMouseTracking(True)

        self._mode: str = self.MODE_AUTO
        self._params: PhysicsParams = PhysicsParams()
        self._wind_eff: float = 0.0

        # Pure grid world coordinates (units = 屏距, y upward)
        self._self_world = QPointF(2.0, 0.0)
        self._enemy_world = QPointF(12.0, 0.0)
        self._grid_zoom: float = 1.0

        # Optional static screenshot backdrop
        self._bg_pixmap: Optional[QPixmap] = None
        self._bg_self_px: Optional[QPointF] = None   # in original image pixel coords
        self._bg_enemy_px: Optional[QPointF] = None  # in original image pixel coords
        self._bg_px_per_screen: float = 800.0
        self._bg_ruler_p1: Optional[QPointF] = None  # image coords for ruler drag visual
        self._bg_ruler_p2: Optional[QPointF] = None

        # Solutions to draw
        self._solutions: List[ShotSolution] = []
        self._selected_index: int = 0

        # Drag interaction state
        self._dragging: Optional[str] = None  # "self", "enemy", "ruler"

    # ---- Public API ----

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if mode == self.MODE_RULER:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def has_backdrop(self) -> bool:
        return self._bg_pixmap is not None and not self._bg_pixmap.isNull()

    def set_params_and_solutions(
        self,
        params: PhysicsParams,
        wind_eff: float,
        solutions: List[ShotSolution],
        selected_index: int = 0,
    ) -> None:
        self._params = params
        self._wind_eff = wind_eff
        self._solutions = list(solutions)
        self._selected_index = max(0, min(selected_index, len(self._solutions) - 1)) if self._solutions else 0
        self.update()

    def set_selected_solution(self, index: int) -> None:
        if 0 <= index < len(self._solutions):
            self._selected_index = index
            self.update()

    def set_relative_target(self, dx_abs: float, dy: float, facing: int) -> None:
        """Update enemy position from numeric spinboxes without emitting feedback loop."""
        dx_signed = abs(dx_abs) * (1 if facing >= 0 else -1)
        if self.has_backdrop() and self._bg_self_px is not None:
            px_per_unit = self._px_per_unit()
            ex = self._bg_self_px.x() + dx_signed * px_per_unit
            ey = self._bg_self_px.y() - dy * px_per_unit  # image Y points downward
            self._bg_enemy_px = QPointF(ex, ey)
        else:
            sx = self._self_world.x()
            sy = self._self_world.y()
            self._enemy_world = QPointF(sx + dx_signed, sy + dy)
        self.update()

    def set_backdrop_image(
        self,
        pixmap: QPixmap,
        px_per_screen: float,
        self_px: Optional[QPointF] = None,
        enemy_px: Optional[QPointF] = None,
    ) -> None:
        """Load a static game screenshot into canvas with calibrated 1-screen pixel width."""
        self._bg_pixmap = pixmap
        self._bg_px_per_screen = max(40.0, px_per_screen)
        w, h = pixmap.width(), pixmap.height()
        self._bg_self_px = self_px if self_px is not None else QPointF(w * 0.25, h * 0.65)
        self._bg_enemy_px = enemy_px if enemy_px is not None else QPointF(w * 0.75, h * 0.65)
        self._bg_ruler_p1 = None
        self._bg_ruler_p2 = None
        self._emit_geometry()
        self.update()

    def update_screen_px_scale(self, px_per_screen: float) -> None:
        self._bg_px_per_screen = max(40.0, px_per_screen)
        if self.has_backdrop():
            self._emit_geometry()
        self.update()

    def clear_backdrop(self) -> None:
        self._bg_pixmap = None
        self._bg_self_px = None
        self._bg_enemy_px = None
        self._bg_ruler_p1 = None
        self._bg_ruler_p2 = None
        self._grid_zoom = 1.0
        self.update()

    def reset_view(self) -> None:
        self._grid_zoom = 1.0
        self.update()

    def current_geometry(self) -> Tuple[float, float, int]:
        """Return (dx_abs, dy, facing) in 屏距 units."""
        if self.has_backdrop() and self._bg_self_px is not None and self._bg_enemy_px is not None:
            ppu = self._px_per_unit()
            dx_signed = (self._bg_enemy_px.x() - self._bg_self_px.x()) / ppu
            dy = (self._bg_self_px.y() - self._bg_enemy_px.y()) / ppu  # upward positive
        else:
            dx_signed = self._enemy_world.x() - self._self_world.x()
            dy = self._enemy_world.y() - self._self_world.y()
        facing = 1 if dx_signed >= 0.0 else -1
        return (abs(dx_signed), dy, facing)

    # ---- Coordinate Transforms ----

    def _px_per_unit(self) -> float:
        ups = max(1.0, self._params.units_per_screen)
        return self._bg_px_per_screen / ups

    def _image_draw_rect(self) -> QRectF:
        """Aspect-fit destination rectangle for backdrop image inside widget."""
        if not self.has_backdrop():
            return QRectF(self.rect())
        assert self._bg_pixmap is not None
        margin = 10.0
        avail_w = max(10.0, self.width() - 2 * margin)
        avail_h = max(10.0, self.height() - 2 * margin)
        iw, ih = float(self._bg_pixmap.width()), float(self._bg_pixmap.height())
        scale = min(avail_w / iw, avail_h / ih)
        dw, dh = iw * scale, ih * scale
        ox = (self.width() - dw) * 0.5
        oy = (self.height() - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def _img_to_widget(self, pt: QPointF) -> QPointF:
        r = self._image_draw_rect()
        assert self._bg_pixmap is not None
        sx = r.width() / max(1.0, float(self._bg_pixmap.width()))
        sy = r.height() / max(1.0, float(self._bg_pixmap.height()))
        return QPointF(r.left() + pt.x() * sx, r.top() + pt.y() * sy)

    def _widget_to_img(self, pt: QPointF) -> QPointF:
        r = self._image_draw_rect()
        assert self._bg_pixmap is not None
        sx = float(self._bg_pixmap.width()) / max(1.0, r.width())
        sy = float(self._bg_pixmap.height()) / max(1.0, r.height())
        x = max(0.0, min(float(self._bg_pixmap.width()), (pt.x() - r.left()) * sx))
        y = max(0.0, min(float(self._bg_pixmap.height()), (pt.y() - r.top()) * sy))
        return QPointF(x, y)

    def _grid_transform(self) -> Tuple[float, float, float]:
        """Compute (scale_px_per_unit, origin_x_px, origin_y_px) for pure grid mode."""
        pad_l, pad_r, pad_t, pad_b = 46.0, 26.0, 38.0, 38.0
        w = max(80.0, self.width() - pad_l - pad_r)
        h = max(80.0, self.height() - pad_t - pad_b)

        dx_abs, dy, _ = self.current_geometry()
        span_x = max(16.0, dx_abs + 6.0) / self._grid_zoom
        # Estimate max apex from current solutions for comfortable vertical fit
        max_apex = max(6.0, max(0.0, dy) + 3.0)
        if self._solutions and 0 <= self._selected_index < len(self._solutions):
            max_apex = max(max_apex, self._solutions[self._selected_index].apex_y + 2.0)
        min_y = min(-3.0, dy - 2.0)
        span_y = max(10.0, (max_apex - min_y)) / self._grid_zoom

        scale = min(w / span_x, h / span_y)
        scale = max(8.0, min(120.0, scale))

        # Center horizontally around midpoint of self & enemy
        mid_x = 0.5 * (self._self_world.x() + self._enemy_world.x())
        origin_x = pad_l + w * 0.5 - mid_x * scale
        # Place ground (y=0) nicely in lower portion
        y_center = 0.5 * (max_apex + min_y)
        origin_y = pad_t + h * 0.5 + y_center * scale
        return (scale, origin_x, origin_y)

    def _world_to_widget(self, pt: QPointF) -> QPointF:
        scale, ox, oy = self._grid_transform()
        return QPointF(ox + pt.x() * scale, oy - pt.y() * scale)

    def _widget_to_world(self, pt: QPointF) -> QPointF:
        scale, ox, oy = self._grid_transform()
        return QPointF((pt.x() - ox) / scale, (oy - pt.y()) / scale)

    def _self_widget_pos(self) -> QPointF:
        if self.has_backdrop() and self._bg_self_px is not None:
            return self._img_to_widget(self._bg_self_px)
        return self._world_to_widget(self._self_world)

    def _enemy_widget_pos(self) -> QPointF:
        if self.has_backdrop() and self._bg_enemy_px is not None:
            return self._img_to_widget(self._bg_enemy_px)
        return self._world_to_widget(self._enemy_world)

    def _emit_geometry(self) -> None:
        dx_abs, dy, facing = self.current_geometry()
        self.geometryChanged.emit(dx_abs, dy, facing)

    # ---- Mouse / Wheel Events ----

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        btn = event.button()

        if self._mode == self.MODE_RULER and btn == Qt.MouseButton.LeftButton and self.has_backdrop():
            self._dragging = "ruler"
            img_pt = self._widget_to_img(pos)
            self._bg_ruler_p1 = img_pt
            self._bg_ruler_p2 = img_pt
            self.update()
            return

        if btn == Qt.MouseButton.RightButton:
            self._dragging = "enemy"
            self._set_point_from_widget("enemy", pos)
            return

        if btn == Qt.MouseButton.LeftButton:
            if self._mode == self.MODE_SELF:
                self._dragging = "self"
                self._set_point_from_widget("self", pos)
                return
            if self._mode == self.MODE_ENEMY:
                self._dragging = "enemy"
                self._set_point_from_widget("enemy", pos)
                return
            # Auto mode: drag nearest marker if within 22px, else place self marker
            sp = self._self_widget_pos()
            ep = self._enemy_widget_pos()
            ds = math.hypot(pos.x() - sp.x(), pos.y() - sp.y())
            de = math.hypot(pos.x() - ep.x(), pos.y() - ep.y())
            if de < ds and de <= 26.0:
                self._dragging = "enemy"
                self._set_point_from_widget("enemy", pos)
            else:
                self._dragging = "self"
                self._set_point_from_widget("self", pos)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        pos = event.position()
        if self._dragging == "ruler" and self.has_backdrop():
            self._bg_ruler_p2 = self._widget_to_img(pos)
            self.update()
            return
        self._set_point_from_widget(self._dragging, pos)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging == "ruler" and self.has_backdrop() and self._bg_ruler_p1 and self._bg_ruler_p2:
            span = math.hypot(
                self._bg_ruler_p2.x() - self._bg_ruler_p1.x(),
                self._bg_ruler_p2.y() - self._bg_ruler_p1.y(),
            )
            if span >= 30.0:
                self._bg_px_per_screen = span
                self.scaleCalibrated.emit(span)
                self._emit_geometry()
            self._mode = self.MODE_AUTO
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self._dragging = None
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.has_backdrop():
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self._grid_zoom = min(3.0, self._grid_zoom * 1.12)
        elif delta < 0:
            self._grid_zoom = max(0.35, self._grid_zoom / 1.12)
        self.update()

    def _set_point_from_widget(self, which: str, wpos: QPointF) -> None:
        if self.has_backdrop():
            ipt = self._widget_to_img(wpos)
            if which == "self":
                self._bg_self_px = ipt
            else:
                self._bg_enemy_px = ipt
        else:
            wpt = self._widget_to_world(wpos)
            # Snap softly to 0.1 屏距
            wpt = QPointF(round(wpt.x(), 1), round(wpt.y(), 1))
            if which == "self":
                self._self_world = wpt
            else:
                self._enemy_world = wpt
        self._emit_geometry()
        self.update()

    # ---- Painting ----

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#f8fafc"))

        if self.has_backdrop():
            self._paint_backdrop(p)
        else:
            self._paint_grid(p)

        self._paint_trajectories(p)
        self._paint_markers(p)
        self._paint_hud_badge(p)
        p.end()

    def _paint_backdrop(self, p: QPainter) -> None:
        assert self._bg_pixmap is not None
        r = self._image_draw_rect()
        p.drawPixmap(r.toRect(), self._bg_pixmap)
        # Subtle scrim so trajectories pop cleanly over bright game maps
        p.fillRect(r, QColor(15, 23, 42, 42))
        p.setPen(QPen(QColor("#cbd5e1"), 1.0))
        p.drawRect(r)

        # Draw subtle 1-unit & 1-screen reference vertical ticks along bottom of image
        if self._bg_self_px is not None:
            sx_img = self._bg_self_px.x()
            ppu = self._px_per_unit()
            ups = max(1, int(round(self._params.units_per_screen)))
            img_w = float(self._bg_pixmap.width())
            k_min = -int(sx_img / ppu) - 1
            k_max = int((img_w - sx_img) / ppu) + 1
            for k in range(k_min, k_max + 1):
                ix = sx_img + k * ppu
                if not (0 <= ix <= img_w):
                    continue
                wx = self._img_to_widget(QPointF(ix, 0)).x()
                is_screen = (k != 0 and abs(k) % ups == 0)
                if is_screen:
                    p.setPen(QPen(QColor(56, 189, 248, 130), 1.2, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(wx, r.top()), QPointF(wx, r.bottom()))
                else:
                    p.setPen(QPen(QColor(148, 163, 184, 70), 1.0))
                    p.drawLine(QPointF(wx, r.bottom() - 10), QPointF(wx, r.bottom()))

        # Active ruler drag visualization
        if self._bg_ruler_p1 and self._bg_ruler_p2:
            wp1 = self._img_to_widget(self._bg_ruler_p1)
            wp2 = self._img_to_widget(self._bg_ruler_p2)
            p.setPen(QPen(QColor("#fbbf24"), 2.5))
            p.drawLine(wp1, wp2)
            span = math.hypot(
                self._bg_ruler_p2.x() - self._bg_ruler_p1.x(),
                self._bg_ruler_p2.y() - self._bg_ruler_p1.y(),
            )
            mid = QPointF(0.5 * (wp1.x() + wp2.x()), 0.5 * (wp1.y() + wp2.y()) - 10)
            p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            p.drawText(mid, f"1屏 = {span:.0f} px")

    def _paint_grid(self, p: QPainter) -> None:
        scale, ox, oy = self._grid_transform()
        w, h = float(self.width()), float(self.height())
        ups = max(1.0, self._params.units_per_screen)

        # Visible world bounds
        x_min = math.floor((0.0 - ox) / scale) - 1
        x_max = math.ceil((w - ox) / scale) + 1
        y_min = math.floor((oy - h) / scale) - 1
        y_max = math.ceil((oy - 0.0) / scale) + 1

        step = 1 if scale >= 18 else (2 if scale >= 9 else 5)
        sx0 = self._self_world.x()

        p.setFont(QFont("Consolas", 9))
        # Vertical grid lines relative to self X (so player immediately sees 屏距!)
        k_start = math.floor((x_min - sx0) / step) * step
        k_end = math.ceil((x_max - sx0) / step) * step
        for k in range(int(k_start), int(k_end) + 1, step):
            wx = ox + (sx0 + k) * scale
            if wx < 36 or wx > w - 10:
                continue
            is_zero = (k == 0)
            is_screen = (k != 0 and abs(k % round(ups)) < 1e-6)
            if is_zero:
                p.setPen(QPen(QColor(16, 185, 129, 160), 1.4))
            elif is_screen:
                p.setPen(QPen(QColor(2, 132, 199, 130), 1.2, Qt.PenStyle.DashLine))
            else:
                p.setPen(QPen(QColor(226, 232, 240, 230), 1.0))
            p.drawLine(QPointF(wx, 28), QPointF(wx, h - 26))

            if is_zero or is_screen or (step == 1 and k % 2 == 0) or step > 1:
                p.setPen(QColor("#0284c7") if is_screen else QColor("#64748b"))
                lbl = f"{abs(k)}距" if not is_screen else f"{abs(k)}({abs(k)/ups:.0f}P)"
                p.drawText(QPointF(wx - 12, h - 10), lbl)

        # Horizontal grid lines relative to self Y
        sy0 = self._self_world.y()
        yk_start = math.floor((y_min - sy0) / step) * step
        yk_end = math.ceil((y_max - sy0) / step) * step
        for k in range(int(yk_start), int(yk_end) + 1, step):
            wy = oy - (sy0 + k) * scale
            if wy < 42 or wy > h - 26:
                continue
            if k == 0:
                p.setPen(QPen(QColor(148, 163, 184, 210), 1.4))
            else:
                p.setPen(QPen(QColor(226, 232, 240, 230), 1.0))
            p.drawLine(QPointF(38, wy), QPointF(w - 10, wy))
            if k == 0 or k % (step * 2) == 0:
                p.setPen(QColor("#334155") if k == 0 else QColor("#64748b"))
                p.drawText(QPointF(6, wy + 4), f"{k:+d}" if k != 0 else "0")

    def _firing_to_widget(self, x_fwd: float, y_up: float, facing: int) -> QPointF:
        """Convert firing-frame offset (x_fwd >= 0, y_up) to widget pixel position."""
        if self.has_backdrop() and self._bg_self_px is not None:
            ppu = self._px_per_unit()
            ix = self._bg_self_px.x() + facing * x_fwd * ppu
            iy = self._bg_self_px.y() - y_up * ppu
            return self._img_to_widget(QPointF(ix, iy))
        wx = self._self_world.x() + facing * x_fwd
        wy = self._self_world.y() + y_up
        return self._world_to_widget(QPointF(wx, wy))

    def _paint_trajectories(self, p: QPainter) -> None:
        if not self._solutions:
            return
        dx_abs, dy, facing = self.current_geometry()
        if dx_abs <= 1e-3:
            return

        # Draw non-selected solutions as faint comparison curves first
        for idx, sol in enumerate(self._solutions):
            if idx == self._selected_index:
                continue
            pts = sample_trajectory(sol, dx_abs, dy, self._wind_eff, self._params, num_points=64)
            path = QPainterPath()
            for i, (xf, yu) in enumerate(pts):
                wp = self._firing_to_widget(xf, yu, facing)
                if i == 0:
                    path.moveTo(wp)
                else:
                    path.lineTo(wp)
            p.setPen(QPen(QColor(100, 116, 139, 115), 1.3, Qt.PenStyle.DotLine))
            p.drawPath(path)

        # Draw selected solution brightly with glow + apex marker
        if 0 <= self._selected_index < len(self._solutions):
            sol = self._solutions[self._selected_index]
            pts = sample_trajectory(sol, dx_abs, dy, self._wind_eff, self._params, num_points=96)
            path = QPainterPath()
            apex_wp = None
            max_y = -1e9
            for i, (xf, yu) in enumerate(pts):
                wp = self._firing_to_widget(xf, yu, facing)
                if i == 0:
                    path.moveTo(wp)
                else:
                    path.lineTo(wp)
                if yu > max_y:
                    max_y = yu
                    apex_wp = wp

            on_img = self.has_backdrop()
            # Outer subtle glow
            glow_col = QColor(251, 191, 36, 75) if on_img else QColor(217, 119, 6, 52)
            arc_col = QColor("#fbbf24") if on_img else QColor("#d97706")
            ray_col = QColor("#38bdf8") if on_img else QColor("#0284c7")
            apex_txt_col = QColor("#fde68a") if on_img else QColor("#b45309")

            p.setPen(QPen(glow_col, 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPath(path)
            # Crisp main arc
            p.setPen(QPen(arc_col, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPath(path)

            # Launch angle ray preview near self marker
            sp = self._self_widget_pos()
            rad = math.radians(sol.angle_deg)
            ray_len = 46.0
            ray_end = QPointF(sp.x() + facing * ray_len * math.cos(rad), sp.y() - ray_len * math.sin(rad))
            p.setPen(QPen(ray_col, 2.0))
            p.drawLine(sp, ray_end)

            # Apex label
            if apex_wp is not None and 25 < apex_wp.y() < self.height() - 20:
                p.setBrush(QBrush(arc_col))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(apex_wp, 3.5, 3.5)
                p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
                p.setPen(apex_txt_col)
                p.drawText(
                    QPointF(apex_wp.x() - 32, max(44.0, apex_wp.y() - 8.0)),
                    f"高 {sol.apex_y:.1f}距 · {sol.flight_time:.1f}s",
                )

    def _paint_markers(self, p: QPainter) -> None:
        sp = self._self_widget_pos()
        ep = self._enemy_widget_pos()

        # Connecting baseline dashed vector
        p.setPen(QPen(QColor(2, 132, 199, 105), 1.1, Qt.PenStyle.DashLine))
        p.drawLine(sp, ep)

        # Self marker (emerald green)
        self._draw_crosshair(p, sp, QColor("#059669"), "我方")
        # Enemy marker (rose red)
        self._draw_crosshair(p, ep, QColor("#e11d48"), "敌方")

    def _draw_crosshair(self, p: QPainter, pt: QPointF, color: QColor, text: str) -> None:
        p.setPen(QPen(color, 2.0))
        p.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 40)))
        p.drawEllipse(pt, 9.0, 9.0)
        p.drawLine(QPointF(pt.x() - 13, pt.y()), QPointF(pt.x() + 13, pt.y()))
        p.drawLine(QPointF(pt.x(), pt.y() - 13), QPointF(pt.x(), pt.y() + 13))
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(pt, 3.0, 3.0)

        # Pill label
        p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        pill = QRectF(pt.x() - 18, pt.y() + 12, 36, 18)
        p.setBrush(QBrush(QColor(255, 255, 255, 236)))
        p.setPen(QPen(color, 1.2))
        p.drawRoundedRect(pill, 4, 4)
        p.setPen(color)
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_hud_badge(self, p: QPainter) -> None:
        dx_abs, dy, facing = self.current_geometry()
        ups = max(1.0, self._params.units_per_screen)
        dir_txt = "向右发射 →" if facing > 0 else "← 向左发射"
        elev_txt = "平地" if abs(dy) < 0.05 else (f"打高 +{dy:.1f}距" if dy > 0 else f"打低 {dy:.1f}距")
        if abs(self._wind_eff) < 0.05:
            wind_txt = "无风"
        elif self._wind_eff > 0:
            wind_txt = f"顺风 +{self._wind_eff:.1f}"
        else:
            wind_txt = f"逆风 {self._wind_eff:.1f}"

        mode_hint = {
            self.MODE_AUTO: "左键我方 · 右键敌方",
            self.MODE_SELF: "点击设我方",
            self.MODE_ENEMY: "点击设敌方",
            self.MODE_RULER: "拖动拉1屏宽",
        }.get(self._mode, "")

        top_bar = QRectF(8, 6, self.width() - 16, 26)
        p.setBrush(QBrush(QColor(255, 255, 255, 238)))
        p.setPen(QPen(QColor("#cbd5e1"), 1.0))
        p.drawRoundedRect(top_bar, 6, 6)

        p.setFont(QFont("Microsoft YaHei UI", 9))
        p.setPen(QColor("#0f172a"))
        summary = (
            f"  {dir_txt}  |  水平 {dx_abs:.2f} 距 ({dx_abs/ups:.2f} 屏)  |  "
            f"{elev_txt}  |  {wind_txt}"
        )
        p.drawText(top_bar.adjusted(4, 0, -135, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, summary)
        p.setPen(QColor("#64748b"))
        p.drawText(top_bar.adjusted(0, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, mode_hint)
