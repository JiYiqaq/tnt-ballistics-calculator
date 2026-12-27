# -*- coding: utf-8 -*-
"""Live minimap trajectory overlay, obstacle-mask visualization & wind diagnostic widgets."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..vision import FrameDetection, ObstructionResult


def render_minimap_with_trajectories(
    mm_rgb: np.ndarray,
    det: FrameDetection,
    active_obs: Optional[ObstructionResult] = None,
    other_obs: Optional[List[ObstructionResult]] = None,
    show_mask: bool = False,
    crop_to_bounds: bool = False,
    render_scale: int = 2,
) -> QPixmap:
    """Render live minimap with optional terrain-mask tint, ghost curves, active curve & hit mark."""
    H, W, _ = mm_rgb.shape
    vis = mm_rgb.copy()

    # Optional translucent red overlay on detected solid terrain/buildings
    if show_mask and det.terrain_mask is not None:
        mh, mw = det.terrain_mask.shape
        if mh == H and mw == W:
            m_full = det.terrain_mask
        else:
            ys = np.clip(np.rint(np.linspace(0, mh - 1, H)).astype(np.int32), 0, mh - 1)
            xs = np.clip(np.rint(np.linspace(0, mw - 1, W)).astype(np.int32), 0, mw - 1)
            m_full = det.terrain_mask[ys[:, None], xs[None, :]]
        vis[m_full] = vis[m_full] * 0.62 + np.array([0.95, 0.22, 0.28], dtype=np.float32) * 0.38

    # Optional tight crop to minimap interior + sky headroom for compact inline card
    ox, oy = 0, 0
    pad_top = 0
    if crop_to_bounds and det.minimap_bounds is not None:
        bx1, by1, bx2, by2 = det.minimap_bounds
        ox = max(0, bx1 - 2)
        oy = max(0, by1 - 2)
        ex2 = min(W, bx2 + 3)
        ey2 = min(H, by2 + 3)
        vis = vis[oy:ey2, ox:ex2]
        pad_top = max(14, int((ey2 - oy) * 0.16))

    ch, cw, _ = vis.shape
    if pad_top > 0:
        canvas_arr = np.full((ch + pad_top, cw, 3), [0.93, 0.95, 0.98], dtype=np.float32)
        canvas_arr[pad_top:, :, :] = vis
    else:
        canvas_arr = vis

    u8 = np.ascontiguousarray(np.clip(canvas_arr * 255.0, 0, 255).astype(np.uint8))
    th, tw, _ = u8.shape
    qimg = QImage(u8.data, tw, th, tw * 3, QImage.Format.Format_RGB888).copy()
    sc = max(1, render_scale)
    pix = QPixmap.fromImage(qimg).scaled(
        tw * sc,
        th * sc,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )

    def to_pt(mx: float, my: float) -> QPointF:
        return QPointF((mx - ox) * sc, (my - oy + pad_top) * sc)

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 1. 1-screen viewport box (supports all 5 rainbow turn colors: green/yellow/cyan/orange/magenta)
    if det.box_rect is not None:
        x1, y1, x2, y2 = det.box_rect
        box_qcol = {
            "green": QColor(74, 222, 128, 195),
            "yellow": QColor(250, 204, 21, 195),
            "cyan": QColor(34, 211, 238, 195),
            "orange": QColor(251, 146, 60, 195),
            "magenta": QColor(240, 171, 252, 180),
        }.get(det.box_color or "", QColor(240, 171, 252, 180))
        p.setPen(QPen(box_qcol, 1.4 * sc * 0.65))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(to_pt(x1, y1), to_pt(x2, y2)))

    # 2. Ghost candidate trajectories (thin translucent emerald=clear / red=blocked)
    if other_obs:
        for obs in other_obs:
            if not obs.minimap_points:
                continue
            col = QColor(244, 63, 94, 110) if obs.blocked else QColor(52, 211, 153, 115)
            p.setPen(QPen(col, 1.2 * sc * 0.65))
            prev: Optional[QPointF] = None
            for mx, my in obs.minimap_points:
                pt = to_pt(mx, my)
                if prev is not None:
                    p.drawLine(prev, pt)
                prev = pt

    # 3. Active selected trajectory (bold glowing curve + bright yellow/red ✕ on collision)
    if active_obs is not None and active_obs.minimap_points:
        pts = active_obs.minimap_points
        hit_idx = int(round(active_obs.hit_progress * (len(pts) - 1))) if active_obs.blocked else len(pts)

        # Dark halo for contrast over any map background
        p.setPen(QPen(QColor(15, 23, 42, 190), 3.4 * sc * 0.65))
        prev = None
        for mx, my in pts:
            pt = to_pt(mx, my)
            if prev is not None:
                p.drawLine(prev, pt)
            prev = pt

        # Pre-impact solid segment
        main_col = QColor("#f43f5e") if active_obs.blocked else QColor("#fbbf24")
        p.setPen(QPen(main_col, 2.0 * sc * 0.65))
        prev = None
        for idx, (mx, my) in enumerate(pts):
            pt = to_pt(mx, my)
            if prev is not None:
                if active_obs.blocked and idx > hit_idx:
                    p.setPen(QPen(QColor(244, 63, 94, 130), 1.3 * sc * 0.65, Qt.PenStyle.DashLine))
                p.drawLine(prev, pt)
            prev = pt

        # Impact marker ✕
        if active_obs.blocked and active_obs.hit_point is not None:
            hp = to_pt(*active_obs.hit_point)
            r_x = 4.2 * sc * 0.75
            p.setPen(QPen(QColor("#0f172a"), 3.6 * sc * 0.65))
            p.drawLine(QPointF(hp.x() - r_x, hp.y() - r_x), QPointF(hp.x() + r_x, hp.y() + r_x))
            p.drawLine(QPointF(hp.x() - r_x, hp.y() + r_x), QPointF(hp.x() + r_x, hp.y() - r_x))
            p.setPen(QPen(QColor("#fef08a"), 2.0 * sc * 0.65))
            p.drawLine(QPointF(hp.x() - r_x, hp.y() - r_x), QPointF(hp.x() + r_x, hp.y() + r_x))
            p.drawLine(QPointF(hp.x() - r_x, hp.y() + r_x), QPointF(hp.x() + r_x, hp.y() - r_x))

    # 4. Player circles (self = green, enemy = red/orange)
    if det.self_dot is not None:
        p.setPen(QPen(QColor("#10b981"), 1.9 * sc * 0.65))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(to_pt(det.self_dot.x, det.self_dot.y), 5.2 * sc * 0.75, 5.2 * sc * 0.75)

    enemy_pool = det.red_dots if (
        (det.self_dot is not None and det.self_dot in det.blue_dots)
        or (det.enemy_dot is not None and det.enemy_dot in det.red_dots)
    ) else det.blue_dots
    for ed in enemy_pool:
        is_sel = det.enemy_dot is not None and abs(ed.x - det.enemy_dot.x) < 1.0 and abs(ed.y - det.enemy_dot.y) < 1.0
        p.setPen(QPen(QColor("#f43f5e") if is_sel else QColor("#fb923c"), (1.9 if is_sel else 1.3) * sc * 0.65))
        rad = (5.2 if is_sel else 4.0) * sc * 0.75
        p.drawEllipse(to_pt(ed.x, ed.y), rad, rad)

    p.end()
    return pix


class _OverlayThumb(QLabel):
    """Displays an RGB float32 crop with optional CV overlay annotations."""

    def __init__(self, placeholder: str, min_w: int, fixed_h: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(placeholder, parent)
        self.setMinimumWidth(min_w)
        self.setFixedHeight(fixed_h)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; color: #64748b; font-size: 11px;"
        )

    @staticmethod
    def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
        u8 = np.ascontiguousarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        h, w, _ = u8.shape
        qimg = QImage(u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def show_minimap(
        self,
        mm_rgb: np.ndarray,
        det: FrameDetection,
        active_obs: Optional[ObstructionResult] = None,
        other_obs: Optional[List[ObstructionResult]] = None,
        show_mask: bool = False,
        crop_to_bounds: bool = False,
    ) -> None:
        pix = render_minimap_with_trajectories(
            mm_rgb,
            det,
            active_obs=active_obs,
            other_obs=other_obs,
            show_mask=show_mask,
            crop_to_bounds=crop_to_bounds,
            render_scale=2,
        )
        scaled = pix.scaled(
            max(120, self.width() - 4),
            max(64, self.height() - 4),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def show_wind(self, wind_rgb: np.ndarray, det: FrameDetection) -> None:
        pix = self._rgb_to_pixmap(wind_rgb)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if det.wind_arrow_rect is not None:
            x1, y1, x2, y2 = det.wind_arrow_rect
            p.setPen(QPen(QColor("#0284c7"), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
        if det.wind_dir is not None and det.wind_mag is not None:
            arrow = "→" if det.wind_dir > 0 else ("←" if det.wind_dir < 0 else "无风")
            txt = f"{arrow} {det.wind_mag:.1f}" if det.wind_dir != 0 else "无风 0.0"
            p.setBrush(QBrush(QColor(255, 255, 255, 228)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(QRectF(0, pix.height() - 18, pix.width(), 18))
            p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            p.setPen(QColor("#b45309"))
            p.drawText(QRectF(0, pix.height() - 18, pix.width(), 18), Qt.AlignmentFlag.AlignCenter, txt)
        p.end()
        scaled = pix.scaled(
            max(100, self.width() - 4),
            max(64, self.height() - 4),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class InlineMinimapCard(QFrame):
    """Compact live minimap + trajectory overlay card shown inside the mini side window."""

    maskToggled = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setSpacing(5)
        self.lbl_title = QLabel("小地图实时弹道与避障预览")
        self.lbl_title.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600;")
        hdr.addWidget(self.lbl_title, 1)

        self.btn_show_mask = QPushButton("地形红框")
        self.btn_show_mask.setObjectName("MiniBtn")
        self.btn_show_mask.setCheckable(True)
        self.btn_show_mask.setToolTip("叠加显示算法识别出的实体建筑/地形区域，方便核对遮挡判定")
        self.btn_show_mask.toggled.connect(self.maskToggled.emit)
        hdr.addWidget(self.btn_show_mask)
        lay.addLayout(hdr)

        self.thumb = _OverlayThumb("开启实时识别后自动叠画小地图弹道", 320, 140)
        lay.addWidget(self.thumb)

    def update_minimap(
        self,
        mm_rgb: np.ndarray,
        det: FrameDetection,
        active_obs: Optional[ObstructionResult] = None,
        other_obs: Optional[List[ObstructionResult]] = None,
    ) -> None:
        self.thumb.show_minimap(
            mm_rgb,
            det,
            active_obs=active_obs,
            other_obs=other_obs,
            show_mask=self.btn_show_mask.isChecked(),
            crop_to_bounds=True,
        )


class LiveMonitorPreview(QFrame):
    """Expanded-drawer horizontal bar showing real-time minimap trajectory overlay & wind crop."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        self.mm_thumb = _OverlayThumb("小地图实时监控预览\n(开启实时识别后显示)", 240, 118)
        self.wind_thumb = _OverlayThumb("风标实时预览", 140, 118)
        lay.addWidget(self.mm_thumb, 3)
        lay.addWidget(self.wind_thumb, 2)

    def update_preview(
        self,
        mm_rgb: np.ndarray,
        wind_rgb: np.ndarray,
        det: FrameDetection,
        active_obs: Optional[ObstructionResult] = None,
        other_obs: Optional[List[ObstructionResult]] = None,
        show_mask: bool = False,
    ) -> None:
        self.mm_thumb.show_minimap(
            mm_rgb,
            det,
            active_obs=active_obs,
            other_obs=other_obs,
            show_mask=show_mask,
            crop_to_bounds=False,
        )
        self.wind_thumb.show_wind(wind_rgb, det)
