# -*- coding: utf-8 -*-
"""Passive read-only Windows game & Android emulator viewport auto-detection and live tracking.

Uses only standard Win32 window-geometry queries (EnumWindows / GetClientRect / ClientToScreen)
to locate and follow Android emulator render canvases (LDPlayer/雷电, MuMu, BlueStacks, Nox,
MEmu, GameLoop, Scrcpy) or TNT game windows across DPI scales and multi-monitor layouts.
Zero memory access, zero injection, zero input automation.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtGui import QGuiApplication

# Known top-level emulator / game window signatures: (priority, friendly_label, title_keywords, class_keywords)
_EMULATOR_SIGNATURES: Tuple[Tuple[int, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    (100, "雷电模拟器", ("雷电模拟器", "ldplayer"), ("ldplayermainframe",)),
    (98, "MuMu模拟器", ("mumu模拟器", "网易mumu", "mumu player", "nemuplayer"), ("nemuplayer",)),
    (96, "蓝叠模拟器", ("bluestacks", "蓝叠"), ("bluestacks",)),
    (95, "夜神模拟器", ("夜神模拟器", "noxplayer"), ("nox",)),
    (94, "逍遥模拟器", ("逍遥模拟器", "memu"), ("memu",)),
    (92, "腾讯手游助手", ("腾讯手游助手", "gameloop"), ()),
    (90, "手机投屏", ("qtscrcpy", "scrcpy", "雷电云"), ()),
    (88, "TNT游戏窗口", ("这不是tnt", "tnt-qseven", "tnt弹道", "tnt 弹道", "弹道轨迹"), ()),
)

# Child HWND class/title keywords that identify the pure rendered game canvas (excluding emulator toolbars)
_RENDER_CHILD_KEYWORDS: Tuple[str, ...] = (
    "renderwindow",
    "therender",
    "nemuwin",
    "nemurender",
    "screenboardclasswindow",
    "aenginerenderwindow",
    "bluestacks android plugin",
    "hd-player",
    "subwin",
    "opengl",
    "d3d",
)

# Windows that should never be treated as a game viewport during Tier-2 visual fallback
_IGNORED_CLASSES = frozenset({
    "progman",
    "workerw",
    "shell_traywnd",
    "shell_secondarytraywnd",
    "windows.ui.core.corewindow",
    "applicationframewindow",
})


@dataclass
class TrackedWindow:
    """Auto-detected game/emulator viewport in Qt global logical screen coordinates."""

    hwnd: int            # Top-level window HWND
    render_hwnd: int     # Inner render child HWND (or same as hwnd if single-HWND client)
    label: str           # Friendly short name (e.g. "雷电模拟器")
    title: str           # Full top-level window title
    rect: Tuple[int, int, int, int]  # (x, y, w, h) in Qt global logical coords
    priority: int = 0


# Non-game IDE / browser / editor titles that should never match generic TNT title keywords
_NON_GAME_TITLE_KEYWORDS: Tuple[str, ...] = (
    "弹道计算器",
    "antigravity",
    "visual studio code",
    "vscode",
    "cursor",
    "pycharm",
    "google chrome",
    "microsoft edge",
    "mozilla firefox",
    "notepad",
    "记事本",
)


def classify_window_signature(title: str, class_name: str) -> Optional[Tuple[int, str]]:
    """Pure helper: match a top-level window's title/class against known emulators or TNT clients."""
    t_low = (title or "").strip().lower()
    c_low = (class_name or "").strip().lower()
    if not t_low and not c_low:
        return None
    # Never match our own calculator window
    if "弹道计算器" in t_low:
        return None
    is_non_game_app = any(k in t_low for k in _NON_GAME_TITLE_KEYWORDS)
    for prio, label, t_keys, c_keys in _EMULATOR_SIGNATURES:
        # Generic TNT title match should not hijack an IDE/browser tab mentioning TNT
        if prio <= 88 and is_non_game_app:
            continue
        if any(k in c_low for k in c_keys) or any(k in t_low for k in t_keys):
            return (prio, label)
    return None


def _is_render_child_name(title: str, class_name: str) -> bool:
    t_low = (title or "").strip().lower()
    c_low = (class_name or "").strip().lower()
    return any(k in c_low or k in t_low for k in _RENDER_CHILD_KEYWORDS)


if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _dwmapi = getattr(ctypes.windll, "dwmapi", None)

    _EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    _MONITOR_DEFAULTTONEAREST = 2
    _DWMWA_CLOAKED = 14

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD),
            ("rcMonitor", wt.RECT),
            ("rcWork", wt.RECT),
            ("dwFlags", wt.DWORD),
            ("szDevice", wt.WCHAR * 32),
        ]

    def _get_window_text(hwnd: int) -> str:
        n = _user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(n + 1)
        _user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value

    def _get_class_name(hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        n = _user32.GetClassNameW(hwnd, buf, 256)
        return buf.value[:n] if n > 0 else ""

    def _is_window_cloaked(hwnd: int) -> bool:
        if _dwmapi is None:
            return False
        cloaked = wt.DWORD(0)
        res = _dwmapi.DwmGetWindowAttribute(
            wt.HWND(hwnd),
            wt.DWORD(_DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return res == 0 and cloaked.value != 0

    def _get_client_physical_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
        """Return (phys_x, phys_y, phys_w, phys_h) of hwnd's client area, or None if invalid."""
        if not _user32.IsWindow(hwnd) or not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return None
        cr = wt.RECT()
        if not _user32.GetClientRect(hwnd, ctypes.byref(cr)):
            return None
        w = int(cr.right - cr.left)
        h = int(cr.bottom - cr.top)
        if w < 200 or h < 120:
            return None
        pt = wt.POINT(0, 0)
        if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None
        return (int(pt.x), int(pt.y), w, h)

    def physical_rect_to_qt_logical(px: int, py: int, pw: int, ph: int) -> Tuple[int, int, int, int]:
        """Convert Win32 physical pixel rect accurately into Qt global logical screen coords."""
        screens = QGuiApplication.screens()
        if not screens:
            return (px, py, pw, ph)

        cx = px + pw // 2
        cy = py + ph // 2
        hmon = _user32.MonitorFromPoint(wt.POINT(cx, cy), _MONITOR_DEFAULTTONEAREST)
        mon_left, mon_top, dev_name = 0, 0, ""
        if hmon:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                mon_left = int(mi.rcMonitor.left)
                mon_top = int(mi.rcMonitor.top)
                dev_name = mi.szDevice

        target_screen = None
        if dev_name:
            for sc in screens:
                if sc.name() == dev_name:
                    target_screen = sc
                    break
        if target_screen is None:
            target_screen = QGuiApplication.primaryScreen() or screens[0]

        geo = target_screen.geometry()
        dpr = float(target_screen.devicePixelRatio() or 1.0)
        lx = int(geo.x() + round((px - mon_left) / dpr))
        ly = int(geo.y() + round((py - mon_top) / dpr))
        lw = max(1, int(round(pw / dpr)))
        lh = max(1, int(round(ph / dpr)))
        return (lx, ly, lw, lh)

    def _find_best_render_child(parent_hwnd: int, parent_phys: Tuple[int, int, int, int]) -> Tuple[int, Tuple[int, int, int, int]]:
        """Locate inner render child canvas (e.g. LDPlayer RenderWindow) to strip emulator chrome."""
        _, _, pw, ph = parent_phys
        parent_area = float(max(1, pw * ph))
        named_hits: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
        large_hits: List[Tuple[int, int, Tuple[int, int, int, int]]] = []

        def cb(ch: int, _lp: int) -> bool:
            crect = _get_client_physical_rect(ch)
            if crect is None:
                return True
            _, _, cw, ch_h = crect
            if cw < 300 or ch_h < 180:
                return True
            area = cw * ch_h
            # Ignore exact-full-size wrapper shells if a true inner render window exists; keep as fallback
            cname = _get_class_name(ch)
            ctitle = _get_window_text(ch)
            if _is_render_child_name(ctitle, cname):
                named_hits.append((area, ch, crect))
            elif area >= parent_area * 0.52 and (cw < pw - 4 or ch_h < ph - 4):
                ar = cw / max(1.0, float(ch_h))
                if 1.05 <= ar <= 2.5:
                    large_hits.append((area, ch, crect))
            return True

        _user32.EnumChildWindows(parent_hwnd, _EnumWindowsProc(cb), 0)

        if named_hits:
            named_hits.sort(key=lambda t: -t[0])
            _, ch, crect = named_hits[0]
            return (ch, crect)
        if large_hits:
            large_hits.sort(key=lambda t: -t[0])
            _, ch, crect = large_hits[0]
            return (ch, crect)
        return (parent_hwnd, parent_phys)

    def query_tracked_rect(tracked: TrackedWindow) -> Optional[Tuple[int, int, int, int]]:
        """Re-read live Qt logical viewport rect for an already-locked window (tracks moves/resizes)."""
        if not _user32.IsWindow(tracked.hwnd) or not _user32.IsWindowVisible(tracked.hwnd) or _user32.IsIconic(tracked.hwnd):
            return None
        phys = _get_client_physical_rect(tracked.render_hwnd)
        if phys is None:
            # Render child might have been recreated (e.g. emulator reboot); re-resolve from parent
            p_phys = _get_client_physical_rect(tracked.hwnd)
            if p_phys is None:
                return None
            new_child, phys = _find_best_render_child(tracked.hwnd, p_phys)
            tracked.render_hwnd = new_child
        rect = physical_rect_to_qt_logical(*phys)
        tracked.rect = rect
        return rect

    def list_candidate_windows(exclude_pid: Optional[int] = None) -> List[TrackedWindow]:
        """Enumerate visible non-minimized top-level windows in Z-order (known emulators/TNT first)."""
        own_pid = os.getpid() if exclude_pid is None else exclude_pid
        known: List[TrackedWindow] = []
        generic: List[TrackedWindow] = []

        def cb(hwnd: int, _lp: int) -> bool:
            if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
                return True
            if _is_window_cloaked(hwnd):
                return True
            pid = wt.DWORD(0)
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == own_pid:
                return True
            title = _get_window_text(hwnd)
            cname = _get_class_name(hwnd)
            if cname.lower() in _IGNORED_CLASSES:
                return True
            p_phys = _get_client_physical_rect(hwnd)
            if p_phys is None:
                return True
            _, _, pw, ph = p_phys
            if pw < 420 or ph < 260:
                return True

            sig = classify_window_signature(title, cname)
            if sig is not None:
                prio, label = sig
                r_hwnd, r_phys = _find_best_render_child(hwnd, p_phys)
                known.append(
                    TrackedWindow(
                        hwnd=hwnd,
                        render_hwnd=r_hwnd,
                        label=label,
                        title=title or label,
                        rect=physical_rect_to_qt_logical(*r_phys),
                        priority=prio,
                    )
                )
            elif title and pw >= 560 and ph >= 340:
                ar = pw / max(1.0, float(ph))
                if 1.1 <= ar <= 2.4:
                    generic.append(
                        TrackedWindow(
                            hwnd=hwnd,
                            render_hwnd=hwnd,
                            label=title[:14],
                            title=title,
                            rect=physical_rect_to_qt_logical(*p_phys),
                            priority=10,
                        )
                    )
            return True

        _user32.EnumWindows(_EnumWindowsProc(cb), 0)
        # Keep Z-order among equal priorities; highest priority emulator/TNT windows first
        known.sort(key=lambda w: -w.priority)
        return known + generic[:6]

    def qt_logical_to_physical_rect(lx: int, ly: int, lw: int, lh: int) -> Tuple[int, int, int, int]:
        """Convert Qt global logical screen coordinates back to Win32 physical pixel rect (<0.1 ms)."""
        screens = QGuiApplication.screens()
        if not screens:
            return (lx, ly, lw, lh)

        cx = lx + lw // 2
        cy = ly + lh // 2
        target_screen = QGuiApplication.screenAt(QPoint(cx, cy)) or QGuiApplication.primaryScreen() or screens[0]
        geo = target_screen.geometry()
        dpr = float(target_screen.devicePixelRatio() or 1.0)
        dev_name = target_screen.name()

        # Find Win32 physical origin of `target_screen` by matching its device name (handles mixed-DPI multi-monitor)
        mon_left, mon_top = int(round(geo.x() * dpr)), int(round(geo.y() * dpr))
        if dev_name:
            found_origin: List[Tuple[int, int]] = []
            _EnumMonitorsProc = ctypes.WINFUNCTYPE(
                ctypes.c_bool, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM
            )

            def _mon_cb(hmon: int, _hdc: int, _lprc, _lp: int) -> bool:
                mi = _MONITORINFOEXW()
                mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
                if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)) and mi.szDevice == dev_name:
                    found_origin.append((int(mi.rcMonitor.left), int(mi.rcMonitor.top)))
                    return False
                return True

            _user32.EnumDisplayMonitors(0, 0, _EnumMonitorsProc(_mon_cb), 0)
            if found_origin:
                mon_left, mon_top = found_origin[0]

        px = int(mon_left + round((lx - geo.x()) * dpr))
        py = int(mon_top + round((ly - geo.y()) * dpr))
        pw = max(1, int(round(lw * dpr)))
        ph = max(1, int(round(lh * dpr)))
        return (px, py, pw, ph)

    def query_tracked_physical_rect(tracked: TrackedWindow) -> Optional[Tuple[int, int, int, int]]:
        """Re-read Win32 physical client rect of a tracked window without touching Qt (thread-safe!)."""
        if not _user32.IsWindow(tracked.hwnd) or not _user32.IsWindowVisible(tracked.hwnd) or _user32.IsIconic(tracked.hwnd):
            return None
        phys = _get_client_physical_rect(tracked.render_hwnd)
        if phys is None:
            p_phys = _get_client_physical_rect(tracked.hwnd)
            if p_phys is None:
                return None
            new_child, phys = _find_best_render_child(tracked.hwnd, p_phys)
            tracked.render_hwnd = new_child
        return phys

    _gdi32 = ctypes.windll.gdi32
    _SRCCOPY = 0x00CC0020
    _DIB_RGB_COLORS = 0

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]

    _gdi32.GetDIBits.argtypes = [
        wt.HDC,
        wt.HBITMAP,
        wt.UINT,
        wt.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int

    class Win32ScreenCapturer:
        """Thread-safe reusable Win32 GDI BitBlt screen-region capturer (zero Qt GUI thread calls!).

        Reuses its compatible DC, bitmap, and BGRA staging buffer across consecutive frames of the
        same dimensions so background capture threads avoid repeated GDI object churn.
        """

        def __init__(self) -> None:
            self._hdc_mem: int = 0
            self._hbmp: int = 0
            self._old_obj: int = 0
            self._w: int = 0
            self._h: int = 0
            self._buf: Optional[np.ndarray] = None
            self._bmi = _BITMAPINFOHEADER()
            self._bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            self._bmi.biPlanes = 1
            self._bmi.biBitCount = 32
            self._bmi.biCompression = 0

        def _release_target(self) -> None:
            if self._hdc_mem and self._old_obj:
                try:
                    _gdi32.SelectObject(self._hdc_mem, self._old_obj)
                except Exception:
                    pass
                self._old_obj = 0
            if self._hbmp:
                try:
                    _gdi32.DeleteObject(self._hbmp)
                except Exception:
                    pass
                self._hbmp = 0
            if self._hdc_mem:
                try:
                    _gdi32.DeleteDC(self._hdc_mem)
                except Exception:
                    pass
                self._hdc_mem = 0
            self._w = 0
            self._h = 0
            self._buf = None

        def close(self) -> None:
            self._release_target()

        def __del__(self) -> None:
            self._release_target()

        def grab_physical(self, px: int, py: int, pw: int, ph: int) -> Optional[np.ndarray]:
            """Capture physical screen rectangle `(px, py, pw, ph)` as contiguous RGB888 uint8 (H, W, 3)."""
            if pw < 32 or ph < 32:
                return None
            hdc_scr = _user32.GetDC(0)
            if not hdc_scr:
                return None
            try:
                if self._w != pw or self._h != ph or not self._hdc_mem or not self._hbmp or self._buf is None:
                    self._release_target()
                    hdc_mem = _gdi32.CreateCompatibleDC(hdc_scr)
                    if not hdc_mem:
                        return None
                    hbmp = _gdi32.CreateCompatibleBitmap(hdc_scr, pw, ph)
                    if not hbmp:
                        _gdi32.DeleteDC(hdc_mem)
                        return None
                    old_obj = _gdi32.SelectObject(hdc_mem, hbmp)
                    self._hdc_mem = hdc_mem
                    self._hbmp = hbmp
                    self._old_obj = old_obj
                    self._w = pw
                    self._h = ph
                    self._buf = np.empty((ph, pw, 4), dtype=np.uint8)
                    self._bmi.biWidth = pw
                    self._bmi.biHeight = -ph  # top-down DIB

                if not _gdi32.BitBlt(self._hdc_mem, 0, 0, pw, ph, hdc_scr, int(px), int(py), _SRCCOPY):
                    return None
                rows = _gdi32.GetDIBits(
                    self._hdc_mem,
                    self._hbmp,
                    0,
                    ph,
                    self._buf.ctypes.data,
                    ctypes.byref(self._bmi),
                    _DIB_RGB_COLORS,
                )
                if rows != ph:
                    return None
                # BGRA -> contiguous RGB888 copy
                return np.ascontiguousarray(self._buf[:, :, 2::-1])
            except Exception:
                self._release_target()
                return None
            finally:
                _user32.ReleaseDC(0, hdc_scr)

    def auto_discover_game_window(
        visual_probe: Optional[Callable[[Tuple[int, int, int, int]], bool]] = None,
        exclude_pid: Optional[int] = None,
    ) -> Optional[TrackedWindow]:
        """Auto-detect the active TNT game or emulator window (Tier-1 signature + Tier-2 visual probe)."""
        cands = list_candidate_windows(exclude_pid=exclude_pid)
        if not cands:
            return None

        known = [c for c in cands if c.priority >= 50]
        generic = [c for c in cands if c.priority < 50]

        # If a visual probe (checks top-left minimap magenta box) is supplied:
        # 1) Prefer a known emulator/TNT window that currently shows an active TNT battle minimap
        if visual_probe is not None:
            for c in known:
                if visual_probe(c.rect):
                    return c
            # 2) Otherwise check top Z-order generic windows (browser / unlisted client / fullscreen)
            for c in generic:
                if visual_probe(c.rect):
                    return c

        # 3) If not in battle yet (e.g. game lobby), still lock onto the top known emulator/TNT window!
        if known:
            return known[0]
        return None

else:
    def qt_logical_to_physical_rect(lx: int, ly: int, lw: int, lh: int) -> Tuple[int, int, int, int]:
        return (lx, ly, lw, lh)

    def query_tracked_physical_rect(tracked: TrackedWindow) -> Optional[Tuple[int, int, int, int]]:
        return tracked.rect

    class Win32ScreenCapturer:
        def grab_physical(self, px: int, py: int, pw: int, ph: int) -> Optional[np.ndarray]:
            return None

        def close(self) -> None:
            pass

    def query_tracked_rect(tracked: TrackedWindow) -> Optional[Tuple[int, int, int, int]]:
        return tracked.rect

    def list_candidate_windows(exclude_pid: Optional[int] = None) -> List[TrackedWindow]:
        return []

    def qt_logical_to_physical_rect(lx: int, ly: int, lw: int, lh: int) -> Tuple[int, int, int, int]:
        """Convert Qt global logical screen coordinates back to Win32 physical pixel rect (<0.1 ms)."""
        screens = QGuiApplication.screens()
        if not screens:
            return (lx, ly, lw, lh)

        cx = lx + lw // 2
        cy = ly + lh // 2
        target_screen = QGuiApplication.screenAt(QPoint(cx, cy)) or QGuiApplication.primaryScreen() or screens[0]
        geo = target_screen.geometry()
        dpr = float(target_screen.devicePixelRatio() or 1.0)
        dev_name = target_screen.name()

        # Find Win32 physical origin of `target_screen` by matching its device name (handles mixed-DPI multi-monitor)
        mon_left, mon_top = int(round(geo.x() * dpr)), int(round(geo.y() * dpr))
        if dev_name:
            found_origin: List[Tuple[int, int]] = []
            _EnumMonitorsProc = ctypes.WINFUNCTYPE(
                ctypes.c_bool, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM
            )

            def _mon_cb(hmon: int, _hdc: int, _lprc, _lp: int) -> bool:
                mi = _MONITORINFOEXW()
                mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
                if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)) and mi.szDevice == dev_name:
                    found_origin.append((int(mi.rcMonitor.left), int(mi.rcMonitor.top)))
                    return False
                return True

            _user32.EnumDisplayMonitors(0, 0, _EnumMonitorsProc(_mon_cb), 0)
            if found_origin:
                mon_left, mon_top = found_origin[0]

        px = int(mon_left + round((lx - geo.x()) * dpr))
        py = int(mon_top + round((ly - geo.y()) * dpr))
        pw = max(1, int(round(lw * dpr)))
        ph = max(1, int(round(lh * dpr)))
        return (px, py, pw, ph)

    def query_tracked_physical_rect(tracked: TrackedWindow) -> Optional[Tuple[int, int, int, int]]:
        """Re-read Win32 physical client rect of a tracked window without touching Qt (thread-safe!)."""
        if not _user32.IsWindow(tracked.hwnd) or not _user32.IsWindowVisible(tracked.hwnd) or _user32.IsIconic(tracked.hwnd):
            return None
        phys = _get_client_physical_rect(tracked.render_hwnd)
        if phys is None:
            p_phys = _get_client_physical_rect(tracked.hwnd)
            if p_phys is None:
                return None
            new_child, phys = _find_best_render_child(tracked.hwnd, p_phys)
            tracked.render_hwnd = new_child
        return phys

    _gdi32 = ctypes.windll.gdi32
    _SRCCOPY = 0x00CC0020
    _DIB_RGB_COLORS = 0

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]

    _gdi32.GetDIBits.argtypes = [
        wt.HDC,
        wt.HBITMAP,
        wt.UINT,
        wt.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int

    class Win32ScreenCapturer:
        """Thread-safe reusable Win32 GDI BitBlt screen-region capturer (zero Qt GUI thread calls!).

        Reuses its compatible DC, bitmap, and BGRA staging buffer across consecutive frames of the
        same dimensions so background capture threads avoid repeated GDI object churn.
        """

        def __init__(self) -> None:
            self._hdc_mem: int = 0
            self._hbmp: int = 0
            self._old_obj: int = 0
            self._w: int = 0
            self._h: int = 0
            self._buf: Optional[np.ndarray] = None
            self._bmi = _BITMAPINFOHEADER()
            self._bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            self._bmi.biPlanes = 1
            self._bmi.biBitCount = 32
            self._bmi.biCompression = 0

        def _release_target(self) -> None:
            if self._hdc_mem and self._old_obj:
                try:
                    _gdi32.SelectObject(self._hdc_mem, self._old_obj)
                except Exception:
                    pass
                self._old_obj = 0
            if self._hbmp:
                try:
                    _gdi32.DeleteObject(self._hbmp)
                except Exception:
                    pass
                self._hbmp = 0
            if self._hdc_mem:
                try:
                    _gdi32.DeleteDC(self._hdc_mem)
                except Exception:
                    pass
                self._hdc_mem = 0
            self._w = 0
            self._h = 0
            self._buf = None

        def close(self) -> None:
            self._release_target()

        def __del__(self) -> None:
            self._release_target()

        def grab_physical(self, px: int, py: int, pw: int, ph: int) -> Optional[np.ndarray]:
            """Capture physical screen rectangle `(px, py, pw, ph)` as contiguous RGB888 uint8 (H, W, 3)."""
            if pw < 32 or ph < 32:
                return None
            hdc_scr = _user32.GetDC(0)
            if not hdc_scr:
                return None
            try:
                if self._w != pw or self._h != ph or not self._hdc_mem or not self._hbmp or self._buf is None:
                    self._release_target()
                    hdc_mem = _gdi32.CreateCompatibleDC(hdc_scr)
                    if not hdc_mem:
                        return None
                    hbmp = _gdi32.CreateCompatibleBitmap(hdc_scr, pw, ph)
                    if not hbmp:
                        _gdi32.DeleteDC(hdc_mem)
                        return None
                    old_obj = _gdi32.SelectObject(hdc_mem, hbmp)
                    self._hdc_mem = hdc_mem
                    self._hbmp = hbmp
                    self._old_obj = old_obj
                    self._w = pw
                    self._h = ph
                    self._buf = np.empty((ph, pw, 4), dtype=np.uint8)
                    self._bmi.biWidth = pw
                    self._bmi.biHeight = -ph  # top-down DIB

                if not _gdi32.BitBlt(self._hdc_mem, 0, 0, pw, ph, hdc_scr, int(px), int(py), _SRCCOPY):
                    return None
                rows = _gdi32.GetDIBits(
                    self._hdc_mem,
                    self._hbmp,
                    0,
                    ph,
                    self._buf.ctypes.data,
                    ctypes.byref(self._bmi),
                    _DIB_RGB_COLORS,
                )
                if rows != ph:
                    return None
                # BGRA -> contiguous RGB888 copy
                return np.ascontiguousarray(self._buf[:, :, 2::-1])
            except Exception:
                self._release_target()
                return None
            finally:
                _user32.ReleaseDC(0, hdc_scr)

    def auto_discover_game_window(
        visual_probe: Optional[Callable[[Tuple[int, int, int, int]], bool]] = None,
        exclude_pid: Optional[int] = None,
    ) -> Optional[TrackedWindow]:
        return None
