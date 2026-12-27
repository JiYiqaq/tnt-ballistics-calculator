# -*- coding: utf-8 -*-
"""Official Win32 RegisterHotKey wrapper via Qt nativeEventFilter (zero hooks/injection)."""

from __future__ import annotations

import ctypes
import sys
from typing import Callable, Dict

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray

WM_HOTKEY = 0x0312
VK_F2 = 0x71
VK_F3 = 0x72
VK_F4 = 0x73


class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers non-intrusive system hotkeys (F2/F3) on Windows."""

    def __init__(self) -> None:
        super().__init__()
        self._callbacks: Dict[int, Callable[[], None]] = {}
        self._registered: set[int] = set()

    def register(self, hotkey_id: int, vk_code: int, callback: Callable[[], None], modifiers: int = 0) -> bool:
        if sys.platform != "win32":
            return False
        self.unregister(hotkey_id)
        try:
            ok = bool(ctypes.windll.user32.RegisterHotKey(None, hotkey_id, modifiers, vk_code))
        except Exception:
            ok = False
        if ok:
            self._callbacks[hotkey_id] = callback
            self._registered.add(hotkey_id)
        return ok

    def unregister(self, hotkey_id: int) -> None:
        if sys.platform != "win32":
            return
        if hotkey_id in self._registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
            except Exception:
                pass
            self._registered.discard(hotkey_id)
        self._callbacks.pop(hotkey_id, None)

    def unregister_all(self) -> None:
        for hid in list(self._registered):
            self.unregister(hid)

    def nativeEventFilter(self, eventType: QByteArray, message: int):  # noqa: N802
        if sys.platform != "win32":
            return False, 0
        if eventType == b"windows_generic_MSG" or eventType == b"windows_dispatcher_MSG":
            class _MSG(ctypes.Structure):
                _fields_ = [
                    ("hwnd", ctypes.c_void_p),
                    ("message", ctypes.c_uint),
                    ("wParam", ctypes.c_size_t),
                    ("lParam", ctypes.c_ssize_t),
                    ("time", ctypes.c_uint),
                    ("pt_x", ctypes.c_long),
                    ("pt_y", ctypes.c_long),
                ]

            try:
                msg = _MSG.from_address(int(message))
                if msg.message == WM_HOTKEY:
                    cb = self._callbacks.get(int(msg.wParam))
                    if cb is not None:
                        cb()
                        return True, 0
            except Exception:
                pass
        return False, 0
