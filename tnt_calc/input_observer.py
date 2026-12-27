# -*- coding: utf-8 -*-
"""Passive, strictly viewport-scoped gameplay input observer for match recording.

Observes ONLY:
1. Mouse left/right press & release coordinates when the pointer lands inside the
   tracked game viewport window (and not on our own app or another overlapping window).
2. Whitelisted gameplay hotkeys (Space, arrow/WASD keys, 1-6 skill slots, common
   emulator action bindings) ONLY when the tracked game/emulator window is foreground.

Uses read-only Win32 polling (`GetAsyncKeyState` / `GetCursorPos` / `WindowFromPoint` /
`GetForegroundWindow`) on a lightweight Qt timer — zero global OS hooks, zero DLL
injection, zero game memory access, zero input simulation.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

# Win32 virtual-key constants (mouse + gameplay whitelist ONLY; never captures arbitrary text)
VK_LBUTTON = 0x01
VK_RBUTTON = 0x02

GAMEPLAY_KEY_VKS: Tuple[Tuple[int, str], ...] = (
    (0x20, "Space"),
    (0x0D, "Enter"),
    (0x1B, "Esc"),
    (0x09, "Tab"),
    (0x25, "Left"),
    (0x26, "Up"),
    (0x27, "Right"),
    (0x28, "Down"),
    (0x31, "1"),
    (0x32, "2"),
    (0x33, "3"),
    (0x34, "4"),
    (0x35, "5"),
    (0x36, "6"),
    (0x57, "W"),
    (0x41, "A"),
    (0x53, "S"),
    (0x44, "D"),
    (0x51, "Q"),
    (0x45, "E"),
    (0x52, "R"),
    (0x46, "F"),
    (0x54, "T"),
    (0x47, "G"),
    (0x5A, "Z"),
    (0x58, "X"),
    (0x43, "C"),
    (0x56, "V"),
    (0x42, "B"),
    (0x50, "P"),
)

_MOUSE_BUTTONS: Tuple[Tuple[int, str], ...] = (
    (VK_LBUTTON, "left"),
    (VK_RBUTTON, "right"),
)

_GA_ROOT = 2

if sys.platform == "win32":
    _user32 = ctypes.windll.user32

    def _win32_is_vk_down(vk: int) -> bool:
        return bool(_user32.GetAsyncKeyState(int(vk)) & 0x8000)

    def _win32_window_pid(hwnd: int) -> int:
        if not hwnd:
            return 0
        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
        return int(pid.value)

    def _win32_root_hwnd(hwnd: int) -> int:
        if not hwnd:
            return 0
        root = int(_user32.GetAncestor(wt.HWND(hwnd), _GA_ROOT) or 0)
        return root if root else int(hwnd)

    def _win32_cursor_hits_target(tracked_hwnd: Optional[int], own_pid: int) -> bool:
        """Verify cursor physically sits over the tracked game window (not own HUD or overlapping app)."""
        pt = wt.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            return False
        hit_hwnd = int(_user32.WindowFromPoint(pt) or 0)
        if not hit_hwnd:
            return False
        if _win32_window_pid(hit_hwnd) == own_pid:
            return False
        if tracked_hwnd:
            root = _win32_root_hwnd(hit_hwnd)
            if root != int(tracked_hwnd) and hit_hwnd != int(tracked_hwnd):
                return False
        return True

    def _win32_foreground_matches(tracked_hwnd: Optional[int], own_pid: int) -> bool:
        """Verify the tracked game/emulator window is the active foreground window."""
        fg = int(_user32.GetForegroundWindow() or 0)
        if not fg:
            return False
        if _win32_window_pid(fg) == own_pid:
            return False
        if tracked_hwnd:
            return _win32_root_hwnd(fg) == int(tracked_hwnd) or fg == int(tracked_hwnd)
        return True

else:
    def _win32_is_vk_down(vk: int) -> bool:
        return False

    def _win32_cursor_hits_target(tracked_hwnd: Optional[int], own_pid: int) -> bool:
        return False

    def _win32_foreground_matches(tracked_hwnd: Optional[int], own_pid: int) -> bool:
        return False


@dataclass
class ObservedInputEvent:
    """One passive in-game input event normalized to the tracked game viewport."""

    input_type: str  # "mouse_down" | "mouse_click" | "mouse_drag" | "key_down" | "key_press"
    timestamp: float
    button: Optional[str] = None
    key: Optional[str] = None
    rx: Optional[float] = None
    ry: Optional[float] = None
    end_rx: Optional[float] = None
    end_ry: Optional[float] = None
    hold_ms: Optional[int] = None
    drag_dist: Optional[float] = None


class GameInputObserver:
    """Pure-polling passive observer for in-game clicks, drags, and gameplay keys.

    All OS/Qt dependencies can be injected for deterministic headless unit testing.
    """

    DRAG_THRESHOLD_NORM = 0.025  # >=2.5% viewport travel counts as drag instead of click

    def __init__(
        self,
        *,
        key_state_fn: Optional[Callable[[int], bool]] = None,
        cursor_logical_fn: Optional[Callable[[], Optional[Tuple[int, int]]]] = None,
        cursor_target_ok_fn: Optional[Callable[[Optional[int], int], bool]] = None,
        foreground_ok_fn: Optional[Callable[[Optional[int], int], bool]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        own_pid: Optional[int] = None,
    ) -> None:
        self._is_vk_down = key_state_fn or _win32_is_vk_down
        self._cursor_logical_fn = cursor_logical_fn
        self._cursor_target_ok = cursor_target_ok_fn or _win32_cursor_hits_target
        self._foreground_ok = foreground_ok_fn or _win32_foreground_matches
        self._clock = clock_fn or time.monotonic
        self._own_pid = os.getpid() if own_pid is None else int(own_pid)

        self._running: bool = False
        self._prev_down: Dict[int, bool] = {}
        # button_name -> (down_ts, rx, ry)
        self._active_mouse: Dict[str, Tuple[float, float, float]] = {}
        # key_name -> down_ts
        self._active_keys: Dict[str, float] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Reset edge states from currently held buttons/keys so startup emits zero phantom events."""
        self._running = True
        self._active_mouse.clear()
        self._active_keys.clear()
        self._prev_down = {}
        for vk, _ in _MOUSE_BUTTONS:
            self._prev_down[vk] = bool(self._is_vk_down(vk))
        for vk, _ in GAMEPLAY_KEY_VKS:
            self._prev_down[vk] = bool(self._is_vk_down(vk))

    def stop(self) -> None:
        self._running = False
        self._active_mouse.clear()
        self._active_keys.clear()
        self._prev_down.clear()

    @staticmethod
    def _point_to_norm(
        pos: Optional[Tuple[int, int]],
        region: Optional[Tuple[int, int, int, int]],
        *,
        clamp: bool = False,
    ) -> Optional[Tuple[float, float]]:
        if pos is None or region is None:
            return None
        gx, gy, gw, gh = region
        if gw < 32 or gh < 32:
            return None
        cx, cy = pos
        rx = (cx - gx) / float(gw)
        ry = (cy - gy) / float(gh)
        if clamp:
            return (max(0.0, min(1.0, rx)), max(0.0, min(1.0, ry)))
        if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
            return (rx, ry)
        return None

    def poll(
        self,
        *,
        region: Optional[Tuple[int, int, int, int]],
        tracked_hwnd: Optional[int] = None,
        now: Optional[float] = None,
    ) -> List[ObservedInputEvent]:
        """Poll one 20-30 ms step and return any newly observed in-game input events."""
        if not self._running:
            return []

        t_now = self._clock() if now is None else float(now)
        events: List[ObservedInputEvent] = []

        cursor_pos: Optional[Tuple[int, int]] = None
        if self._cursor_logical_fn is not None:
            try:
                cursor_pos = self._cursor_logical_fn()
            except Exception:
                cursor_pos = None

        # ---- 1. Mouse buttons (left / right) inside tracked game viewport ----
        for vk, btn in _MOUSE_BUTTONS:
            down = bool(self._is_vk_down(vk))
            was_down = self._prev_down.get(vk, False)
            self._prev_down[vk] = down

            if down and not was_down:
                norm = self._point_to_norm(cursor_pos, region, clamp=False)
                if norm is not None and self._cursor_target_ok(tracked_hwnd, self._own_pid):
                    rx, ry = norm
                    self._active_mouse[btn] = (t_now, rx, ry)
                    events.append(
                        ObservedInputEvent(
                            input_type="mouse_down",
                            timestamp=t_now,
                            button=btn,
                            rx=round(rx, 4),
                            ry=round(ry, 4),
                        )
                    )
            elif not down and was_down and btn in self._active_mouse:
                down_ts, srx, sry = self._active_mouse.pop(btn)
                hold_ms = max(0, int(round((t_now - down_ts) * 1000.0)))
                end_norm = self._point_to_norm(cursor_pos, region, clamp=True)
                erx, ery = end_norm if end_norm is not None else (srx, sry)
                dist = float(((erx - srx) ** 2 + (ery - sry) ** 2) ** 0.5)
                is_drag = dist >= self.DRAG_THRESHOLD_NORM
                events.append(
                    ObservedInputEvent(
                        input_type="mouse_drag" if is_drag else "mouse_click",
                        timestamp=t_now,
                        button=btn,
                        rx=round(srx, 4),
                        ry=round(sry, 4),
                        end_rx=round(erx, 4),
                        end_ry=round(ery, 4),
                        hold_ms=hold_ms,
                        drag_dist=round(dist, 4),
                    )
                )

        # ---- 2. Whitelisted gameplay keys ONLY when tracked game window is foreground ----
        fg_ok: Optional[bool] = None
        cursor_in_region: Optional[bool] = None

        def _can_record_key() -> bool:
            nonlocal fg_ok, cursor_in_region
            if fg_ok is None:
                fg_ok = bool(self._foreground_ok(tracked_hwnd, self._own_pid))
            if not fg_ok:
                return False
            # In manual capture mode (no tracked_hwnd), require cursor inside the game region too
            if not tracked_hwnd:
                if cursor_in_region is None:
                    cursor_in_region = self._point_to_norm(cursor_pos, region, clamp=False) is not None
                return bool(cursor_in_region)
            return True

        for vk, key_name in GAMEPLAY_KEY_VKS:
            down = bool(self._is_vk_down(vk))
            was_down = self._prev_down.get(vk, False)
            self._prev_down[vk] = down

            if down and not was_down:
                if region is not None and _can_record_key():
                    self._active_keys[key_name] = t_now
                    events.append(
                        ObservedInputEvent(
                            input_type="key_down",
                            timestamp=t_now,
                            key=key_name,
                        )
                    )
            elif not down and was_down and key_name in self._active_keys:
                down_ts = self._active_keys.pop(key_name)
                hold_ms = max(0, int(round((t_now - down_ts) * 1000.0)))
                events.append(
                    ObservedInputEvent(
                        input_type="key_press",
                        timestamp=t_now,
                        key=key_name,
                        hold_ms=hold_ms,
                    )
                )

        return events
