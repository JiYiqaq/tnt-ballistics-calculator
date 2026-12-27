# -*- coding: utf-8 -*-
"""Pure-Python thread-safe worker-to-GUI mailbox (eliminates cross-thread PySide6 Signal(object))."""

from __future__ import annotations

from collections import deque
from dataclasses import is_dataclass, replace
import threading
from typing import Any, Deque, List, Optional, Tuple

import numpy as np


class UiMailbox:
    """Lock-guarded mailbox drained strictly on the main Qt GUI thread via QTimer.

    Avoids marshaling arbitrary PyObjects / large NumPy arrays across native Python
    `threading.Thread` boundaries through Shiboken's C++ `QMetaCallEvent` queue.
    """

    def __init__(self, *, max_preview_h: int = 360, max_logs: int = 400) -> None:
        self._lock = threading.Lock()
        self._max_preview_h = max(120, int(max_preview_h))
        self._logs: Deque[str] = deque(maxlen=max_logs)
        self._stats: Optional[Any] = None
        self._frame: Optional[Tuple[np.ndarray, Optional[Tuple[float, float]]]] = None
        self._stopped: List[str] = []
        self._events: List[Tuple[str, Any]] = []

    def post_log(self, line: str) -> None:
        s = str(line)
        with self._lock:
            self._logs.append(s)

    def post_stats(self, st: Any) -> None:
        snap = replace(st) if is_dataclass(st) and not isinstance(st, type) else st
        with self._lock:
            self._stats = snap

    def post_frame(
        self,
        frame_u8: Optional[np.ndarray],
        target_norm: Optional[Tuple[float, float]] = None,
    ) -> None:
        if frame_u8 is None or getattr(frame_u8, "ndim", 0) != 3 or frame_u8.shape[2] < 3:
            return
        h = int(frame_u8.shape[0])
        step = max(1, h // self._max_preview_h)
        thumb = np.ascontiguousarray(frame_u8[::step, ::step, :3], dtype=np.uint8)
        tgt = (float(target_norm[0]), float(target_norm[1])) if target_norm is not None else None
        with self._lock:
            # Coalesce to a single latest preview slot so UI stalls never queue gigabytes of frames
            self._frame = (thumb, tgt)

    def post_stopped(self, reason: str) -> None:
        r = str(reason)
        with self._lock:
            self._stopped.append(r)

    def post_event(self, kind: str, payload: Any = None) -> None:
        with self._lock:
            self._events.append((kind, payload))

    def peek_pending_frame_shape(self) -> Optional[Tuple[int, int, int]]:
        with self._lock:
            if self._frame is None:
                return None
            sh = self._frame[0].shape
            return (int(sh[0]), int(sh[1]), int(sh[2]))

    def drain(
        self,
    ) -> Tuple[
        List[str],
        Optional[Any],
        Optional[Tuple[np.ndarray, Optional[Tuple[float, float]]]],
        List[str],
        List[Tuple[str, Any]],
    ]:
        with self._lock:
            logs = list(self._logs)
            self._logs.clear()
            stats = self._stats
            self._stats = None
            frame = self._frame
            self._frame = None
            stopped = list(self._stopped)
            self._stopped.clear()
            events = list(self._events)
            self._events.clear()
        return (logs, stats, frame, stopped, events)
