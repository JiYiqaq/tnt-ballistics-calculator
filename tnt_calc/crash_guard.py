# -*- coding: utf-8 -*-
"""Native-thread restraint and fatal crash forensics (faulthandler + uncaught hooks)."""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import IO, Optional

from .profiles import get_app_dir, is_pure_release_build
from .version import APP_VERSION

_CRASH_LOG_FH: Optional[IO[str]] = None
_LOG_LOCK = threading.Lock()


def configure_native_thread_limits() -> None:
    """Cap OpenBLAS/OMP/MKL worker pools before NumPy loads to prevent excess thread contention."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")


def install_crash_handlers(
    *,
    log_path: Optional[Path] = None,
    install_global_hooks: bool = True,
) -> Optional[IO[str]]:
    """Open `battle_logs/crash.log` and attach `faulthandler` + uncaught Python exception hooks.

    In pure redistribution builds (`is_pure_release_build()`), skip creating `battle_logs/` on disk
    unless an explicit `log_path` is passed (e.g. in tests).
    """
    global _CRASH_LOG_FH
    if log_path is None and is_pure_release_build():
        return None
    target = log_path or (get_app_dir() / "battle_logs" / "crash.log")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if target.exists() and target.stat().st_size > 1_048_576:
            tail = target.read_bytes()[-524_288:]
            nl = tail.find(b"\n")
            target.write_bytes(tail[nl + 1 :] if nl >= 0 else tail)
    except Exception:
        pass

    fh = target.open("a", encoding="utf-8", buffering=1)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    fh.write(f"\n=== Session start {ts} | App=v{APP_VERSION} | PID={os.getpid()} | Python={sys.version.split()[0]} ===\n")
    fh.flush()

    if install_global_hooks:
        _CRASH_LOG_FH = fh
        try:
            faulthandler.enable(file=fh, all_threads=True)
        except Exception:
            pass

        orig_sys_hook = sys.excepthook
        orig_thr_hook = threading.excepthook

        def _sys_hook(exc_type, exc_value, exc_tb) -> None:
            with _LOG_LOCK:
                try:
                    fh.write(f"\n[UNCAUGHT SYS EXCEPTION {time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                    traceback.print_exception(exc_type, exc_value, exc_tb, file=fh)
                    fh.flush()
                except Exception:
                    pass
            orig_sys_hook(exc_type, exc_value, exc_tb)

        def _thr_hook(args: threading.ExceptHookArgs) -> None:
            with _LOG_LOCK:
                try:
                    tname = args.thread.name if args.thread is not None else "unknown"
                    fh.write(f"\n[UNCAUGHT THREAD EXCEPTION ({tname}) {time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=fh)
                    fh.flush()
                except Exception:
                    pass
            orig_thr_hook(args)

        sys.excepthook = _sys_hook
        threading.excepthook = _thr_hook

    return fh
