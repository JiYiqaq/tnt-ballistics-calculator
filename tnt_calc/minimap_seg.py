# -*- coding: utf-8 -*-
"""Lightweight ONNX Runtime minimap terrain & overhead-ceiling semantic segmentation engine.

Runs `tnt_calc/assets/tnt_minimap_seg.onnx` (`TNTMinimapSegNet`, 1.03M params, ~3.94 MB FP32,
~13 ms/frame on pure x86 CPU) using pure NumPy preprocessing (ZERO Pillow / SciPy / PyTorch
runtime dependency, 100% PyInstaller single-file compatible!).

If `onnxruntime` or the `.onnx` model file is unavailable, every entry point returns `None`
cleanly so `vision.py` seamlessly falls back to the classic gradient-based terrain mask.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import os
import sys
import threading
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

MODEL_H: int = 192
MODEL_W: int = 320

_COORD_X: np.ndarray = np.linspace(-1.0, 1.0, MODEL_W, dtype=np.float32)[None, :].repeat(MODEL_H, axis=0)
_COORD_Y: np.ndarray = np.linspace(-1.0, 1.0, MODEL_H, dtype=np.float32)[:, None].repeat(MODEL_W, axis=1)
_IM_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IM_INV_STD: np.ndarray = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32))[:, None, None]
_INPUT_TEMPLATE: np.ndarray = np.zeros((1, 6, MODEL_H, MODEL_W), dtype=np.float32)
_INPUT_TEMPLATE[0, 3] = _COORD_X
_INPUT_TEMPLATE[0, 4] = _COORD_Y

_SESSION_LOCK = threading.Lock()
_SESSION: Optional[object] = None
_SESSION_INIT_TRIED: bool = False
_SESSION_MODEL_PATH: Optional[str] = None
_SESSION_ERROR: str = ""
_SESSION_INTRA_THREADS: int = 0
_CONCURRENT_INSTANCES: int = 1
_CONCURRENCY_SCOPE_STACK: list[int] = []
_INFER_SEM: Optional[threading.Semaphore] = None


def _compute_intra_threads(concurrent_instances: int) -> int:
    """Choose intra-op ONNX threads to prevent thread oversubscription during multi-instance farming."""
    cores = max(1, int(os.cpu_count() or 2))
    inst = max(1, int(concurrent_instances))
    if inst <= 1:
        return max(1, min(4, cores))
    # Cap per-session intra-op threads to 1-2 under multi-instance concurrency so N emulators + N workers
    # never thrash CPU cores via N x 4 simultaneous ONNX worker threads.
    return max(1, min(2, max(1, cores // max(2, inst))))


def _compute_infer_concurrency_limit(concurrent_instances: int) -> Optional[int]:
    """Return max simultaneous `sess.run()` calls when running multi-instance concurrency (`None` = unthrottled)."""
    inst = max(1, int(concurrent_instances))
    if inst <= 1:
        return None
    cores = max(1, int(os.cpu_count() or 2))
    return 1 if cores <= 6 else 2


def configure_onnx_concurrency(concurrent_instances: int = 1) -> Tuple[int, Optional[int]]:
    """Adjust ONNX Runtime threading and concurrent inference cap for single vs multi-instance workloads.

    Returns `(intra_op_threads, max_simultaneous_inferences)` for diagnostics/testing.
    """
    global _CONCURRENT_INSTANCES, _INFER_SEM, _SESSION, _SESSION_INIT_TRIED, _SESSION_INTRA_THREADS
    inst = max(1, int(concurrent_instances))
    desired_threads = _compute_intra_threads(inst)
    sem_limit = _compute_infer_concurrency_limit(inst)
    with _SESSION_LOCK:
        _CONCURRENT_INSTANCES = inst
        _INFER_SEM = threading.Semaphore(sem_limit) if sem_limit is not None else None
        # If an existing session was built with a different thread cap, invalidate lazily so the next
        # inference rebuilds with the right intra-op thread count without blocking running calls.
        if _SESSION is not None and _SESSION_INTRA_THREADS != desired_threads:
            _SESSION = None
            _SESSION_INIT_TRIED = False
            _SESSION_INTRA_THREADS = 0
    return (desired_threads, sem_limit)


def get_onnx_concurrency_config() -> Tuple[int, int, Optional[int]]:
    """Return `(concurrent_instances, effective_intra_threads, max_simultaneous_inferences)`."""
    with _SESSION_LOCK:
        inst = _CONCURRENT_INSTANCES
        threads = _SESSION_INTRA_THREADS or _compute_intra_threads(inst)
        sem_limit = _compute_infer_concurrency_limit(inst)
        return (inst, threads, sem_limit)


@contextmanager
def onnx_concurrency_scope(concurrent_instances: int) -> Iterator[Tuple[int, Optional[int]]]:
    """Scoped multi-instance ONNX concurrency limiter that automatically restores prior setting on exit."""
    with _SESSION_LOCK:
        prev = _CONCURRENT_INSTANCES
        _CONCURRENCY_SCOPE_STACK.append(prev)
    cfg = configure_onnx_concurrency(concurrent_instances)
    try:
        yield cfg
    finally:
        with _SESSION_LOCK:
            restore = _CONCURRENCY_SCOPE_STACK.pop() if _CONCURRENCY_SCOPE_STACK else 1
        configure_onnx_concurrency(restore)


def _max3(arr: np.ndarray) -> np.ndarray:
    """Fast 3-channel elementwise max (~5.7x faster than `arr.max(axis=2)`)."""
    return np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])


@lru_cache(maxsize=128)
def _bilinear_axis_params(in_len: int, out_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, max(0.0, in_len - 1.0), out_len, dtype=np.float32)
    i0 = np.floor(xs).astype(np.int32)
    i1 = np.minimum(i0 + 1, in_len - 1)
    w = (xs - i0).astype(np.float32)
    return (i0, i1, w)


def _resize_2d_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable pure-NumPy bilinear resize for 2D float32 arrays."""
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float32, copy=False)
    y0, y1, wy = _bilinear_axis_params(in_h, out_h)
    r0 = arr[y0]
    row_interp = r0 + (arr[y1] - r0) * wy[:, None]
    x0, x1, wx = _bilinear_axis_params(in_w, out_w)
    c0 = row_interp[:, x0]
    return (c0 + (row_interp[:, x1] - c0) * wx[None, :]).astype(np.float32, copy=False)


def _resize_rgb_bilinear(rgb_f32: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable pure-NumPy bilinear resize for `(H, W, 3)` float32 RGB arrays."""
    in_h, in_w, _ = rgb_f32.shape
    if in_h == out_h and in_w == out_w:
        return rgb_f32.astype(np.float32, copy=False)
    y0, y1, wy = _bilinear_axis_params(in_h, out_h)
    r0 = rgb_f32[y0]
    row_interp = r0 + (rgb_f32[y1] - r0) * wy[:, None, None]
    x0, x1, wx = _bilinear_axis_params(in_w, out_w)
    c0 = row_interp[:, x0, :]
    return (c0 + (row_interp[:, x1, :] - c0) * wx[None, :, None]).astype(np.float32, copy=False)


def resolve_model_path() -> Optional[Path]:
    """Locate bundled `tnt_minimap_seg.onnx` across source tree and PyInstaller `_MEIPASS`."""
    env_override = os.environ.get("TNT_MINIMAP_SEG_ONNX", "").strip()
    if env_override:
        p_env = Path(env_override)
        try:
            return p_env if p_env.is_file() else None
        except OSError:
            return None
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass = Path(getattr(sys, "_MEIPASS"))
        candidates.append(meipass / "tnt_calc" / "assets" / "tnt_minimap_seg.onnx")
        candidates.append(meipass / "assets" / "tnt_minimap_seg.onnx")
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "assets" / "tnt_minimap_seg.onnx")
    candidates.append(pkg_dir.parent / "assets" / "tnt_minimap_seg.onnx")

    for p in candidates:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def build_6ch_input_f32(rgb_f32_01: np.ndarray) -> np.ndarray:
    """Build `(1, 6, 192, 320)` float32 tensor `[RGB_norm, CoordX, CoordY, PixelArtSharpness]`
    from a `(H, W, 3)` float32 `[0, 1]` minimap interior patch.
    """
    f = _resize_rgb_bilinear(np.clip(rgb_f32_01, 0.0, 1.0), MODEL_H, MODEL_W)
    # Single 2-px edge pad serves BOTH 1-px and 2-px central-difference sharpness gradients
    p = np.pad(f, ((2, 2), (2, 2), (0, 0)), mode="edge")
    g1 = np.hypot(
        _max3(np.abs(p[2:-2, 3:-1] - p[2:-2, 1:-3])),
        _max3(np.abs(p[3:-1, 2:-2] - p[1:-3, 2:-2])),
    )
    g3 = np.hypot(
        _max3(np.abs(p[2:-2, 4:] - p[2:-2, :-4])),
        _max3(np.abs(p[4:, 2:-2] - p[:-4, 2:-2])),
    )
    sharp = np.clip((g1 / np.maximum(0.05, g3)) * np.clip(g1 * 4.5, 0.0, 1.0), 0.0, 2.0) - 0.5
    inp = _INPUT_TEMPLATE.copy()
    inp[0, 0:3] = (np.transpose(f, (2, 0, 1)) - _IM_MEAN) * _IM_INV_STD
    inp[0, 5] = sharp
    return inp


def _get_session() -> Optional[object]:
    """Thread-safe lazy initialization of ONNX Runtime CPU session."""
    global _SESSION, _SESSION_INIT_TRIED, _SESSION_MODEL_PATH, _SESSION_ERROR, _SESSION_INTRA_THREADS
    if _SESSION_INIT_TRIED:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION_INIT_TRIED:
            return _SESSION
        _SESSION_INIT_TRIED = True
        if os.environ.get("TNT_DISABLE_ONNX_SEG", "").strip().lower() in ("1", "true", "yes"):
            _SESSION_ERROR = "disabled_by_env"
            return None
        model_path = resolve_model_path()
        if model_path is None:
            _SESSION_ERROR = "model_not_found"
            return None
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            intra_threads = _compute_intra_threads(_CONCURRENT_INSTANCES)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = intra_threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3  # suppress info/warning chatter on stdout
            _SESSION = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _SESSION_MODEL_PATH = str(model_path)
            _SESSION_ERROR = ""
            _SESSION_INTRA_THREADS = intra_threads
        except Exception as exc:
            _SESSION = None
            _SESSION_ERROR = f"{type(exc).__name__}: {exc}"
            _SESSION_INTRA_THREADS = 0
        return _SESSION


def reset_session_for_tests() -> None:
    """Reset cached ONNX session (for unit tests checking fallback / custom model paths)."""
    global _SESSION, _SESSION_INIT_TRIED, _SESSION_MODEL_PATH, _SESSION_ERROR
    global _SESSION_INTRA_THREADS, _CONCURRENT_INSTANCES, _INFER_SEM
    with _SESSION_LOCK:
        _SESSION = None
        _SESSION_INIT_TRIED = False
        _SESSION_MODEL_PATH = None
        _SESSION_ERROR = ""
        _SESSION_INTRA_THREADS = 0
        _CONCURRENT_INSTANCES = 1
        _CONCURRENCY_SCOPE_STACK.clear()
        _INFER_SEM = None


def is_onnx_seg_available() -> bool:
    """Return True if the bundled ONNX minimap segmentation model loaded cleanly."""
    return _get_session() is not None


def get_onnx_seg_status() -> Tuple[bool, str]:
    """Return `(available, model_path_or_error)` for diagnostics."""
    sess = _get_session()
    if sess is not None:
        return (True, _SESSION_MODEL_PATH or "")
    return (False, _SESSION_ERROR or "unavailable")


def predict_minimap_probs(
    mm_rgb_f32: np.ndarray,
    bounds: Tuple[int, int, int, int],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Predict `(solid_prob, ceiling_prob)` float32 maps of shape `(H, W)` matching `mm_rgb_f32`,
    with predictions computed cleanly on the cropped minimap interior `bounds = (x1, y1, x2, y2)`
    and mapped back at native aspect ratio.

    Returns `None` if ONNX Runtime / model file is unavailable or input crop is too small.
    """
    sess = _get_session()
    if sess is None:
        return None
    if mm_rgb_f32 is None or mm_rgb_f32.ndim != 3 or mm_rgb_f32.shape[2] < 3:
        return None

    H, W = mm_rgb_f32.shape[:2]
    x1, y1, x2, y2 = bounds
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(x1 + 1, min(W, int(x2)))
    y2 = max(y1 + 1, min(H, int(y2)))
    ih, iw = y2 - y1, x2 - x1
    if iw < 40 or ih < 36:
        return None

    crop = mm_rgb_f32[y1:y2, x1:x2, :3]
    if crop.dtype != np.float32:
        crop = crop.astype(np.float32)
    if float(crop.max()) > 1.5:
        crop = crop * (1.0 / 255.0)

    try:
        x_in = build_6ch_input_f32(crop)
        sem = _INFER_SEM
        if sem is not None:
            with sem:
                probs = sess.run(None, {"minimap_6ch": x_in})[0][0]  # (2, 192, 320)
        else:
            probs = sess.run(None, {"minimap_6ch": x_in})[0][0]  # (2, 192, 320)
    except Exception:
        return None

    solid_nat = _resize_2d_bilinear(probs[0], ih, iw)
    ceil_nat = _resize_2d_bilinear(probs[1], ih, iw)

    solid_full = np.zeros((H, W), dtype=np.float32)
    ceil_full = np.zeros((H, W), dtype=np.float32)
    solid_full[y1:y2, x1:x2] = solid_nat
    ceil_full[y1:y2, x1:x2] = ceil_nat
    return (solid_full, ceil_full)
