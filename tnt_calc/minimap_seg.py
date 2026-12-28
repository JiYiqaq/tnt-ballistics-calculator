# -*- coding: utf-8 -*-
"""Lightweight ONNX Runtime minimap terrain & overhead-ceiling semantic segmentation engine.

Runs `tnt_calc/assets/tnt_minimap_seg.onnx` (`TNTMinimapSegNet`, 1.03M params, ~3.94 MB FP32,
~13 ms/frame on pure x86 CPU) using pure NumPy preprocessing (ZERO Pillow / SciPy / PyTorch
runtime dependency, 100% PyInstaller single-file compatible!).

If `onnxruntime` or the `.onnx` model file is unavailable, every entry point returns `None`
cleanly so `vision.py` seamlessly falls back to the classic gradient-based terrain mask.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

MODEL_H: int = 192
MODEL_W: int = 320

_COORD_X: np.ndarray = np.linspace(-1.0, 1.0, MODEL_W, dtype=np.float32)[None, :].repeat(MODEL_H, axis=0)
_COORD_Y: np.ndarray = np.linspace(-1.0, 1.0, MODEL_H, dtype=np.float32)[:, None].repeat(MODEL_W, axis=1)
_IM_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IM_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

_SESSION_LOCK = threading.Lock()
_SESSION: Optional[object] = None
_SESSION_INIT_TRIED: bool = False
_SESSION_MODEL_PATH: Optional[str] = None
_SESSION_ERROR: str = ""


def _resize_2d_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable pure-NumPy bilinear resize for 2D float32 arrays."""
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float32, copy=False)
    ys = np.linspace(0.0, max(0.0, in_h - 1.0), out_h, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wy = (ys - y0)[:, None]
    row_interp = arr[y0] * (1.0 - wy) + arr[y1] * wy
    xs = np.linspace(0.0, max(0.0, in_w - 1.0), out_w, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wx = (xs - x0)[None, :]
    return (row_interp[:, x0] * (1.0 - wx) + row_interp[:, x1] * wx).astype(np.float32, copy=False)


def _resize_rgb_bilinear(rgb_f32: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable pure-NumPy bilinear resize for `(H, W, 3)` float32 RGB arrays."""
    in_h, in_w, _ = rgb_f32.shape
    if in_h == out_h and in_w == out_w:
        return rgb_f32.astype(np.float32, copy=False)
    ys = np.linspace(0.0, max(0.0, in_h - 1.0), out_h, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wy = (ys - y0)[:, None, None]
    row_interp = rgb_f32[y0] * (1.0 - wy) + rgb_f32[y1] * wy
    xs = np.linspace(0.0, max(0.0, in_w - 1.0), out_w, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wx = (xs - x0)[None, :, None]
    return (row_interp[:, x0, :] * (1.0 - wx) + row_interp[:, x1, :] * wx).astype(np.float32, copy=False)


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
    pad1 = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    g1 = np.hypot(
        np.abs(pad1[1:-1, 2:] - pad1[1:-1, :-2]).max(axis=2),
        np.abs(pad1[2:, 1:-1] - pad1[:-2, 1:-1]).max(axis=2),
    )
    pad3 = np.pad(f, ((2, 2), (2, 2), (0, 0)), mode="edge")
    g3 = np.hypot(
        np.abs(pad3[2:-2, 4:] - pad3[2:-2, :-4]).max(axis=2),
        np.abs(pad3[4:, 2:-2] - pad3[:-4, 2:-2]).max(axis=2),
    )
    sharp = np.clip((g1 / np.maximum(0.05, g3)) * np.clip(g1 * 4.5, 0.0, 1.0), 0.0, 2.0) - 0.5
    rgb_norm = (np.transpose(f, (2, 0, 1)) - _IM_MEAN) / _IM_STD
    inp = np.concatenate(
        [rgb_norm, _COORD_X[None, :, :], _COORD_Y[None, :, :], sharp[None, :, :].astype(np.float32)],
        axis=0,
    )
    return np.ascontiguousarray(inp[None, :, :, :], dtype=np.float32)


def _get_session() -> Optional[object]:
    """Thread-safe lazy initialization of ONNX Runtime CPU session."""
    global _SESSION, _SESSION_INIT_TRIED, _SESSION_MODEL_PATH, _SESSION_ERROR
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

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, min(4, int(os.cpu_count() or 2)))
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3  # suppress info/warning chatter on stdout
            _SESSION = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _SESSION_MODEL_PATH = str(model_path)
            _SESSION_ERROR = ""
        except Exception as exc:
            _SESSION = None
            _SESSION_ERROR = f"{type(exc).__name__}: {exc}"
        return _SESSION


def reset_session_for_tests() -> None:
    """Reset cached ONNX session (for unit tests checking fallback / custom model paths)."""
    global _SESSION, _SESSION_INIT_TRIED, _SESSION_MODEL_PATH, _SESSION_ERROR
    with _SESSION_LOCK:
        _SESSION = None
        _SESSION_INIT_TRIED = False
        _SESSION_MODEL_PATH = None
        _SESSION_ERROR = ""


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
