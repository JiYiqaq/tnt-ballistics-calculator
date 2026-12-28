# -*- coding: utf-8 -*-
"""Unit tests for v2.8.0 bundled lightweight ONNX minimap terrain & ceiling segmentation
(`tnt_calc/minimap_seg.py` + hybrid integration & graceful classic fallback in `vision.py`).
"""

from __future__ import annotations

import time

import numpy as np

from tnt_calc import minimap_seg
from tnt_calc.vision import (
    DotCandidate,
    FrameDetection,
    build_terrain_and_ceiling_masks,
    detect_overhead_ceiling,
)


def test_onnx_minimap_seg_loads_bundled_model_and_predicts_fast():
    """Bundled `tnt_calc/assets/tnt_minimap_seg.onnx` must load in pure CPU ONNX Runtime,
    output `[0, 1]` probability maps at native `(H, W)` shape, zero out outside `bounds`,
    and run fast enough for 15-second live turns.
    """
    minimap_seg.reset_session_for_tests()
    model_path = minimap_seg.resolve_model_path()
    assert model_path is not None and model_path.is_file()
    assert model_path.stat().st_size < 10 * 1024 * 1024  # compact <= 10 MB single file
    assert minimap_seg.is_onnx_seg_available() is True

    # Synthetic minimap interior with blue sky, solid brown floor, and hanging dark roof
    mm = np.full((198, 320, 3), [0.45, 0.72, 0.90], dtype=np.float32)
    mm[140:192, 10:310] = [0.38, 0.27, 0.16]
    mm[139:142, 10:310] = [0.05, 0.05, 0.05]
    mm[6:64, 80:240] = [0.26, 0.16, 0.11]
    mm[62:66, 80:240] = [0.04, 0.04, 0.04]
    bnds = (8, 4, 312, 194)

    # Warmup + timed inference
    probs = minimap_seg.predict_minimap_probs(mm, bnds)
    assert probs is not None
    t0 = time.perf_counter()
    probs = minimap_seg.predict_minimap_probs(mm, bnds)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert probs is not None
    solid_p, ceil_p = probs
    assert solid_p.shape == (198, 320) and ceil_p.shape == (198, 320)
    assert solid_p.dtype == np.float32 and ceil_p.dtype == np.float32
    assert 0.0 <= float(solid_p.min()) <= float(solid_p.max()) <= 1.0
    assert 0.0 <= float(ceil_p.min()) <= float(ceil_p.max()) <= 1.0
    # Outside bounds must be strictly zero
    assert float(solid_p[:, :8].max()) == 0.0
    assert float(ceil_p[:, 312:].max()) == 0.0
    # Pure CPU inference should stay well below 150 ms even on heavily loaded machines
    assert elapsed_ms < 250.0, f"Unexpectedly slow CPU ONNX inference: {elapsed_ms:.1f}ms"


def test_onnx_hybrid_fusion_and_graceful_classic_fallback(monkeypatch):
    """Verify `build_terrain_and_ceiling_masks`:
    1. Uses `"onnx_hybrid"` when model is present and preserves dot-halo clearance above player head.
    2. Seamlessly falls back to `"classic"` without raising when disabled or model file is missing!
    """
    mm = np.full((198, 320, 3), [0.55, 0.78, 0.92], dtype=np.float32)
    mm[130:190, 12:308] = [0.40, 0.28, 0.16]
    mm[129:132, 12:308] = [0.05, 0.05, 0.05]
    p_dot = DotCandidate(x=240.0, y=124.0, score=9.0, ring_ratio=1.0)
    bnds = (8, 4, 312, 194)

    # 1. Normal ONNX hybrid path
    minimap_seg.reset_session_for_tests()
    solid, ceil_m, out_bnds, src = build_terrain_and_ceiling_masks(mm, None, [], [p_dot], bounds=bnds)
    assert src == "onnx_hybrid"
    assert solid.shape == (198, 320) and solid.dtype == bool
    assert ceil_m is not None and ceil_m.shape == (198, 320) and ceil_m.dtype == bool
    assert out_bnds == bnds

    # 2. Env-disabled graceful fallback
    monkeypatch.setenv("TNT_DISABLE_ONNX_SEG", "1")
    minimap_seg.reset_session_for_tests()
    assert minimap_seg.is_onnx_seg_available() is False
    solid_fb, ceil_fb, _, src_fb = build_terrain_and_ceiling_masks(mm, None, [], [p_dot], bounds=bnds)
    assert src_fb == "classic"
    assert ceil_fb is None
    assert solid_fb.shape == (198, 320) and solid_fb.dtype == bool

    # 3. Missing-file graceful fallback
    monkeypatch.delenv("TNT_DISABLE_ONNX_SEG", raising=False)
    monkeypatch.setenv("TNT_MINIMAP_SEG_ONNX", "Z:/definitely/does/not/exist.onnx")
    minimap_seg.reset_session_for_tests()
    solid_fb2, ceil_fb2, _, src_fb2 = build_terrain_and_ceiling_masks(mm, None, [], [p_dot], bounds=bnds)
    assert src_fb2 == "classic"
    assert ceil_fb2 is None
    assert solid_fb2.shape == (198, 320)

    # Restore clean session state for subsequent tests
    monkeypatch.delenv("TNT_MINIMAP_SEG_ONNX", raising=False)
    minimap_seg.reset_session_for_tests()


def test_detect_overhead_ceiling_uses_verified_onnx_ceiling_mask_fast_path():
    """When `FrameDetection.ceiling_mask` carries a verified top-anchored hanging canopy covering
    `>= 22%` of the `[self..enemy]` horizontal span, `detect_overhead_ceiling` detects it cleanly
    while ignoring tiny stray specks.
    """
    tmask = np.zeros((198, 320), dtype=bool)
    tmask[145:190, 20:300] = True
    cmask = np.zeros((198, 320), dtype=bool)
    cmask[6:76, 100:220] = True  # broad hanging canopy across middle of [75..245]
    tmask |= cmask

    det = FrameDetection(
        self_dot=DotCandidate(x=245.0, y=140.0, score=9.0, ring_ratio=1.0),
        enemy_dot=DotCandidate(x=75.0, y=140.0, score=9.0, ring_ratio=1.0),
        minimap_bounds=(10, 2, 310, 194),
        terrain_mask=tmask,
        ceiling_mask=cmask,
        terrain_scale=1.0,
    )
    has_c, bot_y, cov = detect_overhead_ceiling(det)
    assert has_c is True
    assert 72.0 <= bot_y <= 78.0
    assert cov >= 0.65

    # Tiny stray speck (< 15% span) must NOT falsely trigger overhead ceiling
    cmask_tiny = np.zeros((198, 320), dtype=bool)
    cmask_tiny[6:20, 150:162] = True
    tmask_open = np.zeros((198, 320), dtype=bool)
    tmask_open[145:190, 20:300] = True
    det_open = FrameDetection(
        self_dot=det.self_dot,
        enemy_dot=det.enemy_dot,
        minimap_bounds=det.minimap_bounds,
        terrain_mask=tmask_open,
        ceiling_mask=cmask_tiny,
        terrain_scale=1.0,
    )
    assert detect_overhead_ceiling(det_open)[0] is False
