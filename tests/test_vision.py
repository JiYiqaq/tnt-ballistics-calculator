# -*- coding: utf-8 -*-
"""Vision engine tests against real battle screenshots and synthetic edge cases."""

from __future__ import annotations

from tests._local_fixtures import LOCAL_BATTLE_LOGS, local_sample_path

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage

from tnt_calc.physics import PhysicsParams, solve_force_for_angle
from tnt_calc.vision import (
    FrameDetection,
    TemporalSmoother,
    analyze_battle_frame,
    check_trajectory_obstruction,
    detect_wind,
)

REAL_IMG_1 = local_sample_path("media_1797576476545_96354f6d.jpg")
REAL_IMG_2 = local_sample_path("media_1797576476846_146dcee2.jpg")


def _load_rgb_float(path: Path) -> np.ndarray:
    img = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    return raw.astype(np.float32) / 255.0


@pytest.mark.skipif(not REAL_IMG_1.exists(), reason="Local sample screenshot 1 unavailable")
def test_real_screenshot_1_right_wind_2_8():
    rgb = _load_rgb_float(REAL_IMG_1)
    t0 = time.perf_counter()
    det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue")
    ms = (time.perf_counter() - t0) * 1000.0
    assert ms < 120.0, f"Too slow: {ms:.1f} ms"
    assert det.box_rect is not None
    assert det.box_width is not None and 115.0 <= det.box_width <= 125.0
    assert det.self_dot is not None and det.enemy_dot is not None
    assert det.facing == 1
    assert det.dx is not None and 16.6 <= det.dx <= 17.4
    assert det.dy is not None and -1.2 <= det.dy <= 0.0
    assert det.wind_dir == 1
    assert det.wind_mag == pytest.approx(2.8, abs=0.05)


@pytest.mark.skipif(not REAL_IMG_2.exists(), reason="Local sample screenshot 2 unavailable")
def test_real_screenshot_2_left_wind_4_8_over_blue_sky():
    rgb = _load_rgb_float(REAL_IMG_2)
    det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue")
    assert det.box_rect is not None
    assert det.box_width is not None and 115.0 <= det.box_width <= 125.0
    assert det.self_dot is not None and det.enemy_dot is not None
    assert det.facing == 1
    assert det.dx is not None and 16.6 <= det.dx <= 17.4
    assert det.wind_dir == -1
    assert det.wind_mag == pytest.approx(4.8, abs=0.05)

    # Also verify red-team flip works symmetrically
    det_red, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="red")
    assert det_red.facing == -1
    assert det_red.dx == pytest.approx(det.dx, abs=0.05)
    assert det_red.dy == pytest.approx(-det.dy, abs=0.05)


@pytest.mark.skipif(not REAL_IMG_1.exists(), reason="Local sample screenshot 1 unavailable")
def test_hidpi_scaled_frame_1_5x_consistency():
    """Ensure recognition remains accurate when the emulator/monitor runs at 1.5x higher pixel resolution."""
    img = QImage(str(REAL_IMG_1)).convertToFormat(QImage.Format.Format_RGB888)
    scaled = img.scaled(int(img.width() * 1.5), int(img.height() * 1.5))
    w, h, bpl = scaled.width(), scaled.height(), scaled.bytesPerLine()
    raw = np.frombuffer(scaled.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    rgb = raw.astype(np.float32) / 255.0
    det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue")
    assert det.box_width is not None and 170.0 <= det.box_width <= 188.0
    assert det.facing == 1
    assert det.dx is not None and 16.6 <= det.dx <= 17.4
    assert det.wind_dir == 1
    assert det.wind_mag == pytest.approx(2.8, abs=0.05)


def test_zero_wind_detection_on_clean_sky():
    sky = np.full((60, 120, 3), [0.30, 0.58, 0.85], dtype=np.float32)
    wdir, wval, wconf, wrect = detect_wind(sky)
    assert wdir == 0
    assert wval == 0.0
    assert wrect is None


def test_temporal_smoother_rejects_single_frame_wind_glitch():
    sm = TemporalSmoother()
    from tnt_calc.vision import FrameDetection

    d1 = sm.update(FrameDetection(box_rect=(0, 0, 120, 70), box_width=120.0, dx=14.0, dy=-0.5, wind_dir=1, wind_mag=2.8, wind_conf=0.5))
    assert (d1.wind_dir, d1.wind_mag) == (1, 2.8)
    d2 = sm.update(FrameDetection(box_rect=(0, 0, 120, 70), box_width=120.0, dx=14.1, dy=-0.5, wind_dir=1, wind_mag=2.8, wind_conf=0.5))
    assert (d2.wind_dir, d2.wind_mag) == (1, 2.8)
    # Single glitch frame should NOT overwrite stable wind
    d3 = sm.update(FrameDetection(box_rect=(0, 0, 120, 70), box_width=120.0, dx=14.0, dy=-0.5, wind_dir=-1, wind_mag=9.9, wind_conf=0.4))
    assert (d3.wind_dir, d3.wind_mag) == (1, 2.8)
    # Two consistent new frames DO update stable wind
    sm.update(FrameDetection(box_rect=(0, 0, 120, 70), box_width=120.0, dx=14.0, dy=-0.5, wind_dir=-1, wind_mag=4.8, wind_conf=0.5))
    d5 = sm.update(FrameDetection(box_rect=(0, 0, 120, 70), box_width=120.0, dx=14.0, dy=-0.5, wind_dir=-1, wind_mag=4.8, wind_conf=0.5))
    assert (d5.wind_dir, d5.wind_mag) == (-1, 4.8)


@pytest.mark.skipif(not REAL_IMG_1.exists(), reason="Local sample screenshot 1 unavailable")
def test_real_screenshot_1_obstruction_low_vs_high_arcs():
    rgb = _load_rgb_float(REAL_IMG_1)
    det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue")
    assert det.terrain_mask is not None and det.minimap_bounds is not None
    params = PhysicsParams()
    wind_eff = det.wind_dir * det.wind_mag * det.facing

    # Ultra-low 15°/20° arc collides with the bone pipe rim/floating pipe; 45°/65°/74° clear cleanly
    sol_low = solve_force_for_angle(det.dx, det.dy, wind_eff, 15.0, params)
    sol_mid = solve_force_for_angle(det.dx, det.dy, wind_eff, 45.0, params)
    sol_high = solve_force_for_angle(det.dx, det.dy, wind_eff, 65.0, params)
    assert sol_low and sol_mid and sol_high

    r_low = check_trajectory_obstruction(det, sol_low, det.dx, det.dy, wind_eff, params)
    r_mid = check_trajectory_obstruction(det, sol_mid, det.dx, det.dy, wind_eff, params)
    r_high = check_trajectory_obstruction(det, sol_high, det.dx, det.dy, wind_eff, params)
    assert r_low.blocked and r_low.hit_point is not None
    assert not r_mid.blocked
    assert not r_high.blocked
    assert len(r_high.minimap_points) >= 50


@pytest.mark.skipif(not REAL_IMG_2.exists(), reason="Local sample screenshot 2 unavailable")
def test_real_screenshot_2_obstruction_hits_floating_pipe_at_15deg():
    rgb = _load_rgb_float(REAL_IMG_2)
    det, _, _ = analyze_battle_frame(rgb, units_per_screen=12.0, self_team="blue")
    assert det.terrain_mask is not None and det.minimap_bounds is not None
    params = PhysicsParams()
    wind_eff = det.wind_dir * det.wind_mag * det.facing

    sol_15 = solve_force_for_angle(det.dx, det.dy, wind_eff, 15.0, params)
    sol_65 = solve_force_for_angle(det.dx, det.dy, wind_eff, 65.0, params)
    assert sol_15 and sol_65

    r15 = check_trajectory_obstruction(det, sol_15, det.dx, det.dy, wind_eff, params)
    r65 = check_trajectory_obstruction(det, sol_65, det.dx, det.dy, wind_eff, params)
    assert r15.blocked and r15.hit_point is not None
    # Impact should land on the floating middle bone pipe (~x=85..105)
    assert 80.0 <= r15.hit_point[0] <= 112.0
    assert not r65.blocked


def test_synthetic_tall_building_blocks_low_and_mid_angles_only():
    """Verify a central tall wall blocks 37°/45° shots while 75° high-throw clears above it."""
    from tnt_calc.vision import DotCandidate

    mask = np.zeros((180, 260), dtype=bool)
    # Place a tall central building from x=115..135, y=45..175
    mask[45:175, 115:135] = True

    det = FrameDetection(
        box_rect=(5.0, 20.0, 125.0, 90.0),
        box_width=120.0,
        minimap_bounds=(2, 10, 255, 175),
        terrain_mask=mask,
        terrain_scale=1.0,
        self_dot=DotCandidate(x=50.0, y=130.0, score=3.0, ring_ratio=0.8),
        enemy_dot=DotCandidate(x=200.0, y=130.0, score=3.0, ring_ratio=0.8),
        dx=15.0,
        dy=0.0,
        facing=1,
    )
    params = PhysicsParams(units_per_screen=12.0)
    sol_37 = solve_force_for_angle(15.0, 0.0, 0.0, 37.0, params)
    sol_45 = solve_force_for_angle(15.0, 0.0, 0.0, 45.0, params)
    sol_75 = solve_force_for_angle(15.0, 0.0, 0.0, 75.0, params)
    assert sol_37 and sol_45 and sol_75

    r37 = check_trajectory_obstruction(det, sol_37, 15.0, 0.0, 0.0, params)
    r45 = check_trajectory_obstruction(det, sol_45, 15.0, 0.0, 0.0, params)
    r75 = check_trajectory_obstruction(det, sol_75, 15.0, 0.0, 0.0, params)
    assert r37.blocked and r37.hit_point is not None and 113.0 <= r37.hit_point[0] <= 122.0
    assert r45.blocked
    assert not r75.blocked


def test_dark_cave_map_dots_and_small_wide_map_box():
    """Verify player dots are detected on dark cave/night maps and smaller 1-screen boxes on wide maps."""
    from tnt_calc.vision import analyze_rois

    # Dark cave minimap (H=198, W=266, dark background V=0.14)
    mm = np.full((198, 266, 3), [0.10, 0.11, 0.14], dtype=np.float32)
    # Minimap dark bezel border
    mm[15:18, 2:250] = 0.04
    mm[178:181, 2:250] = 0.04
    mm[15:181, 248:251] = 0.04
    # Smaller 1-screen magenta box (width=64px -> ~3.8-screen huge map!)
    mm[40, 20:85] = [0.85, 0.25, 0.78]
    mm[76, 20:85] = [0.85, 0.25, 0.78]
    mm[40:77, 20] = [0.85, 0.25, 0.78]
    mm[40:77, 84] = [0.85, 0.25, 0.78]

    # Vivid blue self dot at (50, 95) & vivid red enemy dot at (178, 95) with dark ring
    yy, xx = np.ogrid[:198, :266]
    for cx, cy, col in ((50, 95, [0.15, 0.55, 0.98]), (178, 95, [0.98, 0.18, 0.18])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.04, 0.04, 0.04]
        mm[r2 <= 10] = col

    sky = np.full((60, 120, 3), [0.10, 0.12, 0.16], dtype=np.float32)
    det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue")
    assert det.box_width is not None and 60.0 <= det.box_width <= 68.0
    assert det.self_dot is not None and det.enemy_dot is not None
    # dx_px = 128, box_w = 64 => 2.0 screens = 24.0 距
    assert det.dx is not None and 23.0 <= det.dx <= 25.0


def test_tiered_recommendations_always_show_all_tiers_and_mark_easiest_dig():
    """Verify 高抛/半抛/低抛 ALWAYS shows all reachable tiers (even when blocked),
    and marks the thinnest-wall tier with is_dig_fallback=True when all tiers are blocked.
    """
    from tnt_calc.vision import DotCandidate, recommend_tiered_shots

    params = PhysicsParams(units_per_screen=12.0)

    # Case 1: Tall central wall blocks 低抛 & 半抛, leaves 高抛 clear -> ALL 3 tiers still returned!
    mask_partial = np.zeros((180, 260), dtype=bool)
    mask_partial[35:175, 115:135] = True  # wall reaches up to y=35
    det_partial = FrameDetection(
        box_rect=(5.0, 20.0, 125.0, 87.5),
        box_width=120.0,
        box_height=67.5,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 10, 255, 175),
        terrain_mask=mask_partial,
        terrain_scale=1.0,
        self_dot=DotCandidate(x=50.0, y=130.0, score=3.0, ring_ratio=0.8),
        enemy_dot=DotCandidate(x=200.0, y=130.0, score=3.0, ring_ratio=0.8),
        dx=15.0,
        dy=0.0,
        facing=1,
    )
    recs_p = recommend_tiered_shots(15.0, 0.0, 0.0, 10.0, 85.0, params, det_partial)
    by_name = {r.tier_name: r for r in recs_p}
    assert set(by_name.keys()) == {"高抛", "半抛", "低抛"}
    assert not by_name["高抛"].obstruction.blocked
    assert by_name["低抛"].obstruction.blocked
    assert all(not r.is_dig_fallback for r in recs_p)

    # Case 2: Full-height wall (all angles blocked) with a THIN 4px section at mid-low height
    # and a THICK 45px stone bunker everywhere else -> STILL returns all 3 tiers AND flags
    # the single thinnest-wall tier with is_dig_fallback=True!
    mask_all = np.zeros((180, 260), dtype=bool)
    mask_all[10:25, 40:220] = True      # thick roof blocking all high throws
    mask_all[25:175, 105:150] = True    # 45px thick wall everywhere...
    mask_all[88:118, 105:146] = False   # ...except a thin 4px wall (x=146..150) at mid-low arc height!

    det_all = FrameDetection(
        box_rect=(5.0, 20.0, 125.0, 87.5),
        box_width=120.0,
        box_height=67.5,
        viewport_aspect=16.0 / 9.0,
        minimap_bounds=(2, 10, 255, 175),
        terrain_mask=mask_all,
        terrain_scale=1.0,
        self_dot=DotCandidate(x=50.0, y=130.0, score=3.0, ring_ratio=0.8),
        enemy_dot=DotCandidate(x=200.0, y=130.0, score=3.0, ring_ratio=0.8),
        dx=15.0,
        dy=0.0,
        facing=1,
    )
    recs_all = recommend_tiered_shots(15.0, 0.0, 0.0, 10.0, 85.0, params, det_all)
    assert [r.tier_name for r in recs_all] == ["高抛", "半抛", "低抛"]
    assert all(r.obstruction.blocked for r in recs_all)
    dig_winners = [r for r in recs_all if r.is_dig_fallback]
    assert len(dig_winners) == 1
    # Winning easiest-to-dig tier should pass through the thin ~0.4-距 slot instead of the 4.5-距 thick wall!
    assert dig_winners[0].obstruction.solid_distance_units < 1.5


def test_elevation_vertical_squash_compensation():
    """Verify dy uses box_height + viewport_aspect so vertically squashed minimaps preserve true dy."""
    from tnt_calc.vision import analyze_rois

    # 16:9 viewport (1280x720 => 12 wide x 6.75 tall), but minimap squashes Y by 0.75x:
    # box_w = 120px (10px/距), true box_h would be 67.5px, squashed box_h = 50.6px (7.5px/距).
    # Enemy is 30px higher than self => true dy = 30 / 7.5 = +4.0 距 (old box_w formula gave only +3.0!).
    mm = np.full((198, 266, 3), [0.10, 0.11, 0.14], dtype=np.float32)
    mm[15:18, 2:250] = 0.04
    mm[178:181, 2:250] = 0.04
    mm[15:181, 248:251] = 0.04
    # Squashed magenta box: width=120 (x=20..140), height=51 (y=40..91)
    mm[40, 20:141] = [0.85, 0.25, 0.78]
    mm[91, 20:141] = [0.85, 0.25, 0.78]
    mm[40:92, 20] = [0.85, 0.25, 0.78]
    mm[40:92, 140] = [0.85, 0.25, 0.78]
    yy, xx = np.ogrid[:198, :266]
    for cx, cy, col in ((50, 125, [0.15, 0.55, 0.98]), (170, 95, [0.98, 0.18, 0.18])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.04, 0.04, 0.04]
        mm[r2 <= 10] = col

    sky = np.full((60, 120, 3), [0.10, 0.12, 0.16], dtype=np.float32)
    det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det.dx is not None and 11.7 <= det.dx <= 12.3
    assert det.dy is not None and 3.7 <= det.dy <= 4.3


@pytest.mark.skipif(not REAL_IMG_1.exists(), reason="Local sample screenshot 1 unavailable")
def test_edge_touching_box_and_1600x900_physical_dpi():
    """Verify corner-flush magenta box (player's turn) and 1600x900 physical 125%-DPI resolution."""
    from tnt_calc.vision import _resize_rgb

    rgb_act = _load_rgb_float(REAL_IMG_1)[34:648, :, :]

    # 1. Magenta box flush against top-left (y=0, x=0) as on player's turn at map corner
    flush = rgb_act[4:, 4:, :]
    det_flush, _, _ = analyze_battle_frame(flush, units_per_screen=12.0, self_team="blue")
    assert det_flush.box_rect is not None
    assert det_flush.dx is not None and 16.5 <= det_flush.dx <= 17.6
    assert det_flush.wind_dir == 1 and det_flush.wind_mag == pytest.approx(2.8, abs=0.05)

    # 2. 16:9 1600x900 physical (LDPlayer 1280x720 @ 125% Windows DPI): exact B=1, R=1 & wind=2.8
    hi_1600 = _resize_rgb(rgb_act, 900, 1600)
    det_hi, _, _ = analyze_battle_frame(hi_1600, units_per_screen=12.0, self_team="blue")
    assert det_hi.box_rect is not None
    assert len(det_hi.blue_dots) == 1 and len(det_hi.red_dots) == 1
    assert det_hi.dx is not None and 16.6 <= det_hi.dx <= 17.4
    assert det_hi.wind_dir == 1 and det_hi.wind_mag == pytest.approx(2.8, abs=0.05)


def test_temporal_smoother_holds_blinking_self_dot_on_player_turn():
    """Verify a brief 2-frame blink/pulse of self_dot during battle keeps dx/dy locked smoothly."""
    from tnt_calc.vision import DotCandidate

    sm = TemporalSmoother()
    s_dot = DotCandidate(x=40.0, y=90.0, score=4.2, ring_ratio=0.9)
    e_dot = DotCandidate(x=160.0, y=90.0, score=3.8, ring_ratio=0.8)

    d1 = sm.update(
        FrameDetection(
            box_rect=(2, 2, 122, 70),
            box_width=120.0,
            box_height=68.0,
            viewport_aspect=16.0 / 9.0,
            self_dot=s_dot,
            enemy_dot=e_dot,
            dx=12.0,
            dy=0.0,
            facing=1,
        ),
        units_per_screen=12.0,
    )
    assert d1.dx == pytest.approx(12.0, abs=0.1)

    # Next frame: self_dot blinks out momentarily while box & enemy_dot remain visible
    d2 = sm.update(
        FrameDetection(
            box_rect=(2, 2, 122, 70),
            box_width=120.0,
            box_height=68.0,
            viewport_aspect=16.0 / 9.0,
            self_dot=None,
            enemy_dot=e_dot,
            dx=None,
            dy=None,
            facing=None,
        ),
        units_per_screen=12.0,
    )
    assert d2.self_dot is not None
    assert d2.dx == pytest.approx(12.0, abs=0.1)
    assert d2.facing == 1


def test_neon_green_active_turn_box_on_green_forest_with_pillarbox():
    """Verify neon lime-green active viewport box (TNT Q-Seven player turn) is locked cleanly
    with zero false magenta hallucination over left pillarbox + forest terrain.
    """
    from tnt_calc.vision import analyze_rois

    # Forest green minimap (H=198, W=320) with dark slate-blue left pillarbox (x=0..34)
    mm = np.full((198, 320, 3), [0.38, 0.58, 0.42], dtype=np.float32)
    mm[:, :35] = [0.16, 0.20, 0.28]  # dark slate-blue 16:9 pillarbox bar
    # Dark minimap bezels (y=4, y=130, x=36, x=285)
    mm[3:5, 35:286] = 0.08
    mm[129:132, 35:286] = 0.08
    mm[3:132, 35:37] = 0.08
    mm[3:132, 284:287] = 0.08
    # Neon lime-green 1-screen viewport box RGB=[139, 255, 50]/255 (w=96, h=58, ar=1.655)
    gcol = [139 / 255.0, 1.0, 50 / 255.0]
    mm[12:14, 180:277] = gcol
    mm[70:72, 180:277] = gcol
    mm[12:72, 180:182] = gcol
    mm[12:72, 275:277] = gcol
    # Blue self dot on right (230, 48) + Red enemy dot on left (70, 56) -> dx = 160 / (96/12) = 20.0 距
    yy, xx = np.ogrid[:198, :320]
    for cx, cy, col in ((230, 48, [0.15, 0.60, 0.96]), (70, 56, [0.95, 0.20, 0.20])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.05, 0.05, 0.05]
        mm[r2 <= 10] = col
    # Tiny white turn arrow directly above blue dot
    mm[32:37, 234:239] = [0.98, 0.98, 0.98]

    sky = np.full((60, 120, 3), [0.38, 0.58, 0.42], dtype=np.float32)
    det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det.box_rect is not None
    assert det.box_width is not None and 93.0 <= det.box_width <= 99.0
    assert det.facing == -1
    assert det.dx is not None and 19.3 <= det.dx <= 20.7
    assert det.dy is not None and -1.5 <= det.dy <= -0.5


def test_dark_night_space_map_left_pillarbox_and_compact_red_dot():
    """Verify dark purple night sky does NOT get swallowed by left pillarbox removal,
    preserving far-left blue dot and compact 3x3 crimson red dot inside pink viewport box.
    """
    from tnt_calc.vision import analyze_rois

    # Dark purple space minimap (H=198, W=320) with slate-blue left pillarbox (x=0..35)
    mm = np.full((198, 320, 3), [0.23, 0.14, 0.30], dtype=np.float32)
    mm[:, :36] = [0.13, 0.17, 0.25]  # 16:9 left pillarbox bar
    mm[3:156, 36:38] = [0.06, 0.04, 0.08]  # crisp dark left bezel
    mm[3:5, 36:295] = 0.06
    mm[154:156, 36:295] = 0.06
    mm[3:156, 294:296] = 0.06
    # Pink viewport box on top-right (w=128, h=74)
    pcol = [0.90, 0.30, 0.78]
    mm[5:7, 165:294] = pcol
    mm[78:80, 165:294] = pcol
    mm[5:80, 165:167] = pcol
    mm[5:80, 292:294] = pcol

    # Far-left blue dot right next to left bezel (x=46, y=110) + compact 3x3 red dot (x=270, y=42)
    yy, xx = np.ogrid[:198, :320]
    r2_b = (xx - 46) ** 2 + (yy - 110) ** 2
    mm[r2_b <= 25] = [0.04, 0.04, 0.04]
    mm[r2_b <= 10] = [0.15, 0.56, 0.80]
    r2_r = (xx - 270) ** 2 + (yy - 42) ** 2
    mm[r2_r <= 12] = [0.05, 0.03, 0.05]
    mm[r2_r <= 3] = [0.74, 0.18, 0.27]  # compact ~9-11 px crimson dot

    sky = np.full((60, 120, 3), [0.23, 0.14, 0.30], dtype=np.float32)
    det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det.minimap_bounds is not None and det.minimap_bounds[0] <= 40
    assert det.self_dot is not None and abs(det.self_dot.x - 46.0) < 3.0
    assert det.enemy_dot is not None and abs(det.enemy_dot.x - 270.0) < 3.0
    assert det.facing == 1
    # dx_px = 224, box_w = 128 => 1.75 screens = 21.0 距
    assert det.dx is not None and 20.2 <= det.dx <= 21.8
    assert det.dy is not None and det.dy > 4.5


def test_auto_team_detection_green_box_pass_button_and_close_range():
    """Verify automatic blue/red team inference across green active box, PASS button, enemy pink box, and close range."""
    from tnt_calc.vision import analyze_rois

    # 1. Real IMG 1 (pink box + PASS visible -> Tier 2 blue) & IMG 2 (pink box + no PASS -> Tier 1 blue)
    if REAL_IMG_1.exists():
        d1, _, _ = analyze_battle_frame(_load_rgb_float(REAL_IMG_1))
        assert d1.pass_visible is True
        assert d1.inferred_team == "blue" and d1.inferred_team_tier == 2
    if REAL_IMG_2.exists():
        d2, _, _ = analyze_battle_frame(_load_rgb_float(REAL_IMG_2))
        assert d2.pass_visible is False
        assert d2.inferred_team == "blue" and d2.inferred_team_tier == 1

    # 2. Red-team player turn with neon-green box around RED dot -> Tier 2 red!
    mm = np.full((198, 320, 3), [0.35, 0.52, 0.40], dtype=np.float32)
    mm[3:5, 10:290] = 0.06
    mm[150:152, 10:290] = 0.06
    mm[3:152, 288:290] = 0.06
    gcol = [139 / 255.0, 1.0, 50 / 255.0]
    mm[15:17, 160:270] = gcol
    mm[81:83, 160:270] = gcol
    mm[15:83, 160:162] = gcol
    mm[15:83, 268:270] = gcol
    yy, xx = np.ogrid[:198, :320]
    # Red dot inside green box (215, 52), Blue dot far left outside (50, 52)
    for cx, cy, col in ((50, 52, [0.15, 0.60, 0.96]), (215, 52, [0.95, 0.20, 0.20])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.05, 0.05, 0.05]
        mm[r2 <= 10] = col
    sky = np.full((60, 120, 3), [0.35, 0.52, 0.40], dtype=np.float32)
    det_r = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue")
    assert det_r.box_color == "green"
    assert det_r.inferred_team == "red" and det_r.inferred_team_tier == 2

    # 3. Close-range fight: BOTH blue & red dots inside green box, white turn arrow directly above RED dot -> Tier 2 red!
    mm_close = mm.copy()
    # Move blue dot inside the same green box (182, 52) and place white turn arrow right above red (215, 36)
    mm_close[25:80, 25:75] = [0.35, 0.52, 0.40]
    r2_b = (xx - 182) ** 2 + (yy - 52) ** 2
    mm_close[r2_b <= 25] = [0.05, 0.05, 0.05]
    mm_close[r2_b <= 10] = [0.15, 0.60, 0.96]
    mm_close[34:39, 213:218] = [0.98, 0.98, 0.98]
    det_c = analyze_rois(mm_close, sky, units_per_screen=12.0, self_team="blue")
    assert det_c.inferred_team == "red" and det_c.inferred_team_tier == 2


def test_full_screen_scene_classification_and_battle_gate():
    """Verify full-screen classifier distinguishes battle / room / loading / lobby and blocks non-battle output."""
    from tnt_calc.vision import (
        SCENE_BATTLE,
        SCENE_LOADING,
        SCENE_LOBBY,
        SCENE_ROOM,
        SceneClassification,
        SceneTracker,
        classify_game_scene,
    )

    # 1. Real battle full-screen screenshots -> SCENE_BATTLE (high battle_score, valid dx)
    if REAL_IMG_1.exists():
        rgb1 = _load_rgb_float(REAL_IMG_1)
        sc1 = classify_game_scene(rgb1)
        assert sc1.scene == SCENE_BATTLE and sc1.battle_hits >= 3
        det1, _, _ = analyze_battle_frame(rgb1)
        assert det1.scene == SCENE_BATTLE and det1.dx is not None

    # 2. Real title/lobby screen -> SCENE_LOBBY, battle gate blocks dx/box output
    title_img = local_sample_path("media_1797582369340_15e6f2ce.jpg")
    if title_img.exists():
        rgb_t = _load_rgb_float(title_img)
        sc_t = classify_game_scene(rgb_t)
        assert sc_t.scene != SCENE_BATTLE
        det_t, _, _ = analyze_battle_frame(rgb_t)
        assert det_t.scene != SCENE_BATTLE
        assert det_t.dx is None and det_t.box_rect is None

    # 3. Synthetic full-screen waiting room (blue player card + dark charcoal empty slot cards, NO battle HUD)
    room_rgb = np.full((360, 640, 3), [0.24, 0.22, 0.28], dtype=np.float32)
    # 16:9 dark pillarboxes
    room_rgb[:, :20] = [0.13, 0.17, 0.25]
    room_rgb[:, 620:] = [0.13, 0.17, 0.25]
    # Player seat #1 (translucent blue vertical card with sharp vertical borders)
    room_rgb[12:170, 58:158] = [0.16, 0.36, 0.56]
    room_rgb[12:170, 58:62] = [0.10, 0.45, 0.78]
    room_rgb[12:170, 154:158] = [0.10, 0.45, 0.78]
    # Empty charcoal seat cards #2, #3, #4 across the top row with bright circular 'O' lock icons
    for sx in (168, 280, 392):
        room_rgb[12:170, sx : sx + 100] = [0.22, 0.23, 0.25]
        room_rgb[12:170, sx : sx + 3] = [0.10, 0.10, 0.12]
        room_rgb[12:170, sx + 97 : sx + 100] = [0.10, 0.10, 0.12]
        room_rgb[16:38, sx + 74 : sx + 92] = [0.76, 0.76, 0.78]
        room_rgb[20:34, sx + 78 : sx + 88] = [0.22, 0.23, 0.25]
    sc_r = classify_game_scene(room_rgb)
    assert sc_r.scene == SCENE_ROOM
    det_r, _, _ = analyze_battle_frame(room_rgb)
    assert det_r.scene == SCENE_ROOM and det_r.dx is None and det_r.box_rect is None

    # 4. Synthetic matching / loading dark scrim (even with magenta/blue/red character art in top-left!)
    load_rgb = np.full((360, 640, 3), [0.28, 0.29, 0.31], dtype=np.float32)
    # Paint fake purple hair + blue dress + red pendant in top-left
    load_rgb[35:65, 110:155] = [0.68, 0.42, 0.78]
    load_rgb[75:95, 115:145] = [0.15, 0.55, 0.95]
    load_rgb[68:74, 128:135] = [0.92, 0.20, 0.35]
    sc_l = classify_game_scene(load_rgb)
    assert sc_l.scene == SCENE_LOADING
    det_l, _, _ = analyze_battle_frame(load_rgb)
    assert det_l.scene == SCENE_LOADING and det_l.dx is None and det_l.box_rect is None

    # 5. SceneTracker hysteresis: room -> instant battle -> 1-frame blackout hold -> 4-frame room fast exit
    tr = SceneTracker()
    s, in_b, ex = tr.update(SceneClassification(scene=SCENE_ROOM, room_score=2.0, full_screen=True), now=1.0)
    assert s == SCENE_ROOM and not in_b and not ex
    s, in_b, ex = tr.update(SceneClassification(scene=SCENE_BATTLE, battle_score=6.5, battle_hits=4, full_screen=True), now=2.0)
    assert s == SCENE_BATTLE and in_b and not ex
    # 1-frame cutscene blackout holds battle
    s, in_b, ex = tr.update(SceneClassification(scene=SCENE_LOADING, loading_score=2.0, full_screen=True), now=2.2)
    assert s == SCENE_BATTLE and in_b and not ex
    # 4 consecutive waiting-room frames immediately exit battle
    for k in range(3):
        s, in_b, ex = tr.update(SceneClassification(scene=SCENE_ROOM, room_score=2.1, full_screen=True), now=3.0 + k * 0.15)
        assert in_b and not ex
    s, in_b, ex = tr.update(SceneClassification(scene=SCENE_ROOM, room_score=2.1, full_screen=True), now=3.45)
    assert s == SCENE_ROOM and not in_b and ex


def test_orange_zoomed_box_preserves_true_scale_and_real_battle_logs_replay():
    """Verify orange super-zoom box never inflates dx, and replay real battle_logs fixtures when present."""
    from tnt_calc.vision import DotCandidate, SCENE_BATTLE, SCENE_LOADING, SCENE_ROOM, analyze_rois

    # 1. Synthetic test: normal green box 198px -> dx=19.8; zoomed orange box 151px -> smoother keeps 198px scale!
    sm = TemporalSmoother()
    d_norm = FrameDetection(
        box_rect=(53.0, 52.0, 251.0, 170.0),
        box_color="green",
        box_width=198.0,
        box_height=118.0,
        viewport_aspect=16.0 / 9.0,
        self_dot=DotCandidate(x=78.0, y=126.0, score=7.0, ring_ratio=0.9),
        enemy_dot=DotCandidate(x=404.0, y=126.0, score=7.0, ring_ratio=0.9),
        dx=19.76,
        dy=0.0,
        facing=1,
    )
    out1 = sm.update(d_norm, units_per_screen=12.0)
    assert out1.dx == pytest.approx(19.76, abs=0.1)

    d_zoom = FrameDetection(
        box_rect=(53.0, 72.0, 204.0, 162.0),
        box_color="orange",
        box_width=151.0,
        box_height=90.0,
        viewport_aspect=16.0 / 9.0,
        self_dot=DotCandidate(x=78.0, y=126.0, score=7.0, ring_ratio=0.9),
        enemy_dot=DotCandidate(x=404.0, y=126.0, score=7.0, ring_ratio=0.9),
        dx=25.91,
        dy=0.0,
        facing=1,
    )
    out2 = sm.update(d_zoom, units_per_screen=12.0)
    assert out2.box_width == pytest.approx(198.0, abs=0.5)
    assert out2.dx is not None and 19.4 <= out2.dx <= 20.1

    # 2. Replay real battle_logs fixtures if present on developer machine
    blog_root = LOCAL_BATTLE_LOGS
    m01_room = blog_root / "match_20261218_185908_386_01/frames/raw_001_anom_missing_viewport_box.png"
    m01_load = blog_root / "match_20261218_185908_386_01/frames/raw_002_turn_magenta.png"
    m02_yg = blog_root / "match_20261218_185926_013_02/frames/raw_004_anom_missing_viewport_box.png"
    m03_roof = blog_root / "match_20261218_190001_119_03/frames/raw_007_anom_low_wind_conf.png"
    m04_w69 = blog_root / "match_20261218_190118_035_04/frames/raw_015_wind_change.png"
    m04_or = blog_root / "match_20261218_190118_035_04/frames/raw_004_anom_missing_viewport_box.png"
    if all(p.exists() for p in (m01_room, m01_load, m02_yg, m03_roof, m04_w69, m04_or)):
        import json
        from tnt_calc.match_recorder import load_raw_rois_png

        def _load_fixture(p: Path):
            with open(p.parent.parent / "events.jsonl", encoding="utf-8") as fp:
                rois = [json.loads(l)["rois"] for l in fp if json.loads(l).get("rois")][0]
            return load_raw_rois_png(p, rois)

        mm, wi, pa = _load_fixture(m01_room)
        assert analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa).scene == SCENE_ROOM

        mm, wi, pa = _load_fixture(m01_load)
        assert analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa).scene == SCENE_LOADING

        mm, wi, pa = _load_fixture(m02_yg)
        d_yg = analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa)
        assert d_yg.scene == SCENE_BATTLE and d_yg.box_color == "green" and d_yg.dx is not None and 19.3 <= d_yg.dx <= 20.3

        mm, wi, pa = _load_fixture(m03_roof)
        d_rf = analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa)
        assert d_rf.scene == SCENE_BATTLE and d_rf.wind_dir == 1 and d_rf.wind_mag == pytest.approx(7.4, abs=0.05)

        mm, wi, pa = _load_fixture(m04_w69)
        d_69 = analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa)
        assert d_69.scene == SCENE_BATTLE and d_69.wind_dir == 1 and d_69.wind_mag == pytest.approx(6.9, abs=0.05)

        mm, wi, pa = _load_fixture(m04_or)
        d_or = analyze_rois(mm, wi, self_team="red", viewport_aspect=16.0 / 9.0, pass_rgb=pa)
        assert d_or.scene == SCENE_BATTLE and d_or.box_color == "orange" and d_or.wind_mag == pytest.approx(1.7, abs=0.05)


def test_rainbow_viewport_boxes_and_narrow_short_minimaps():
    """Verify v1.9.0 full-rainbow viewport box detection (yellow/cyan/peach) plus short & narrow-tall bezels."""
    from tnt_calc.vision import analyze_rois

    # 1. Yellow, cyan, and peach/orange viewport boxes on a short-height minimap above zoom bar
    for col_name, rgb_col in (
        ("yellow", [1.0, 0.96, 0.18]),
        ("cyan", [0.16, 0.96, 0.92]),
        ("orange", [0.99, 0.62, 0.45]),
    ):
        mm = np.full((198, 320, 3), [0.32, 0.56, 0.80], dtype=np.float32)
        mm[:, :34] = [0.14, 0.18, 0.26]  # 16:9 left pillarbox
        # Short minimap bezel ending cleanly at y=118 (above zoom bar at y=155..178)
        mm[2:4, 35:280] = 0.06
        mm[117:119, 35:280] = 0.06
        mm[2:119, 35:37] = 0.06
        mm[2:119, 279:281] = 0.06
        # Dark zoom-bar below sky gap (must NOT stretch minimap bottom bounds down to y=178!)
        mm[155:176, 40:170] = [0.10, 0.14, 0.22]
        # Viewport box (w=110, h=64)
        mm[14:16, 140:251] = rgb_col
        mm[78:80, 140:251] = rgb_col
        mm[14:80, 140:142] = rgb_col
        mm[14:80, 249:251] = rgb_col
        yy, xx = np.ogrid[:198, :320]
        for cx, cy, col in ((68, 72, [0.15, 0.60, 0.96]), (195, 72, [0.95, 0.20, 0.20])):
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mm[r2 <= 25] = [0.05, 0.05, 0.05]
            mm[r2 <= 10] = col
        sky = np.full((60, 120, 3), [0.32, 0.56, 0.80], dtype=np.float32)
        det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
        assert det.box_rect is not None, f"{col_name} box missed"
        assert det.box_color == col_name
        assert det.box_width is not None and 107.0 <= det.box_width <= 113.0
        assert det.minimap_bounds is not None and det.minimap_bounds[3] <= 125
        assert det.dx is not None and 13.3 <= det.dx <= 14.4

    # 2. Narrow tall vertical minimap (aspect ~ 0.72, like Clouds tower map)
    mm_tall = np.full((198, 320, 3), [0.40, 0.64, 0.88], dtype=np.float32)
    mm_tall[:, :34] = [0.14, 0.18, 0.26]
    mm_tall[2:4, 35:175] = 0.06
    mm_tall[188:190, 35:175] = 0.06
    mm_tall[2:190, 35:37] = 0.06
    mm_tall[2:190, 174:176] = 0.06
    ycol = [1.0, 0.96, 0.20]
    mm_tall[40:42, 42:152] = ycol
    mm_tall[104:106, 42:152] = ycol
    mm_tall[40:106, 42:44] = ycol
    mm_tall[40:106, 150:152] = ycol
    det_t = analyze_rois(mm_tall, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det_t.minimap_bounds is not None and det_t.minimap_bounds[2] <= 180
    assert det_t.box_rect is not None and det_t.box_color == "yellow"


def test_floating_chest_dot_ignored_while_real_platform_blocks():
    """Verify floating supply chest dots (宝箱) on minimap are NOT treated as solid obstacles,
    while genuine floating terrain platforms still trigger obstruction detection.
    """
    from tnt_calc.vision import analyze_rois, check_trajectory_obstruction

    mm = np.full((198, 320, 3), [0.42, 0.68, 0.92], dtype=np.float32)
    mm[2:4, 10:300] = 0.06
    mm[178:180, 10:300] = 0.06
    mm[2:180, 10:12] = 0.06
    mm[2:180, 298:300] = 0.06
    # Solid ground floor at y=135..177
    mm[135:178, 12:298] = [0.36, 0.26, 0.16]
    # Viewport box (w=120, h=68)
    gcol = [0.55, 1.0, 0.20]
    mm[60:62, 40:161] = gcol
    mm[128:130, 40:161] = gcol
    mm[60:130, 40:42] = gcol
    mm[60:130, 159:161] = gcol
    # Blue self (70, 128) & Red enemy (220, 128) -> dx = 150 / 10 = 15.0 距
    yy, xx = np.ogrid[:198, :320]
    for cx, cy, col in ((70, 128, [0.15, 0.60, 0.96]), (220, 128, [0.95, 0.20, 0.20])):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.05, 0.05, 0.05]
        mm[r2 <= 10] = col

    # Paint a realistic floating supply chest dot (4x4 bright-gold/white icon with 1px dark rim = 6x6)
    # directly on the 45° arc midpoint (x=145, y=82)
    mm_chest = mm.copy()
    mm_chest[79:85, 142:148] = [0.15, 0.12, 0.08]
    mm_chest[80:84, 143:147] = [0.99, 0.94, 0.72]

    sky = np.full((60, 120, 3), [0.42, 0.68, 0.92], dtype=np.float32)
    det_c = analyze_rois(mm_chest, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det_c.terrain_mask is not None and det_c.dx is not None
    # Chest dot region (79..85, 142..148) must be filtered out of solid terrain mask!
    assert int(det_c.terrain_mask[76:88, 139:151].sum()) == 0
    params = PhysicsParams()
    sol_45 = solve_force_for_angle(det_c.dx, det_c.dy or 0.0, 0.0, 45.0, params)
    assert sol_45 is not None
    obs_c = check_trajectory_obstruction(det_c, sol_45, det_c.dx, det_c.dy or 0.0, 0.0, params)
    assert not obs_c.blocked

    # Now place a REAL solid floating stone platform (28x16, area=448) at the same arc midpoint -> MUST block!
    mm_plat = mm.copy()
    mm_plat[74:90, 131:159] = [0.38, 0.28, 0.18]
    mm_plat[74:76, 131:159] = [0.12, 0.09, 0.06]
    det_p = analyze_rois(mm_plat, sky, units_per_screen=12.0, self_team="blue", viewport_aspect=16.0 / 9.0)
    assert det_p.terrain_mask is not None
    assert int(det_p.terrain_mask[74:90, 131:159].sum()) >= 120
    obs_p = check_trajectory_obstruction(det_p, sol_45, det_p.dx or det_c.dx, det_p.dy or 0.0, 0.0, params)
    assert obs_p.blocked


def test_temporal_smoother_spatial_continuity_and_wind_shimmer_immunity():
    """Verify TemporalSmoother rejects 1-frame dot teleports & 2-frame 0<->8 wind shimmers,
    while smoothly accepting genuine sustained movement and genuine wind changes.
    """
    from tnt_calc.vision import DotCandidate

    sm = TemporalSmoother()
    s_real = DotCandidate(x=80.0, y=100.0, score=6.5, ring_ratio=0.9)
    e_real = DotCandidate(x=220.0, y=100.0, score=6.5, ring_ratio=0.9)
    e_speck = DotCandidate(x=350.0, y=98.0, score=4.5, ring_ratio=0.8)  # 130px distant background speck

    def _mk(s_dots, e_dots, w_dir=-1, w_mag=7.0):
        return FrameDetection(
            box_rect=(20.0, 40.0, 140.0, 108.0),
            box_color="yellow",
            box_width=120.0,
            box_height=68.0,
            viewport_aspect=16.0 / 9.0,
            blue_dots=list(s_dots),
            red_dots=list(e_dots),
            self_dot=s_dots[0] if s_dots else None,
            enemy_dot=e_dots[0] if e_dots else None,
            dx=abs((e_dots[0].x - s_dots[0].x) / 10.0) if (s_dots and e_dots) else None,
            dy=0.0 if (s_dots and e_dots) else None,
            facing=1 if (s_dots and e_dots) else None,
            wind_dir=w_dir,
            wind_mag=w_mag,
            wind_conf=0.72,
        )

    # 1. Establish lock at dx=14.0, wind=-7.0
    d1 = sm.update(_mk([s_real], [e_real], -1, 7.0), units_per_screen=12.0)
    assert d1.dx == pytest.approx(14.0, abs=0.1)
    assert d1.wind_dir == -1 and d1.wind_mag == pytest.approx(7.0, abs=0.05)

    # 2. 1-frame teleport to distant speck (130px away) + 2-frame 7.0 -> 7.8 shimmer flash -> MUST reject both!
    d2 = sm.update(_mk([s_real], [e_speck], -1, 7.8), units_per_screen=12.0)
    assert d2.dx == pytest.approx(14.0, abs=0.2)
    assert d2.wind_mag == pytest.approx(7.0, abs=0.05)

    d3 = sm.update(_mk([s_real], [e_real], -1, 7.8), units_per_screen=12.0)
    assert d3.dx == pytest.approx(14.0, abs=0.2)
    assert d3.wind_mag == pytest.approx(7.0, abs=0.05)

    # 3. Genuine direction reversal to +4.2 over 2 frames -> snaps cleanly
    sm.update(_mk([s_real], [e_real], +1, 4.2), units_per_screen=12.0)
    d5 = sm.update(_mk([s_real], [e_real], +1, 4.2), units_per_screen=12.0)
    assert d5.wind_dir == +1 and d5.wind_mag == pytest.approx(4.2, abs=0.05)

    # 4. Weak decoy speck (score=4.5 < 5.6) stays REJECTED even across 5 frames;
    #    genuine high-confidence relocation (e.g. teleport item, score=6.8) is accepted on frame 5!
    for _ in range(5):
        d_decoy = sm.update(_mk([s_real], [e_speck], +1, 4.2), units_per_screen=12.0)
        assert d_decoy.enemy_dot is not None and abs(d_decoy.enemy_dot.x - 220.0) < 2.0

    e_real_tp = DotCandidate(x=350.0, y=98.0, score=6.8, ring_ratio=0.92)
    for _ in range(4):
        d_mid = sm.update(_mk([s_real], [e_real_tp], +1, 4.2), units_per_screen=12.0)
        assert d_mid.enemy_dot is not None and abs(d_mid.enemy_dot.x - 220.0) < 2.0
    d8 = sm.update(_mk([s_real], [e_real_tp], +1, 4.2), units_per_screen=12.0)
    assert d8.enemy_dot is not None and abs(d8.enemy_dot.x - 350.0) < 2.0


def test_translucent_pass_over_warm_bg_all_color_zoom_guard_and_nonzero_wind_dir_guard():
    """Verify v1.9.1 fixes:
    1) Translucent glass PASS button over saturated golden-brown background is detected (and plain bg is rejected).
    2) Impossible (dir=0, mag>=0.05) wind readings are rejected by TemporalSmoother.
    3) Super-zoom box shrink (<0.85x) preserves true 1-screen scale on ANY box color (e.g. green), not just orange.
    4) Real Golden-Buddha battle_logs fixtures (10.0 left wind, 5.4 left wind, translucent PASS) replay cleanly.
    """
    from tnt_calc.vision import DotCandidate, analyze_rois, detect_pass_button

    # 1. Synthetic translucent PASS glass pill over warm golden-brown statue fingers
    bg = np.full((72, 128, 3), [0.56, 0.42, 0.20], dtype=np.float32)
    # Add warm textured vertical finger ridges
    bg[:, 20:45] *= 0.85
    bg[:, 65:95] *= 1.12
    assert detect_pass_button(bg) is False

    # Draw crisp rounded glass PASS rectangle (x=29..98, y=14..40) with bright rim & high-contrast 'PASS' strokes
    pass_img = bg.copy()
    pass_img[14:41, 29:99] = pass_img[14:41, 29:99] * 0.72 + 0.14
    pass_img[14:16, 30:98] = [0.92, 0.89, 0.82]
    pass_img[39:41, 30:98] = [0.78, 0.75, 0.68]
    pass_img[15:40, 29:31] = [0.88, 0.85, 0.78]
    pass_img[15:40, 97:99] = [0.88, 0.85, 0.78]
    # Crisp white letter strokes with dark drop-shadow inside box
    for lx in (42, 54, 66, 78):
        pass_img[22:34, lx : lx + 2] = [0.08, 0.08, 0.08]
        pass_img[21:33, lx + 2 : lx + 6] = [0.96, 0.94, 0.88]
        pass_img[22:34, lx + 6 : lx + 8] = [0.10, 0.10, 0.10]
    assert detect_pass_button(pass_img) is True

    # 2. TemporalSmoother rejects impossible (dir=0, mag=7.6) & preserves true scale on green-box zoom shrink
    sm = TemporalSmoother()
    s_d = DotCandidate(x=60.0, y=120.0, score=6.8, ring_ratio=0.9)
    e_d = DotCandidate(x=348.0, y=120.0, score=6.8, ring_ratio=0.9)
    d1 = sm.update(
        FrameDetection(
            box_rect=(20.0, 60.0, 224.0, 181.0),
            box_color="green",
            box_width=204.0,
            box_height=121.0,
            viewport_aspect=16.0 / 9.0,
            blue_dots=[e_d],
            red_dots=[s_d],
            self_dot=s_d,
            enemy_dot=e_d,
            dx=288.0 / (204.0 / 12.0),
            dy=0.0,
            facing=1,
            wind_dir=-1,
            wind_mag=7.6,
            wind_conf=0.75,
        ),
        units_per_screen=12.0,
    )
    assert d1.dx == pytest.approx(16.94, abs=0.1)
    assert d1.wind_dir == -1 and d1.wind_mag == pytest.approx(7.6, abs=0.05)

    # Next frame: green box zooms in to 156px AND wind hits impossible (dir=0, mag=7.6) -> BOTH must be rejected!
    d2 = sm.update(
        FrameDetection(
            box_rect=(40.0, 75.0, 196.0, 168.0),
            box_color="green",
            box_width=156.0,
            box_height=93.0,
            viewport_aspect=16.0 / 9.0,
            blue_dots=[e_d],
            red_dots=[s_d],
            self_dot=s_d,
            enemy_dot=e_d,
            dx=288.0 / (156.0 / 12.0),
            dy=0.0,
            facing=1,
            wind_dir=0,
            wind_mag=7.6,
            wind_conf=0.78,
        ),
        units_per_screen=12.0,
    )
    assert d2.box_width == pytest.approx(204.0, abs=0.5)
    assert d2.dx == pytest.approx(16.94, abs=0.15)
    assert d2.wind_dir == -1 and d2.wind_mag == pytest.approx(7.6, abs=0.05)

    # 3. Replay real Golden-Buddha match_20261218_201712_572_01 fixtures if present
    m2017 = (LOCAL_BATTLE_LOGS / "match_20261218_201712_572_01")
    f_10 = m2017 / "frames/raw_002_wind_change.png"
    f_54 = m2017 / "frames/raw_030_override_red.png"
    f_76 = m2017 / "frames/raw_035_wind_change.png"
    if all(p.exists() for p in (f_10, f_54, f_76)):
        import json
        from tnt_calc.match_recorder import load_raw_rois_png

        evs = [json.loads(l) for l in (m2017 / "events.jsonl").read_text(encoding="utf-8").splitlines()]

        def _load_ev(fname: str):
            ev = next(e for e in evs if e.get("raw_frame") and fname in e["raw_frame"])
            return load_raw_rois_png(m2017 / ev["raw_frame"], ev["rois"])

        mm10, wi10, pa10 = _load_ev("raw_002_wind_change.png")
        d10 = analyze_rois(mm10, wi10, self_team="blue", viewport_aspect=16.0 / 9.0, pass_rgb=pa10)
        assert d10.pass_visible is True
        assert d10.inferred_team == "red" and d10.inferred_team_tier == 2
        assert d10.wind_dir == -1 and d10.wind_mag == pytest.approx(10.0, abs=0.05)

        mm54, wi54, _ = _load_ev("raw_030_override_red.png")
        d54 = analyze_rois(mm54, wi54, self_team="red", viewport_aspect=16.0 / 9.0)
        assert d54.wind_dir == -1 and d54.wind_mag == pytest.approx(5.4, abs=0.05)

        mm76, wi76, _ = _load_ev("raw_035_wind_change.png")
        d76 = analyze_rois(mm76, wi76, self_team="red", viewport_aspect=16.0 / 9.0)
        assert d76.wind_dir == -1 and d76.wind_mag == pytest.approx(7.6, abs=0.05)

    # 4. Giant white background patch (e.g. Christmas white teddy bear head) above a red ornament
    # MUST NOT fool has_white_arrow into picking the red ornament over the true blue player dot!
    from tnt_calc.vision import infer_self_team

    mm_bear = np.full((198, 320, 3), [0.35, 0.45, 0.35], dtype=np.float32)
    # Paint giant white teddy bear head (22x20 = 440 white px) directly above red ornament at (150, 110)
    mm_bear[85:105, 138:162] = [0.98, 0.98, 0.98]
    # Real blue player dot at (200, 100) with compact 4x4 white turn arrow above it (16 px)
    mm_bear[84:88, 198:202] = [0.98, 0.98, 0.98]
    b_real = DotCandidate(x=200.0, y=100.0, score=6.4, ring_ratio=0.9)
    r_orn = DotCandidate(x=150.0, y=110.0, score=5.7, ring_ratio=0.8)
    team_b, tier_b = infer_self_team(mm_bear, (100.0, 50.0, 260.0, 150.0), "green", [b_real], [r_orn], pass_visible=True)
    assert team_b == "blue" and tier_b == 2


def test_dec19_red_orange_box_missing_enemy_pass_lock_and_wind_zero_drop_guard():
    """Verify v1.10.0 fixes:
    1. Deep red-orange viewport box (RGB=[0.98, 0.298, 0.09]) is detected cleanly.
    2. Tier-2 PASS+box team lock succeeds even when opponent dot outside the box temporarily blinks out.
    3. TemporalSmoother requires 4 zero-wind frames before dropping non-zero wind to 0.0 (shields brief banner occlusions).
    4. Replay key Dec 19 real match fixtures when present locally (9.9, 2.3, 2.7, M10/M14 bounds, M09/M07 open sky).
    """
    from tnt_calc.vision import DotCandidate, TemporalSmoother, detect_viewport_box, infer_self_team

    # 1. Deep red-orange viewport box (g = 0.298)
    mm_ro = np.full((198, 320, 3), [0.35, 0.28, 0.24], dtype=np.float32)
    ro = [0.98, 0.298, 0.09]
    mm_ro[10:12, 80:221] = ro
    mm_ro[96:98, 80:221] = ro
    mm_ro[10:98, 80:82] = ro
    mm_ro[10:98, 219:221] = ro
    rect_ro, col_ro = detect_viewport_box(mm_ro)
    assert rect_ro is not None and col_ro == "orange"
    assert 136.0 <= (rect_ro[2] - rect_ro[0]) <= 144.0

    # 2. Tier-2 PASS+box team lock when enemy dot temporarily occluded (reds_w empty)
    b_only = [DotCandidate(x=120.0, y=80.0, score=6.3, ring_ratio=0.95)]
    t_ok, tier_ok = infer_self_team(mm_ro, (50.0, 10.0, 220.0, 110.0), "green", b_only, [], pass_visible=True)
    assert t_ok == "blue" and tier_ok == 2
    # Tier-1 (PASS absent) still requires both teams visible
    t_no, tier_no = infer_self_team(mm_ro, (50.0, 10.0, 220.0, 110.0), "green", b_only, [], pass_visible=False)
    assert t_no is None and tier_no == 0

    # 3. Non-zero wind resists 2-3 frame popup zero-wind drop, switching only on 4th agreeing 0.0 frame
    sm = TemporalSmoother()

    def _wframe(wd: int, wm: float, wc: float = 0.78) -> FrameDetection:
        return FrameDetection(
            box_rect=(20.0, 20.0, 180.0, 110.0),
            box_width=160.0,
            box_height=90.0,
            wind_dir=wd,
            wind_mag=wm,
            wind_conf=wc,
        )

    d0 = sm.update(_wframe(-1, 4.9))
    assert d0.wind_dir == -1 and d0.wind_mag == pytest.approx(4.9)
    for _ in range(3):
        dz = sm.update(_wframe(0, 0.0, 0.90))
        assert dz.wind_dir == -1 and dz.wind_mag == pytest.approx(4.9)
    d4 = sm.update(_wframe(0, 0.0, 0.90))
    assert d4.wind_dir == 0 and d4.wind_mag == pytest.approx(0.0)

    # 4. Replay local Dec 19 real match frames if available
    logs = LOCAL_BATTLE_LOGS
    f_m02_99 = logs / "match_20261219_190347_789_02/frames/raw_010_wind_change.png"
    f_m08_23 = logs / "match_20261219_191053_260_08/frames/raw_016_wind_change.png"
    f_m14_27 = logs / "match_20261219_192113_232_14/frames/raw_022_wind_change.png"
    f_m09_sky = logs / "match_20261219_191317_388_09/frames/raw_003_team_change.png"
    if all(p.exists() for p in (f_m02_99, f_m08_23, f_m14_27, f_m09_sky)):
        from tnt_calc.vision import analyze_rois, recommend_tiered_shots

        def _split_raw(p: Path):
            arr = _load_rgb_float(p)
            w = arr.shape[1]
            col_sum = arr.sum(axis=(0, 2))
            cs = [x for x in range(int(w * 0.5), int(w * 0.8)) if col_sum[x] == 0 and col_sum[min(w - 1, x + 1)] == 0]
            sx = cs[0] if cs else int(w * 0.66)
            mm = arr[:, :sx, :]
            rt = arr[:, sx + 2 :, :]
            nz = np.where(rt.sum(axis=(1, 2)) > 0.01)[0]
            return mm, rt[: int(nz[-1]) + 1 if len(nz) else rt.shape[0], :, :]

        for fp, exp_d, exp_v in ((f_m02_99, -1, 9.9), (f_m08_23, 1, 2.3), (f_m14_27, 1, 2.7)):
            mm_c, wi_c = _split_raw(fp)
            dc = analyze_rois(mm_c, wi_c, 12.0, "blue", viewport_aspect=16.0 / 9.0)
            assert dc.wind_dir == exp_d and dc.wind_mag == pytest.approx(exp_v, abs=0.05)

        mm9, wi9 = _split_raw(f_m09_sky)
        d9 = analyze_rois(mm9, wi9, 12.0, "red", viewport_aspect=16.0 / 9.0)
        assert d9.dx is not None and d9.facing is not None
        we9 = (d9.wind_dir or 0) * (d9.wind_mag or 0.0) * d9.facing
        r9 = recommend_tiered_shots(d9.dx, d9.dy or 0.0, we9, 10.0, 85.0, PhysicsParams(), det=d9)
        assert len(r9) == 3 and all(not r.obstruction.blocked for r in r9)


def test_false_small_dx_royal_blue_bullet_hot_pink_crit_and_camera_anchor():
    """Verify v1.10.1 anti-false-small-dx protections:
    1. Electric royal-blue flying projectiles (H~238°) are rejected (do not impersonate blue player).
    2. Hot-pink damage popups ('超爆击' H~336°) are rejected (do not impersonate red player).
    3. Camera-box anchor promotes the real player framed inside the active viewport box ahead of distant decoys.
    """
    from tnt_calc.vision import analyze_rois

    mm = np.full((198, 320, 3), [0.22, 0.25, 0.30], dtype=np.float32)
    mm[2:4, 8:310] = 0.04
    mm[178:180, 8:310] = 0.04
    mm[2:180, 8:10] = 0.04
    mm[2:180, 308:310] = 0.04
    # Active green viewport box on right side framing real blue dot at (260, 100)
    gcol = [0.40, 0.98, 0.25]
    mm[40:42, 180:301] = gcol
    mm[130:132, 180:301] = gcol
    mm[40:132, 180:182] = gcol
    mm[40:132, 299:301] = gcol

    yy, xx = np.ogrid[:198, :320]

    def _paint_ringed(cx: int, cy: int, col):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mm[r2 <= 25] = [0.03, 0.03, 0.03]
        mm[r2 <= 10] = col

    # True players 200px apart (box_w=120 => true dx = 20.0 距!)
    _paint_ringed(60, 100, [0.95, 0.16, 0.18])    # True Red (H ~ 359°)
    _paint_ringed(260, 100, [0.16, 0.65, 0.96])   # True Sky-Blue (H ~ 203°)
    # Fake electric royal-blue bullet (H ~ 238°) right next to Red at (72, 92)
    _paint_ringed(72, 92, [0.08, 0.12, 0.98])
    # Fake hot-pink '超爆击' text blob (H ~ 334°) right next to Blue at (248, 110)
    _paint_ringed(248, 110, [0.96, 0.14, 0.50])

    sky = np.full((60, 120, 3), [0.22, 0.25, 0.30], dtype=np.float32)
    det = analyze_rois(mm, sky, units_per_screen=12.0, self_team="red", viewport_aspect=16.0 / 9.0)
    assert len(det.blue_dots) == 1 and abs(det.blue_dots[0].x - 260.0) < 3.0
    assert len(det.red_dots) == 1 and abs(det.red_dots[0].x - 60.0) < 3.0
    assert det.dx is not None and 19.3 <= det.dx <= 20.7
