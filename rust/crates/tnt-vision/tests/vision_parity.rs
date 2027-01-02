//! Golden parity & benchmark tests for `tnt-vision` against Python v2.17.2.

use std::path::PathBuf;
use std::time::Instant;

use serde::Deserialize;
use tnt_core::physics::PhysicsParams;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{
    analyze_rois, build_6ch_input_f32, build_terrain_and_ceiling_masks, clamp_safe_target_xy,
    classify_game_scene, detect_minimap_bounds_ex, detect_minimap_dots, detect_overhead_ceiling,
    detect_turn_countdown, detect_viewport_box, detect_wind, is_onnx_seg_available,
    load_template_rgb, match_template_ncc, predict_minimap_probs, recommend_tiered_shots,
    reset_session_for_tests, AnalyzeRoisOptions, DotCandidate, FrameDetection, Mask2D,
    MinimapTerrainCache, RgbF32, SceneClassification, SceneTracker, TemporalSmoother, SCENE_BATTLE,
    SCENE_LOADING, SCENE_LOBBY, SCENE_ROOM, WIND_DIGIT_BITMAPS,
};

#[derive(Debug, Deserialize)]
struct GoldenDot {
    x: f64,
    y: f64,
    score: f64,
    ring: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenTier {
    tier_name: String,
    angle: f64,
    force: f64,
    blocked: bool,
    ceiling_blocked: bool,
    is_dig_fallback: bool,
}

#[derive(Debug, Deserialize)]
struct GoldenMinimap {
    bounds: [usize; 4],
    bezel_quality: f64,
    box_rect: Option<[f64; 4]>,
    box_color: Option<String>,
    blue_dots: Vec<GoldenDot>,
    red_dots: Vec<GoldenDot>,
    onnx_input_ch5_mean: f64,
    onnx_input_ch5_max: f64,
    onnx_solid_mean: f64,
    onnx_solid_floor_prob: f64,
    onnx_solid_sky_prob: f64,
    onnx_ceil_mean: f64,
    onnx_ceil_roof_prob: f64,
    classic_solid_count: usize,
    onnx_solid_count: usize,
    src_classic: String,
    src_onnx: String,
}

#[derive(Debug, Deserialize)]
struct GoldenWind {
    zero: (i32, f64, f64),
    right_2_8: (i32, f64, f64),
    left_4_8: (i32, f64, f64),
}

#[derive(Debug, Deserialize)]
struct GoldenAnalyze {
    dx: f64,
    dy: f64,
    facing: i32,
    wind_dir: i32,
    wind_mag: f64,
    tiers: Vec<GoldenTier>,
}

#[derive(Debug, Deserialize)]
struct VisionGolden {
    minimap: GoldenMinimap,
    wind: GoldenWind,
    analyze_rois: GoldenAnalyze,
    ncc_hdr_my_bag: Option<[f64; 3]>,
    clamp_cases: Vec<[f64; 2]>,
    clamp_expected: Vec<[f64; 2]>,
}

fn load_golden() -> VisionGolden {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("golden")
        .join("vision_golden.json");
    let raw = std::fs::read_to_string(&path).expect("vision_golden.json missing");
    serde_json::from_str(&raw).expect("vision_golden.json invalid")
}

fn make_synthetic_minimap() -> RgbF32 {
    let mut mm = RgbF32::filled(198, 320, [0.45, 0.72, 0.90]);
    let fill_rect = |img: &mut RgbF32, y0: usize, y1: usize, x0: usize, x1: usize, rgb: [f32; 3]| {
        for y in y0..y1 {
            for x in x0..x1 {
                img.set_pixel(y, x, rgb);
            }
        }
    };
    fill_rect(&mut mm, 0, 198, 0, 8, [0.06, 0.08, 0.11]);
    fill_rect(&mut mm, 0, 198, 312, 320, [0.06, 0.08, 0.11]);
    fill_rect(&mut mm, 0, 4, 0, 320, [0.06, 0.08, 0.11]);
    fill_rect(&mut mm, 194, 198, 0, 320, [0.06, 0.08, 0.11]);

    fill_rect(&mut mm, 140, 192, 10, 310, [0.38, 0.27, 0.16]);
    fill_rect(&mut mm, 139, 142, 10, 310, [0.04, 0.04, 0.04]);

    fill_rect(&mut mm, 98, 142, 148, 172, [0.32, 0.24, 0.18]);
    fill_rect(&mut mm, 97, 100, 147, 173, [0.04, 0.04, 0.04]);
    fill_rect(&mut mm, 97, 142, 147, 150, [0.04, 0.04, 0.04]);
    fill_rect(&mut mm, 97, 142, 170, 173, [0.04, 0.04, 0.04]);

    fill_rect(&mut mm, 6, 64, 80, 240, [0.26, 0.16, 0.11]);
    fill_rect(&mut mm, 62, 66, 80, 240, [0.04, 0.04, 0.04]);
    fill_rect(&mut mm, 6, 66, 79, 82, [0.04, 0.04, 0.04]);
    fill_rect(&mut mm, 6, 66, 238, 241, [0.04, 0.04, 0.04]);

    let box_col = [0.12, 0.96, 0.22];
    fill_rect(&mut mm, 72, 74, 36, 177, box_col);
    fill_rect(&mut mm, 153, 155, 36, 177, box_col);
    fill_rect(&mut mm, 72, 155, 36, 38, box_col);
    fill_rect(&mut mm, 72, 155, 175, 177, box_col);

    let draw_dot = |img: &mut RgbF32, cx: f64, cy: f64, col: [f32; 3]| {
        for y in 0..198 {
            for x in 0..320 {
                let d = (x as f64 - cx).hypot(y as f64 - cy);
                if (3.2..=5.2).contains(&d) {
                    img.set_pixel(y, x, [0.03, 0.03, 0.03]);
                } else if d < 3.2 {
                    img.set_pixel(y, x, col);
                }
            }
        }
    };
    draw_dot(&mut mm, 74.0, 134.0, [0.16, 0.68, 0.98]);
    draw_dot(&mut mm, 248.0, 134.0, [0.96, 0.16, 0.16]);
    mm
}

fn make_synthetic_wind_roi(direction: i32, digits: &str) -> RgbF32 {
    let h = 96usize;
    let w = 220usize;
    let mut img = RgbF32::filled(h, w, [0.24, 0.50, 0.80]);
    if direction == 0 {
        return img;
    }
    let yel = [0.98f32, 0.86, 0.12];
    let ax1 = 52usize;
    let ax2 = 168usize;
    let cy = 34isize;
    for x in ax1..=ax2 {
        let half_h: isize = if direction > 0 {
            if x < 136 {
                13
            } else {
                let t = (x - 136) as f64 / (ax2 - 136).max(1) as f64;
                (21.0 * (1.0 - t)).round() as isize
            }
        } else if x > 84 {
            13
        } else {
            let t = (84 - x) as f64 / (84 - ax1).max(1) as f64;
            (21.0 * (1.0 - t)).round() as isize
        };
        if half_h >= 1 {
            for y in (cy - half_h)..=(cy + half_h) {
                img.set_pixel(y as usize, x, yel);
            }
        }
    }

    let mut cx_cursor = if direction > 0 { 72usize } else { 96usize };
    let y_top = (cy - 9) as usize;
    for ch in digits.chars() {
        if ch == '.' {
            for y in (y_top + 15)..(y_top + 18) {
                for x in cx_cursor..(cx_cursor + 3) {
                    img.set_pixel(y, x, [0.98, 0.98, 0.98]);
                }
            }
            cx_cursor += 6;
            continue;
        }
        let s = ch.to_string();
        let (_, bm) = WIND_DIGIT_BITMAPS
            .iter()
            .find(|(k, _)| *k == s)
            .expect("digit bitmap");
        let bh = bm.len();
        let bw = bm[0].len();
        for (r, line) in bm.iter().enumerate() {
            for (c, cch) in line.chars().enumerate() {
                if cch == '#' {
                    let yy = y_top + (r as f64 * 1.5).round() as usize;
                    let xx = cx_cursor + (c as f64 * 1.5).round() as usize;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            img.set_pixel(yy + dy, xx + dx, [0.98, 0.98, 0.98]);
                        }
                    }
                }
            }
        }
        cx_cursor += (bw as f64 * 1.5).round() as usize + 5;
        let _ = bh;
    }
    img
}

#[test]
fn test_minimap_box_bounds_dots_and_onnx_parity() {
    let golden = load_golden();
    let mm = make_synthetic_minimap();

    let (bnds, bezel_q) = detect_minimap_bounds_ex(&mm, None);
    assert_eq!(
        [bnds.0, bnds.1, bnds.2, bnds.3],
        golden.minimap.bounds,
        "minimap bounds mismatch"
    );
    assert!(
        (bezel_q - golden.minimap.bezel_quality).abs() < 0.02,
        "bezel quality mismatch: rust={bezel_q} py={}",
        golden.minimap.bezel_quality
    );

    let (box_rect, box_color) = detect_viewport_box(&mm, None);
    assert_eq!(box_color, golden.minimap.box_color);
    let br = box_rect.expect("viewport box must be detected");
    let gbr = golden.minimap.box_rect.unwrap();
    for k in 0..4 {
        assert!(
            (br[k] - gbr[k]).abs() < 1.0,
            "box_rect[{k}] mismatch: rust={} py={}",
            br[k],
            gbr[k]
        );
    }

    let (blues, reds) = detect_minimap_dots(&mm, br[2] - br[0], Some(bnds), None);
    assert_eq!(blues.len(), golden.minimap.blue_dots.len());
    assert_eq!(reds.len(), golden.minimap.red_dots.len());
    assert!((blues[0].x - golden.minimap.blue_dots[0].x).abs() < 0.5);
    assert!((blues[0].y - golden.minimap.blue_dots[0].y).abs() < 0.5);
    assert!((blues[0].score - golden.minimap.blue_dots[0].score).abs() < 0.25);
    assert!((blues[0].ring_ratio - golden.minimap.blue_dots[0].ring).abs() < 0.1);
    assert!((reds[0].x - golden.minimap.red_dots[0].x).abs() < 0.5);
    assert!((reds[0].y - golden.minimap.red_dots[0].y).abs() < 0.5);
    assert!((reds[0].score - golden.minimap.red_dots[0].score).abs() < 0.25);
    assert!((reds[0].ring_ratio - golden.minimap.red_dots[0].ring).abs() < 0.1);

    // 6-ch ONNX preprocessing exact parity
    let crop = mm.crop(bnds.0, bnds.1, bnds.2, bnds.3);
    let x_in = build_6ch_input_f32(&crop);
    let plane = 192 * 320;
    let ch5 = &x_in[5 * plane..6 * plane];
    let ch5_mean = ch5.iter().map(|&v| v as f64).sum::<f64>() / plane as f64;
    let ch5_max = ch5.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    assert!(
        (ch5_mean - golden.minimap.onnx_input_ch5_mean).abs() < 1e-4,
        "ch5_mean mismatch: rust={ch5_mean} py={}",
        golden.minimap.onnx_input_ch5_mean
    );
    assert!(
        (ch5_max - golden.minimap.onnx_input_ch5_max).abs() < 1e-4,
        "ch5_max mismatch: rust={ch5_max} py={}",
        golden.minimap.onnx_input_ch5_max
    );

    // Real ONNX Runtime inference via dynamic onnxruntime.dll
    reset_session_for_tests();
    assert!(
        is_onnx_seg_available(),
        "ONNX minimap model + onnxruntime.dll must load cleanly"
    );
    let (solid_p, ceil_p) = predict_minimap_probs(&mm, bnds).expect("ONNX inference failed");
    let solid_mean = solid_p.data.iter().map(|&v| v as f64).sum::<f64>() / solid_p.data.len() as f64;
    let ceil_mean = ceil_p.data.iter().map(|&v| v as f64).sum::<f64>() / ceil_p.data.len() as f64;
    assert!(
        (solid_mean - golden.minimap.onnx_solid_mean).abs() < 2e-3,
        "onnx solid_mean mismatch: rust={solid_mean} py={}",
        golden.minimap.onnx_solid_mean
    );
    assert!(
        (ceil_mean - golden.minimap.onnx_ceil_mean).abs() < 2e-3,
        "onnx ceil_mean mismatch: rust={ceil_mean} py={}",
        golden.minimap.onnx_ceil_mean
    );
    assert!(
        (solid_p.get(160, 100) as f64 - golden.minimap.onnx_solid_floor_prob).abs() < 5e-3
    );
    assert!(
        (solid_p.get(40, 40) as f64 - golden.minimap.onnx_solid_sky_prob).abs() < 5e-3
    );
    assert!(
        (ceil_p.get(30, 160) as f64 - golden.minimap.onnx_ceil_roof_prob).abs() < 5e-3
    );

    let (solid_cl, _, _, src_cl) =
        build_terrain_and_ceiling_masks(&mm, box_rect, &blues, &reds, Some(bnds), false);
    assert_eq!(src_cl, golden.minimap.src_classic);
    let cl_diff = solid_cl.count().abs_diff(golden.minimap.classic_solid_count);
    assert!(
        cl_diff < 250,
        "classic solid count mismatch: rust={} py={}",
        solid_cl.count(),
        golden.minimap.classic_solid_count
    );

    let (solid_ox, _, _, src_ox) =
        build_terrain_and_ceiling_masks(&mm, box_rect, &blues, &reds, Some(bnds), true);
    assert_eq!(src_ox, golden.minimap.src_onnx);
    let ox_diff = solid_ox.count().abs_diff(golden.minimap.onnx_solid_count);
    assert!(
        ox_diff < 300,
        "onnx solid count mismatch: rust={} py={}",
        solid_ox.count(),
        golden.minimap.onnx_solid_count
    );
}

#[test]
fn test_wind_ocr_and_full_analyze_rois_parity() {
    let golden = load_golden();
    let w0 = detect_wind(&make_synthetic_wind_roi(0, "0.0"));
    assert_eq!(w0.direction, golden.wind.zero.0);
    assert!((w0.magnitude - golden.wind.zero.1).abs() < 0.05);

    let wr_img = make_synthetic_wind_roi(1, "2.8");
    let wr = detect_wind(&wr_img);
    assert_eq!(wr.direction, golden.wind.right_2_8.0);
    assert!(
        (wr.magnitude - golden.wind.right_2_8.1).abs() < 0.05,
        "right wind mismatch: rust={} py={}",
        wr.magnitude,
        golden.wind.right_2_8.1
    );

    let wl = detect_wind(&make_synthetic_wind_roi(-1, "4.8"));
    assert_eq!(wl.direction, golden.wind.left_4_8.0);
    assert!(
        (wl.magnitude - golden.wind.left_4_8.1).abs() < 0.05,
        "left wind mismatch: rust={} py={}",
        wl.magnitude,
        golden.wind.left_4_8.1
    );

    let mm = make_synthetic_minimap();
    let det = analyze_rois(&mm, &wr_img, &AnalyzeRoisOptions::default());
    assert_eq!(det.facing, Some(golden.analyze_rois.facing));
    assert!((det.dx.unwrap() - golden.analyze_rois.dx).abs() < 0.15);
    assert!((det.dy.unwrap() - golden.analyze_rois.dy).abs() < 0.15);
    assert_eq!(det.wind_dir, Some(golden.analyze_rois.wind_dir));
    assert!((det.wind_mag.unwrap() - golden.analyze_rois.wind_mag).abs() < 0.05);

    let params = PhysicsParams::default();
    let wind_eff = det.wind_dir.unwrap() as f64 * det.wind_mag.unwrap() * det.facing.unwrap() as f64;
    let tiers = recommend_tiered_shots(
        det.dx.unwrap(),
        det.dy.unwrap(),
        wind_eff,
        20.0,
        80.0,
        &params,
        Some(&det),
        None,
        None,
    );
    assert_eq!(tiers.len(), golden.analyze_rois.tiers.len());
    for (rt, gt) in tiers.iter().zip(&golden.analyze_rois.tiers) {
        assert_eq!(rt.tier_name, gt.tier_name);
        assert!(
            (rt.solution.angle_deg - gt.angle).abs() <= 2.0,
            "tier {} angle mismatch: rust={} py={}",
            rt.tier_name,
            rt.solution.angle_deg,
            gt.angle
        );
        assert!(
            (rt.solution.force - gt.force).abs() <= 2.5,
            "tier {} force mismatch: rust={} py={}",
            rt.tier_name,
            rt.solution.force,
            gt.force
        );
        assert_eq!(rt.obstruction.blocked, gt.blocked);
        assert_eq!(rt.obstruction.ceiling_blocked, gt.ceiling_blocked);
        assert_eq!(rt.is_dig_fallback, gt.is_dig_fallback);
    }

    // Timing check & terrain cache hit verification
    let cache = MinimapTerrainCache::default();
    let t0 = Instant::now();
    let _ = analyze_rois(
        &mm,
        &wr_img,
        &AnalyzeRoisOptions {
            terrain_cache: Some(&cache),
            ..Default::default()
        },
    );
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let _ = analyze_rois(
        &mm,
        &wr_img,
        &AnalyzeRoisOptions {
            terrain_cache: Some(&cache),
            ..Default::default()
        },
    );
    let cached_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let (hits, misses) = cache.stats();
    assert_eq!((hits, misses), (1, 1));
    eprintln!("tnt-vision analyze_rois: cold_onnx={cold_ms:.2}ms cached={cached_ms:.2}ms");
}

#[test]
fn test_fft_template_ncc_and_hud_helpers() {
    let golden = load_golden();
    let hdr_tpl = load_template_rgb("assets/templates/common/hdr_my_bag.png")
        .expect("hdr_my_bag.png template must resolve");
    let mut canvas = RgbFrame::filled(1920, 1080, [24, 24, 24]);
    for ty in 0..hdr_tpl.height {
        for tx in 0..hdr_tpl.width {
            let src = ((ty * hdr_tpl.width + tx) * 3) as usize;
            let dst = (((52 + ty) * 1920 + (320 + tx)) * 3) as usize;
            canvas.data[dst..dst + 3].copy_from_slice(&hdr_tpl.data[src..src + 3]);
        }
    }
    let hit = match_template_ncc(&canvas, &hdr_tpl, Some([0.13, 0.03, 0.32, 0.12]), 1080)
        .expect("NCC hit expected");
    let ghit = golden.ncc_hdr_my_bag.expect("golden ncc expected");
    assert!((hit.0 - ghit[0]).abs() < 0.002);
    assert!((hit.1 - ghit[1]).abs() < 0.002);
    assert!((hit.2 - ghit[2]).abs() < 0.005);

    for (inp, exp) in golden.clamp_cases.iter().zip(&golden.clamp_expected) {
        let got = clamp_safe_target_xy(inp[0], inp[1]);
        assert!((got.0 - exp[0]).abs() < 1e-4 && (got.1 - exp[1]).abs() < 1e-4);
    }
}

#[test]
fn test_overhead_ceiling_and_temporal_smoother() {
    let mut tmask = Mask2D::zeros(198, 320);
    for y in 145..190 {
        for x in 20..300 {
            tmask.set(y, x, true);
        }
    }
    let mut cmask = Mask2D::zeros(198, 320);
    for y in 6..76 {
        for x in 100..220 {
            cmask.set(y, x, true);
            tmask.set(y, x, true);
        }
    }
    let det = FrameDetection {
        self_dot: Some(DotCandidate {
            x: 245.0,
            y: 140.0,
            score: 9.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 75.0,
            y: 140.0,
            score: 9.0,
            ring_ratio: 1.0,
        }),
        minimap_bounds: Some((10, 2, 310, 194)),
        terrain_mask: Some(tmask),
        ceiling_mask: Some(cmask),
        terrain_source: "onnx_hybrid".to_string(),
        terrain_scale: 1.0,
        ..Default::default()
    };
    let (has_c, bot_y, cov) = detect_overhead_ceiling(&det);
    assert!(has_c, "expected overhead ceiling detection");
    assert!(bot_y >= 70.0 && cov >= 0.50);

    // TemporalSmoother rejects 1-frame wind glitch, accepts 2 agreeing reversal frames
    let mut sm = TemporalSmoother::new();
    let make_f = |wdir: i32, wmag: f64, conf: f64| FrameDetection {
        box_rect: Some([0.0, 0.0, 120.0, 70.0]),
        box_width: Some(120.0),
        dx: Some(14.0),
        dy: Some(-0.5),
        wind_dir: Some(wdir),
        wind_mag: Some(wmag),
        wind_conf: conf,
        ..Default::default()
    };
    let d1 = sm.update(make_f(1, 2.8, 0.5), 12.0);
    assert_eq!((d1.wind_dir, d1.wind_mag), (Some(1), Some(2.8)));
    let d2 = sm.update(make_f(-1, 9.9, 0.4), 12.0);
    assert_eq!((d2.wind_dir, d2.wind_mag), (Some(1), Some(2.8)));
    let _ = sm.update(make_f(-1, 4.8, 0.5), 12.0);
    let d4 = sm.update(make_f(-1, 4.8, 0.5), 12.0);
    assert_eq!((d4.wind_dir, d4.wind_mag), (Some(-1), Some(4.8)));
}

#[test]
fn test_scene_tracker_resists_mid_match_splits_and_stale_turn_timestamps() {
    let mut tracker = SceneTracker::new();
    let battle = SceneClassification {
        scene: SCENE_BATTLE.to_string(),
        confidence: 0.92,
        battle_score: 5.5,
        battle_hits: 4,
        room_score: 0.0,
        loading_score: 0.0,
        full_screen: true,
        ..Default::default()
    };
    let lobby = SceneClassification {
        scene: SCENE_LOBBY.to_string(),
        confidence: 0.70,
        battle_score: 1.5,
        battle_hits: 1,
        full_screen: true,
        ..Default::default()
    };
    let room = SceneClassification {
        scene: SCENE_ROOM.to_string(),
        confidence: 0.90,
        room_score: 2.5,
        full_screen: true,
        ..Default::default()
    };

    // Instant entry on high-confidence battle frame
    let (sc, ib, ex) = tracker.update(&battle, 10.0);
    assert_eq!((sc.as_str(), ib, ex), (SCENE_BATTLE, true, false));

    // A 1-frame non-battle glitch even 12s after a blocking turn must NEVER exit battle!
    let (sc, ib, ex) = tracker.update(&lobby, 22.0);
    assert_eq!((sc.as_str(), ib, ex), (SCENE_BATTLE, true, false));
    // Touching battle heartbeat after a turn resets grace window cleanly
    tracker.touch_battle(22.5);
    // A 6.5s enemy Ultimate cutscene (under 9.0s grace) must NEVER split the match
    for step in 1..=6 {
        let (sc, ib, ex) = tracker.update(&lobby, 22.5 + step as f64);
        assert_eq!((sc.as_str(), ib, ex), (SCENE_BATTLE, true, false));
    }
    // Returning to battle refreshes cleanly
    let (sc, ib, ex) = tracker.update(&battle, 29.0);
    assert_eq!((sc.as_str(), ib, ex), (SCENE_BATTLE, true, false));

    // Sustained lobby past NON_BATTLE_HOLD_S (9.0s) AND >=3 consecutive non-battle frames exits
    let (_, ib1, ex1) = tracker.update(&lobby, 38.5);
    assert!(ib1 && !ex1);
    let (_, ib2, ex2) = tracker.update(&lobby, 38.9);
    assert!(ib2 && !ex2);
    let (sc3, ib3, ex3) = tracker.update(&lobby, 39.3);
    assert_eq!((sc3.as_str(), ib3, ex3), (SCENE_LOBBY, false, true));

    // Confirmed waiting room still exits rapidly in 4 frames (~1s)
    let (_, ib, _) = tracker.update(&battle, 50.0);
    assert!(ib);
    for i in 1..=3 {
        let (_, ib_r, ex_r) = tracker.update(&room, 50.0 + i as f64 * 0.3);
        assert!(ib_r && !ex_r);
    }
    let (sc_r, ib_r, ex_r) = tracker.update(&room, 51.2);
    assert_eq!((sc_r.as_str(), ib_r, ex_r), (SCENE_ROOM, false, true));

    // Confirmed post-match settlement exits immediately via force_exit_battle
    let (_, ib, _) = tracker.update(&battle, 60.0);
    assert!(ib);
    let (sc_f, ib_f, ex_f) = tracker.force_exit_battle(SCENE_LOADING);
    assert_eq!((sc_f.as_str(), ib_f, ex_f), (SCENE_LOADING, false, true));
}

#[test]
fn test_volcano_red_power_bar_wind_plume_and_countdown_plume_guard() {
    // 1. Build a 216x384 downsampled stage representing post-Turn-1 Volcano battle HUD:
    //    - Power bar has ONLY 1 full-width cyan border row + 6 red/cyan interior rows (55% red mark)
    //    - Wind ROI has a yellow arrow at y=10..52 PLUS bright yellow lava glow bleeding down to y=88
    let mut stage = RgbF32::filled(216, 384, [0.22, 0.14, 0.12]);
    let pb_x1 = (384.0 * 0.24) as usize;
    let pb_x2 = (384.0 * 0.76) as usize;
    let pb_mid = pb_x1 + ((pb_x2 - pb_x1) as f64 * 0.55) as usize;
    // Single crisp cyan top border row across the power ruler (y = 192 -> 0.889*H)
    for x in pb_x1..pb_x2 {
        stage.set_pixel(192, x, [0.15, 0.75, 0.92]);
    }
    // 6 interior power-bar rows: left 55% red charge mark, right 45% muted cyan + tick contrast
    for y in 194..200 {
        for x in pb_x1..pb_x2 {
            let tick = if x % 5 == 0 { 0.30 } else { 1.0 };
            if x < pb_mid {
                stage.set_pixel(y, x, [0.88 * tick, 0.14 * tick, 0.12 * tick]);
            } else {
                stage.set_pixel(y, x, [0.16 * tick, 0.55 * tick, 0.72 * tick]);
            }
        }
    }

    let mm = make_synthetic_minimap();
    let mut wind = make_synthetic_wind_roi(1, "2.8");
    // Inject yellow lava glow blob below the wind arrow (y=68..86) that stretches naive full bbox
    for y in 68..86 {
        for x in 140..186 {
            wind.set_pixel(y, x, [0.95, 0.82, 0.10]);
        }
    }

    let cls = classify_game_scene(&stage, Some(&mm), Some(&wind), None, None, None, None, 0.0);
    assert_eq!(cls.scene, SCENE_BATTLE, "red-filled power bar + lava wind must stay SCENE_BATTLE: {cls:?}");
    assert!(
        cls.battle_hits >= 3 && cls.battle_score >= 4.5,
        "expected strong battle confidence, got hits={} score={} cues={:?}",
        cls.battle_hits,
        cls.battle_score,
        cls.cues
    );

    // 2. Countdown detector accepts clean floating orange digit (`9`), rejects solid orange lava plume
    let mut f_digit = RgbFrame::filled(1280, 720, [40, 50, 70]);
    for y in 92..126 {
        for x in 618..658 {
            if x <= 626 || x >= 650 || y <= 100 || (108..=114).contains(&y) || y >= 119 {
                let p = (y * 1280 + x) * 3;
                f_digit.data[p] = 235;
                f_digit.data[p + 1] = 125;
                f_digit.data[p + 2] = 20;
            }
        }
    }
    let (cd_ok, frac_d, _, _) = detect_turn_countdown(&f_digit);
    assert!(
        cd_ok && (0.05..=0.25).contains(&frac_d),
        "real digit must pass: ok={cd_ok} frac={frac_d}"
    );

    // Continuous volcano lava column bleeding from bottom edge to top edge of countdown ROI
    let mut f_plume = RgbFrame::filled(1280, 720, [40, 30, 25]);
    for y in 74..148 {
        for x in 605..670 {
            let p = (y * 1280 + x) * 3;
            f_plume.data[p] = 235;
            f_plume.data[p + 1] = 120;
            f_plume.data[p + 2] = 18;
        }
    }
    let (cd_plume, frac_p, _, _) = detect_turn_countdown(&f_plume);
    assert!(!cd_plume && frac_p > 0.28, "volcano lava plume must be rejected: ok={cd_plume} frac={frac_p}");

    // 3. Urgent red countdown digit (<=3s) is also recognized as active countdown
    let mut f_red_digit = RgbFrame::filled(1280, 720, [40, 50, 70]);
    for y in 92..126 {
        for x in 620..656 {
            if y <= 98 || (107..=112).contains(&y) || y >= 120 || (y <= 112 && x >= 648) || (y >= 110 && x <= 628) {
                let p = (y * 1280 + x) * 3;
                f_red_digit.data[p] = 225;
                f_red_digit.data[p + 1] = 40;
                f_red_digit.data[p + 2] = 32;
            }
        }
    }
    let (cd_red, frac_r, _, _) = detect_turn_countdown(&f_red_digit);
    assert!(cd_red && frac_r >= 0.032, "urgent red countdown digit must be detected: ok={cd_red} frac={frac_r}");

    // 4. Wind OCR isolates saturated yellow arrow (`<- 5.5`) even over bright pastel-gold background
    let mut w_gold = make_synthetic_wind_roi(-1, "5.5");
    for y in 0..w_gold.height {
        for x in 0..w_gold.width {
            let p = w_gold.pixel(y, x);
            // Replace blue sky with Golden Clock pastel yellow (R=0.99, G=0.99, B=0.56)
            if p[2] > 0.65 && p[0] < 0.40 {
                w_gold.set_pixel(y, x, [0.99, 0.99, 0.56]);
            }
        }
    }
    let wg = detect_wind(&w_gold);
    assert_eq!(wg.direction, -1, "golden clock wind direction mismatch: {wg:?}");
    assert!(
        (wg.magnitude - 5.5).abs() <= 0.15 && wg.confidence >= 0.22,
        "golden clock wind magnitude mismatch: {wg:?}"
    );
}

#[test]
fn test_world_terrain_hud_mask_edge_clamp_visual_odometry_and_surface_profile() {
    use tnt_vision::{
        build_world_hud_occlusion_mask, estimate_world_camera_scroll_norm_x,
        extract_world_surface_profile, is_camera_clamped_at_edge, is_world_terrain_onnx_available,
        predict_world_terrain_probs, reset_world_session_for_tests, screen_norm_to_world_grid,
        should_tap_own_name_to_center, GridF32, InWorldHpBar, WORLD_MODEL_H, WORLD_MODEL_W,
    };

    // 1. Fixed HUD occlusion mask covers minimap, angle dial, skill bar & fire button, leaves center open
    let valid = build_world_hud_occlusion_mask();
    let (mx, my) = screen_norm_to_world_grid(0.12, 0.22);
    assert!(!valid.get(my as usize, mx as usize), "top-left minimap must be HUD-occluded");
    let (dx, dy) = screen_norm_to_world_grid(0.145, 0.78);
    assert!(!valid.get(dy as usize, dx as usize), "bottom-left Angle Dial must be HUD-occluded");
    let (fx, fy) = screen_norm_to_world_grid(0.88, 0.80);
    assert!(!valid.get(fy as usize, fx as usize), "bottom-right Fire button must be HUD-occluded");
    let (cx, cy) = screen_norm_to_world_grid(0.50, 0.55);
    assert!(valid.get(cy as usize, cx as usize), "center playable viewport must be visible");

    // 2. Map-edge camera clamping prevents useless own-name clicks at left/right map boundaries
    let mut det = FrameDetection {
        minimap_bounds: Some((10, 10, 310, 180)),
        box_rect: Some([12.0, 40.0, 132.0, 130.0]), // pinned against left border mx1=10!
        ..Default::default()
    };
    assert_eq!(is_camera_clamped_at_edge(&det), (true, false));

    let bar_left = InWorldHpBar {
        team: "blue".to_string(),
        body_rx: 0.14,
        body_ry: 0.58,
        bar_rx: 0.154,
        bar_ry: 0.68,
        span_ratio: 1.0,
        score: 5.0,
    };
    assert!(
        !should_tap_own_name_to_center(&det, Some(&bar_left)),
        "must NOT click own name when camera is already clamped at left map edge!"
    );
    // If camera still has panning room on the left (`bx1=90 >> mx1=10`), DO click own name
    det.box_rect = Some([90.0, 40.0, 210.0, 130.0]);
    assert!(should_tap_own_name_to_center(&det, Some(&bar_left)));
    // Missing self HP bar always triggers centering
    assert!(should_tap_own_name_to_center(&det, None));

    // 3. Visual odometry accurately tracks horizontal camera scroll (`cam_move_norm_x`)
    let mut f1 = RgbFrame::filled(640, 360, [40, 65, 100]);
    let mut f2 = RgbFrame::filled(640, 360, [40, 65, 100]);
    let shift_px: isize = -32; // world shifts left 32px -> camera panned RIGHT by +32/640 = +0.050
    for y in 180..290 {
        for x in 0..640usize {
            let pat = (((x * 17 + y * 5) % 97) as u8).saturating_add(40);
            let i1 = (y * 640 + x) * 3;
            f1.data[i1] = pat;
            f1.data[i1 + 1] = pat.saturating_sub(20);
            f1.data[i1 + 2] = 60;
            let x2 = x as isize + shift_px;
            if (0..640).contains(&x2) {
                let i2 = (y * 640 + x2 as usize) * 3;
                f2.data[i2] = pat;
                f2.data[i2 + 1] = pat.saturating_sub(20);
                f2.data[i2 + 2] = 60;
            }
        }
    }
    let (cam_dx, ncc) = estimate_world_camera_scroll_norm_x(&f1, &f2, 0.50).expect("vo must succeed");
    assert!(ncc > 0.90, "visual odometry ncc too low: {ncc}");
    assert!(
        (cam_dx - 0.050).abs() < 0.008,
        "camera scroll mismatch: got {cam_dx}, expected ~0.050"
    );

    // 4. Synthetic wide-band surface extraction: flat center, uphill slope to right (+25°), cliff drop on far left
    let mut solid = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    let mut surf = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    for x in 80..350 {
        let sy = if x < 210 {
            105.0
        } else {
            // Rise gently to the right: -0.45 grid_y per grid_x (~24 deg uphill facing right)
            (105.0 - 0.45 * (x - 210) as f64).max(40.0)
        };
        let yi = sy.round() as usize;
        for y in yi..WORLD_MODEL_H {
            solid.set(y, x, 0.95);
        }
        if yi < WORLD_MODEL_H {
            surf.set(yi, x, 0.92);
        }
    }
    let profile = extract_world_surface_profile(&solid, &surf, &valid, 0.50, 0.612, &det)
        .expect("surface profile must be extracted");
    assert!(profile.points.len() > 120, "must trace wide continuous terrain");
    // Left cliff at x=80 must stop crawl near x=80 (never fall into void x < 75!)
    let min_gx = profile.points.iter().map(|p| p.grid_x).min().unwrap();
    assert!(min_gx >= 78, "cliff guard failed: min_gx={min_gx}");
    // Right uphill ramp slope should be ~+24° facing right
    let ramp_pt = profile
        .points
        .iter()
        .find(|p| p.grid_x == 260)
        .expect("ramp point at x=260 must exist");
    assert!(
        (ramp_pt.slope_deg_right - 24.5).abs() < 3.5,
        "expected ~24.5° ramp slope, got {}",
        ramp_pt.slope_deg_right
    );

    // 5. Cross-view minimap prior projection + real `tnt_world_terrain.onnx` runtime parity check
    // With `box_rect = [90, 40, 210, 130]` (`by1=40, bh=90`), `foot_ry=0.61` projects to `mm_y ≈ 95`
    let mut mm_tmask = Mask2D::zeros(180, 320);
    for y in 95..175 {
        for x in 10..310 {
            mm_tmask.set(y, x, true);
        }
    }
    det.terrain_mask = Some(mm_tmask);
    det.terrain_scale = 1.0;
    let prior = tnt_vision::build_minimap_prior_world_grid(&det, Some((0.50, 0.61)))
        .expect("minimap prior grid must be projected");
    assert_eq!((prior.height, prior.width), (WORLD_MODEL_H, WORLD_MODEL_W));
    assert!(prior.get(15, 192) < 0.10, "upper sky must be low prior");
    assert!(prior.get(130, 192) > 0.85, "lower ground must be high prior");

    reset_world_session_for_tests();
    if is_world_terrain_onnx_available() {
        let (sp, ep) = predict_world_terrain_probs(&f1, Some(&det), Some((0.50, 0.61)))
            .expect("world 7ch ONNX inference must succeed");
        assert_eq!((sp.height, sp.width), (WORLD_MODEL_H, WORLD_MODEL_W));
        assert_eq!((ep.height, ep.width), (WORLD_MODEL_H, WORLD_MODEL_W));
        assert!(sp.data.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}

#[test]
fn test_world_flight_takeoff_clearance_rejects_near_wall_and_passes_high_arc() {
    use tnt_core::physics::PhysicsParams;
    use tnt_vision::{
        build_world_hud_occlusion_mask, check_world_flight_takeoff_clearance,
        screen_norm_to_world_grid, GridF32, WorldFlightTakeoffContext, WORLD_MODEL_H, WORLD_MODEL_W,
    };

    let valid = build_world_hud_occlusion_mask();
    let mut solid = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    // Flat ground below character shoes at foot=(0.62, 0.64) -> gx≈241, gy≈111
    for x in 40..360 {
        for y in 112..WORLD_MODEL_H {
            solid.set(y, x, 0.95);
        }
    }
    // Tall obstacle / ship-wheel spoke ONLY ~70 px (15 grid px) to the LEFT of character (`gx = 216..228`, `gy = 68..112`)
    for x in 216..=228 {
        for y in 68..112 {
            solid.set(y, x, 0.95);
        }
    }

    let ctx = WorldFlightTakeoffContext {
        solid_prob: &solid,
        valid_hud: &valid,
        foot_rx: 0.62,
        foot_ry: 0.64,
        viewport_aspect: 16.0 / 9.0,
    };
    let flight_params = PhysicsParams {
        gravity: 1.0,
        v_scale: 0.095_386,
        v_offset: 0.0,
        drag: 0.108_171,
        x_offset: 0.0,
        wind_accel: 0.0,
        units_per_screen: 12.0,
    };

    // Low/mid left takeoff (57° / 32 force) slams straight into the nearby obstacle ~70px ahead!
    let c57 = check_world_flight_takeoff_clearance(&ctx, 57.0, 32.0, -1, &flight_params);
    assert!(
        !c57.takeoff_clear,
        "57° left must be rejected by near-field wall: {c57:?}"
    );
    assert!(
        c57.blocked_dist_px_1080.is_some_and(|d| d < 180.0),
        "expected close-range block distance < 180px, got {:?}",
        c57.blocked_dist_px_1080
    );

    // Steep left takeoff (80° / 38 force) climbs cleanly OVER the nearby wall!
    let c80 = check_world_flight_takeoff_clearance(&ctx, 80.0, 38.0, -1, &flight_params);
    assert!(
        c80.takeoff_clear,
        "80° left must clear cleanly over the near wall: {c80:?}"
    );
    assert!(c80.min_clearance_grid_px >= 2.0, "expected solid clearance: {c80:?}");

    // HUD-occlusion guard: solid pixels strictly inside bottom-left Angle Dial must NOT falsely block takeoff
    let (dx, dy) = screen_norm_to_world_grid(0.145, 0.78);
    assert!(!valid.get(dy as usize, dx as usize));
}

#[test]
fn test_terrain_foundation_void_vs_grounded_shelf_and_cliff() {
    use tnt_vision::{analyze_terrain_foundation, FrameDetection, Mask2D};

    // Minimap 300x180, box_width=144 -> ppu_x = 12.0 px/unit, box_height=81 -> ppu_y = 12.0 px/unit (16:9)
    let base_det = |mask: Mask2D| FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([60.0, 30.0, 204.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(mask),
        terrain_scale: 1.0,
        ..Default::default()
    };

    // 1. Thin floating bridge over open void: slab y=96..110 (~1.17u thick), empty void y=111..170 (~4.9u drop)
    let mut m_bridge = Mask2D::zeros(180, 300);
    for x in 80..=220 {
        for y in 96..=110 {
            m_bridge.set(y, x, true);
        }
    }
    let det_bridge = base_det(m_bridge);
    let f_mid = analyze_terrain_foundation(&det_bridge, (150.0, 92.0), 12.0)
        .expect("thin bridge foundation must be analyzed");
    assert!(f_mid.true_void_to_bottom, "thin floating bridge must detect open void to bottom: {f_mid:?}");
    assert!(!f_mid.has_lower_shelf && !f_mid.grounded_to_bottom);
    assert!(
        (f_mid.floor_thickness_u - 1.25).abs() < 0.30,
        "expected ~1.25u slab thickness, got {}",
        f_mid.floor_thickness_u
    );
    assert!(f_mid.void_drop_u >= 4.0, "expected >=4.0u void drop, got {}", f_mid.void_drop_u);

    // 1b. Near the left cliff lip of the same floating bridge (x=86 -> ~0.50u from cliff at x=80)
    let f_cliff = analyze_terrain_foundation(&det_bridge, (86.0, 92.0), 12.0)
        .expect("cliff foundation must be analyzed");
    assert!(
        f_cliff.cliff_edge_dist_u <= 0.70,
        "expected tight cliff distance <=0.70u, got {}",
        f_cliff.cliff_edge_dist_u
    );
    assert_eq!(f_cliff.cliff_side, -1, "nearest cliff must be on left (-1)");

    // 2. Two-story platform with lower catch deck (y=96..108 upper, y=134..154 lower shelf)
    let mut m_shelf = Mask2D::zeros(180, 300);
    for x in 50..=250 {
        for y in 96..=108 {
            m_shelf.set(y, x, true);
        }
        for y in 134..=154 {
            m_shelf.set(y, x, true);
        }
    }
    let f_shelf = analyze_terrain_foundation(&base_det(m_shelf), (150.0, 92.0), 12.0)
        .expect("two-story foundation must be analyzed");
    assert!(
        f_shelf.has_lower_shelf && !f_shelf.true_void_to_bottom,
        "lower catch deck must suppress true_void_to_bottom: {f_shelf:?}"
    );

    // 3. Thick grounded earth straight down to minimap bottom (y=102..170)
    let mut m_ground = Mask2D::zeros(180, 300);
    for x in 10..=290 {
        for y in 102..=170 {
            m_ground.set(y, x, true);
        }
    }
    let f_ground = analyze_terrain_foundation(&base_det(m_ground), (150.0, 98.0), 12.0)
        .expect("grounded earth must be analyzed");
    assert!(
        f_ground.grounded_to_bottom && !f_ground.true_void_to_bottom,
        "grounded earth must report grounded_to_bottom=true: {f_ground:?}"
    );

    // 4. Narrow vertical shaft carved into a floating island (high walls at x<=142 and x>=158, floor y=112..126)
    let mut m_shaft = Mask2D::zeros(180, 300);
    for x in 90..=210 {
        for y in 112..=126 {
            m_shaft.set(y, x, true);
        }
    }
    for y in 80..=112 {
        for x in 126..=142 {
            m_shaft.set(y, x, true);
        }
        for x in 158..=174 {
            m_shaft.set(y, x, true);
        }
    }
    let f_shaft = analyze_terrain_foundation(&base_det(m_shaft), (150.0, 108.0), 12.0)
        .expect("narrow shaft foundation must be analyzed");
    assert!(f_shaft.in_narrow_shaft, "narrow shaft walls must be detected: {f_shaft:?}");
    assert!(f_shaft.true_void_to_bottom, "shaft over void must keep true_void_to_bottom=true");

    // 5. v3.5.1 regression: unsegmented empty mask under dot (e.g. FloatingCrates / SkyCastle)
    //    must return None instead of fabricating floor_thickness_u=0.0 + true_void_to_bottom=true!
    let m_empty = Mask2D::zeros(180, 300);
    assert!(
        analyze_terrain_foundation(&base_det(m_empty), (150.0, 90.0), 12.0).is_none(),
        "unsegmented empty air under character must return None instead of 0.00u false pit-drop!"
    );

    // 6. v3.5.1 regression: grounded floor with tiny 0.8u (10px) dark bottom margin (e.g. MushroomForest)
    //    must NOT be misclassified as open void chasm!
    let mut m_bot_rim = Mask2D::zeros(180, 300);
    for x in 10..=290 {
        for y in 130..=159 {
            // y=160..170 is a 10px (~0.83u) dark minimap bottom border
            m_bot_rim.set(y, x, true);
        }
    }
    let f_rim = analyze_terrain_foundation(&base_det(m_bot_rim), (150.0, 126.0), 12.0)
        .expect("grounded floor with small bottom rim must be analyzed");
    assert!(
        !f_rim.true_void_to_bottom && f_rim.grounded_to_bottom,
        "0.83u dark bottom margin must be treated as grounded, NOT open void: {f_rim:?}"
    );
}

#[test]
fn test_v350_map_edge_clamped_hp_bar_guard_and_unclamped_foot_anchor() {
    use tnt_vision::{
        apply_inworld_hp_fusion, is_hp_bar_edge_clamped, resolve_unclamped_self_foot_norm,
        DotCandidate, FrameDetection, InWorldHpBar,
    };

    // Reproduce real right-edge frame (e.g. Match 143):
    // minimap x=[10..290], viewport box pinned at right edge [146..290] (bw=144 -> 12 px/unit).
    // Self red dot stands at far right x=282.8 (u=0.95 -> true screen rx=0.95),
    // Enemy blue dot stands at x=160.4 (u=0.10 -> true dx = 122.4/12 = 10.2 units).
    // Game client clamps self HP bar inward to bar_rx=0.855 (body_rx=0.841) so level badge stays readable!
    let mut det = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([146.0, 20.0, 290.0, 101.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        red_dots: vec![DotCandidate {
            x: 282.8,
            y: 42.0,
            score: 11.0,
            ring_ratio: 0.95,
        }],
        blue_dots: vec![DotCandidate {
            x: 160.4,
            y: 62.0,
            score: 11.0,
            ring_ratio: 0.95,
        }],
        ..Default::default()
    };

    let iw_red_clamped = InWorldHpBar {
        team: "red".to_string(),
        body_rx: 0.841,
        body_ry: 0.240,
        bar_rx: 0.855,
        bar_ry: 0.338,
        span_ratio: 0.98,
        score: 4.1,
    };
    let iw_blue_mid = InWorldHpBar {
        team: "blue".to_string(),
        body_rx: 0.120,
        body_ry: 0.450,
        bar_rx: 0.134,
        bar_ry: 0.548,
        span_ratio: 0.96,
        score: 4.0,
    };

    assert!(
        is_hp_bar_edge_clamped(&iw_red_clamped, &det, det.red_dots.first()),
        "right-edge inward-clamped HP bar must be detected"
    );

    apply_inworld_hp_fusion(
        &mut det,
        Some(&iw_blue_mid),
        Some(&iw_red_clamped),
        "red",
        0,
        12.0,
        None,
    );
    assert_eq!(det.inworld_fusion_source, "inworld_edge_guarded");
    // Minimap true dx is (282.8 - 160.4) / 12.0 = 10.20 (NOT corrupted inward to (0.841 - 0.120)*12 = 8.65!)
    assert!(
        det.dx.is_some_and(|d| (d - 10.20).abs() < 0.25),
        "edge-clamped HP bar must NOT pull minimap dx inward! got dx={:?}",
        det.dx
    );

    // Build a 1280x720 frame with active stage [0..1] and a bright golden turn arrow at x=0.945 above self
    let mut frame = RgbFrame::filled(1280, 720, [52, 68, 92]);
    let ax = (0.945 * 1280.0) as usize;
    let ay = (0.145 * 720.0) as usize;
    for dy in 0..10 {
        let half = (10 - dy) / 2;
        for dx_i in 0..=(half * 2) {
            let x = ax.saturating_sub(half) + dx_i;
            let y = ay + dy;
            let p = (y * 1280 + x) * 3;
            frame.data[p] = 248;
            frame.data[p + 1] = 212;
            frame.data[p + 2] = 35;
        }
    }

    let (foot_rx, _) =
        resolve_unclamped_self_foot_norm(&frame, &det, Some(&iw_red_clamped))
            .expect("must resolve unclamped foot norm");
    assert!(
        foot_rx >= 0.91,
        "unclamped self foot_rx must track true right-edge character (~0.95) instead of clamped HP bar (0.841), got {foot_rx:.4}"
    );

    // Centered non-clamped bar must preserve exact bar.body_rx
    let iw_centered = InWorldHpBar {
        team: "red".to_string(),
        body_rx: 0.512,
        body_ry: 0.480,
        bar_rx: 0.526,
        bar_ry: 0.578,
        span_ratio: 1.0,
        score: 4.2,
    };
    let mut det_center = det.clone();
    det_center.box_rect = Some([70.0, 20.0, 214.0, 101.0]);
    det_center.self_dot = Some(DotCandidate {
        x: 143.7,
        y: 62.0,
        score: 11.0,
        ring_ratio: 0.95,
    });
    assert!(!is_hp_bar_edge_clamped(
        &iw_centered,
        &det_center,
        det_center.self_dot.as_ref()
    ));
    let (cfx, _) = resolve_unclamped_self_foot_norm(&frame, &det_center, Some(&iw_centered))
        .expect("centered foot norm");
    assert!((cfx - 0.512).abs() < 1e-4);
}
