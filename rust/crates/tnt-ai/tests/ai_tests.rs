//! Integration & parity tests for `tnt-ai`: power-bar & calibrator, angle dial OCR + >90°,
//! v2.17.2 skill slot classifier (46% gold border + slots 3-5 pickup isolation), online battle
//! learning & indestructible memory store, TNT flight escape, and full mock-device turn execution.

use std::collections::VecDeque;

use tnt_ai::{
    classify_skill_bar_slots, compute_minimap_fingerprint, detect_flight_skill_ready,
    detect_ultimate_ready, estimate_power_bar_state, estimate_power_bar_state_ex,
    evaluate_previous_shot, fingerprint_hamming, get_flight_physics_params, plan_ballistic_turn,
    plan_flight_escape, plan_reverse_ballistic_turn, read_angle_dial_state,
    read_enemy_hp_ratio_with_source, read_top_hud_hp_ratios, resolve_reverse_world_angle_bounds,
    AngleDialState, BallisticTurnConfig, BallisticTurnExecutor, BattleDevice, BattleMemoryStore,
    IndestructibleZone, MatchMemory, PlanOptions, PowerChargeCalibrator, ShotOutcomeSnapshot,
    BTN_FIRE, BTN_FLIGHT_SKILL, BTN_ULTIMATE_RAGE, DIAL_CENTER_XY, SKILL_SLOT_XYS,
};
use tnt_core::physics::PhysicsParams;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{DotCandidate, FrameDetection, Mask2D};

fn blank_frame(w: u32, h: u32, rgb: [u8; 3]) -> RgbFrame {
    let mut data = vec![0u8; (w * h * 3) as usize];
    for px in data.as_chunks_mut::<3>().0 {
        *px = rgb;
    }
    RgbFrame {
        width: w,
        height: h,
        data,
    }
}

fn fill_rect(f: &mut RgbFrame, x1: usize, y1: usize, x2: usize, y2: usize, rgb: [u8; 3]) {
    let w = f.width as usize;
    let h = f.height as usize;
    for y in y1.min(h)..y2.min(h) {
        for x in x1.min(w)..x2.min(w) {
            let p = (y * w + x) * 3;
            f.data[p] = rgb[0];
            f.data[p + 1] = rgb[1];
            f.data[p + 2] = rgb[2];
        }
    }
}

fn draw_synthetic_dial(
    frame: &mut RgbFrame,
    facing: &str,
    angle_deg: f64,
    sector_lo: f64,
    sector_hi: f64,
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cx = DIAL_CENTER_XY.0 * w as f64;
    let cy = DIAL_CENTER_XY.1 * h as f64;
    let r_in = 0.085 * h as f64;
    let r_out = 0.150 * h as f64;

    // Draw red sector wedge
    for y in 0..h {
        let dy = cy - y as f64;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r = dx.hypot(dy);
            if r < r_in || r > r_out {
                continue;
            }
            let mut phi = dy.atan2(dx).to_degrees();
            if phi < -90.0 {
                phi += 360.0;
            }
            let dial_ang = if facing == "right" { phi } else { 180.0 - phi };
            if dial_ang >= sector_lo && dial_ang <= sector_hi {
                let p = (y * w + x) * 3;
                frame.data[p] = 195;
                frame.data[p + 1] = 48;
                frame.data[p + 2] = 48;
            }
        }
    }

    // Draw crisp white dotted aiming ray
    let phi_rad = if facing == "right" {
        angle_deg.to_radians()
    } else {
        (180.0 - angle_deg).to_radians()
    };
    for step in 0..16 {
        let rr = (0.044 + step as f64 * 0.0068) * h as f64;
        let px = (cx + rr * phi_rad.cos()).round() as isize;
        let py = (cy - rr * phi_rad.sin()).round() as isize;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let xx = px + dx;
                let yy = py + dy;
                if xx >= 0 && (xx as usize) < w && yy >= 0 && (yy as usize) < h {
                    let p = (yy as usize * w + xx as usize) * 3;
                    frame.data[p] = 248;
                    frame.data[p + 1] = 248;
                    frame.data[p + 2] = 248;
                }
            }
        }
    }
}

fn draw_top_hud_hp(frame: &mut RgbFrame, blue_frac: f64, red_frac: f64) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let y1 = (0.0535 * h as f64).round() as usize;
    let y2 = ((0.0615 * h as f64).round() as usize).max(y1 + 4);
    for (x1f, x2f, frac) in [(0.330, 0.422, blue_frac), (0.606, 0.698, red_frac)] {
        let x1 = (x1f * w as f64).round() as usize;
        let x2 = (x2f * w as f64).round() as usize;
        fill_rect(frame, x1, y1, x2, y2, [28, 28, 36]);
        let fill_x2 = x1 + ((x2 - x1) as f64 * frac.clamp(0.0, 1.0)).round() as usize;
        fill_rect(frame, x1, y1, fill_x2, y2, [45, 210, 65]);
    }
}

fn draw_power_bar_16_9(frame: &mut RgbFrame, gold_pct: f64, crimson_pct: Option<f64>) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let ry1 = (0.920 * h as f64) as usize;
    let ry2 = (0.956 * h as f64) as usize;
    let left_anchor = (0.256 * w as f64) as usize;
    let right_anchor = (0.727 * w as f64) as usize;
    // Left cyan border & right red 100-tick
    fill_rect(frame, left_anchor, ry1, left_anchor + 2, ry2, [25, 195, 235]);
    fill_rect(frame, right_anchor, ry1, right_anchor + 2, ry2, [225, 35, 35]);
    let x1 = left_anchor + 2;
    let x2 = right_anchor - 2;
    let bw = x2 - x1;
    fill_rect(frame, x1, ry1, x2, ry2, [24, 34, 48]);
    if let Some(cp) = crimson_pct {
        let cx2 = x1 + ((bw - 1) as f64 * (cp / 100.0)).round() as usize + 1;
        fill_rect(frame, x1, ry1, cx2.min(x2), ry2, [152, 46, 46]);
    }
    if gold_pct > 0.0 {
        let gx2 = x1 + ((bw - 1) as f64 * (gold_pct / 100.0)).round() as usize + 1;
        fill_rect(frame, x1, ry1, gx2.min(x2), ry2, [248, 195, 78]);
    }
}

#[test]
fn power_bar_estimator_and_calibrator_ols_convergence() {
    let mut f = blank_frame(1280, 720, [18, 26, 38]);
    draw_power_bar_16_9(&mut f, 42.0, Some(68.5));
    let (pf, pm) = estimate_power_bar_state(&f);
    assert!((pf - 42.0).abs() <= 1.2, "power_fill={pf}");
    assert!(
        pm.is_some_and(|v| (v - 68.5).abs() <= 1.2),
        "power_mark={pm:?}"
    );

    // Calibrator adaptation + stale-mark rejection
    let mut cal = PowerChargeCalibrator::default();
    let h50 = cal.hold_ms_for_force(50.0);
    assert_eq!(h50, 2700);

    // Simulate true emulator plant: ms = 195 + 50.0 * force
    for target in [25.0, 45.0, 70.0, 88.0, 35.0, 80.0] {
        let held = cal.hold_ms_for_force(target);
        let actual = ((held as f64 - 195.0) / 50.0).clamp(5.0, 98.0);
        cal.observe_actual_force(target, held, Some(actual), None);
    }
    assert!(cal.samples >= 5);
    assert!((cal.ms_per_force - 50.0).abs() < 1.5, "slope={}", cal.ms_per_force);

    // Stale mark guard: actual == prev_force while target differed by >= 5
    let off_before = cal.offset_ms;
    let s_before = cal.samples;
    cal.observe_actual_force(60.0, 3200, Some(40.2), Some(40.0));
    assert_eq!(cal.samples, s_before);
    assert!((cal.offset_ms - off_before).abs() < 1e-9);
}

#[test]
fn skill_slots_v2_17_2_gold_46_and_slots_3_5_isolation() {
    let mut f = blank_frame(1280, 720, [24, 34, 48]);
    let w = f.width as usize;
    let h = f.height as usize;

    let draw_slot_icon = |fr: &mut RgbFrame, idx: usize, top_rgb: [u8; 3], bot_rgb: [u8; 3]| {
        let (sx, sy) = SKILL_SLOT_XYS[idx];
        let x1 = ((sx - 0.018) * w as f64) as usize;
        let x2 = ((sx + 0.018) * w as f64) as usize;
        let y1 = ((sy - 0.025) * h as f64) as usize;
        let y2 = ((sy + 0.025) * h as f64) as usize;
        let ym = (y1 + y2) / 2;
        fill_rect(fr, x1, y1, x2, ym, top_rgb);
        fill_rect(fr, x1, ym, x2, y2, bot_rgb);
        // Add crisp high-contrast stripes so edge_energy >= 16 and std >= 20
        for row in (y1 + 2..y2.saturating_sub(2)).step_by(4) {
            fill_rect(fr, x1 + 4, row, x2.saturating_sub(4), row + 1, [20, 20, 20]);
        }
    };

    // Slot 0: Upgraded 46% damage boost (crimson upper arrow + bright gold lower border/text!)
    draw_slot_icon(&mut f, 0, [235, 32, 35], [248, 205, 50]);
    // Slot 1: +2 extra shots (vivid orange-gold)
    draw_slot_icon(&mut f, 1, [248, 178, 40], [240, 155, 35]);
    // Slot 2: ×3 trident (electric cyan-blue)
    draw_slot_icon(&mut f, 2, [40, 190, 248], [35, 165, 240]);
    // Slot 3: Battlefield red-cross Medical Kit (MUST stay "other", NEVER "damage_boost"!)
    draw_slot_icon(&mut f, 3, [235, 28, 32], [235, 28, 32]);

    let slots = classify_skill_bar_slots(&f);
    assert_eq!(slots.len(), 6);
    assert_eq!(slots[0].kind, "damage_boost");
    assert!(slots[0].available);
    assert_eq!(slots[1].kind, "extra_shots");
    assert!(slots[1].available);
    assert_eq!(slots[2].kind, "trident");
    assert!(slots[2].available);
    assert_eq!(slots[3].kind, "other");
    assert_eq!(slots[4].kind, "empty");
    assert_eq!(slots[5].kind, "empty");

    // Also test Ultimate glow & Flight ready detectors
    let ux1 = (BTN_ULTIMATE_RAGE.0 * w as f64) as usize - 24;
    let uy1 = (BTN_ULTIMATE_RAGE.1 * h as f64) as usize - 24;
    fill_rect(&mut f, ux1, uy1, ux1 + 48, uy1 + 48, [252, 178, 45]);
    assert!(detect_ultimate_ready(&f).0);

    let fx1 = (BTN_FLIGHT_SKILL.0 * w as f64) as usize - 20;
    let fy1 = (BTN_FLIGHT_SKILL.1 * h as f64) as usize - 20;
    fill_rect(&mut f, fx1, fy1, fx1 + 40, fy1 + 40, [65, 215, 245]);
    assert!(detect_flight_skill_ready(&f).0);
}

#[test]
fn dial_reader_and_reverse_ballistic_planner() {
    let mut f = blank_frame(1280, 720, [22, 30, 42]);
    draw_synthetic_dial(&mut f, "right", 52.0, 32.0, 68.0);
    let dial = read_angle_dial_state(&f);
    assert_eq!(dial.facing.as_deref(), Some("right"));
    assert!(
        dial.angle_deg.is_some_and(|a| (a - 52.0).abs() <= 1.5),
        "angle={:?}",
        dial.angle_deg
    );
    assert!(
        dial.sector_min_deg.is_some_and(|lo| (lo - 32.0).abs() <= 3.0),
        "sector_min={:?}",
        dial.sector_min_deg
    );
    assert!(
        dial.sector_max_deg.is_some_and(|hi| (hi - 68.0).abs() <= 3.0),
        "sector_max={:?}",
        dial.sector_max_deg
    );

    // Test >90° reverse-facing planning (`back_facing`, sector `[86°, 118°]` -> world `[63°..87°]`)
    let rev_dial = AngleDialState {
        facing: Some("left".to_string()),
        angle_deg: Some(104.0),
        sector_min_deg: Some(86.0),
        sector_max_deg: Some(118.0),
        confidence: 1.0,
    };
    let bounds = resolve_reverse_world_angle_bounds(&rev_dial, Some(32.0)).unwrap();
    assert_eq!(bounds, (63, 87));

    let params = PhysicsParams::default();
    let rev_plan = plan_reverse_ballistic_turn(
        6.5,
        0.0,
        0.0,
        &rev_dial,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            ..Default::default()
        },
    )
    .expect("should plan reverse shot");
    assert!(rev_plan.use_reverse_facing);
    assert!(rev_plan.target_dial_deg() >= 93);
    assert_eq!(rev_plan.target_dial_deg() + rev_plan.target_angle_deg, 180);
}

#[test]
fn battle_learning_memory_store_and_flight_escape() {
    // Build synthetic terrain mask with flat floor + thick tall wall blocking direct fire
    let mut mask = Mask2D::zeros(180, 300);
    for y in 125..170 {
        for x in 10..290 {
            mask.set(y, x, true);
        }
    }
    // Tall indestructible wall right between self(80,120) and enemy(220,120)
    for y in 55..130 {
        for x in 135..155 {
            mask.set(y, x, true);
        }
    }

    let det = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([40.0, 40.0, 160.0, 108.0]),
        box_width: Some(120.0),
        box_height: Some(68.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(mask),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 80.0,
            y: 120.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 220.0,
            y: 120.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(14.0),
        dy: Some(0.0),
        facing: Some(1),
        ..Default::default()
    };

    let fp = compute_minimap_fingerprint(&det);
    assert_eq!(fp.len(), 40);
    assert_eq!(fingerprint_hamming(&fp, &fp), 0);

    // Persistence roundtrip in temp file
    let tmp_path = std::env::temp_dir().join(format!(
        "tnt_rust_test_mem_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_path);
    let store = BattleMemoryStore::new(Some(tmp_path.clone()));
    let z = IndestructibleZone {
        nx: 0.48,
        ny: 0.55,
        radius: 0.058,
        confirmations: 1,
        last_seen_ts: 1000.0,
    };
    store.record_indestructible_zone(&fp, &z);
    store.record_indestructible_zone(&fp, &z);

    let store_reloaded = BattleMemoryStore::new(Some(tmp_path.clone()));
    let zones = store_reloaded.get_confirmed_zones(&fp, 2);
    assert_eq!(zones.len(), 1);
    assert!(zones[0].confirmations >= 2);
    let _ = std::fs::remove_file(&tmp_path);

    // Evaluate previous dig shot against unchanged solid wall -> indestructible_detected
    let mut hud_frame = blank_frame(1280, 720, [20, 28, 40]);
    draw_top_hud_hp(&mut hud_frame, 1.0, 0.85);
    let top_hp = read_top_hud_hp_ratios(&hud_frame).unwrap();
    assert!((top_hp.1 - 0.85).abs() < 0.05);

    let mut mm = MatchMemory::default();
    let snap = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 35.0,
        force: 55.0,
        dx: 14.0,
        dy: 0.0,
        wind_eff: 0.0,
        facing_sign: 1,
        was_dig_shot: true,
        was_flight: false,
        was_ultimate: false,
        enemy_hp_before: Some(top_hp.1),
        self_xy_norm: Some((0.25, 0.68)),
        hit_point_norm: Some((0.48, 0.55)),
        hit_patch_solid_ratio: Some(0.90),
        map_fingerprint: fp.clone(),
        flight_expected_norm: None,
        enemy_hp_source: "top_hud".to_string(),
    };
    let ev = evaluate_previous_shot(&snap, &hud_frame, &det, "blue", &mut mm, None);
    assert_eq!(ev.outcome, "indestructible_detected");
    assert_eq!(mm.indestructible_zones.len(), 1);

    // Verify flight physics parameters are wind-immune and plan_flight_escape finds a safe landing pad
    let fp_phys = get_flight_physics_params(12.0);
    assert_eq!(fp_phys.wind_accel, 0.0);

    let attack_params = PhysicsParams::default();
    let fplan = plan_flight_escape::<fn(&FrameDetection, f64, f64, f64, i32) -> (bool, f64, Option<i32>)>(
        &det,
        0.0,
        25,
        82,
        1,
        &attack_params,
        &mm.indestructible_zones,
        None,
        5.0,
        false,
        true,
        &[],
    );
    assert!(fplan.is_some(), "should find safe flight landing pad over wall");
}

struct MockDevice {
    frames: VecDeque<RgbFrame>,
    fallback: RgbFrame,
    taps: Vec<(f64, f64)>,
    holds: Vec<(f64, f64, i32)>,
}

impl BattleDevice for MockDevice {
    fn capture_frame(&mut self) -> Option<RgbFrame> {
        Some(self.frames.pop_front().unwrap_or_else(|| self.fallback.clone()))
    }

    fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32)) {
        self.taps.push((rx, ry));
        (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
    }

    fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32)) {
        self.holds.push((rx, ry, duration_ms));
        (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
    }
}

#[test]
fn mock_executor_completes_clean_turn_and_updates_calibrator() {
    let params = PhysicsParams::default();
    let dial_init = AngleDialState {
        facing: Some("right".to_string()),
        angle_deg: Some(50.0),
        sector_min_deg: Some(30.0),
        sector_max_deg: Some(70.0),
        confidence: 1.0,
    };
    let expected_plan = plan_ballistic_turn(
        7.5,
        0.0,
        0.0,
        &dial_init,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            ..Default::default()
        },
    )
    .expect("clean shot plan");

    let mut frame_ready = blank_frame(1280, 720, [20, 30, 42]);
    draw_synthetic_dial(
        &mut frame_ready,
        "right",
        expected_plan.target_angle_deg as f64,
        30.0,
        70.0,
    );
    draw_top_hud_hp(&mut frame_ready, 1.0, 0.90);

    let mut frame_post = frame_ready.clone();
    draw_power_bar_16_9(&mut frame_post, 0.0, Some(expected_plan.target_force));

    let det = FrameDetection {
        box_rect: Some([20.0, 20.0, 140.0, 88.0]),
        box_width: Some(120.0),
        box_height: Some(68.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 60.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 135.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(7.5),
        dy: Some(0.0),
        facing: Some(1),
        wind_dir: Some(0),
        wind_mag: Some(0.0),
        ..Default::default()
    };

    let mut dev = MockDevice {
        frames: VecDeque::from([frame_post.clone()]),
        fallback: frame_post,
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let mut cal = PowerChargeCalibrator::default();
    let cfg = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: false,
        allow_slope_walk: false,
        allow_flight_escape: false,
        ..Default::default()
    };
    let mut mm = MatchMemory::default();
    let rep = {
        let mut exec = BallisticTurnExecutor::new(&mut dev, params, &mut cal, cfg);
        exec.execute_turn(frame_ready, det, "blue", Some(&mut mm))
    };

    assert!(rep.fired, "turn should fire cleanly, reason={}", rep.reason);
    assert_eq!(rep.planned_angle_deg, Some(expected_plan.target_angle_deg));
    assert!(dev.holds.iter().any(|&(x, y, _)| (x - BTN_FIRE.0).abs() < 1e-3 && (y - BTN_FIRE.1).abs() < 1e-3));
    assert_eq!(cal.samples, 1, "post-shot red mark should update calibrator");
    assert!(mm.last_shot.is_some());
}

#[test]
fn v0_2_1_regressions_ocean_foam_bar_90deg_dial_and_battle_info_hp_fallback() {
    // 1. Ocean-foam translucent crimson power bar (e.g. Match 18 bright cyan/white wave at 74..86%)
    let mut f_foam = blank_frame(1280, 720, [18, 26, 38]);
    let w = f_foam.width as usize;
    let h = f_foam.height as usize;
    let ry1 = (0.920 * h as f64) as usize;
    let ry2 = (0.956 * h as f64) as usize;
    let ym = (ry1 + ry2) / 2;
    let left_anchor = (0.256 * w as f64) as usize;
    let right_anchor = (0.727 * w as f64) as usize;
    fill_rect(&mut f_foam, left_anchor, ry1, left_anchor + 2, ry2, [25, 195, 235]);
    fill_rect(&mut f_foam, right_anchor, ry1, right_anchor + 2, ry2, [225, 35, 35]);
    let x1 = left_anchor + 2;
    let x2 = right_anchor - 2;
    let bw = x2 - x1;
    fill_rect(&mut f_foam, x1, ry1, x2, ry2, [55, 155, 165]);
    let x74 = x1 + ((bw - 1) as f64 * 0.74).round() as usize;
    let x86 = x1 + ((bw - 1) as f64 * 0.86).round() as usize;
    fill_rect(&mut f_foam, x1, ry1, x74, ym, [136, 70, 78]);
    fill_rect(&mut f_foam, x1, ym, x74, ry2, [103, 56, 70]);
    // Bright wave crest under 74..86% lifts G to 88..91 while preserving crimson delta
    fill_rect(&mut f_foam, x74, ry1, x86, ym, [139, 88, 96]);
    fill_rect(&mut f_foam, x74, ym, x86, ry2, [103, 69, 82]);

    let (_, pm_foam, anchored_foam) = estimate_power_bar_state_ex(&f_foam);
    assert!(anchored_foam);
    assert!(
        pm_foam.is_some_and(|v| (v - 86.0).abs() <= 1.2),
        "ocean foam power mark should reach ~86.0, got {pm_foam:?}"
    );

    // Unanchored victory screen with red ribbon near x=2% must report anchored=false
    let mut f_vic = blank_frame(1280, 720, [40, 30, 25]);
    fill_rect(&mut f_vic, x1, ry1, x1 + 14, ry2, [210, 35, 35]);
    let (_, _, anchored_vic) = estimate_power_bar_state_ex(&f_vic);
    assert!(!anchored_vic, "victory screen without HUD anchors must not be anchored");

    // 2. Angle dial crossing 90° (`79°..109°`) occluded by the white UP-arrow triangle at 84°..96°
    let mut f_dial = blank_frame(1280, 720, [30, 145, 165]);
    let cx = DIAL_CENTER_XY.0 * w as f64;
    let cy = DIAL_CENTER_XY.1 * h as f64;
    for y in 0..h {
        let dy = cy - y as f64;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r = dx.hypot(dy);
            if r < 0.125 * h as f64 || r > 0.165 * h as f64 {
                continue;
            }
            let phi = dy.atan2(dx).to_degrees();
            if (79.0..=109.0).contains(&phi) {
                let p = (y * w + x) * 3;
                f_dial.data[p] = 225;
                f_dial.data[p + 1] = 48;
                f_dial.data[p + 2] = 24;
            }
        }
    }
    // Paint white UP arrow triangle occluding r=0.124..0.148H across 84°..96°
    for y in 0..h {
        let dy = cy - y as f64;
        for x in 0..w {
            let dx = x as f64 - cx;
            if dy >= 0.126 * h as f64 && dy <= 0.148 * h as f64 && dx.abs() <= 0.018 * h as f64 {
                let p = (y * w + x) * 3;
                f_dial.data[p] = 236;
                f_dial.data[p + 1] = 216;
                f_dial.data[p + 2] = 210;
            }
        }
    }
    // Draw white dotted ray at 79°
    let phi_rad = 79.0f64.to_radians();
    for step in 0..15 {
        let rr = (0.044 + step as f64 * 0.007) * h as f64;
        let px = (cx + rr * phi_rad.cos()).round() as isize;
        let py = (cy - rr * phi_rad.sin()).round() as isize;
        for dyy in -1..=1 {
            for dxx in -1..=1 {
                let xx = (px + dxx) as usize;
                let yy = (py + dyy) as usize;
                let p = (yy * w + xx) * 3;
                f_dial.data[p] = 248;
                f_dial.data[p + 1] = 248;
                f_dial.data[p + 2] = 248;
            }
        }
    }
    let d90 = read_angle_dial_state(&f_dial);
    assert_eq!(d90.facing.as_deref(), Some("right"));
    assert!(
        d90.sector_min_deg.is_some_and(|lo| (lo - 79.0).abs() <= 2.5),
        "90-crossing sector_min={:?}",
        d90.sector_min_deg
    );
    assert!(
        d90.sector_max_deg.is_some_and(|hi| (hi - 109.0).abs() <= 2.5),
        "90-crossing sector_max={:?}",
        d90.sector_max_deg
    );

    // 3. Top-HUD enemy HP=0.0 falls back to live battle_info HP when enemy is still alive
    let mut f_hp = blank_frame(1280, 720, [138, 62, 35]);
    draw_top_hud_hp(&mut f_hp, 0.92, 0.0);
    // Draw cool blue-steel battle_info panel frame + blue row 0 + red row 1
    let steel = [52u8, 86, 128];
    fill_rect(&mut f_hp, (0.813 * w as f64) as usize, (0.108 * h as f64) as usize, (0.966 * w as f64) as usize, (0.124 * h as f64) as usize, steel);
    fill_rect(&mut f_hp, (0.813 * w as f64) as usize, (0.108 * h as f64) as usize, (0.822 * w as f64) as usize, (0.260 * h as f64) as usize, steel);
    fill_rect(&mut f_hp, (0.956 * w as f64) as usize, (0.108 * h as f64) as usize, (0.966 * w as f64) as usize, (0.260 * h as f64) as usize, steel);
    let ry_b = (0.1394 * h as f64).round() as usize;
    fill_rect(&mut f_hp, (0.826 * w as f64) as usize, ry_b - 9, (0.845 * w as f64) as usize, ry_b + 9, [42, 115, 205]);
    fill_rect(&mut f_hp, (0.850 * w as f64) as usize, ry_b + 6, (0.942 * w as f64) as usize, ry_b + 14, [45, 210, 65]);
    let ry_r = (0.1861 * h as f64).round() as usize;
    fill_rect(&mut f_hp, (0.826 * w as f64) as usize, ry_r - 9, (0.845 * w as f64) as usize, ry_r + 9, [195, 42, 38]);
    fill_rect(&mut f_hp, (0.850 * w as f64) as usize, ry_r + 6, (0.925 * w as f64) as usize, ry_r + 14, [45, 210, 65]);
    let (ehp, esrc) = read_enemy_hp_ratio_with_source(&f_hp, "blue");
    assert_eq!(esrc, "battle_info");
    assert!(ehp.is_some_and(|v| v > 0.25), "ehp={ehp:?}");
}
