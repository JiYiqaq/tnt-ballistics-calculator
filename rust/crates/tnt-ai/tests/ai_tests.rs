//! Integration & parity tests for `tnt-ai`: power-bar & calibrator, angle dial OCR + >90°,
//! v2.17.2 skill slot classifier (46% gold border + slots 3-5 pickup isolation), online battle
//! learning & indestructible memory store, TNT flight escape, and full mock-device turn execution.

use std::collections::VecDeque;

use tnt_ai::{
    classify_skill_bar_slots, compute_minimap_fingerprint, detect_flight_skill_ready,
    detect_power_bar_cap, detect_self_debuffs, detect_ultimate_ready, estimate_power_bar_state,
    estimate_power_bar_state_ex, evaluate_previous_shot,
    evaluate_tactical_attack_decision_with_buffs, fingerprint_hamming, get_flight_physics_params,
    is_forward_sector_past_vertical, plan_ballistic_turn, plan_flight_escape,
    plan_flight_escape_with_world_capped, plan_over_vertical_wind_shot,
    plan_reverse_ballistic_turn, read_angle_dial_state, read_enemy_hp_ratio_with_source,
    read_top_hud_hp_ratios, resolve_raw_sector_bounds, resolve_reverse_world_angle_bounds,
    AngleDialState, BallisticTurnConfig, BallisticTurnExecutor, BattleDevice, BattleMemoryStore,
    FlightTakeoffMode, IndestructibleZone, MatchMemory, PitDropTier, PlanOptions,
    PowerChargeCalibrator, ShotOutcomeSnapshot, WeaponCraterProfile, BTN_FACE_LEFT, BTN_FACE_RIGHT,
    BTN_FIRE, BTN_FLIGHT_SKILL, BTN_PASS_TURN, BTN_ULTIMATE_RAGE, DIAL_CENTER_XY, SKILL_SLOT_XYS,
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

    // Draw crisp white-with-black-outline center digits so >90° quadrants disambiguate identically to live game HUD
    draw_synthetic_dial_digits(frame, angle_deg.round() as i32);
}

fn draw_synthetic_dial_digits(frame: &mut RgbFrame, val: i32) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cx = (DIAL_CENTER_XY.0 * w as f64).round() as isize;
    let cy = (DIAL_CENTER_XY.1 * h as f64).round() as isize;
    let s = val.to_string();
    let digit_h = ((0.018 * h as f64).round() as isize).max(12);
    let digit_w = ((digit_h as f64 * 0.72).round() as isize).max(8);
    let gap = 3isize;
    let total_w = s.len() as isize * digit_w + (s.len() as isize - 1) * gap;
    let start_x = cx - total_w / 2;
    let top_y = cy - digit_h / 2;

    // Dark outline backing box around the center digits (matches real game's black stroke)
    fill_rect(
        frame,
        (start_x - 3).max(0) as usize,
        (top_y - 3).max(0) as usize,
        (start_x + total_w + 3).max(0) as usize,
        (top_y + digit_h + 3).max(0) as usize,
        [18, 18, 18],
    );

    let glyph = |ch: char| -> [&'static str; 12] {
        match ch {
            '0' => [
                "########", "##....##", "##....##", "##....##", "##....##", "##....##",
                "##....##", "##....##", "##....##", "##....##", "##....##", "########",
            ],
            '1' => [
                "...##...", "..###...", "..###...", "...##...", "...##...", "...##...",
                "...##...", "...##...", "...##...", "...##...", "...##...", "..####..",
            ],
            '2' => [
                "########", "##....##", "......##", "......##", "......##", "########",
                "##......", "##......", "##......", "##......", "##....##", "########",
            ],
            '3' => [
                "########", "##....##", "......##", "......##", "......##", "..######",
                "......##", "......##", "......##", "......##", "##....##", "########",
            ],
            '4' => [
                "##....##", "##....##", "##....##", "##....##", "##....##", "########",
                "########", "......##", "......##", "......##", "......##", "......##",
            ],
            '5' => [
                "######..", "##......", "##......", "##......", "##......", "########",
                ".....###", "......##", "......##", "......##", "##....##", "########",
            ],
            '6' => [
                "######..", "##......", "##......", "##......", "##......", "########",
                "##....##", "##....##", "##....##", "##....##", "##....##", "########",
            ],
            '7' => [
                "########", ".....###", ".....###", "....###.", "....###.", "....##..",
                "...##...", "...##...", "..###...", "..##....", ".###....", ".##.....",
            ],
            '8' => [
                ".######.", ".##..##.", ".##...#.", ".##..##.", ".##..##.", "########",
                "##....##", "##....##", "##....##", "##....##", "##....##", "########",
            ],
            '9' => [
                "########", "##....##", "##....##", "##....##", "##....##", "########",
                ".....###", "......##", "......##", "......##", "##....##", "########",
            ],
            _ => [
                "........", "........", "........", "........", "........", "########",
                "########", "........", "........", "........", "........", "........",
            ],
        }
    };

    for (ci, ch) in s.chars().enumerate() {
        let g = glyph(ch);
        let gx0 = start_x + ci as isize * (digit_w + gap);
        for ry in 0..digit_h {
            let tr = ((ry as f64 / digit_h as f64) * 12.0).floor().min(11.0) as usize;
            let row_b = g[tr].as_bytes();
            for rx in 0..digit_w {
                let tc = ((rx as f64 / digit_w as f64) * 8.0).floor().min(7.0) as usize;
                if row_b[tc] == b'#' {
                    let px = gx0 + rx;
                    let py = top_y + ry;
                    if px >= 0 && (px as usize) < w && py >= 0 && (py as usize) < h {
                        let p = (py as usize * w + px as usize) * 3;
                        frame.data[p] = 248;
                        frame.data[p + 1] = 248;
                        frame.data[p + 2] = 248;
                    }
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
        ..Default::default()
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
        ..Default::default()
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

#[test]
fn v3_0_1_regressions_past_90_slope_flight_ult_guard_walk_reverse_and_full_bar() {
    let params = PhysicsParams::default();

    // 1. Full 100% crimson power bar with red noise around 43% must NOT drop to 43.8%
    let mut f_full = blank_frame(1280, 720, [18, 26, 38]);
    let w = f_full.width as usize;
    let h = f_full.height as usize;
    let ry1 = (0.920 * h as f64) as usize;
    let ry2 = (0.956 * h as f64) as usize;
    let left_anchor = (0.256 * w as f64) as usize;
    let right_anchor = (0.727 * w as f64) as usize;
    fill_rect(&mut f_full, left_anchor, ry1, left_anchor + 2, ry2, [25, 195, 235]);
    fill_rect(&mut f_full, right_anchor, ry1, right_anchor + 2, ry2, [225, 35, 35]);
    let x1 = left_anchor + 2;
    let x2 = right_anchor - 2;
    // Fill entire 0..100 bar with intense crimson (even past rx_lo=0.705*w) plus a bright red 43% stripe
    fill_rect(&mut f_full, x1, ry1, x2, ry2, [175, 42, 42]);
    let x43 = x1 + ((x2 - x1) as f64 * 0.43) as usize;
    fill_rect(&mut f_full, x43, ry1, x43 + 4, ry2, [215, 28, 28]);
    let (_, pm_full, anchored_full) = estimate_power_bar_state_ex(&f_full);
    assert!(anchored_full, "100% full crimson bar must stay anchored");
    assert!(
        pm_full.is_some_and(|v| v >= 99.0),
        "100% crimson bar should read >= 99.0 instead of falling back to 43%, got {pm_full:?}"
    );

    // 2. Past-vertical steep slope sector [104°..135°]: helper checks + strong tailwind blowback
    let steep_dial = AngleDialState {
        facing: Some("left".to_string()),
        angle_deg: Some(104.0),
        sector_min_deg: Some(104.0),
        sector_max_deg: Some(135.0),
        confidence: 1.0,
    };
    assert!(is_forward_sector_past_vertical(&steep_dial, Some(31.0)));
    assert_eq!(resolve_raw_sector_bounds(&steep_dial, Some(31.0)), Some((105, 134)));

    // At 104° even 8.8 tailwind cannot physically curve 8.5 units forward -> must honestly return None
    assert!(
        plan_over_vertical_wind_shot(
            8.5,
            -2.5,
            8.8,
            &steep_dial,
            &params,
            &PlanOptions {
                facing_sign: Some(-1),
                ..Default::default()
            },
        )
        .is_none(),
        "physically unreachable 104° blowback must return None instead of fabricating a fake shot"
    );

    // At 92° under strong 9.5 tailwind, blowback curves forward cleanly onto nearby enemy (x_max ~ 1.94)
    let mild_over90_dial = AngleDialState {
        facing: Some("left".to_string()),
        angle_deg: Some(92.0),
        sector_min_deg: Some(91.0),
        sector_max_deg: Some(121.0),
        confidence: 1.0,
    };
    let wind_plan = plan_over_vertical_wind_shot(
        1.8,
        -2.0,
        9.5,
        &mild_over90_dial,
        &params,
        &PlanOptions {
            facing_sign: Some(-1),
            ..Default::default()
        },
    );
    assert!(
        wind_plan.is_some_and(|p| p.target_angle_deg >= 91 && p.tier_tag.contains("顺风回旋")),
        "strong tailwind should solve physically reachable >90° blowback shot"
    );

    // 3. Past-vertical steep slope with NO wind/walk/flight: must NOT fabricate fake 86°/98.5 or burn Ultimate/props
    let mut mask_thick = Mask2D::zeros(180, 300);
    for y in 120..170 {
        for x in 10..290 {
            mask_thick.set(y, x, true);
        }
    }
    let det_steep = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([120.0, 60.0, 260.0, 140.0]),
        box_width: Some(140.0),
        box_height: Some(80.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(mask_thick.clone()),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 200.0,
            y: 118.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 60.0,
            y: 140.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(12.0),
        dy: Some(-3.0),
        facing: Some(-1),
        wind_dir: Some(1),
        wind_mag: Some(3.1),
        wind_conf: 0.9,
        ..Default::default()
    };

    let mut f_steep = blank_frame(1280, 720, [20, 30, 42]);
    draw_synthetic_dial(&mut f_steep, "left", 104.0, 104.0, 135.0);
    draw_top_hud_hp(&mut f_steep, 1.0, 1.0);
    // Glow Ultimate button + make skill slots bright to prove guardrails block wasting them
    let ux1 = (BTN_ULTIMATE_RAGE.0 * w as f64) as usize - 24;
    let uy1 = (BTN_ULTIMATE_RAGE.1 * h as f64) as usize - 24;
    fill_rect(&mut f_steep, ux1, uy1, ux1 + 48, uy1 + 48, [252, 178, 45]);
    assert!(detect_ultimate_ready(&f_steep).0);

    let mut dev_guard = MockDevice {
        frames: VecDeque::new(),
        fallback: f_steep.clone(),
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let mut cal_guard = PowerChargeCalibrator::default();
    let cfg_guard = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: true,
        use_ultimate: true,
        allow_slope_walk: false,
        allow_flight_escape: false,
        ..Default::default()
    };
    let rep_guard = {
        let mut exec = BallisticTurnExecutor::new(&mut dev_guard, params, &mut cal_guard, cfg_guard);
        exec.execute_turn(f_steep.clone(), det_steep.clone(), "blue", None)
    };
    assert!(rep_guard.fired, "should still execute safe slope-dig turn");
    assert!(
        !rep_guard.ultimate_used,
        "must NOT burn Ultimate when dial is stuck past 90° backward!"
    );
    assert!(
        rep_guard.props_used.is_empty(),
        "must NOT waste attack props on backward slope-dig shot"
    );
    assert!(
        rep_guard.planned_angle_deg.is_some_and(|a| a >= 104),
        "must use real sector bound >=104° instead of fake 86°, got {:?}",
        rep_guard.planned_angle_deg
    );
    assert!(
        rep_guard.planned_force.is_some_and(|f| f <= 16.0),
        "thick ground should use gentle low-power slope dig (<=16 force), got {:?}",
        rep_guard.planned_force
    );

    // 4. Reverse-dial Flight Escape when sector is [104°..135°] (facing left) and safe flat pad lies to the right
    let mut mask_fly = Mask2D::zeros(180, 300);
    for y in 120..170 {
        for x in 10..290 {
            mask_fly.set(y, x, true);
        }
    }
    let mut det_fly = det_steep.clone();
    det_fly.terrain_mask = Some(mask_fly);
    det_fly.self_dot = Some(DotCandidate {
        x: 165.0,
        y: 118.0,
        score: 10.0,
        ring_ratio: 1.0,
    });
    det_fly.enemy_dot = Some(DotCandidate {
        x: 45.0,
        y: 118.0,
        score: 10.0,
        ring_ratio: 1.0,
    });
    det_fly.dx = Some(10.3);
    det_fly.dy = Some(0.0);

    let mut f_fly = f_steep.clone();
    // Light up the Flight Skill icon
    let fx1 = (BTN_FLIGHT_SKILL.0 * w as f64) as usize - 20;
    let fy1 = (BTN_FLIGHT_SKILL.1 * h as f64) as usize - 20;
    fill_rect(&mut f_fly, fx1, fy1, fx1 + 40, fy1 + 40, [65, 215, 245]);
    assert!(detect_flight_skill_ready(&f_fly).0);

    // Dynamic mock device that adjusts synthetic dial angle when ANGLE_UP/DOWN is pressed
    struct DialSimDevice {
        base_frame: RgbFrame,
        facing: String,
        angle_deg: f64,
        sector_lo: f64,
        sector_hi: f64,
        taps: Vec<(f64, f64)>,
        holds: Vec<(f64, f64, i32)>,
    }
    impl DialSimDevice {
        fn render(&self) -> RgbFrame {
            let mut f = self.base_frame.clone();
            draw_synthetic_dial(&mut f, &self.facing, self.angle_deg, self.sector_lo, self.sector_hi);
            f
        }
    }
    impl BattleDevice for DialSimDevice {
        fn capture_frame(&mut self) -> Option<RgbFrame> {
            Some(self.render())
        }
        fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32)) {
            self.taps.push((rx, ry));
            if (rx - tnt_ai::BTN_ANGLE_UP.0).abs() < 0.02 && (ry - tnt_ai::BTN_ANGLE_UP.1).abs() < 0.02 {
                self.angle_deg = (self.angle_deg + 1.0).clamp(self.sector_lo, self.sector_hi);
            } else if (rx - tnt_ai::BTN_ANGLE_DOWN.0).abs() < 0.02
                && (ry - tnt_ai::BTN_ANGLE_DOWN.1).abs() < 0.02
            {
                self.angle_deg = (self.angle_deg - 1.0).clamp(self.sector_lo, self.sector_hi);
            }
            (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
        }
        fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32)) {
            self.holds.push((rx, ry, duration_ms));
            let deg_delta = duration_ms as f64 / 55.0;
            if (rx - tnt_ai::BTN_ANGLE_UP.0).abs() < 0.02 && (ry - tnt_ai::BTN_ANGLE_UP.1).abs() < 0.02 {
                self.angle_deg = (self.angle_deg + deg_delta).clamp(self.sector_lo, self.sector_hi);
            } else if (rx - tnt_ai::BTN_ANGLE_DOWN.0).abs() < 0.02
                && (ry - tnt_ai::BTN_ANGLE_DOWN.1).abs() < 0.02
            {
                self.angle_deg = (self.angle_deg - deg_delta).clamp(self.sector_lo, self.sector_hi);
            } else if (rx - BTN_FACE_RIGHT.0).abs() < 0.02 && (ry - BTN_FACE_RIGHT.1).abs() < 0.02 {
                // Turning right on this steep slope moves sector to [4°..35°]
                self.facing = "right".to_string();
                self.sector_lo = 4.0;
                self.sector_hi = 35.0;
                self.angle_deg = 20.0;
            } else if (rx - BTN_FACE_LEFT.0).abs() < 0.02 && (ry - BTN_FACE_LEFT.1).abs() < 0.02 {
                self.facing = "left".to_string();
                self.sector_lo = 104.0;
                self.sector_hi = 135.0;
                self.angle_deg = 104.0;
            }
            (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
        }
    }

    let mut base_fly = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut base_fly, 1.0, 1.0);
    fill_rect(&mut base_fly, fx1, fy1, fx1 + 40, fy1 + 40, [65, 215, 245]);
    let mut sim_dev = DialSimDevice {
        base_frame: base_fly,
        facing: "left".to_string(),
        angle_deg: 104.0,
        sector_lo: 104.0,
        sector_hi: 135.0,
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let start_fly_frame = sim_dev.render();
    let mut cal_fly = PowerChargeCalibrator::default();
    let cfg_fly = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: false,
        allow_slope_walk: false,
        allow_flight_escape: true,
        ..Default::default()
    };
    let rep_fly = {
        let mut exec = BallisticTurnExecutor::new(&mut sim_dev, params, &mut cal_fly, cfg_fly);
        exec.execute_turn(start_fly_frame, det_fly, "blue", None)
    };
    assert!(
        rep_fly.flight_used,
        "steep >90° sector with safe flat landing pad should trigger reverse-dial Flight Escape! reason={}",
        rep_fly.reason
    );
    assert_eq!(
        rep_fly.telemetry["flight_plan"]["use_reverse_takeoff"].as_bool(),
        Some(true),
        "flight plan should use reverse >90° takeoff, telemetry={}",
        rep_fly.telemetry
    );
    let td = rep_fly.telemetry["flight_plan"]["target_dial_deg"]
        .as_i64()
        .unwrap_or(0);
    assert!(
        (104..=135).contains(&td),
        "target_dial_deg must stay inside physical [104..135] sector, got {td}"
    );
    assert!(
        sim_dev
            .taps
            .iter()
            .any(|&(x, y)| (x - BTN_FLIGHT_SKILL.0).abs() < 1e-3 && (y - BTN_FLIGHT_SKILL.1).abs() < 1e-3),
        "should tap Flight Skill button"
    );

    // 5. Slope-walk stall reversal: walking into a wall with 0 angle gain must auto-reverse direction
    let mut mask_wall = Mask2D::zeros(180, 300);
    for y in 120..170 {
        for x in 10..290 {
            mask_wall.set(y, x, true);
        }
    }
    // Draw a tall vertical tower wall immediately to the left of self(200, 118)
    for y in 75..120 {
        for x in 186..196 {
            mask_wall.set(y, x, true);
        }
    }
    let mut det_walk = det_steep.clone();
    det_walk.terrain_mask = Some(mask_wall);

    // Draw bright skill slots so maybe_reposition_on_slope stamina/slot gate passes
    let mut base_walk = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut base_walk, 1.0, 1.0);
    for (idx, &(sx, sy)) in SKILL_SLOT_XYS.iter().enumerate().take(2) {
        let sx1 = ((sx - 0.018) * w as f64) as usize;
        let sx2 = ((sx + 0.018) * w as f64) as usize;
        let sy1 = ((sy - 0.025) * h as f64) as usize;
        let sy2 = ((sy + 0.025) * h as f64) as usize;
        let rgb = if idx == 0 { [235, 32, 35] } else { [248, 178, 40] };
        fill_rect(&mut base_walk, sx1, sy1, sx2, sy2, rgb);
        for row in (sy1 + 2..sy2.saturating_sub(2)).step_by(4) {
            fill_rect(&mut base_walk, sx1 + 4, row, sx2.saturating_sub(4), row + 1, [20, 20, 20]);
        }
    }

    // Track walk directions pressed: on steep slope left=[104..135], right=[4..35];
    // walking right escapes the steep slope onto flat ground [55..85].
    struct WalkSimDevice {
        base_frame: RgbFrame,
        facing: String,
        angle_deg: f64,
        escaped: bool,
        walk_right_holds: usize,
        walk_left_holds: usize,
    }
    impl WalkSimDevice {
        fn sector(&self) -> (f64, f64) {
            if self.escaped {
                (55.0, 85.0)
            } else if self.facing == "left" {
                (104.0, 135.0)
            } else {
                (4.0, 35.0)
            }
        }
        fn render(&self) -> RgbFrame {
            let mut f = self.base_frame.clone();
            let (lo, hi) = self.sector();
            draw_synthetic_dial(&mut f, &self.facing, self.angle_deg.clamp(lo, hi), lo, hi);
            f
        }
    }
    impl BattleDevice for WalkSimDevice {
        fn capture_frame(&mut self) -> Option<RgbFrame> {
            Some(self.render())
        }
        fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32)) {
            let (lo, hi) = self.sector();
            if (rx - tnt_ai::BTN_ANGLE_UP.0).abs() < 0.02 && (ry - tnt_ai::BTN_ANGLE_UP.1).abs() < 0.02 {
                self.angle_deg = (self.angle_deg + 1.0).clamp(lo, hi);
            } else if (rx - tnt_ai::BTN_ANGLE_DOWN.0).abs() < 0.02
                && (ry - tnt_ai::BTN_ANGLE_DOWN.1).abs() < 0.02
            {
                self.angle_deg = (self.angle_deg - 1.0).clamp(lo, hi);
            }
            (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
        }
        fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32)) {
            if (rx - BTN_FACE_RIGHT.0).abs() < 0.02 && (ry - BTN_FACE_RIGHT.1).abs() < 0.02 {
                self.facing = "right".to_string();
                if duration_ms >= 180 {
                    // Walking right escapes the steep slope onto flat ground!
                    self.walk_right_holds += 1;
                    self.escaped = true;
                    self.angle_deg = 70.0;
                } else {
                    self.angle_deg = if self.escaped { 70.0 } else { 20.0 };
                }
            } else if (rx - BTN_FACE_LEFT.0).abs() < 0.02 && (ry - BTN_FACE_LEFT.1).abs() < 0.02 {
                self.facing = "left".to_string();
                if duration_ms >= 180 {
                    // Walking left hits the tower wall (stays trapped on steep slope!)
                    self.walk_left_holds += 1;
                }
                self.angle_deg = if self.escaped { 70.0 } else { 104.0 };
            } else if (rx - tnt_ai::BTN_ANGLE_UP.0).abs() < 0.02 && (ry - tnt_ai::BTN_ANGLE_UP.1).abs() < 0.02 {
                let (lo, hi) = self.sector();
                self.angle_deg = (self.angle_deg + duration_ms as f64 / 55.0).clamp(lo, hi);
            } else if (rx - tnt_ai::BTN_ANGLE_DOWN.0).abs() < 0.02 && (ry - tnt_ai::BTN_ANGLE_DOWN.1).abs() < 0.02 {
                let (lo, hi) = self.sector();
                self.angle_deg = (self.angle_deg - duration_ms as f64 / 55.0).clamp(lo, hi);
            }
            (true, ((rx * 1280.0) as i32, (ry * 720.0) as i32))
        }
    }

    let mut walk_dev = WalkSimDevice {
        base_frame: base_walk,
        facing: "left".to_string(),
        angle_deg: 104.0,
        escaped: false,
        walk_right_holds: 0,
        walk_left_holds: 0,
    };
    let start_walk_frame = walk_dev.render();
    let mut cal_walk = PowerChargeCalibrator::default();
    let cfg_walk = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: false,
        allow_slope_walk: true,
        allow_flight_escape: false,
        ..Default::default()
    };
    let rep_walk = {
        let mut exec = BallisticTurnExecutor::new(&mut walk_dev, params, &mut cal_walk, cfg_walk);
        exec.execute_turn(start_walk_frame, det_walk, "blue", None)
    };
    assert!(rep_walk.fired);
    assert!(
        walk_dev.walk_right_holds >= 1,
        "when left side is a tower wall, slope walk should pick or reverse to right! left={}, right={}",
        walk_dev.walk_left_holds,
        walk_dev.walk_right_holds
    );
    assert!(
        rep_walk.planned_angle_deg.is_some_and(|a| (55..=85).contains(&a)),
        "after escaping right onto flat ground, planned angle should lie in [55..85], got {:?}",
        rep_walk.planned_angle_deg
    );
}

#[test]
fn v3_2_0_wide_world_walk_multi_turn_full_stamina_investment_and_edge_safety() {
    use tnt_ai::{plan_world_slope_walk, WorldWalkInput};
    use tnt_vision::{WorldSurfacePoint, WorldSurfaceProfile};

    let params = PhysicsParams::default();

    // Build a flat clean minimap terrain (no ceiling/mountains) so post-walk angle sector governs reachability
    let mut mm_mask = Mask2D::zeros(180, 300);
    for y in 125..175 {
        for x in 10..290 {
            mm_mask.set(y, x, true);
        }
    }
    let det = FrameDetection {
        terrain_mask: Some(mm_mask),
        terrain_scale: 1.0,
        minimap_bounds: Some((10, 10, 290, 175)),
        box_rect: Some([80.0, 40.0, 220.0, 140.0]),
        box_width: Some(140.0),
        box_height: Some(100.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 200.0,
            y: 120.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 90.0,
            y: 120.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        dx: Some(9.4),
        dy: Some(0.0),
        facing: Some(-1),
        ..Default::default()
    };

    // Helper: build a wide WorldSurfaceProfile centered at foot_rx=0.50 (gx=192)
    let build_profile = |slope_fn: &dyn Fn(f64) -> f64| -> WorldSurfaceProfile {
        let mut pts = Vec::new();
        for gx in 60..=324usize {
            let srx = 0.03 + (gx as f64 / 384.0) * 0.94;
            let dx_n = srx - 0.50;
            let sl_r = slope_fn(dx_n);
            pts.push(WorldSurfacePoint {
                grid_x: gx,
                surface_y: 100.0,
                screen_rx: srx,
                screen_ry: 0.65,
                dx_screen_norm: dx_n,
                dy_screen_norm: 0.0,
                slope_deg_right: sl_r,
                ground_thickness_px: 12.0,
                cliff_margin_norm: (srx - 0.17).min(0.83 - srx).max(0.0),
                is_hud_occluded: false,
            });
        }
        WorldSurfaceProfile {
            foot_grid_x: 192,
            foot_surface_y: 100.0,
            foot_screen_rx: 0.50,
            foot_screen_ry: 0.65,
            foot_slope_deg_right: slope_fn(0.0),
            left_min_rx: 0.17,
            right_max_rx: 0.83,
            points: pts,
        }
    };

    // Case 1: Stuck on steep >90° slope (`[104°..135°]` facing left, cur_slope_right = -40° -> facing left uphill = +40°).
    // Close stops (|dx| < 0.10) stay steep (-40°), while walking RIGHT by +0.135 screen width (~81% stamina!)
    // reaches a flat plateau (`slope_right = 0°` -> Δθ = -40° -> sector becomes `[64°..95°]`, unlocking clean shot!).
    let prof_far_escape = build_profile(&|dx_n| if dx_n >= 0.125 { 0.0 } else { -40.0 });
    let dial_steep = AngleDialState {
        facing: Some("left".to_string()),
        angle_deg: Some(104.0),
        sector_min_deg: Some(104.0),
        sector_max_deg: Some(135.0),
        confidence: 1.0,
    };
    let opts = PlanOptions {
        det: Some(&det),
        facing_sign: Some(-1),
        known_weapon_span_deg: Some(31.0),
        ..Default::default()
    };
    let wplan1 = plan_world_slope_walk(&WorldWalkInput {
        profile: &prof_far_escape,
        det: &det,
        dial: &dial_steep,
        cur_plan: None,
        dx: 9.4,
        dy: 0.0,
        wind_eff: 0.0,
        req_facing_sign: -1,
        cur_stamina: 1.0,
        ult_ready: false,
        ult_pierces_terrain: false,
        stamina_per_norm_x: 6.0,
        observed_weapon_span_deg: Some(31.0),
        params: &params,
        opts: &opts,
    })
    .expect("must invest full stamina to reach multi-turn unobstructed plateau!");
    assert_eq!(wplan1.walk_dir, "right");
    assert!(wplan1.unlocks_clean_shot, "must unlock clean unobstructed shot");
    assert!(
        wplan1.uses_full_stamina_investment && wplan1.estimated_stamina_cost >= 0.70,
        "must willingly invest >=70% stamina for multi-turn clean vantage! cost={}",
        wplan1.estimated_stamina_cost
    );
    assert!(
        wplan1.predicted_sector_lo <= 70,
        "predicted sector must drop below 70° onto flat plateau: [{}..{}]",
        wplan1.predicted_sector_lo,
        wplan1.predicted_sector_hi
    );

    // Case 2: Already on clean comfortable flat ground `[48°..78°]` -> must stay put (None)!
    let dial_comfy = AngleDialState {
        facing: Some("left".to_string()),
        angle_deg: Some(62.0),
        sector_min_deg: Some(48.0),
        sector_max_deg: Some(78.0),
        confidence: 1.0,
    };
    let cur_clean = plan_ballistic_turn(9.4, 0.0, 0.0, &dial_comfy, &params, &opts);
    assert!(cur_clean.is_some());
    let prof_flat = build_profile(&|_| 0.0);
    let wplan_stay = plan_world_slope_walk(&WorldWalkInput {
        profile: &prof_flat,
        det: &det,
        dial: &dial_comfy,
        cur_plan: cur_clean.as_ref(),
        dx: 9.4,
        dy: 0.0,
        wind_eff: 0.0,
        req_facing_sign: -1,
        cur_stamina: 1.0,
        ult_ready: false,
        ult_pierces_terrain: false,
        stamina_per_norm_x: 6.0,
        observed_weapon_span_deg: Some(30.0),
        params: &params,
        opts: &opts,
    });
    assert!(
        wplan_stay.is_none(),
        "already unobstructed & comfortable -> must NOT waste stamina walking!"
    );

    // Case 3: Both a close stop (+0.04) and a far stop (+0.14) unlock flat unobstructed ground -> prefer closer!
    let prof_near_and_far = build_profile(&|dx_n| if dx_n >= 0.035 { 0.0 } else { -40.0 });
    let wplan_near = plan_world_slope_walk(&WorldWalkInput {
        profile: &prof_near_and_far,
        det: &det,
        dial: &dial_steep,
        cur_plan: None,
        dx: 9.4,
        dy: 0.0,
        wind_eff: 0.0,
        req_facing_sign: -1,
        cur_stamina: 1.0,
        ult_ready: false,
        ult_pierces_terrain: false,
        stamina_per_norm_x: 6.0,
        observed_weapon_span_deg: Some(31.0),
        params: &params,
        opts: &opts,
    })
    .expect("must find clean near plateau");
    assert!(
        wplan_near.target_dx_screen_norm.abs() < 0.07,
        "when near stop already unlocks clean shot, must pick closer stop to save stamina: dx={}",
        wplan_near.target_dx_screen_norm
    );
}

#[test]
fn v3_3_0_dual_scale_flight_planner_avoids_near_main_screen_wall() {
    use tnt_ai::{plan_flight_escape_with_world, FlightTakeoffMode};
    use tnt_vision::{
        build_world_hud_occlusion_mask, GridF32, WorldFlightTakeoffContext, WORLD_MODEL_H,
        WORLD_MODEL_W,
    };

    let params = PhysicsParams::default();
    // Minimap looks wide open on the left (simulating coarse minimap missing a thin nearby spoke/lip)
    let mut mm_mask = Mask2D::zeros(180, 300);
    for y in 122..172 {
        for x in 10..290 {
            mm_mask.set(y, x, true);
        }
    }
    let det = FrameDetection {
        terrain_mask: Some(mm_mask),
        terrain_scale: 1.0,
        minimap_bounds: Some((10, 10, 290, 175)),
        box_rect: Some([100.0, 40.0, 240.0, 140.0]),
        box_width: Some(140.0),
        box_height: Some(100.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 195.0,
            y: 120.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 75.0,
            y: 120.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        dx: Some(10.3),
        dy: Some(0.0),
        facing: Some(-1),
        ..Default::default()
    };

    // High-res main screen reveals a tall foreground obstacle 75 px to the LEFT of our character
    // that blocks every takeoff angle <= 66°, while >= 74° clears cleanly!
    let valid = build_world_hud_occlusion_mask();
    let mut solid = GridF32::zeros(WORLD_MODEL_H, WORLD_MODEL_W);
    for x in 20..364 {
        for y in 112..WORLD_MODEL_H {
            solid.set(y, x, 0.95);
        }
    }
    for x in 214..=226 {
        for y in 62..112 {
            solid.set(y, x, 0.95);
        }
    }
    let wctx = WorldFlightTakeoffContext {
        solid_prob: &solid,
        valid_hud: &valid,
        foot_rx: 0.62,
        foot_ry: 0.64,
        viewport_aspect: 16.0 / 9.0,
    };

    let modes = [FlightTakeoffMode {
        char_facing_sign: -1,
        flight_dir_sign: -1,
        world_angle_lo: 45,
        world_angle_hi: 84,
        use_reverse_takeoff: false,
    }];
    let eval_ok = |_d: &FrameDetection, _dx: f64, _dy: f64, _w: f64, _f: i32| (true, 30.0, Some(50));

    let fp = plan_flight_escape_with_world(
        &det,
        0.0,
        &modes,
        -1,
        &params,
        &[],
        Some(&eval_ok),
        20.0,
        false,
        true,
        false,
        &[],
        Some(&wctx),
    )
    .expect("must find high-clearance left flight over the near wall");

    assert!(fp.world_verified, "plan must carry main-screen verification flag");
    assert!(
        fp.target_angle_deg >= 72,
        "must reject <=66° wall-slam arcs and pick clear >=72° arc over near wall, got {}° ({})",
        fp.target_angle_deg,
        fp.reason
    );
}

#[test]
fn v3_4_0_pit_drop_vs_damage_boost_crater_learning_indestructible_and_void_survival() {
    use tnt_ai::{
        assess_self_void_danger, evaluate_tactical_attack_decision,
        is_floor_indestructible_at_norm, plan_flight_escape_with_world, plan_world_slope_walk,
        BattleMemoryStore, FlightTakeoffMode, MatchMemory, PitDropTier, SelfVoidDanger,
        WeaponCraterProfile, WorldWalkInput,
    };
    use tnt_vision::{TerrainFoundationAnalysis, WorldSurfacePoint, WorldSurfaceProfile};

    let params = PhysicsParams::default();

    // === A. Tactical Attack Decision Matrix: 增伤 vs +2 挖坑 ===
    let thin_void = TerrainFoundationAnalysis {
        floor_thickness_u: 1.05,
        true_void_to_bottom: true,
        has_lower_shelf: false,
        grounded_to_bottom: false,
        void_drop_u: 4.8,
        cliff_edge_dist_u: 2.5,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.78,
    };
    let med_void = TerrainFoundationAnalysis {
        floor_thickness_u: 1.75,
        ..thin_void.clone()
    };
    let cliff_void = TerrainFoundationAnalysis {
        floor_thickness_u: 2.15,
        cliff_edge_dist_u: 0.50,
        cliff_side: 1,
        ..thin_void.clone()
    };
    let lower_shelf = TerrainFoundationAnalysis {
        floor_thickness_u: 1.05,
        true_void_to_bottom: false,
        has_lower_shelf: true,
        grounded_to_bottom: false,
        void_drop_u: 1.8,
        cliff_edge_dist_u: 3.0,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.80,
    };
    let grounded = TerrainFoundationAnalysis {
        floor_thickness_u: 5.5,
        true_void_to_bottom: false,
        has_lower_shelf: false,
        grounded_to_bottom: true,
        void_drop_u: 0.0,
        cliff_edge_dist_u: 4.0,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.95,
    };

    let balanced = WeaponCraterProfile::resolve_for_mode("balanced", &WeaponCraterProfile::default());
    let light_dps = WeaponCraterProfile::resolve_for_mode("light_dps", &WeaponCraterProfile::default());

    // A1. Thin void floor + balanced weapon + healthy enemy -> 1-turn instant drop-kill (+2+增伤) + high-lob drill
    let dec_thin = evaluate_tactical_attack_decision(
        Some(&thin_void),
        false,
        &balanced,
        Some(0.85),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_thin.pit_tier, PitDropTier::InstantKill1Turn);
    assert_eq!(dec_thin.prop_queue[0], "extra_shots");
    assert_eq!(dec_thin.prop_queue[1], "damage_boost");
    assert!(dec_thin.prefer_high_lob_drill && dec_thin.is_pit_drop_attempt);

    // A2. Medium-thin void floor + balanced weapon -> 1-turn instant drop-kill (+2+2)
    let dec_med = evaluate_tactical_attack_decision(
        Some(&med_void),
        false,
        &balanced,
        Some(0.85),
        8.0,
        70,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_med.pit_tier, PitDropTier::InstantKill1Turn);
    assert_eq!(dec_med.prop_queue[0], "extra_shots");
    assert_eq!(dec_med.prop_queue[1], "extra_shots");

    // A3. Void cliff edge -> +2+×3 wide shave drop-kill
    let dec_cliff = evaluate_tactical_attack_decision(
        Some(&cliff_void),
        false,
        &balanced,
        Some(0.90),
        7.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_cliff.pit_tier, PitDropTier::InstantKill1Turn);
    assert_eq!(dec_cliff.prop_queue[0], "extra_shots");
    assert_eq!(dec_cliff.prop_queue[1], "trident");

    // A4. Same thin void floor + shallow light_dps weapon (can't dig through!) -> 双增伤!
    let dec_light = evaluate_tactical_attack_decision(
        Some(&thin_void),
        false,
        &light_dps,
        Some(0.90),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_light.pit_tier, PitDropTier::NotFeasible);
    assert_eq!(dec_light.prop_queue, vec!["damage_boost", "damage_boost"]);

    // A5. Indestructible enemy floor -> NEVER waste +2 digging; force 双增伤!
    let dec_indestr = evaluate_tactical_attack_decision(
        Some(&thin_void),
        true,
        &balanced,
        Some(0.95),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_indestr.pit_tier, PitDropTier::NotFeasible);
    assert_eq!(dec_indestr.prop_queue, vec!["damage_boost", "damage_boost"]);

    // A6. Low-HP enemy (<=30%) on thin void floor -> direct 双增伤 kill is safer!
    let dec_lowhp = evaluate_tactical_attack_decision(
        Some(&thin_void),
        false,
        &balanced,
        Some(0.24),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_lowhp.pit_tier, PitDropTier::NotFeasible);
    assert_eq!(dec_lowhp.prop_queue, vec!["damage_boost", "damage_boost"]);

    // A7. Lower catch shelf or grounded earth -> 双增伤!
    let dec_shelf = evaluate_tactical_attack_decision(
        Some(&lower_shelf),
        false,
        &balanced,
        Some(0.90),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_shelf.pit_tier, PitDropTier::NotFeasible);
    assert_eq!(dec_shelf.prop_queue, vec!["damage_boost", "damage_boost"]);

    let dec_ground = evaluate_tactical_attack_decision(
        Some(&grounded),
        false,
        &balanced,
        Some(0.90),
        8.0,
        68,
        false,
        0.0,
        0.9,
        false,
    );
    assert_eq!(dec_ground.pit_tier, PitDropTier::NotFeasible);
    assert_eq!(dec_ground.prop_queue, vec!["damage_boost", "damage_boost"]);

    // === B. High-Lob Vertical Drill Angle Preference in `plan_ballistic_turn` ===
    let wide_dial = AngleDialState {
        facing: Some("right".to_string()),
        angle_deg: Some(50.0),
        sector_min_deg: Some(38.0),
        sector_max_deg: Some(78.0),
        confidence: 1.0,
    };
    let p_normal = plan_ballistic_turn(
        8.0,
        0.0,
        0.0,
        &wide_dial,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            prefer_high_lob_drill: false,
            ..Default::default()
        },
    )
    .expect("normal plan");
    let p_drill = plan_ballistic_turn(
        8.0,
        0.0,
        0.0,
        &wide_dial,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            prefer_high_lob_drill: true,
            ..Default::default()
        },
    )
    .expect("pit-drill plan");
    assert!(
        p_drill.target_angle_deg >= 65 && p_drill.target_angle_deg > p_normal.target_angle_deg,
        "pit-drop mode must bias toward steeper vertical drill angle! normal={}°, drill={}°",
        p_normal.target_angle_deg,
        p_drill.target_angle_deg
    );

    // === C. Online Weapon Crater Learning, Fast Swap Adaptation & Indestructible-Floor Detection ===
    let mut prof = WeaponCraterProfile::default();
    // Observe 3 heavy-dig shots (5 shells carving 3.3u deep x 2.1u wide)
    for _ in 0..3 {
        prof.observe_crater(3.30, 2.10, 5);
    }
    assert!(
        prof.depth_per_shell_u >= 0.95 && prof.shape_tag() == "深大坑重挖",
        "heavy dig weapon should learn deep crater profile: {prof:?}"
    );
    // User swaps to a shallow light_dps weapon (5 shells carving only 0.72u deep) -> fast adaptation on 2nd shot!
    prof.observe_crater(0.72, 0.70, 5);
    prof.observe_crater(0.72, 0.70, 5);
    assert!(
        prof.depth_per_shell_u < 0.55,
        "fast weapon-swap recalibration must quickly lower crater depth: {prof:?}"
    );

    // Online crater measurement + indestructible-floor detection via `evaluate_previous_shot`
    let tmp_store_path = std::env::temp_dir().join(format!(
        "tnt_v340_mem_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_store_path);
    let store = BattleMemoryStore::new(Some(tmp_store_path.clone()));

    // Build a thin bridge minimap mask (x=60..240, y=96..114)
    let mut m_before = Mask2D::zeros(180, 300);
    for x in 60..=240 {
        for y in 96..=114 {
            m_before.set(y, x, true);
        }
    }
    // Case C1: Enemy hit AND real crater carved at enemy x=210, y=96..112 (14x18 px carved!)
    let mut m_carved = m_before.clone();
    for x in 202..=218 {
        for y in 96..=111 {
            m_carved.set(y, x, false);
        }
    }
    let det_carved = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([60.0, 30.0, 204.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(m_carved),
        terrain_scale: 1.0,
        ..Default::default()
    };
    let mut f_hp_after = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut f_hp_after, 0.90, 0.55);

    let e_nx = (210.0 - 10.0) / 280.0;
    let e_ny = (92.0 - 10.0) / 160.0;
    let snap_carved = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 72.0,
        force: 64.0,
        facing_sign: 1,
        dx: 8.0,
        dy: 0.0,
        wind_eff: 0.0,
        enemy_hp_before: Some(0.95),
        enemy_xy_norm: Some((e_nx, e_ny)),
        was_pit_drop_shot: true,
        shells_fired: 5,
        enemy_floor_solid_before: Some(0.85),
        units_per_screen: 12.0,
        pre_terrain_mask: Some(m_before.clone()),
        pre_minimap_bounds: Some((10, 10, 290, 170)),
        pre_terrain_scale: 1.0,
        ..Default::default()
    };
    let mut mmem = MatchMemory::default();
    let res_carved = evaluate_previous_shot(
        &snap_carved,
        &f_hp_after,
        &det_carved,
        "blue",
        &mut mmem,
        Some(&store),
    );
    assert_eq!(res_carved.outcome, "hit");
    assert!(
        store.get_weapon_crater_profile().observations >= 1,
        "real crater diff must update BattleMemoryStore weapon_crater!"
    );
    // Verify persistence roundtrip to disk
    let store_reloaded = BattleMemoryStore::new(Some(tmp_store_path.clone()));
    assert_eq!(
        store_reloaded.get_weapon_crater_profile().observations,
        store.get_weapon_crater_profile().observations
    );

    // Case C2: Pit-drop shot HIT enemy (hp dropped!) yet terrain under enemy is 100% INTACT (indestructible bridge!)
    let det_intact = FrameDetection {
        terrain_mask: Some(m_before.clone()),
        ..det_carved.clone()
    };
    let res_indestr = evaluate_previous_shot(
        &snap_carved,
        &f_hp_after,
        &det_intact,
        "blue",
        &mut mmem,
        Some(&store),
    );
    assert!(
        res_indestr.new_zone.is_some(),
        "zero terrain erosion after 5-shell pit-drop hit MUST mark IndestructibleZone! res={res_indestr:?}"
    );
    assert!(
        is_floor_indestructible_at_norm(Some((e_nx, e_ny)), &mmem.indestructible_zones),
        "newly marked indestructible floor must be recognized on next turn"
    );
    let _ = std::fs::remove_file(&tmp_store_path);

    // === D. Self Void-Fall Survival: Walk Evacuation & Flight Thick-Pad Selection ===
    // Minimap: x=50..135 is a razor-thin floating crust (y=102..111, ~0.75u thick over open void!);
    // x=136..270 is thick grounded earth straight down to y=170!
    // Self starts at x=122 (on the razor-thin void crust!), enemy at x=220.
    let mut m_surv = Mask2D::zeros(180, 300);
    for x in 50..=135 {
        for y in 102..=111 {
            m_surv.set(y, x, true);
        }
    }
    for x in 136..=270 {
        for y in 102..=170 {
            m_surv.set(y, x, true);
        }
    }
    let det_surv = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([50.0, 30.0, 194.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(m_surv.clone()),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 122.0,
            y: 99.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 220.0,
            y: 99.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        dx: Some(8.2),
        dy: Some(0.0),
        facing: Some(1),
        ..Default::default()
    };

    let sf_cur = tnt_vision::analyze_terrain_foundation(&det_surv, (122.0, 99.0), 12.0);
    let (danger_cur, _) = assess_self_void_danger(&det_surv, sf_cur.as_ref(), &[], Some(4.0), Some(0.08));
    assert_eq!(danger_cur, SelfVoidDanger::Critical, "razor-thin void crust must trigger Critical self danger");

    // Build flat main-screen surface profile: left half thin (4px), right half (+0.08..+0.25) thick (20px)
    let mut surv_pts = Vec::new();
    for gx in 80..=304usize {
        let srx = 0.03 + (gx as f64 / 384.0) * 0.94;
        let dx_n = srx - 0.50;
        let thick_px = if dx_n >= 0.11 { 20.0 } else { 4.0 };
        surv_pts.push(WorldSurfacePoint {
            grid_x: gx,
            surface_y: 100.0,
            screen_rx: srx,
            screen_ry: 0.65,
            dx_screen_norm: dx_n,
            dy_screen_norm: 0.0,
            slope_deg_right: 0.0,
            ground_thickness_px: thick_px,
            cliff_margin_norm: (srx - 0.22).min(0.78 - srx).max(0.0),
            is_hud_occluded: false,
        });
    }
    let prof_surv = WorldSurfaceProfile {
        foot_grid_x: 192,
        foot_surface_y: 100.0,
        foot_screen_rx: 0.50,
        foot_screen_ry: 0.65,
        foot_slope_deg_right: 0.0,
        left_min_rx: 0.22,
        right_max_rx: 0.78,
        points: surv_pts,
    };
    let dial_ok = AngleDialState {
        facing: Some("right".to_string()),
        angle_deg: Some(60.0),
        sector_min_deg: Some(45.0),
        sector_max_deg: Some(75.0),
        confidence: 1.0,
    };
    let opts_surv = PlanOptions {
        det: Some(&det_surv),
        facing_sign: Some(1),
        known_weapon_span_deg: Some(30.0),
        ..Default::default()
    };
    let cur_clean = plan_ballistic_turn(8.2, 0.0, 0.0, &dial_ok, &params, &opts_surv);
    assert!(cur_clean.is_some(), "current attack IS completely unobstructed!");

    // Even though current attack is unobstructed, Critical void danger MUST make walk planner evacuate RIGHT onto thick earth!
    let w_escape = plan_world_slope_walk(&WorldWalkInput {
        profile: &prof_surv,
        det: &det_surv,
        dial: &dial_ok,
        cur_plan: cur_clean.as_ref(),
        dx: 8.2,
        dy: 0.0,
        wind_eff: 0.0,
        req_facing_sign: 1,
        cur_stamina: 1.0,
        ult_ready: false,
        ult_pierces_terrain: false,
        stamina_per_norm_x: 6.0,
        observed_weapon_span_deg: Some(30.0),
        params: &params,
        opts: &opts_surv,
    })
    .expect("Critical void danger MUST evacuate thin crust even when attack is unobstructed!");
    assert_eq!(w_escape.walk_dir, "right", "must walk right onto thick grounded refuge!");
    assert!(
        w_escape.reason.contains("被坑"),
        "walk reason should highlight void evacuation: {}",
        w_escape.reason
    );

    // D2. Flight escape pad selection: self stuck in thin void center (x=150);
    // LEFT side (x=40..120) is a razor-thin void trap (0.75u thick), RIGHT side (x=185..270) is thick grounded earth!
    let mut m_fly_pad = Mask2D::zeros(180, 300);
    // Left razor-thin trap
    for x in 40..=120 {
        for y in 118..=127 {
            m_fly_pad.set(y, x, true);
        }
    }
    // Center island where self stands
    for x in 140..=160 {
        for y in 118..=127 {
            m_fly_pad.set(y, x, true);
        }
    }
    // Right thick grounded safe fortress
    for x in 185..=270 {
        for y in 118..=170 {
            m_fly_pad.set(y, x, true);
        }
    }
    let det_fly_pad = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([80.0, 30.0, 224.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(m_fly_pad),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 150.0,
            y: 115.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 245.0,
            y: 115.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        dx: Some(7.9),
        dy: Some(0.0),
        facing: Some(1),
        ..Default::default()
    };
    let modes_both = [
        FlightTakeoffMode {
            char_facing_sign: -1,
            flight_dir_sign: -1,
            world_angle_lo: 50,
            world_angle_hi: 80,
            use_reverse_takeoff: false,
        },
        FlightTakeoffMode {
            char_facing_sign: 1,
            flight_dir_sign: 1,
            world_angle_lo: 50,
            world_angle_hi: 80,
            use_reverse_takeoff: false,
        },
    ];
    let eval_eq = |_d: &FrameDetection, _dx: f64, _dy: f64, _w: f64, _f: i32| (true, 25.0, Some(60));
    let fp_safe = plan_flight_escape_with_world(
        &det_fly_pad,
        0.0,
        &modes_both,
        1,
        &params,
        &[],
        Some(&eval_eq),
        20.0,
        true, // pit_escape = true (escaping void!)
        false,
        false,
        &[],
        None,
    )
    .expect("flight escape must find thick grounded pad");
    assert_eq!(
        fp_safe.target_facing, "right",
        "void-escape flight MUST reject left thin-void pad and fly right onto thick grounded earth! got {fp_safe:?}"
    );
}

#[test]
fn v3_4_1_indestructible_floor_bridge_span_migration_and_cross_match_persistence() {
    use tnt_ai::{
        compute_minimap_fingerprint, evaluate_previous_shot, is_floor_indestructible_at_norm,
        plan_flight_escape_with_world, trace_contiguous_floor_span_norm, BattleMemoryStore,
        FlightTakeoffMode, MatchMemory, ShotOutcomeSnapshot,
    };

    let params = PhysicsParams::default();

    // Build a map with:
    // - Thin floating steel bridge: x=80..=210, y=96..=108 (13px thick over open void)
    // - Adjacent thick destructible dirt island starting at x=211..=270, y=96..=168 (73px thick!)
    let mut mask = Mask2D::zeros(180, 300);
    for x in 80..=210 {
        for y in 96..=108 {
            mask.set(y, x, true);
        }
    }
    for x in 211..=270 {
        for y in 96..=168 {
            mask.set(y, x, true);
        }
    }
    let det = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([60.0, 30.0, 204.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(mask.clone()),
        terrain_scale: 1.0,
        ..Default::default()
    };
    let map_fp = compute_minimap_fingerprint(&det);
    assert!(!map_fp.is_empty());

    // 1. Direct horizontal bridge tracer: enemy at x=180 on the steel bridge
    let e_nx = (180.0 - 10.0) / 280.0;
    let e_ny = (92.0 - 10.0) / 160.0;
    let (cx_n, cy_n, hw_n) =
        trace_contiguous_floor_span_norm(&det, (e_nx, e_ny)).expect("bridge span must be traced");
    assert!(
        (0.45..=0.70).contains(&cy_n),
        "bridge center y_norm should sit on slab: {cy_n}"
    );
    assert!(
        hw_n >= 0.20,
        "must span across the contiguous steel bridge (>=20% half-width), got {hw_n}"
    );
    // Must stop cleanly near the bridge-to-island joint (x=210 -> norm 0.714) without swallowing x=255 (norm 0.875)!
    assert!(
        cx_n + hw_n <= 0.78,
        "bridge trace must stop at thickness jump into thick dirt island! span=[{}, {}]",
        cx_n - hw_n,
        cx_n + hw_n
    );

    // 2. Single confirmed +2 pit-drop HIT with zero erosion persists IMMEDIATELY for next match (Turn 1)!
    let tmp_root = std::env::temp_dir().join(format!(
        "tnt_v341_mem_root_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let _ = std::fs::create_dir_all(&tmp_root);
    let mem_path = tmp_root.join("battle_memory.json");
    let store = BattleMemoryStore::new(Some(mem_path.clone()));

    let mut f_hit = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut f_hit, 0.90, 0.55);

    let snap = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 72.0,
        force: 64.0,
        facing_sign: 1,
        dx: 8.0,
        dy: 0.0,
        wind_eff: 0.0,
        enemy_hp_before: Some(0.95),
        enemy_xy_norm: Some((e_nx, e_ny)),
        map_fingerprint: map_fp.clone(),
        was_pit_drop_shot: true,
        shells_fired: 5,
        enemy_floor_solid_before: Some(0.85),
        units_per_screen: 12.0,
        pre_terrain_mask: Some(mask.clone()),
        pre_minimap_bounds: Some((10, 10, 290, 170)),
        pre_terrain_scale: 1.0,
        ..Default::default()
    };

    // 2a. Zero-damage MISS must NOT falsely mark floor indestructible!
    let mut f_miss = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut f_miss, 0.90, 0.95);
    let mut mm_miss = MatchMemory::default();
    let res_miss = evaluate_previous_shot(&snap, &f_miss, &det, "blue", &mut mm_miss, Some(&store));
    assert!(res_miss.new_zone.is_none(), "miss must not mark indestructible floor!");
    assert!(store.get_confirmed_zones(&map_fp, 2).is_empty());

    // 2b. Confirmed HIT + zero floor erosion -> immediately stored with is_floor=true, confirmations>=2!
    let mut mm_hit = MatchMemory::default();
    let res_hit = evaluate_previous_shot(&snap, &f_hit, &det, "blue", &mut mm_hit, Some(&store));
    let nz = res_hit
        .new_zone
        .expect("triple-verified indestructible floor must be emitted on 1st confirmed hit");
    assert!(nz.is_floor && nz.confirmations >= 2 && nz.half_w >= 0.20);

    // 2c. Reload fresh store in a BRAND-NEW match -> Turn 1 already covers the OPPOSITE end of the bridge (x=92)!
    let store_next = BattleMemoryStore::new(Some(mem_path.clone()));
    let next_zones = store_next.get_confirmed_zones(&map_fp, 2);
    assert_eq!(next_zones.len(), 1);
    let other_end_nx = (92.0 - 10.0) / 280.0;
    assert!(
        is_floor_indestructible_at_norm(Some((other_end_nx, e_ny)), &next_zones),
        "other end of the same contiguous steel bridge MUST be covered from Turn 1 of next match!"
    );
    let dirt_island_nx = (255.0 - 10.0) / 280.0;
    assert!(
        !is_floor_indestructible_at_norm(Some((dirt_island_nx, e_ny)), &next_zones),
        "adjacent thick destructible dirt island MUST remain destructible!"
    );

    // 3. Flight escape treats proven `is_floor` indestructible bridge as SAFE void-proof landing pad
    //    (self on crumbling right island x=245 -> only bridge on left x=80..210 is reachable & void-proof!)
    let mut m_fly = Mask2D::zeros(180, 300);
    for x in 80..=200 {
        for y in 118..=127 {
            m_fly.set(y, x, true);
        }
    }
    for x in 232..=258 {
        for y in 118..=127 {
            m_fly.set(y, x, true);
        }
    }
    let det_fly = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([90.0, 30.0, 234.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(m_fly),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 245.0,
            y: 115.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 92.0,
            y: 115.0,
            score: 12.0,
            ring_ratio: 1.0,
        }),
        dx: Some(12.7),
        dy: Some(0.0),
        facing: Some(-1),
        ..Default::default()
    };
    let steel_bridge_zone = IndestructibleZone {
        nx: (140.0 - 10.0) / 280.0,
        ny: (122.0 - 10.0) / 160.0,
        radius: 0.062,
        half_w: 0.22,
        is_floor: true,
        confirmations: 2,
        last_seen_ts: 1000.0,
    };
    let modes_left = [FlightTakeoffMode {
        char_facing_sign: -1,
        flight_dir_sign: -1,
        world_angle_lo: 50,
        world_angle_hi: 80,
        use_reverse_takeoff: false,
    }];
    let eval_ok = |_d: &FrameDetection, _dx: f64, _dy: f64, _w: f64, _f: i32| (true, 25.0, Some(60));
    let fp_indestr = plan_flight_escape_with_world(
        &det_fly,
        0.0,
        &modes_left,
        -1,
        &params,
        &[steel_bridge_zone],
        Some(&eval_ok),
        20.0,
        true,
        false,
        false,
        &[],
        None,
    );
    assert!(
        fp_indestr.is_some(),
        "flight escape must treat proven indestructible floor bridge as safe void-proof landing pad!"
    );

    // 4. Legacy `<root>/battle_logs/battle_memory.json` auto-migration (without half_w / is_floor fields)
    let mig_root = std::env::temp_dir().join(format!(
        "tnt_v341_mig_root_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&mig_root);
    let legacy_dir = mig_root.join("battle_logs");
    let _ = std::fs::create_dir_all(&legacy_dir);
    let legacy_json = serde_json::json!({
        "schema": "1.1",
        "maps": {
            map_fp.clone(): {
                "updated_ts": 1000.0,
                "zones": [{
                    "nx": 0.45,
                    "ny": 0.55,
                    "radius": 0.06,
                    "confirmations": 3,
                    "last_seen_ts": 1000.0
                }]
            }
        },
        "weapon_crater": {
            "depth_per_shell_u": 1.02,
            "width_per_shell_u": 1.24,
            "observations": 5
        }
    });
    std::fs::write(
        legacy_dir.join("battle_memory.json"),
        serde_json::to_string_pretty(&legacy_json).unwrap(),
    )
    .unwrap();

    let new_mem_path = mig_root.join("battle_memory.json");
    assert!(!new_mem_path.exists());
    let migrated_store = BattleMemoryStore::new(Some(new_mem_path.clone()));
    assert!(new_mem_path.is_file(), "legacy battle_memory.json must auto-migrate to root!");
    assert_eq!(migrated_store.get_confirmed_zones(&map_fp, 2).len(), 1);
    assert!((migrated_store.get_weapon_crater_profile().depth_per_shell_u - 1.02).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&tmp_root);
    let _ = std::fs::remove_dir_all(&mig_root);
}

#[test]
fn v3_5_0_debuff_detection_power_cap_50_shield_counterplay_stealth_and_pass() {
    let params = PhysicsParams::default();

    // 1. Power-bar 50-cap visual detector (yellow-black 50-barrier + 45° diagonal hazard stripes)
    let mut f_clean = blank_frame(1280, 720, [24, 34, 48]);
    draw_power_bar_16_9(&mut f_clean, 0.0, Some(62.0));
    assert_eq!(detect_power_bar_cap(&f_clean), None, "normal power bar must not trigger cap");
    assert_eq!(detect_self_debuffs(&f_clean).active_red_count, 0);

    let mut f_cap = f_clean.clone();
    let w = f_cap.width as usize;
    let h = f_cap.height as usize;
    // Draw alternating yellow & black vertical caution post at x=0.494..0.498, y=0.914..0.955
    let bx1 = (0.494 * w as f64) as usize;
    let bx2 = (0.498 * w as f64) as usize;
    let by1 = (0.914 * h as f64) as usize;
    let by2 = (0.955 * h as f64) as usize;
    for y in by1..by2 {
        let is_yel = ((y - by1) / 4) % 2 == 0;
        let col = if is_yel { [240u8, 210, 25] } else { [20u8, 20, 20] };
        for x in bx1..bx2 {
            let p = (y * w + x) * 3;
            f_cap.data[p..p + 3].copy_from_slice(&col);
        }
    }
    // Draw 45° upper-right diagonal hazard stripes across 50..100 right half
    let rx1 = (0.508 * w as f64) as usize;
    let rx2 = (0.718 * w as f64) as usize;
    for y in by1..by2 {
        for x in rx1..rx2 {
            let stripe = ((x + y) / 6) % 2 == 0;
            let col = if stripe { [35u8, 35, 40] } else { [150u8, 165, 175] };
            let p = (y * w + x) * 3;
            f_cap.data[p..p + 3].copy_from_slice(&col);
        }
    }
    assert_eq!(
        detect_power_bar_cap(&f_cap),
        Some(50.0),
        "yellow-black 50 barrier + diagonal stripes must detect PowerCap50"
    );

    // 2. Crimson-bordered status strip DEBUFF classification (S1=Rooted, S2=SkillsSealed)
    let draw_red_box = |fr: &mut RgbFrame, slot_idx: usize, fill_fn: &dyn Fn(usize, usize) -> [u8; 3]| {
        let fw = fr.width as usize;
        let fh = fr.height as usize;
        let x1 = ((0.8110 - slot_idx as f64 * 0.0452) * fw as f64).round() as usize;
        let x2 = ((0.8505 - slot_idx as f64 * 0.0452) * fw as f64).round() as usize;
        let y1 = (0.625 * fh as f64).round() as usize;
        let y2 = (0.699 * fh as f64).round() as usize;
        for y in y1..y2 {
            for x in x1..x2 {
                let on_rim = y < y1 + 3 || y >= y2 - 3 || x < x1 + 3 || x >= x2 - 3;
                let col = if on_rim {
                    [195u8, 52, 48]
                } else {
                    fill_fn(x - x1, y - y1)
                };
                let p = (y * fw + x) * 3;
                fr.data[p..p + 3].copy_from_slice(&col);
            }
        }
    };
    let mut f_deb = f_cap.clone();
    // S1: Rooted (green vines ~10% + dark shadows ~12% over beige skin)
    draw_red_box(&mut f_deb, 0, &|lx, ly| {
        if (lx + ly) % 10 == 0 {
            [45, 165, 55] // green vine
        } else if (lx * 3 + ly) % 8 == 0 {
            [35, 35, 35] // dark shadow
        } else {
            [180, 140, 115] // skin tone
        }
    });
    // S2: SkillsSealed (purple magic circle + pink chains)
    draw_red_box(&mut f_deb, 1, &|lx, ly| {
        if (lx + ly) % 4 == 0 {
            [145, 55, 195] // purple
        } else if (lx + ly) % 4 == 1 {
            [235, 115, 205] // pink
        } else {
            [150, 105, 110]
        }
    });
    let deb = detect_self_debuffs(&f_deb);
    assert_eq!(deb.power_cap, Some(50.0));
    assert!(deb.active_red_count >= 2, "deb={deb:?}");
    assert!(deb.rooted, "green vine + dark shadow DEBUFF must classify as rooted: {deb:?}");
    assert!(deb.flight_blocked, "rooted must also block flight");
    assert!(deb.skills_sealed, "purple+pink DEBUFF must classify as skills_sealed: {deb:?}");

    // 3. Planner & Flight escape strictly obey max_force_override = Some(49.5)
    let dial_mid = AngleDialState {
        facing: Some("right".to_string()),
        angle_deg: Some(50.0),
        sector_min_deg: Some(25.0),
        sector_max_deg: Some(75.0),
        confidence: 1.0,
    };
    let capped_plan = plan_ballistic_turn(
        6.5,
        0.0,
        0.0,
        &dial_mid,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            max_force_override: Some(49.5),
            ..Default::default()
        },
    )
    .expect("dx=6.5 must be reachable <=49.5 force via mid/low angle");
    assert!(
        capped_plan.target_force <= 49.5,
        "PowerCap50 plan must stay <= 49.5 force, got {}",
        capped_plan.target_force
    );

    // Flight escape under cap=49.5 must never emit force > 49.5
    let mut mask_f = Mask2D::zeros(180, 300);
    for x in 10..=290 {
        for y in 120..=168 {
            mask_f.set(y, x, true);
        }
    }
    let det_f = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([20.0, 30.0, 164.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(mask_f.clone()),
        terrain_scale: 1.0,
        self_dot: Some(DotCandidate {
            x: 60.0,
            y: 117.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 240.0,
            y: 117.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(15.0),
        dy: Some(0.0),
        facing: Some(1),
        ..Default::default()
    };
    let modes_r = [FlightTakeoffMode {
        char_facing_sign: 1,
        flight_dir_sign: 1,
        world_angle_lo: 35,
        world_angle_hi: 75,
        use_reverse_takeoff: false,
    }];
    let eval_ok = |_d: &FrameDetection, _dx: f64, _dy: f64, _w: f64, _f: i32| (true, 26.0, Some(50));
    if let Some(fp_cap) = plan_flight_escape_with_world_capped(
        &det_f,
        0.0,
        &modes_r,
        1,
        &params,
        &[],
        Some(&eval_ok),
        20.0,
        false,
        true,
        false,
        &[],
        None,
        Some(49.5),
    ) {
        assert!(
            fp_cap.target_force <= 49.5,
            "capped flight must never exceed 49.5 force, got {}",
            fp_cap.target_force
        );
    }

    // 4. Enemy Sacred Shield / Frozen detection: real crater right at enemy feet + 0 HP drop
    //    must classify as `enemy_shielded_or_frozen` and MUST NOT blacklist the valid angle band!
    let mut pre_mask = Mask2D::zeros(180, 300);
    for x in 10..=290 {
        for y in 100..=165 {
            pre_mask.set(y, x, true);
        }
    }
    let mut post_mask = pre_mask.clone();
    // Carve an unmistakable 12x10 crater right under enemy (x=200, y=100..110)
    for y in 100..=110 {
        for x in 194..=206 {
            post_mask.set(y, x, false);
        }
    }
    let det_post = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([60.0, 30.0, 204.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(post_mask),
        terrain_scale: 1.0,
        ..Default::default()
    };
    let e_nx = (200.0 - 10.0) / 280.0;
    let e_ny = (98.0 - 10.0) / 160.0;
    let snap_shield = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 65.0,
        force: 56.0,
        facing_sign: 1,
        dx: 8.5,
        dy: 0.0,
        wind_eff: 0.0,
        was_dig_shot: false,
        enemy_hp_before: Some(0.95),
        self_xy_norm: Some((0.25, 0.55)),
        enemy_xy_norm: Some((e_nx, e_ny)),
        shells_fired: 1,
        units_per_screen: 12.0,
        pre_terrain_mask: Some(pre_mask),
        pre_minimap_bounds: Some((10, 10, 290, 170)),
        pre_terrain_scale: 1.0,
        ..Default::default()
    };
    let mut f_zero_dmg = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut f_zero_dmg, 0.90, 0.95);
    let mut mm_shield = MatchMemory::default();
    let ev_sh = evaluate_previous_shot(
        &snap_shield,
        &f_zero_dmg,
        &det_post,
        "blue",
        &mut mm_shield,
        None,
    );
    assert_eq!(ev_sh.outcome, "enemy_shielded_or_frozen");
    assert!(
        mm_shield.blocked_angle_bands.is_empty(),
        "direct hit into shield/freeze must NOT blacklist valid angle band!"
    );
    assert!(mm_shield.enemy_mitigation_turns >= 2 && mm_shield.enemy_mitigation_streak >= 1);

    // 5. Tactical BUFF counterplay: pit-drop bypasses low-HP shield/revive; thick grounded earth holds burst
    let thin_void = tnt_vision::TerrainFoundationAnalysis {
        floor_thickness_u: 1.4,
        void_drop_u: 5.0,
        true_void_to_bottom: true,
        has_lower_shelf: false,
        grounded_to_bottom: false,
        cliff_edge_dist_u: 2.0,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.7,
    };
    let crater = WeaponCraterProfile::default();
    let dec_pit = evaluate_tactical_attack_decision_with_buffs(
        Some(&thin_void),
        false,
        &crater,
        Some(0.24), // low HP (24%) normally skips pit-drop, EXCEPT under shield/revive mitigation!
        8.0,
        70,
        false,
        0.0,
        0.65,
        false,
        true,
    );
    assert_eq!(
        dec_pit.pit_tier,
        PitDropTier::InstantKill1Turn,
        "void pit-drop bypasses Bird Feather/Luna Revive/Sacred Shield -> must prioritize even at 24% HP"
    );

    let thick_ground = tnt_vision::TerrainFoundationAnalysis {
        floor_thickness_u: 5.5,
        void_drop_u: 0.0,
        true_void_to_bottom: false,
        has_lower_shelf: false,
        grounded_to_bottom: true,
        cliff_edge_dist_u: 6.0,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.95,
    };
    let dec_hold = evaluate_tactical_attack_decision_with_buffs(
        Some(&thick_ground),
        false,
        &crater,
        Some(0.85),
        8.0,
        65,
        false,
        0.0,
        0.65,
        false,
        true,
    );
    assert!(dec_hold.hold_heavy_burst_for_mitigation);
    assert_eq!(dec_hold.prop_queue, vec!["damage_boost".to_string()]);

    // 6. Executor under PowerCap50: fires <= 49.5 AND skips calibrator update so calibrator stays uncorrupted!
    let mut f_exec_cap = f_cap.clone();
    draw_synthetic_dial(&mut f_exec_cap, "right", 45.0, 25.0, 75.0);
    draw_top_hud_hp(&mut f_exec_cap, 1.0, 0.90);
    let mut f_exec_post = f_exec_cap.clone();
    draw_power_bar_16_9(&mut f_exec_post, 0.0, Some(38.0));
    let det_cap = FrameDetection {
        box_rect: Some([20.0, 20.0, 140.0, 88.0]),
        box_width: Some(120.0),
        box_height: Some(68.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 50.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 115.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(6.5),
        dy: Some(0.0),
        facing: Some(1),
        wind_dir: Some(0),
        wind_mag: Some(0.0),
        ..Default::default()
    };
    let mut dev_cap = MockDevice {
        frames: VecDeque::from([f_exec_post.clone()]),
        fallback: f_exec_post,
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let mut cal_cap = PowerChargeCalibrator::default();
    let cfg_cap = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: false,
        allow_slope_walk: false,
        allow_flight_escape: false,
        ..Default::default()
    };
    let rep_cap = {
        let mut exec = BallisticTurnExecutor::new(&mut dev_cap, params, &mut cal_cap, cfg_cap);
        exec.execute_turn(f_exec_cap, det_cap, "blue", None)
    };
    assert!(rep_cap.fired);
    assert!(
        rep_cap.planned_force.is_some_and(|f| f <= 49.5),
        "PowerCap50 turn must clamp force <= 49.5, got {:?}",
        rep_cap.planned_force
    );
    assert_eq!(
        cal_cap.samples, 0,
        "PowerCap50 turn must skip calibrator update so bounced power bars never corrupt OLS slope"
    );

    // 7. Executor tactical PASS when completely unreachable under PowerCap50 (dx=12.0) + PASS visible
    let mut f_pass = f_cap.clone();
    draw_synthetic_dial(&mut f_pass, "right", 45.0, 25.0, 75.0);
    draw_top_hud_hp(&mut f_pass, 1.0, 0.90);
    let det_pass = FrameDetection {
        box_rect: Some([20.0, 20.0, 140.0, 88.0]),
        box_width: Some(120.0),
        box_height: Some(68.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 30.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: Some(DotCandidate {
            x: 150.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        dx: Some(12.0),
        dy: Some(0.0),
        facing: Some(1),
        pass_visible: Some(true),
        ..Default::default()
    };
    let mut dev_pass = MockDevice {
        frames: VecDeque::new(),
        fallback: f_pass.clone(),
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let mut cal_pass = PowerChargeCalibrator::default();
    let cfg_pass = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: false,
        allow_slope_walk: false,
        allow_flight_escape: false,
        ..Default::default()
    };
    let rep_pass = {
        let mut exec = BallisticTurnExecutor::new(&mut dev_pass, params, &mut cal_pass, cfg_pass);
        exec.execute_turn(f_pass, det_pass, "blue", None)
    };
    assert!(rep_pass.fired && rep_pass.pass_used);
    assert!(
        dev_pass
            .taps
            .iter()
            .any(|&(x, y)| (x - BTN_PASS_TURN.0).abs() < 1e-3 && (y - BTN_PASS_TURN.1).abs() < 1e-3),
        "unreachable PowerCap50 turn must tap BTN_PASS_TURN to conserve stamina and build +0.9 rage"
    );

    // 8. Enemy invisibility persistence: enemy_dot=None + alive HP recalls mm.last_enemy_dot!
    let mut f_inv = blank_frame(1280, 720, [20, 30, 42]);
    draw_synthetic_dial(&mut f_inv, "right", 45.0, 25.0, 75.0);
    draw_top_hud_hp(&mut f_inv, 1.0, 0.85);
    let det_inv = FrameDetection {
        box_rect: Some([20.0, 20.0, 140.0, 88.0]),
        box_width: Some(120.0),
        box_height: Some(68.0),
        viewport_aspect: Some(16.0 / 9.0),
        self_dot: Some(DotCandidate {
            x: 50.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        enemy_dot: None, // vanished under Stealth!
        dx: None,
        dy: None,
        facing: None,
        ..Default::default()
    };
    let mut mm_inv = MatchMemory {
        last_enemy_dot: Some(DotCandidate {
            x: 120.0,
            y: 60.0,
            score: 10.0,
            ring_ratio: 1.0,
        }),
        ..Default::default()
    };
    let mut dev_inv = MockDevice {
        frames: VecDeque::new(),
        fallback: f_inv.clone(),
        taps: Vec::new(),
        holds: Vec::new(),
    };
    let mut cal_inv = PowerChargeCalibrator::default();
    let cfg_inv = BallisticTurnConfig {
        step_delay_s: 0.01,
        use_all_in_props: false,
        use_ultimate: true, // even with ult enabled, should suppress on invisible enemy!
        allow_slope_walk: false,
        allow_flight_escape: false,
        ..Default::default()
    };
    let rep_inv = {
        let mut exec = BallisticTurnExecutor::new(&mut dev_inv, params, &mut cal_inv, cfg_inv);
        exec.execute_turn(f_inv, det_inv, "blue", Some(&mut mm_inv))
    };
    assert!(rep_inv.fired, "must synthesize and fire at last confirmed enemy location");
    assert_eq!(mm_inv.enemy_invisible_turns, 1);
    assert!(rep_inv.dx.is_some_and(|d| (d - 7.0).abs() < 0.2));
    assert!(!rep_inv.ultimate_used, "must hold Ultimate when firing at invisible enemy");
}

#[test]
fn v3_5_1_data_driven_fixes_crater_stability_dual_hp_recovery_and_high_wind_angle() {
    let params = PhysicsParams::default();

    // 1. Alternating minimap noise spikes must NOT whipsaw WeaponCraterProfile (same weapon stability!)
    let mut prof = WeaponCraterProfile::default();
    for _ in 0..5 {
        prof.observe_crater(1.50, 1.25, 3); // ~0.73u/shell steady baseline
    }
    let base_d = prof.depth_per_shell_u;
    // Inject alternating high/low noise outliers (like whole-island collapse then thin-floor truncation)
    prof.observe_crater(3.40, 2.20, 1); // +outlier (dir=+1)
    prof.observe_crater(0.42, 0.55, 3); // -outlier (dir=-1 -> resets streak instead of fast-reset!)
    assert!(
        (prof.depth_per_shell_u - base_d).abs() <= 0.22,
        "alternating noise spikes must NOT whipsaw crater profile: base={base_d} now={}",
        prof.depth_per_shell_u
    );

    // 2. Ultimate shot crater must NOT pollute normal weapon crater profile
    let mut pre_m = Mask2D::zeros(180, 300);
    for x in 10..=290 {
        for y in 100..=165 {
            pre_m.set(y, x, true);
        }
    }
    let mut post_m = pre_m.clone();
    for y in 100..=128 {
        for x in 186..=214 {
            post_m.set(y, x, false);
        }
    }
    let det_m = FrameDetection {
        minimap_bounds: Some((10, 10, 290, 170)),
        box_rect: Some([60.0, 30.0, 204.0, 111.0]),
        box_width: Some(144.0),
        box_height: Some(81.0),
        viewport_aspect: Some(16.0 / 9.0),
        terrain_mask: Some(post_m),
        terrain_scale: 1.0,
        ..Default::default()
    };
    let mut f_hit = blank_frame(1280, 720, [20, 30, 42]);
    draw_top_hud_hp(&mut f_hit, 0.90, 0.40);
    let snap_ult = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 60.0,
        force: 55.0,
        facing_sign: 1,
        was_ultimate: true,
        enemy_hp_before: Some(0.90),
        enemy_hp_source: "top_hud".to_string(),
        enemy_xy_norm: Some(((200.0 - 10.0) / 280.0, (98.0 - 10.0) / 160.0)),
        shells_fired: 3,
        units_per_screen: 12.0,
        pre_terrain_mask: Some(pre_m),
        pre_minimap_bounds: Some((10, 10, 290, 170)),
        pre_terrain_scale: 1.0,
        ..Default::default()
    };
    let mut mm_u = MatchMemory::default();
    let ev_u = evaluate_previous_shot(&snap_ult, &f_hit, &det_m, "blue", &mut mm_u, None);
    assert_eq!(ev_u.outcome, "hit");
    assert_eq!(
        mm_u.weapon_crater.observations, 0,
        "Ultimate shot crater must NOT update normal weapon_crater profile!"
    );

    // 3. Dual-source HP recovery: Turn 1 used top_hud (0.92), Turn 2 Q7 hid top enemy bar (0.0 -> battle_info)!
    //    Snapshot holds enemy_bi_hp_before = 0.215 -> compares cleanly against cur battle_info (0.085) -> HIT!
    let mut f_bi_cur = blank_frame(1280, 720, [30, 45, 70]);
    let w = f_bi_cur.width as usize;
    let h = f_bi_cur.height as usize;
    draw_top_hud_hp(&mut f_bi_cur, 0.85, 0.0); // Q7 hid top-right enemy HP bar!
    let steel = [52u8, 86, 128];
    fill_rect(&mut f_bi_cur, (0.813 * w as f64) as usize, (0.108 * h as f64) as usize, (0.966 * w as f64) as usize, (0.124 * h as f64) as usize, steel);
    fill_rect(&mut f_bi_cur, (0.813 * w as f64) as usize, (0.108 * h as f64) as usize, (0.822 * w as f64) as usize, (0.260 * h as f64) as usize, steel);
    fill_rect(&mut f_bi_cur, (0.956 * w as f64) as usize, (0.108 * h as f64) as usize, (0.966 * w as f64) as usize, (0.260 * h as f64) as usize, steel);
    let ry0 = (0.1394 * h as f64).round() as usize;
    fill_rect(&mut f_bi_cur, (0.826 * w as f64) as usize, ry0 - 9, (0.845 * w as f64) as usize, ry0 + 9, [42, 115, 205]);
    fill_rect(&mut f_bi_cur, (0.850 * w as f64) as usize, ry0 + 6, (0.942 * w as f64) as usize, ry0 + 14, [45, 210, 65]);
    let ry1 = (0.1861 * h as f64).round() as usize;
    fill_rect(&mut f_bi_cur, (0.826 * w as f64) as usize, ry1 - 9, (0.845 * w as f64) as usize, ry1 + 9, [195, 42, 38]);
    // Enemy dropped to ~40% HP on BattleInfo bar (3px-tall thin green bar, matching real Q7 HUD)!
    fill_rect(&mut f_bi_cur, (0.850 * w as f64) as usize, ry1 + 7, (0.892 * w as f64) as usize, ry1 + 10, [45, 210, 65]);

    let snap_dual = ShotOutcomeSnapshot {
        turn_idx: 1,
        angle_deg: 55.0,
        force: 54.0,
        facing_sign: 1,
        enemy_hp_before: Some(0.92),
        enemy_hp_source: "top_hud".to_string(),
        enemy_bi_hp_before: Some(0.240),
        ..Default::default()
    };
    let mut mm_dual = MatchMemory::default();
    let ev_dual = evaluate_previous_shot(
        &snap_dual,
        &f_bi_cur,
        &FrameDetection::default(),
        "blue",
        &mut mm_dual,
        None,
    );
    assert_eq!(
        ev_dual.outcome, "hit",
        "dual-source battle_info fallback must recover confirmed hit instead of returning unknown! ev={ev_dual:?}"
    );

    // 4. High-wind anti-drift selection: under +8.5 tailwind on unobstructed shot, prefer mid-angle over 75°+ sky lob
    let dial_wide = AngleDialState {
        facing: Some("right".to_string()),
        angle_deg: Some(74.0),
        sector_min_deg: Some(45.0),
        sector_max_deg: Some(82.0),
        confidence: 1.0,
    };
    let p_high_w = plan_ballistic_turn(
        11.6,
        -3.2,
        8.5,
        &dial_wide,
        &params,
        &PlanOptions {
            facing_sign: Some(1),
            ..Default::default()
        },
    )
    .expect("clean high-wind plan");
    assert!(
        p_high_w.target_angle_deg <= 68,
        "strong +8.5 tailwind should avoid extreme 73°..82° sky lob when 45°..68° is clear, got {}°",
        p_high_w.target_angle_deg
    );

    // 5. Pit-strategy & void-danger guard reject shallow 0.8u bottom margin & 0.00u unsegmented floor
    let fake_rim = tnt_vision::TerrainFoundationAnalysis {
        floor_thickness_u: 1.6,
        void_drop_u: 0.8, // < 1.55u -> just minimap bottom margin!
        true_void_to_bottom: true,
        has_lower_shelf: false,
        grounded_to_bottom: false,
        cliff_edge_dist_u: 2.5,
        cliff_side: 0,
        in_narrow_shaft: false,
        under_solid_ratio: 0.8,
    };
    let dec_rim = evaluate_tactical_attack_decision_with_buffs(
        Some(&fake_rim),
        false,
        &WeaponCraterProfile::default(),
        Some(0.95),
        8.0,
        65,
        false,
        0.0,
        0.65,
        false,
        false,
    );
    assert_eq!(dec_rim.pit_tier, PitDropTier::NotFeasible);
}
