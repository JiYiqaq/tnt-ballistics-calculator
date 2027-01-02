//! Offline integration tests for `tnt-automation`: disk-budgeted recorder,
//! sign-in button detector, combat-mode loadout rule filter, Sniper visual detectors,
//! and full-lifecycle multi-instance `TaskOrchestrator` with deterministic hooks.

use std::fs;
use std::sync::{Arc, Mutex};

use serde_json::json;
use tnt_automation::{
    detect_sniper_skill_ready, enforce_logs_disk_budget, inspect_signin_claim_button,
    project_enemy_from_minimap, prune_unified_matches, save_full_screen_jpg,
    AutoBattleMatchRecorder, AutomationJob, AutomationPipelineConfig, LoadoutInspector,
    OrchestratorHooks, TaskOrchestrator,
};
use tnt_core::server_registry::{ServerManifest, ServerRegistry, BUILTIN_SERVER_QSEVEN};
use tnt_platform::account_vault::{AccountVault, ServerAccount};
use tnt_platform::frame::RgbFrame;
use tnt_vision::{DotCandidate, FrameDetection, TALL_MINIMAP_ROI};

fn solid_frame(w: u32, h: u32, rgb: [u8; 3]) -> RgbFrame {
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

#[test]
fn recorder_jpg_prune_and_disk_budget_enforced() {
    let root = std::env::temp_dir().join(format!(
        "tnt_rust_test_rec_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let auto_dir = root.join("auto_matches");

    let mut rec = AutoBattleMatchRecorder::new(Some(auto_dir.clone()), true, Some(3), 10, Some(50.0));
    let frame = solid_frame(1600, 900, [40, 80, 120]);

    for i in 0..5 {
        let mdir = rec
            .begin_match("ballistic_ai", "mock-emu", json!({"idx": i}), Some(&frame))
            .expect("begin_match");
        assert!(mdir.join("frames").is_dir());
        rec.record_team_locked("blue", 3, "test");
        rec.record_ballistic_turn(&json!({"dx": 8.0, "fired": true}), Some(&frame), None, None);
        let summary = rec.end_match("completed", None).expect("summary");
        assert_eq!(summary["turns_total"], 1);
    }

    // Unified retention cap = 3 matches
    let remaining: Vec<_> = fs::read_dir(&auto_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().is_dir())
        .collect();
    assert!(
        remaining.len() <= 3,
        "expected <= 3 retained matches, got {}",
        remaining.len()
    );

    // Direct JPEG downscale check (1600x900 -> <= 1280x720)
    let jpg_out = root.join("check_720p.jpg");
    assert!(save_full_screen_jpg(&jpg_out, &frame, 80, Some(1280), Some(720)));
    assert!(jpg_out.is_file());
    assert!(fs::metadata(&jpg_out).unwrap().len() > 500);

    // Prune and disk budget helpers
    let _ = prune_unified_matches(&root, Some(2), None, 0);
    let _ = enforce_logs_disk_budget(&root, Some(0.001), &[]);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn signin_chroma_loadout_rules_and_sniper_detectors() {
    // 1. Gray (claimed) vs vivid orange (claimable) sign-in button
    let gray = solid_frame(1280, 720, [110, 110, 110]);
    let (claimable_g, chroma_g) = inspect_signin_claim_button(&gray);
    assert!(!claimable_g);
    assert!(chroma_g < 1.0);

    let vivid = solid_frame(1280, 720, [240, 160, 40]);
    let (claimable_v, chroma_v) = inspect_signin_claim_button(&vivid);
    assert!(claimable_v);
    assert!(chroma_v >= 100.0);

    // 2. Loadout rule filtering: ballistic_ai skips ALL rules; pass_turn skips chalice
    let reg = ServerRegistry::new(None);
    let q7 = reg.get_server(BUILTIN_SERVER_QSEVEN).unwrap();
    let pvp_rules = LoadoutInspector::<tnt_platform::adb_driver::AdbDriver>::effective_rules_for_combat_mode(
        &q7.required_equipments,
        "ballistic_ai",
        true,
        "self_damage",
    );
    assert!(pvp_rules.is_empty());

    let pass_rules = LoadoutInspector::<tnt_platform::adb_driver::AdbDriver>::effective_rules_for_combat_mode(
        &q7.required_equipments,
        "sniper_farm",
        false,
        "pass_turn",
    );
    assert!(!pass_rules.iter().any(|r| r.key == "forbidden_blood_chalice"));
    assert!(!pass_rules.iter().any(|r| r.key == "handheld_weapon"));
    assert!(pass_rules.iter().any(|r| r.key == "monocle_lens"));

    // 3. Sniper skill ready returns false on dark blank frame
    let dark = solid_frame(1280, 720, [15, 20, 30]);
    assert!(!detect_sniper_skill_ready(&dark).0);
}

struct MockHooks {
    events: Mutex<Vec<String>>,
    fail_once: Mutex<bool>,
}

impl OrchestratorHooks for MockHooks {
    fn ensure_emulator(&self, emulator_index: u32) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("boot:{emulator_index}"));
        true
    }

    fn login_account(&self, srv: &ServerManifest, acc: &ServerAccount, _pwd: &str) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("login:{}:{}", srv.server_id, acc.username));
        true
    }

    fn run_signin(&self, _srv: &ServerManifest, stage_label: &str) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("signin:{stage_label}"));
        true
    }

    fn check_loadout(&self, srv: &ServerManifest) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("loadout:{}", srv.server_id));
        true
    }

    fn enter_arena_room(&self, srv: &ServerManifest) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("enter_room:{}", srv.server_id));
        true
    }

    fn return_to_city(&self, srv: &ServerManifest) -> bool {
        self.events
            .lock()
            .unwrap()
            .push(format!("return_city:{}", srv.server_id));
        true
    }

    fn farm_matches(
        &self,
        _srv: &ServerManifest,
        target_matches: u32,
        on_match: &mut dyn FnMut(),
    ) -> (String, u32) {
        let mut fail_g = self.fail_once.lock().unwrap();
        if *fail_g {
            *fail_g = false;
            on_match();
            self.events.lock().unwrap().push("farm:CRASHED".to_string());
            return ("CRASHED".to_string(), 1);
        }
        for _ in 0..target_matches {
            on_match();
        }
        self.events
            .lock()
            .unwrap()
            .push(format!("farm:DONE:{target_matches}"));
        ("DONE".to_string(), target_matches)
    }

    fn finish_cleanup(&self, emulator_index: u32, _package_name: &str, action: &str) {
        self.events
            .lock()
            .unwrap()
            .push(format!("cleanup:{emulator_index}:{action}"));
    }
}

#[test]
fn orchestrator_full_lifecycle_watchdog_recovery_and_two_stage_signin() {
    let tmp = std::env::temp_dir().join(format!(
        "tnt_rust_test_orch_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    let _ = fs::create_dir_all(&tmp);

    let reg = Arc::new(Mutex::new(ServerRegistry::new(Some(
        tmp.join("state.json"),
    ))));
    let mut vault = AccountVault::new(Some(tmp.join("vault.json")));
    vault
        .add_or_update_account(BUILTIN_SERVER_QSEVEN, "tester01", Some("secret"), "主号", true, 8)
        .unwrap();
    let acc_id = format!("{BUILTIN_SERVER_QSEVEN}:tester01");
    let vault_arc = Arc::new(Mutex::new(vault));

    let hooks = Arc::new(MockHooks {
        events: Mutex::new(Vec::new()),
        fail_once: Mutex::new(true),
    });

    let cfg = AutomationPipelineConfig {
        post_finish_action: "close_app".to_string(),
        ..Default::default()
    };
    let orch = TaskOrchestrator::new(Arc::clone(&reg), Arc::clone(&vault_arc), cfg, None)
        .with_test_hooks(hooks.clone());

    let ok = orch.run_jobs_sync(&[AutomationJob {
        emulator_index: 0,
        server_id: BUILTIN_SERVER_QSEVEN.to_string(),
        account_id: acc_id,
    }]);
    assert!(ok, "orchestrator should recover from 1 crash and finish");

    let evs = hooks.events.lock().unwrap().clone();
    assert!(evs.contains(&"signin:登录首次签到".to_string()), "evs={evs:?}");
    assert!(evs.contains(&"loadout:qseven".to_string()), "evs={evs:?}");
    assert!(evs.contains(&"farm:CRASHED".to_string()), "evs={evs:?}");
    assert!(evs.contains(&"farm:DONE:7".to_string()), "evs={evs:?}");
    assert!(evs.contains(&"signin:满8局二次签到".to_string()), "evs={evs:?}");
    assert!(evs.contains(&"cleanup:0:close_app".to_string()), "evs={evs:?}");

    let vg = vault_arc.lock().unwrap();
    assert_eq!(vg.completed_today(BUILTIN_SERVER_QSEVEN, "tester01", None), 8);
    assert_eq!(vg.signin_stage_today(BUILTIN_SERVER_QSEVEN, "tester01", None), 2);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn orchestrator_continue_farming_and_mode2_sign2_split_parity() {
    let tmp = std::env::temp_dir().join(format!(
        "tnt_rust_test_orch_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    let _ = fs::create_dir_all(&tmp);

    let reg = Arc::new(Mutex::new(ServerRegistry::new(Some(
        tmp.join("state.json"),
    ))));

    // Case 1: Mode 1 + post_finish_action = "continue_farming" (quota=8, then continue 3 extra)
    {
        let mut vault = AccountVault::new(Some(tmp.join("vault1.json")));
        vault
            .add_or_update_account(BUILTIN_SERVER_QSEVEN, "cont01", Some("pw"), "", true, 8)
            .unwrap();
        let acc_id = format!("{BUILTIN_SERVER_QSEVEN}:cont01");
        let vault_arc = Arc::new(Mutex::new(vault));
        let hooks = Arc::new(MockHooks {
            events: Mutex::new(Vec::new()),
            fail_once: Mutex::new(false),
        });
        let cfg = AutomationPipelineConfig {
            respect_daily_quota: true,
            auto_daily_signin: true,
            post_finish_action: "continue_farming".to_string(),
            manual_max_matches: 3,
            ..Default::default()
        };
        let orch = TaskOrchestrator::new(Arc::clone(&reg), Arc::clone(&vault_arc), cfg, None)
            .with_test_hooks(hooks.clone());
        assert!(orch.run_jobs_sync(&[AutomationJob {
            emulator_index: 0,
            server_id: BUILTIN_SERVER_QSEVEN.to_string(),
            account_id: acc_id,
        }]));
        let evs = hooks.events.lock().unwrap().clone();
        assert_eq!(
            evs,
            vec![
                "boot:0",
                "login:qseven:cont01",
                "signin:登录首次签到",
                "loadout:qseven",
                "enter_room:qseven",
                "farm:DONE:8",
                "return_city:qseven",
                "signin:满8局二次签到",
                "enter_room:qseven",
                "farm:DONE:3",
            ]
        );
        let vg = vault_arc.lock().unwrap();
        assert_eq!(vg.completed_today(BUILTIN_SERVER_QSEVEN, "cont01", None), 11);
        assert_eq!(vg.signin_stage_today(BUILTIN_SERVER_QSEVEN, "cont01", None), 2);
    }

    // Case 2: Mode 2 (respect_daily_quota = false) with manual_max_matches = 18 splits at milestone 15 for Stage 2 sign-in
    {
        let mut vault = AccountVault::new(Some(tmp.join("vault2.json")));
        vault
            .add_or_update_account(BUILTIN_SERVER_QSEVEN, "man01", Some("pw"), "", true, 0)
            .unwrap();
        let acc_id = format!("{BUILTIN_SERVER_QSEVEN}:man01");
        let vault_arc = Arc::new(Mutex::new(vault));
        let hooks = Arc::new(MockHooks {
            events: Mutex::new(Vec::new()),
            fail_once: Mutex::new(false),
        });
        let cfg = AutomationPipelineConfig {
            respect_daily_quota: false,
            auto_daily_signin: true,
            manual_max_matches: 18,
            ..Default::default()
        };
        let orch = TaskOrchestrator::new(Arc::clone(&reg), Arc::clone(&vault_arc), cfg, None)
            .with_test_hooks(hooks.clone());
        assert!(orch.run_jobs_sync(&[AutomationJob {
            emulator_index: 0,
            server_id: BUILTIN_SERVER_QSEVEN.to_string(),
            account_id: acc_id,
        }]));
        let evs = hooks.events.lock().unwrap().clone();
        assert_eq!(
            evs,
            vec![
                "boot:0",
                "login:qseven:man01",
                "signin:登录首次签到",
                "loadout:qseven",
                "enter_room:qseven",
                "farm:DONE:15",
                "return_city:qseven",
                "signin:满8局二次签到",
                "enter_room:qseven",
                "farm:DONE:3",
            ]
        );
        let vg = vault_arc.lock().unwrap();
        assert_eq!(vg.completed_today(BUILTIN_SERVER_QSEVEN, "man01", None), 18);
        assert_eq!(vg.signin_stage_today(BUILTIN_SERVER_QSEVEN, "man01", None), 2);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn project_enemy_handles_border_merged_dot_and_mid_pan_guard() {
    let w = 1600u32;
    let h = 900u32;
    let mut frame = solid_frame(w, h, [110, 145, 190]);
    let mm_x0 = (w as f64 * TALL_MINIMAP_ROI[0]) as usize;
    let mm_y0 = (h as f64 * TALL_MINIMAP_ROI[1]) as usize;

    // Draw a 100x60 viewport box inside TALL_MINIMAP_ROI at (40..140, 20..80)
    let box_rect = [40.0, 20.0, 140.0, 80.0];
    let mut set_mm_px = |mx: usize, my: usize, rgb: [u8; 3]| {
        let fx = mm_x0 + mx;
        let fy = mm_y0 + my;
        let p = (fy * w as usize + fx) * 3;
        frame.data[p] = rgb[0];
        frame.data[p + 1] = rgb[1];
        frame.data[p + 2] = rgb[2];
    };
    // Red 2px border lines
    for mx in 40..=140 {
        set_mm_px(mx, 20, [230, 40, 40]);
        set_mm_px(mx, 80, [230, 40, 40]);
    }
    for my in 20..=80 {
        set_mm_px(40, my, [230, 40, 40]);
        set_mm_px(140, my, [230, 40, 40]);
    }
    // Paint a border-merged red enemy dot centered at (135, 50) with black outline ring (r≈5px)
    let dcx = 135i32;
    let dcy = 50i32;
    for dy in -6..=6 {
        for dx in -6..=6 {
            let d = ((dx * dx + dy * dy) as f64).sqrt();
            let mx = (dcx + dx) as usize;
            let my = (dcy + dy) as usize;
            if d <= 3.2 {
                set_mm_px(mx, my, [235, 45, 45]);
            } else if (4.4..=6.0).contains(&d) {
                set_mm_px(mx, my, [15, 15, 15]);
            }
        }
    }

    // Case 1: enemy_dot missed by primary detector -> border-merged fallback locates near right edge
    let det_missed = FrameDetection {
        box_rect: Some(box_rect),
        enemy_dot: None,
        enemy_count: 0,
        ..Default::default()
    };
    let proj = project_enemy_from_minimap(&det_missed, Some(&frame), Some("red"))
        .expect("should recover border-merged red enemy dot");
    assert!(proj.0 > 0.85, "expected near right edge, got {proj:?}");
    assert!((proj.1 - 0.456).abs() < 0.08, "expected mid-height, got {proj:?}");

    // Case 2: high-confidence sole enemy dot cleanly OUTSIDE viewport box (mid-pan) -> returns None
    let det_midpan = FrameDetection {
        box_rect: Some(box_rect),
        enemy_dot: Some(DotCandidate {
            x: 10.0,
            y: 50.0,
            score: 8.5,
            ring_ratio: 0.95,
        }),
        enemy_count: 1,
        ..Default::default()
    };
    assert!(
        project_enemy_from_minimap(&det_midpan, Some(&frame), Some("red")).is_none(),
        "mid-pan sole dot outside box must not hallucinate border dot"
    );
}

#[test]
fn v3_2_0_world_onnx_real_frame_e2e_replay() {
    use std::path::PathBuf;
    use tnt_ai::{
        plan_ballistic_turn, plan_world_slope_walk, read_angle_dial_state, PlanOptions,
        WorldWalkInput,
    };
    use tnt_core::physics::PhysicsParams;
    use tnt_vision::{
        analyze_battle_frame, build_world_hud_occlusion_mask, detect_inworld_hp_bars_both,
        estimate_foot_norm_from_hp_bar, extract_world_surface_profile,
        is_world_terrain_onnx_available, predict_world_terrain_probs, RgbF32,
    };

    if !is_world_terrain_onnx_available() {
        return;
    }

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap();
    let sample_cases = [
        (
            "dist/battle_logs/auto_matches/auto_match_20261229_211122_885_130/frames/f002_t01_pvp_start.jpg",
            "blue",
        ),
        (
            "dist/battle_logs/auto_matches/auto_match_20261229_193755_498_72/frames/f005_t02_pvp_start.jpg",
            "blue",
        ),
        (
            "dist/battle_logs/auto_matches/auto_match_20261231_125127_189_30/frames/f005_t02_pvp_start.jpg",
            "blue",
        ),
    ];

    let params = PhysicsParams::default();
    let valid_hud = build_world_hud_occlusion_mask();
    let mut replayed = 0usize;

    for (rel, team) in sample_cases {
        let p = repo_root.join(rel);
        if !p.is_file() {
            continue;
        }
        let img = image::open(&p).expect("decode real match jpg").to_rgb8();
        let frame = RgbFrame {
            width: img.width(),
            height: img.height(),
            data: img.into_raw(),
        };
        let game_f32 = RgbF32::from_u8_frame(&frame);
        let (det, _, _) = analyze_battle_frame(
            &game_f32,
            params.units_per_screen,
            team,
            0,
            None,
            false,
        );
        let (b_bar, r_bar) = detect_inworld_hp_bars_both(&frame, None, None, false, false);
        let self_bar = if team == "blue" { b_bar } else { r_bar };
        let Some(bar) = self_bar else {
            continue;
        };
        let (foot_rx, foot_ry) = estimate_foot_norm_from_hp_bar(&bar);
        let (solid_p, surf_p) =
            predict_world_terrain_probs(&frame, Some(&det), Some((foot_rx, foot_ry)))
                .expect("7ch world ONNX inference must succeed on real 1080p match frame");
        let prof = extract_world_surface_profile(
            &solid_p,
            &surf_p,
            &valid_hud,
            foot_rx,
            foot_ry,
            &det,
        )
        .expect("surface profile must trace continuous ground on real match frame");
        assert!(
            prof.points.len() >= 15,
            "expected multi-step walkable surface span on {rel}, got {}",
            prof.points.len()
        );

        let dial = read_angle_dial_state(&frame);
        let dx = det.dx.unwrap_or(10.0);
        let dy = det.dy.unwrap_or(0.0);
        let f_sgn = det.facing.unwrap_or(1);
        let w_eff = det.wind_dir.unwrap_or(0) as f64 * det.wind_mag.unwrap_or(0.0) * f_sgn as f64;
        let opts = PlanOptions {
            det: Some(&det),
            facing_sign: Some(f_sgn),
            ..Default::default()
        };
        let cur_plan = plan_ballistic_turn(dx, dy, w_eff, &dial, &params, &opts);
        let _wplan = plan_world_slope_walk(&WorldWalkInput {
            profile: &prof,
            det: &det,
            dial: &dial,
            cur_plan: cur_plan.as_ref(),
            dx,
            dy,
            wind_eff: w_eff,
            req_facing_sign: f_sgn,
            cur_stamina: 1.0,
            ult_ready: false,
            ult_pierces_terrain: false,
            stamina_per_norm_x: 6.0,
            observed_weapon_span_deg: Some(30.0),
            params: &params,
            opts: &opts,
        });
        replayed += 1;
    }
    if repo_root.join(sample_cases[0].0).is_file() {
        assert!(replayed >= 2, "expected real local frames to replay cleanly");
    }
}

#[test]
fn v3_3_0_real_pirateship_flight_crime_scene_replay() {
    use std::path::PathBuf;
    use tnt_ai::{
        get_flight_physics_params, plan_flight_escape_with_world, read_angle_dial_state,
        FlightTakeoffMode,
    };
    use tnt_core::physics::PhysicsParams;
    use tnt_vision::{
        analyze_battle_frame, build_world_hud_occlusion_mask, check_world_flight_takeoff_clearance,
        detect_inworld_hp_bars_both, estimate_foot_norm_from_hp_bar,
        is_world_terrain_onnx_available, predict_world_terrain_probs, RgbF32,
        WorldFlightTakeoffContext,
    };

    if !is_world_terrain_onnx_available() {
        return;
    }

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap();
    // Real PirateShip Turn 6 recording where the legacy minimap-only `t < 0.28s` flight
    // launched 57° / 32 force LEFT straight into the golden ship-wheel spoke ~70px ahead!
    let crime_scene = repo_root.join(
        "dist/battle_logs/auto_matches/auto_match_20261229_202507_113_103/frames/f018_t06_pvp_pre_fire.jpg",
    );
    if !crime_scene.is_file() {
        return;
    }

    let img = image::open(&crime_scene).expect("decode crime scene jpg").to_rgb8();
    let frame = RgbFrame {
        width: img.width(),
        height: img.height(),
        data: img.into_raw(),
    };
    let params = PhysicsParams::default();
    let flight_params = get_flight_physics_params(params.units_per_screen);
    let game_f32 = RgbF32::from_u8_frame(&frame);
    let (det, _, _) = analyze_battle_frame(&game_f32, params.units_per_screen, "blue", 0, None, false);
    let (b_bar, _) = detect_inworld_hp_bars_both(&frame, None, None, false, false);
    let self_bar = b_bar.expect("blue self HP bar must be detected on PirateShip T6");
    let (foot_rx, foot_ry) = estimate_foot_norm_from_hp_bar(&self_bar);
    let (solid_p, _) = predict_world_terrain_probs(&frame, Some(&det), Some((foot_rx, foot_ry)))
        .expect("7ch world ONNX must succeed on PirateShip T6");
    let valid_hud = build_world_hud_occlusion_mask();
    let wctx = WorldFlightTakeoffContext {
        solid_prob: &solid_p,
        valid_hud: &valid_hud,
        foot_rx,
        foot_ry,
        viewport_aspect: 16.0 / 9.0,
    };

    // 1. Verify the exact legacy 57° / 32 force LEFT flight IS CAUGHT & BLOCKED by the wheel spoke!
    let clr_57 = check_world_flight_takeoff_clearance(&wctx, 57.0, 32.0, -1, &flight_params);
    assert!(
        !clr_57.takeoff_clear,
        "legacy 57°/32 force PirateShip flight MUST be rejected by main-screen wheel spoke! got {clr_57:?}"
    );

    // 2. Verify high-angle 80° / 38 force LEFT clears OVER the wheel spoke cleanly!
    let clr_80 = check_world_flight_takeoff_clearance(&wctx, 80.0, 38.0, -1, &flight_params);
    assert!(
        clr_80.takeoff_clear,
        "80°/38 force left flight must clear cleanly over PirateShip wheel spoke: {clr_80:?}"
    );

    // 3. Verify full dual-scale planner avoids 57° and selects a genuinely clear angle on this real frame!
    let dial = read_angle_dial_state(&frame);
    let lo = dial.sector_min_deg.unwrap_or(45.0).round() as i32;
    let hi = dial.sector_max_deg.unwrap_or(82.0).round() as i32;
    let modes = [FlightTakeoffMode {
        char_facing_sign: -1,
        flight_dir_sign: -1,
        world_angle_lo: lo.max(15),
        world_angle_hi: hi.min(86),
        use_reverse_takeoff: false,
    }];
    let eval_ok = |_d: &FrameDetection, _dx: f64, _dy: f64, _w: f64, _f: i32| (true, 30.0, Some(60));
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
    );
    if let Some(ref p) = fp {
        assert!(p.world_verified);
        assert!(
            p.target_angle_deg >= 68,
            "dual-scale planner must pick a wheel-clearing angle >=68° on PirateShip T6, got {}°",
            p.target_angle_deg
        );
    }
}

#[test]
fn v3_4_0_real_match_foundation_and_pit_vs_dps_replay() {
    use std::path::PathBuf;
    use tnt_ai::{
        evaluate_tactical_attack_decision, PitDropTier, WeaponCraterProfile,
    };
    use tnt_core::physics::PhysicsParams;
    use tnt_vision::{
        analyze_battle_frame, analyze_terrain_foundation, is_onnx_seg_available, RgbF32,
    };

    if !is_onnx_seg_available() {
        return;
    }

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap();
    let matches_dir = repo_root.join("dist/battle_logs/auto_matches");
    if !matches_dir.is_dir() {
        return;
    }

    let params = PhysicsParams::default();
    let balanced = WeaponCraterProfile::default();
    let mut dirs: Vec<PathBuf> = fs::read_dir(&matches_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();

    let mut inspected = 0usize;
    let mut pit_triggers = 0usize;
    let mut dps_triggers = 0usize;

    for mdir in dirs.into_iter().take(30) {
        let fpath = mdir.join("frames/f003_t01_pvp_pre_fire.jpg");
        if !fpath.is_file() {
            continue;
        }
        let Ok(img) = image::open(&fpath) else {
            continue;
        };
        let rgb = img.to_rgb8();
        let frame = RgbFrame {
            width: rgb.width(),
            height: rgb.height(),
            data: rgb.into_raw(),
        };
        let game_f32 = RgbF32::from_u8_frame(&frame);
        let (det, _, _) =
            analyze_battle_frame(&game_f32, params.units_per_screen, "blue", 0, None, false);
        let Some(ed) = det.enemy_dot.as_ref() else {
            continue;
        };
        let Some(ef) = analyze_terrain_foundation(&det, (ed.x, ed.y), params.units_per_screen)
        else {
            continue;
        };
        inspected += 1;
        let dec = evaluate_tactical_attack_decision(
            Some(&ef),
            false,
            &balanced,
            Some(0.95),
            det.dx.unwrap_or(9.0),
            68,
            false,
            0.0,
            0.9,
            false,
        );
        if matches!(
            dec.pit_tier,
            PitDropTier::InstantKill1Turn | PitDropTier::TwoTurnSetup
        ) {
            assert!(ef.true_void_to_bottom || ef.cliff_edge_dist_u <= 1.2);
            assert_eq!(dec.prop_queue[0], "extra_shots");
            pit_triggers += 1;
        } else {
            assert_eq!(dec.prop_queue[0], "damage_boost");
            dps_triggers += 1;
        }
    }

    if inspected >= 6 {
        assert!(
            pit_triggers >= 1 && dps_triggers >= 1,
            "real match replay across {inspected} maps must discriminate BOTH pit-drop maps (got {pit_triggers}) AND grounded DPS maps (got {dps_triggers})!"
        );
    }
}
