//! Offline integration tests for `tnt-automation`: disk-budgeted recorder,
//! sign-in button detector, combat-mode loadout rule filter, Sniper visual detectors,
//! and full-lifecycle multi-instance `TaskOrchestrator` with deterministic hooks.

use std::fs;
use std::sync::{Arc, Mutex};

use serde_json::json;
use tnt_automation::{
    detect_sniper_skill_ready, enforce_logs_disk_budget, inspect_signin_claim_button,
    prune_unified_matches, save_full_screen_jpg, AutoBattleMatchRecorder, AutomationJob,
    AutomationPipelineConfig, LoadoutInspector, OrchestratorHooks, TaskOrchestrator,
};
use tnt_core::server_registry::{ServerManifest, ServerRegistry, BUILTIN_SERVER_QSEVEN};
use tnt_platform::account_vault::{AccountVault, ServerAccount};
use tnt_platform::frame::RgbFrame;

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
