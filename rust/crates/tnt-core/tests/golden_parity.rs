//! Golden parity test suite comparing `tnt-core` against Python `v2.17.2` outputs.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use tnt_core::calibration::{
    calibrate_full_params, calibrate_wind_accel, evaluate_reference_table, CalibrationSample,
};
use tnt_core::physics::{
    apex_time_and_height, impact_times, landing_x, position_at, recommend_shots,
    sample_trajectory, solve_angle_for_target_force, solve_force_for_angle, velocity_at,
    PhysicsParams, ShotBranch, ShotSolution,
};
use tnt_core::profiles::{build_default_profiles, AppConfig, ServerProfile};
use tnt_core::reference_table::iter_reference_points;
use tnt_core::server_registry::{build_builtin_servers, ServerManifest, ServerRegistry};
use tnt_core::version::PYTHON_PARITY_BASELINE;

#[derive(Debug, Deserialize)]
struct GoldenBundle {
    python_baseline_version: String,
    param_sets: HashMap<String, PhysicsParams>,
    reference_table_count: usize,
    reference_table_eval: GoldenRefEval,
    kinematics_cases: Vec<GoldenKinematicsCase>,
    solve_cases: Vec<GoldenSolveCase>,
    recommend_cases: Vec<GoldenRecommendCase>,
    wind_calibration: GoldenWindCalib,
    full_calibration: GoldenFullCalib,
    default_profiles_count: usize,
    default_profile_names: Vec<String>,
    builtin_server_ids: Vec<String>,
    default_active_profile: String,
}

#[derive(Debug, Deserialize)]
struct GoldenRefEval {
    mae: f64,
    rmse: f64,
    max_err: f64,
    within_02: usize,
    total: usize,
}

#[derive(Debug, Deserialize)]
struct GoldenKinematicsCase {
    params: String,
    t: f64,
    angle_deg: f64,
    force: f64,
    wind_eff: f64,
    dy: f64,
    position: [f64; 2],
    velocity: [f64; 2],
    apex: [f64; 2],
    impact_times: [Option<f64>; 2],
    landing_down: Option<[f64; 2]>,
    landing_up: Option<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct GoldenSolveCase {
    params: String,
    dx: f64,
    dy: f64,
    wind_eff: f64,
    angle_deg: f64,
    max_force: f64,
    allow_ascending: bool,
    solution: Option<ShotSolution>,
    trajectory_16: Option<Vec<[f64; 2]>>,
}

#[derive(Debug, Deserialize)]
struct GoldenRecommendCase {
    params: String,
    dx: f64,
    dy: f64,
    wind_eff: f64,
    angle_min: f64,
    angle_max: f64,
    custom_angle: Option<f64>,
    target_high_95: Option<ShotSolution>,
    target_low_55: Option<ShotSolution>,
    recommendations: Vec<ShotSolution>,
}

#[derive(Debug, Deserialize)]
struct GoldenWindCalib {
    base_params: PhysicsParams,
    samples: Vec<CalibrationSample>,
    expected_params: PhysicsParams,
    mae_dx: f64,
    rmse_dx: f64,
    max_err_dx: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenFullCalib {
    initial_params: PhysicsParams,
    samples: Vec<CalibrationSample>,
    expected_params: PhysicsParams,
    mae_dx: f64,
    rmse_dx: f64,
    max_err_dx: f64,
}

fn load_golden() -> GoldenBundle {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("..")
        .join("..")
        .join("golden")
        .join("core_golden.json");
    let raw = fs::read_to_string(&path).expect("failed to read golden/core_golden.json");
    serde_json::from_str(&raw).expect("failed to parse golden/core_golden.json")
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:.12}, expected={expected:.12}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn assert_solution_parity(actual: &ShotSolution, expected: &ShotSolution, ctx: &str) {
    assert_eq!(actual.label, expected.label, "{ctx}.label");
    assert_eq!(actual.tag, expected.tag, "{ctx}.tag");
    assert_eq!(actual.branch, expected.branch, "{ctx}.branch");
    assert_close(actual.angle_deg, expected.angle_deg, 1e-9, &format!("{ctx}.angle_deg"));
    assert_close(actual.force, expected.force, 1e-6, &format!("{ctx}.force"));
    assert_close(actual.flight_time, expected.flight_time, 1e-6, &format!("{ctx}.flight_time"));
    assert_close(actual.apex_y, expected.apex_y, 1e-6, &format!("{ctx}.apex_y"));
    assert_close(
        actual.impact_angle_deg,
        expected.impact_angle_deg,
        1e-5,
        &format!("{ctx}.impact_angle_deg"),
    );
    assert_close(
        actual.wind_drift_per_05,
        expected.wind_drift_per_05,
        1e-6,
        &format!("{ctx}.wind_drift_per_05"),
    );
    assert_close(
        actual.force_sensitivity,
        expected.force_sensitivity,
        1e-5,
        &format!("{ctx}.force_sensitivity"),
    );
}

#[test]
fn reference_table_and_eval_match_python_baseline() {
    let g = load_golden();
    assert_eq!(g.python_baseline_version, PYTHON_PARITY_BASELINE);

    let pts = iter_reference_points();
    assert_eq!(pts.len(), 300);
    assert_eq!(pts.len(), g.reference_table_count);

    let eval = evaluate_reference_table(&PhysicsParams::default());
    assert_eq!(eval.total_count, g.reference_table_eval.total);
    assert_eq!(eval.within_02_count, g.reference_table_eval.within_02);
    assert_close(eval.mae_force, g.reference_table_eval.mae, 1e-7, "ref.mae");
    assert_close(eval.rmse_force, g.reference_table_eval.rmse, 1e-7, "ref.rmse");
    assert_close(eval.max_err_force, g.reference_table_eval.max_err, 1e-6, "ref.max_err");
    assert!(eval.mae_force < 0.12);
    assert!(eval.rmse_force < 0.17);
    assert!(eval.max_err_force < 0.85);
    assert!(eval.within_02_count >= 250);
}

#[test]
fn kinematics_and_impact_times_match_python_baseline() {
    let g = load_golden();
    for (idx, c) in g.kinematics_cases.iter().enumerate() {
        let p = &g.param_sets[&c.params];
        let (px, py) = position_at(c.t, c.angle_deg, c.force, c.wind_eff, p, None);
        assert_close(px, c.position[0], 1e-10, &format!("kin[{idx}].px"));
        assert_close(py, c.position[1], 1e-10, &format!("kin[{idx}].py"));

        let (vx, vy) = velocity_at(c.t, c.angle_deg, c.force, c.wind_eff, p);
        assert_close(vx, c.velocity[0], 1e-10, &format!("kin[{idx}].vx"));
        assert_close(vy, c.velocity[1], 1e-10, &format!("kin[{idx}].vy"));

        let (tap, yap) = apex_time_and_height(c.angle_deg, c.force, p);
        assert_close(tap, c.apex[0], 1e-10, &format!("kin[{idx}].t_apex"));
        assert_close(yap, c.apex[1], 1e-10, &format!("kin[{idx}].y_apex"));

        let (td, tu) = impact_times(c.angle_deg, c.force, c.dy, p);
        match (td, c.impact_times[0]) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-9, &format!("kin[{idx}].t_down")),
            (None, None) => {}
            other => panic!("kin[{idx}].t_down mismatch: {other:?}"),
        }
        match (tu, c.impact_times[1]) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-9, &format!("kin[{idx}].t_up")),
            (None, None) => {}
            other => panic!("kin[{idx}].t_up mismatch: {other:?}"),
        }

        let ld = landing_x(
            c.angle_deg,
            c.force,
            c.dy,
            c.wind_eff,
            p,
            ShotBranch::Descending,
            None,
        );
        match (ld, c.landing_down) {
            (Some((ax, at)), Some([ex, et])) => {
                assert_close(ax, ex, 1e-9, &format!("kin[{idx}].ld.x"));
                assert_close(at, et, 1e-9, &format!("kin[{idx}].ld.t"));
            }
            (None, None) => {}
            other => panic!("kin[{idx}].landing_down mismatch: {other:?}"),
        }

        let lu = landing_x(
            c.angle_deg,
            c.force,
            c.dy,
            c.wind_eff,
            p,
            ShotBranch::Ascending,
            None,
        );
        match (lu, c.landing_up) {
            (Some((ax, at)), Some([ex, et])) => {
                assert_close(ax, ex, 1e-9, &format!("kin[{idx}].lu.x"));
                assert_close(at, et, 1e-9, &format!("kin[{idx}].lu.t"));
            }
            (None, None) => {}
            other => panic!("kin[{idx}].landing_up mismatch: {other:?}"),
        }
    }
}

#[test]
fn solve_force_and_trajectories_match_python_baseline() {
    let g = load_golden();
    for (idx, c) in g.solve_cases.iter().enumerate() {
        let p = &g.param_sets[&c.params];
        let actual = solve_force_for_angle(
            c.dx,
            c.dy,
            c.wind_eff,
            c.angle_deg,
            p,
            c.max_force,
            c.allow_ascending,
            None,
        );
        match (&actual, &c.solution) {
            (Some(a), Some(e)) => {
                assert_solution_parity(a, e, &format!("solve[{idx}]"));
                let traj = sample_trajectory(a, c.dx, c.dy, c.wind_eff, p, 16);
                let expected_traj = c.trajectory_16.as_ref().expect("expected trajectory");
                assert_eq!(traj.len(), expected_traj.len(), "solve[{idx}].traj.len");
                for (pt_i, (&(ax, ay), &[ex, ey])) in traj.iter().zip(expected_traj).enumerate() {
                    assert_close(ax, ex, 1e-6, &format!("solve[{idx}].traj[{pt_i}].x"));
                    assert_close(ay, ey, 1e-6, &format!("solve[{idx}].traj[{pt_i}].y"));
                }
            }
            (None, None) => {}
            _ => panic!("solve[{idx}] presence mismatch: actual={actual:?}, expected={:?}", c.solution),
        }
    }
}

#[test]
fn recommend_shots_matches_python_baseline() {
    let g = load_golden();
    for (idx, c) in g.recommend_cases.iter().enumerate() {
        let p = &g.param_sets[&c.params];
        let th = solve_angle_for_target_force(
            c.dx,
            c.dy,
            c.wind_eff,
            95.0,
            c.angle_min,
            c.angle_max,
            p,
            true,
            None,
        );
        match (&th, &c.target_high_95) {
            (Some(a), Some(e)) => assert_solution_parity(a, e, &format!("rec[{idx}].high95")),
            (None, None) => {}
            _ => panic!("rec[{idx}].high95 mismatch"),
        }

        let tl = solve_angle_for_target_force(
            c.dx,
            c.dy,
            c.wind_eff,
            55.0,
            c.angle_min,
            c.angle_max,
            p,
            false,
            None,
        );
        match (&tl, &c.target_low_55) {
            (Some(a), Some(e)) => assert_solution_parity(a, e, &format!("rec[{idx}].low55")),
            (None, None) => {}
            _ => panic!("rec[{idx}].low55 mismatch"),
        }

        let recs = recommend_shots(
            c.dx,
            c.dy,
            c.wind_eff,
            c.angle_min,
            c.angle_max,
            p,
            c.custom_angle,
        );
        assert_eq!(recs.len(), c.recommendations.len(), "rec[{idx}].len");
        for (j, (a, e)) in recs.iter().zip(&c.recommendations).enumerate() {
            assert_solution_parity(a, e, &format!("rec[{idx}].item[{j}]"));
        }
    }
}

#[test]
fn wind_and_full_calibration_match_python_baseline() {
    let g = load_golden();

    let w_rep = calibrate_wind_accel(&g.wind_calibration.samples, &g.wind_calibration.base_params)
        .expect("wind calibration must succeed");
    assert_close(
        w_rep.params.wind_accel,
        g.wind_calibration.expected_params.wind_accel,
        1e-9,
        "wind_calib.wind_accel",
    );
    assert_close(w_rep.mae_dx, g.wind_calibration.mae_dx, 1e-8, "wind_calib.mae");
    assert_close(w_rep.rmse_dx, g.wind_calibration.rmse_dx, 1e-8, "wind_calib.rmse");
    assert_close(
        w_rep.max_err_dx,
        g.wind_calibration.max_err_dx,
        1e-8,
        "wind_calib.max_err",
    );

    let f_rep = calibrate_full_params(
        &g.full_calibration.samples,
        &g.full_calibration.initial_params,
        true,
    )
    .expect("full calibration must succeed");
    assert_close(
        f_rep.params.v_scale,
        g.full_calibration.expected_params.v_scale,
        1e-4,
        "full_calib.v_scale",
    );
    assert_close(
        f_rep.params.drag,
        g.full_calibration.expected_params.drag,
        1e-4,
        "full_calib.drag",
    );
    assert_close(
        f_rep.params.wind_accel,
        g.full_calibration.expected_params.wind_accel,
        1e-4,
        "full_calib.wind_accel",
    );
    assert!(f_rep.mae_dx < 0.05);
    assert_close(f_rep.mae_dx, g.full_calibration.mae_dx, 1e-3, "full_calib.mae");
    assert_close(f_rep.rmse_dx, g.full_calibration.rmse_dx, 1e-3, "full_calib.rmse");
    assert_close(
        f_rep.max_err_dx,
        g.full_calibration.max_err_dx,
        1e-3,
        "full_calib.max_err",
    );
}

#[test]
fn profiles_and_server_registry_parity_and_isolation() {
    let g = load_golden();

    let defaults = build_default_profiles();
    assert_eq!(defaults.len(), g.default_profiles_count);
    let names: Vec<String> = defaults.iter().map(|p| p.name.clone()).collect();
    assert_eq!(names, g.default_profile_names);
    assert_eq!(AppConfig::default().active_profile, g.default_active_profile);

    let builtins = build_builtin_servers();
    let sids: Vec<String> = builtins.iter().map(|s| s.server_id.clone()).collect();
    assert_eq!(sids, g.builtin_server_ids);

    // Temp-file roundtrip & legacy migration checks (strictly in OS temp dir)
    let tmp_dir = std::env::temp_dir().join(format!(
        "tnt_core_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let cfg_path = tmp_dir.join("profiles.json");
    let mut cfg = AppConfig {
        active_profile: "TNT Q-Seven（私服可标定档）".to_string(),
        calibrated_screen_px: 960.0,
        ..AppConfig::default()
    };
    cfg.upsert_profile(ServerProfile {
        name: "测试自定义档".to_string(),
        description: "测试".to_string(),
        params: PhysicsParams {
            wind_accel: 0.015,
            ..PhysicsParams::default()
        },
        builtin: false,
    });
    cfg.save(Some(&cfg_path)).unwrap();

    let mut loaded = AppConfig::load(Some(&cfg_path));
    assert_eq!(loaded.active_profile, "TNT Q-Seven（私服可标定档）");
    assert_close(loaded.calibrated_screen_px, 960.0, 1e-9, "cfg.screen_px");
    assert_close(
        loaded.get_profile("测试自定义档").params.wind_accel,
        0.015,
        1e-9,
        "cfg.custom_wind",
    );
    assert!(loaded.delete_profile("测试自定义档"));

    // Legacy 50.0/240.0 calibration migration + enum clamps
    let legacy_cfg_path = tmp_dir.join("legacy_profiles.json");
    fs::write(
        &legacy_cfg_path,
        r#"{
            "farm_power_ms_per_force": 50.0,
            "pvp_power_ms_per_force": 50.0,
            "pvp_power_offset_ms": 240.0,
            "capture_mode": "invalid_mode",
            "auto_emulator_index": 2,
            "auto_server_id": "not_tnt"
        }"#,
    )
    .unwrap();
    let migrated = AppConfig::load(Some(&legacy_cfg_path));
    assert_close(migrated.farm_power_ms_per_force, 51.25, 1e-9, "mig.farm_ms");
    assert_close(migrated.pvp_power_ms_per_force, 51.25, 1e-9, "mig.pvp_ms");
    assert_close(migrated.pvp_power_offset_ms, 160.0, 1e-9, "mig.pvp_off");
    assert_eq!(migrated.capture_mode, "auto");
    assert_eq!(migrated.pvp_emulator_index, 2);
    assert_eq!(migrated.pvp_server_id, "not_tnt");

    // ServerRegistry roundtrip, package filtering, and legacy nav coord migration
    let reg_path = tmp_dir.join("automation_state.json");
    let mut reg = ServerRegistry::new(Some(reg_path.clone()));
    reg.record_scanned_packages(
        "ldplayer:0",
        &[
            "com.qsevenstar.game.u50".to_string(),
            "com.ldmnq.launcher3".to_string(),
            "com.example.customtnt".to_string(),
        ],
    );
    assert_eq!(reg.installed_servers_for_instance("ldplayer:0").len(), 1);
    assert_eq!(
        reg.unregistered_packages_for_instance("ldplayer:0"),
        vec!["com.example.customtnt".to_string()]
    );
    reg.upsert_server(ServerManifest {
        server_id: "custom_s1".to_string(),
        name: "自定义私服".to_string(),
        package_name: "com.example.customtnt".to_string(),
        builtin: false,
        ..ServerManifest::default()
    });
    reg.save().unwrap();

    let mut reg_loaded = ServerRegistry::load(Some(&reg_path));
    assert!(reg_loaded.get_server("custom_s1").is_some());
    assert!(reg_loaded.delete_server("custom_s1"));
    assert!(!reg_loaded.delete_server("qseven")); // builtin cannot be deleted

    let _ = fs::remove_dir_all(&tmp_dir);
}
