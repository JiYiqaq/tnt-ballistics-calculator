//! Micro-benchmark comparing pure-Rust `tnt-core` ballistic throughput.

use std::hint::black_box;
use std::time::Instant;

use tnt_core::calibration::evaluate_reference_table;
use tnt_core::physics::{recommend_shots, solve_force_for_angle, PhysicsParams};

fn main() {
    let params = PhysicsParams::default();
    let windy = PhysicsParams {
        wind_accel: 0.032,
        ..params
    };

    // 1. 300-point reference table full evaluation (100 rounds = 30,000 solves)
    let t0 = Instant::now();
    let mut last_eval = evaluate_reference_table(&params);
    for _ in 0..99 {
        last_eval = black_box(evaluate_reference_table(black_box(&params)));
    }
    let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / 100.0;

    // 2. Mixed headwind / tailwind / elevation solves (10,000 solves)
    let cases = [
        (10.0, 0.0, 0.0, 65.0),
        (12.0, 2.5, 2.0, 65.0),
        (12.0, -3.0, -2.5, 50.0),
        (6.0, 1.8, -3.5, 45.0),
        (22.0, -1.5, 3.0, 37.0),
        (10.0, 0.0, -4.5, 75.0),
    ];
    let t1 = Instant::now();
    let mut hits = 0usize;
    for i in 0..10_000usize {
        let (dx, dy, w, ang) = cases[i % cases.len()];
        if let Some(sol) = solve_force_for_angle(
            black_box(dx),
            black_box(dy),
            black_box(w),
            black_box(ang),
            black_box(&windy),
            100.0,
            true,
            None,
        ) {
            black_box(sol.force);
            hits += 1;
        }
    }
    let solve_us = t1.elapsed().as_secs_f64() * 1e6 / 10_000.0;

    // 3. Full `recommend_shots` strategy search (500 calls)
    let t2 = Instant::now();
    let mut total_recs = 0usize;
    for _ in 0..500 {
        let recs = recommend_shots(
            black_box(12.0),
            black_box(0.5),
            black_box(-2.5),
            10.0,
            85.0,
            black_box(&params),
            Some(62.0),
        );
        total_recs += black_box(recs.len());
    }
    let rec_us = t2.elapsed().as_secs_f64() * 1e6 / 500.0;

    println!(
        "300pt_table_eval: {:.3} ms/round (MAE={:.5}, RMSE={:.5}, within_0.2={}/{})",
        ref_ms,
        last_eval.mae_force,
        last_eval.rmse_force,
        last_eval.within_02_count,
        last_eval.total_count
    );
    println!("mixed_solve_force: {:.2} us/solve (hits={hits})", solve_us);
    println!(
        "recommend_shots: {:.2} us/call (avg_strategies={:.1})",
        rec_us,
        total_recs as f64 / 500.0
    );
}
