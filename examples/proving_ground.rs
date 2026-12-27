//! Proving ground: deterministic checksums + single-run wall times.
//! `cargo run --release --example proving_ground`
use dcp_core::{Expr, Problem};
use std::time::Instant;

fn qp_simplex(n: usize) -> (f64, f64, usize) {
    // min Σ (xᵢ − cᵢ)² s.t. Σx = 1, x ≥ 0, cᵢ deterministic pseudo-random.
    let mut p = Problem::new();
    let vars: Vec<_> = (0..n)
        .map(|i| p.variable_bounded(&format!("x{i}"), 0.0, 1.0).unwrap())
        .collect();
    let mut obj = Expr::constant(0.0);
    let mut sum = Expr::constant(0.0);
    for (i, &v) in vars.iter().enumerate() {
        let c = ((i * 2654435761usize) % 1000) as f64 / 1000.0;
        obj = obj + Expr::square(Expr::var(v) - c);
        sum = sum + Expr::var(v);
    }
    p.minimize(obj).unwrap();
    p.subject_to(sum.eq(Expr::constant(1.0))).unwrap();
    let sol = p.solve().unwrap();
    (
        sol.x.iter().sum::<f64>() + sol.objective,
        sol.duality_gap,
        sol.iterations,
    )
}

fn max_entropy(n: usize) -> (f64, f64, usize) {
    let mut p = Problem::new();
    let vars: Vec<_> = (0..n)
        .map(|i| p.variable_bounded(&format!("p{i}"), 0.0, 1.0).unwrap())
        .collect();
    let mut obj = Expr::constant(0.0);
    let mut sum = Expr::constant(0.0);
    for &v in &vars {
        obj = obj + Expr::entropy(Expr::var(v));
        sum = sum + Expr::var(v);
    }
    p.maximize(obj).unwrap();
    p.subject_to(sum.eq(Expr::constant(1.0))).unwrap();
    let sol = p.solve().unwrap();
    (sol.objective, sol.duality_gap, sol.iterations)
}

fn main() {
    for n in [8usize, 32, 64, 128] {
        let t0 = Instant::now();
        let (checksum, gap, it) = qp_simplex(n);
        println!(
            "qp_simplex n={n:4} checksum={checksum:.9} gap={gap:.3e} newton_iters={it} wall={:.3}s",
            t0.elapsed().as_secs_f64()
        );
    }
    for n in [8usize, 32, 64] {
        let t0 = Instant::now();
        let (obj, gap, it) = max_entropy(n);
        println!(
            "max_entropy n={n:4} objective={obj:.9} log_n={:.9} gap={gap:.3e} newton_iters={it} wall={:.3}s",
            (n as f64).ln(),
            t0.elapsed().as_secs_f64()
        );
    }
}
