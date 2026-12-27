//! Portfolio tilt: closest-to-uniform weights meeting a return floor.
//! The solution carries its duality-gap certificate.
use dcp_core::{Expr, Problem};

fn main() {
    let returns = [0.02, 0.05, 0.03, 0.08, 0.04, 0.06];
    let n = returns.len();
    let mut p = Problem::new();
    let vars: Vec<_> = (0..n)
        .map(|i| p.variable_bounded(&format!("w{i}"), 0.0, 1.0).unwrap())
        .collect();
    let mut obj = Expr::constant(0.0);
    let mut sum = Expr::constant(0.0);
    let mut ret = Expr::constant(0.0);
    for (i, &v) in vars.iter().enumerate() {
        obj = obj + Expr::square(Expr::var(v) - 1.0 / n as f64);
        sum = sum + Expr::var(v);
        ret = ret + Expr::var(v) * returns[i];
    }
    p.minimize(obj).unwrap();
    p.subject_to(sum.eq(Expr::constant(1.0))).unwrap();
    p.subject_to(ret.ge(Expr::constant(0.055))).unwrap();
    let sol = p.solve().unwrap();
    println!(
        "weights: {:?}",
        sol.x.iter().map(|w| format!("{w:.4}")).collect::<Vec<_>>()
    );
    println!(
        "objective={:.9} duality_gap={:.3e} stationarity={:.3e} iterations={}",
        sol.objective, sol.duality_gap, sol.stationarity, sol.iterations
    );
}
