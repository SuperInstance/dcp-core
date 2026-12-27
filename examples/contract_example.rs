use dcp_core::{Expr, Problem};

fn main() {
    let mut p = Problem::new();
    let x = p.variable("x");
    let y = p.variable("y");
    p.minimize(Expr::square(Expr::var(x)) + Expr::square(Expr::var(y)))
        .unwrap();
    p.subject_to((Expr::var(x) + Expr::var(y)).ge(Expr::constant(1.0)))
        .unwrap();
    let sol = p.solve().unwrap();
    assert!((sol.objective - 0.5).abs() < 1e-7 && sol.duality_gap < 1e-7);
    println!(
        "x={:?} objective={:.9} gap={:.3e}",
        sol.x, sol.objective, sol.duality_gap
    );
}
