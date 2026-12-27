# dcp-core — contract

Disciplined convex programming: curvature/sign inferred at construction by
DCP rules, non-DCP problems refused by name, epigraph canonicalization,
barrier solver returning a duality-gap certificate. Zero dependencies, MIT.

## Example

Identical code in `examples/contract_example.rs` (compile-verified):

```rust
use dcp_core::{Expr, Problem};
let mut p = Problem::new();
let x = p.variable("x");
let y = p.variable("y");
p.minimize(Expr::square(Expr::var(x)) + Expr::square(Expr::var(y))).unwrap();
p.subject_to((Expr::var(x) + Expr::var(y)).ge(Expr::constant(1.0))).unwrap();
let sol = p.solve().unwrap();
assert!((sol.objective - 0.5).abs() < 1e-7 && sol.duality_gap < 1e-7);
```

## Public signatures

```rust
pub enum Curvature { Constant, Affine, Convex, Concave, Unknown }
pub enum Sign { Nonnegative, Nonpositive, Zero, Unknown }
pub enum Refusal { ObjectiveNotDcp { curvature: Curvature, sense: &'static str },
  ConstraintNotDcp { relation: &'static str, lhs: Curvature, rhs: Curvature },
  NoObjective, Infeasible { slack: f64 }, Unbounded, SolverFailed(String),
  BadVariable(String) }
pub struct Variable(/* opaque */);
pub struct Expr;  // Clone; Add/Sub/Mul/Div/Neg with Expr and f64 rhs; From<f64>
impl Expr { constant(f64) -> Expr; var(Variable) -> Expr;
  curvature(&self) -> Curvature; sign(&self) -> Sign;
  square/abs/pos/exp/log/entropy/sqrt/inv_pos(Expr) -> Expr;
  huber(Expr, f64) -> Expr; max/min(Expr, Expr) -> Expr;
  quad_over_lin(Expr, Expr) -> Expr;
  sum_squares/norm2/log_sum_exp(Vec<Expr>) -> Expr;
  le/ge/eq(self, Expr) -> Constraint }
impl Problem { new() -> Problem; variable(&mut self, &str) -> Variable;
  variable_bounded(&mut self, &str, f64, f64) -> Result<Variable, Refusal>;
  var_expr(&self, Variable) -> Expr;
  minimize(&mut self, Expr) -> Result<(), Refusal>;
  maximize(&mut self, Expr) -> Result<(), Refusal>;
  subject_to(&mut self, Constraint) -> Result<(), Refusal>;
  solve(&self) -> Result<Solution, Refusal> }
pub struct Solution { pub x: Vec<f64>, pub objective: f64,
  pub duality_gap: f64, pub max_violation: f64, pub stationarity: f64,
  pub iterations: usize }
```

## Refusals / errors

`ObjectiveNotDcp` (minimize non-convex / maximize non-concave, curvature
named), `ConstraintNotDcp` (`<=` needs convex≤concave, `>=` concave≥convex,
`==` affine==affine), `NoObjective`, `Infeasible { slack }` (phase-I
minimum maximum violation), `Unbounded` (heuristic: regularized solution
at norm >1e7 with objective <−1e6), `SolverFailed`, `BadVariable`
(duplicate name, empty/NaN bounds). No panics on problem input.

## Invariants guaranteed

- Accepted problems are convex by construction (DCP rules); refused ones
  name the violated rule. Unknown curvature is refused, never guessed.
- `duality_gap` bounds distance to optimal: m/t barrier bound plus the
  1e-12 regularization value at the solution.
- Atom domains (log/entropy/inv_pos/sqrt/quad_over_lin) are enforced as
  constraints; solutions are strictly feasible up to equality residual.
- `stationarity` is the KKT residual minimized over multipliers λ≥0.

## When NOT to use

Large sparse conic problems (n ≫ 128): use Clarabel-class solvers.
Integer/mixed-integer: use a MIP solver. Nonconvex: this crate refuses by
design — use a general NLP solver, or bayesopt-core for black-box tuning.
