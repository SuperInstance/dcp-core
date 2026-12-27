# dcp-core

Disciplined convex programming for Rust: write the math, and convexity is
checked at construction — a problem that violates the DCP rules is refused
by name, and a problem that passes is solved with a duality-gap
certificate.

## Why it exists

Convex optimization has a rare property: a large class of problems can be
*recognized* as convex by syntactic rules, and then solved to global
optimality with a proof. CVX (MATLAB) and CVXPY (Python) turned that
recognition into a modeling discipline — disciplined convex programming —
and Julia has JuMP/Convex.jl. Rust has excellent conic solvers (Clarabel)
but, as of 2026-12-27, no DCP modeling layer above them
(`convex-optimization-modeling` search on crates.io: 0 hits —
TRENDING-SCOUT survey, SuperInstance/synergy-brainstorming). Agents and
engineers who want to *state* a convex problem in Rust must hand-derive
standard forms, where a sign error silently changes the problem. This
crate is the statement layer: expressions carry inferred curvature and
sign, the rules are enforced when the problem is built, and the solver
returns not just a point but a bound on its distance to optimal.

What it deliberately is not: a large-scale conic solver interface, a MIP
solver, or a general NLP solver. It refuses nonconvex problems rather
than approximating them.

## Theory

**DCP rules.** Every expression has a curvature — constant, affine,
convex, concave, or unknown — and a sign, inferred bottom-up. Sums keep
curvature when both sides agree or one is affine; negation flips it;
constant scaling flips it when the constant is negative; multiplication
of two non-constants is *unknown* (x·y is indefinite, and a product of
nonnegative convex functions is not convex in general — the discipline
refuses to guess). Atoms compose by monotonicity: `exp` is convex
nondecreasing, so `exp(convex)` is convex; `log` is concave
nondecreasing, so `log(concave)` is concave; `inv_pos` is convex
nonincreasing on the positive orthant, so `inv_pos(concave)` is convex;
`square` is convex and monotone away from zero, so it accepts affine
arguments, convex-nonnegative, or concave-nonpositive ones. A problem is
DCP when minimizing a convex objective (or maximizing a concave one)
subject to convex ≤ concave, concave ≥ convex, and affine == affine
constraints. These are the Grant–Boyd–Ye rules; unknown curvature where
convexity is required is a refusal, even if the expression happens to be
convex mathematically — the discipline proves, it does not hope.

**Canonicalization.** Nonsmooth atoms become epigraphs: `abs(x)` is
replaced by an auxiliary `t` with `x ≤ t`, `−x ≤ t`; `max`, `pos`, and
`min` similarly (hypograph for `min`). This is valid exactly where DCP
accepted the expression, because the atom then sits in a position
monotone in the direction that pushes `t` onto the atom's graph at any
optimum. Atom domains become explicit constraints: `log x`, `entropy x`,
`inv_pos x`, `sqrt x`, and `quad_over_lin(x, y)` each generate `−arg ≤ 0`,
enforced strictly by the barrier, so iterates never leave the domain.

**Solver.** Primal barrier interior-point method (Boyd & Vandenberghe,
ch. 11): minimize $t f(x) - \sum_i \log(-g_i(x))$ subject to $Ax = b$ by
Newton's method, increase $t$ fivefold, repeat. Gradients and Hessians
are exact second-order forward-mode automatic differentiation (jets), not
finite differences. The Newton system is solved by Schur complement
through a Cholesky factorization of the barrier Hessian, which stays
conditioned as $t$ grows where the raw KKT matrix does not. Phase I
(minimize slack $s$ subject to $g_i(x) \le s$) finds a strictly feasible
point or proves infeasibility. Two numerical facts shaped the
implementation and are worth knowing: centering subproblems are unbounded
when the feasible region has an interior ray along which $f$ is flat, so
the objective carries a vanishing quadratic regularization
($\varepsilon = 10^{-12}$) whose value at the solution is *added to the
reported gap* — the certificate covers the unregularized problem; and the
Newton decrement has a numerical floor near $10^{-8}$ at large $t$, so
centering stops there, contributing $\sim 10^{-8}/t$ to objective error.

**Certificate.** With $m$ inequalities at final barrier parameter $t$,
the returned point is within $m/t$ of optimal (plus the regularization
term above). `Solution` also reports `max_violation` and `stationarity`:
the KKT residual $\|\nabla f + \sum \lambda_i \nabla g_i + A^T\nu\|$
minimized over $\lambda \ge 0$ by least squares with active-set clipping.

## Worked examples

Portfolio tilt (`examples/basic.rs`, measured 2026-12-27 on ProArt):
closest-to-uniform weights over six assets meeting a 5.5% return floor.

```
weights: ["0.0714", "0.1786", "0.1071", "0.2857", "0.1429", "0.2143"]
objective=0.029761905 duality_gap=4.260e-10 stationarity=3.443e-13 iterations=147
```

The weights are exactly proportional to returns (the analytic solution
shape for this QP), the gap certifies optimality to 4.3e-10, and KKT
stationarity holds to 3.4e-13.

Hand-checkable cases pinned by tests: min $x^2+y^2$ s.t. $x+y\ge1$ gives
$(\frac12,\frac12)$, objective $\frac12$; max-entropy over the simplex
gives the uniform distribution with value $\log n$; min $|x-2|+|x+1|$
gives 3 (epigraph canonicalization); min $-\log x - \log(1-x)$ gives
$x=\frac12$. Refusals pinned by tests: minimizing `sqrt(x)` (concave),
minimizing `x*y` (unknown), `x² ≥ 1` (convex ≥ convex), `x² == 1`
(non-affine equality), infeasible bounds, unbounded linear objective.

Proving ground ([docs/PROVING-GROUND.md](docs/PROVING-GROUND.md)):
simplex QPs and max-entropy problems, checksums/gaps/iteration counts
identical on x86_64 (ProArt) and aarch64 (Jetson AGX Thor), gaps
≤ 8.4e-10 throughout. Honest loss: dense jets make Newton steps O(n³);
n=128 QP takes 30 s on the ProArt. Design center is n ≤ 64.

## API guide

```toml
[dependencies]
dcp-core = "0.1"
```

(Not yet on crates.io at first push; manifest version will match the
registry when the publish sequencer reaches it.)

- `Problem::variable(name)` / `variable_bounded(name, lo, hi)` — declare
  variables; `Problem::var_expr(v)` gives a sign-aware expression.
- `Expr` arithmetic (`+ − * /`, negation, `f64` right-hand sides) and
  atoms: `square abs pos exp log entropy sqrt inv_pos huber max min
  quad_over_lin sum_squares norm2 log_sum_exp`. `expr.curvature()` and
  `expr.sign()` expose the inference.
- `Problem::minimize / maximize(expr)` and
  `Problem::subject_to(expr.le/ge/eq(expr))` — verified immediately;
  violations return `Refusal::ObjectiveNotDcp` /
  `ConstraintNotDcp` naming the curvatures involved.
- `Problem::solve()` — `Solution { x, objective, duality_gap,
  max_violation, stationarity, iterations }`, or `Refusal::Infeasible /
  Unbounded / SolverFailed`.

Costs: expression construction is O(size); each Newton step is O(n³)
dense in total variables (including epigraph auxiliaries); iteration
counts in the proving ground run 17–252 depending on problem shape.

## Honest limitations

- **Dense and small.** No sparsity, no conic standard form, no warm
  starts. n ≫ 128 belongs to Clarabel-class solvers.
- **Unboundedness is heuristic**: declared when the regularized solution
  sits at norm > 1e7 with objective < −1e6. A legitimately huge optimum
  beyond that fence is refused as unbounded; rescale the problem.
- **Infeasibility** is phase-I based with shrinking regularization
  (ε = 1e-4, 1e-6, 1e-8); a problem feasible only within a margin below
  ~1e-8 in constraint units may be declared infeasible.
- `norm2` is regularized inside the root (ε=1e-18) so its gradient is
  finite at the origin; value error < 1e-9.
- No integer variables, no parameters-as-variables (rebuild the problem
  to change data), no differentiation through the solution.
- Not `no_std`.

## Not this? Look next

- If you need **acausal physical modeling** (components, connections,
  DAE simulation), use
  [acausal-core](https://github.com/SuperInstance/acausal-core) — it
  simulates equations; this crate optimizes over them. Recipe: simulate
  a plant there, optimize its operating point here.
- If the objective is a **black box** (no expression, expensive
  evaluations), use
  [bayesopt-core](https://github.com/SuperInstance/bayesopt-core) — DCP
  needs the math stated.
- If the problem is **large sparse conic**, use Clarabel directly; this
  crate's checking layer is the part worth porting to target it.

## Goes with

- [acausal-core](https://github.com/SuperInstance/acausal-core): plant
  model → steady-state operating point optimization here; handoff is
  plain `f64` vectors.
- [sinkhorn-core](https://github.com/SuperInstance/sinkhorn-core):
  optimal transport is a linear program with entropy regularization;
  this crate can state small instances, that crate solves the structure
  at scale with certificates.
- [bayesopt-core](https://github.com/SuperInstance/bayesopt-core):
  tune solver/problem hyperparameters (regularization, atom thresholds)
  against measured gap/iteration counts.

## Help improve / expand

- **Conic canonicalization target** (`src/lib.rs`, `Canon`): emit
  Clarabel-style standard form instead of barrier form for QP/SOCP
  subsets; done = portfolio example solved through the conic path with
  matching objective to 1e-9 in a named test.
- **More atoms**: `power(x, p)` for rational p, `geo_mean`, `harmonic
  mean`, matrix atoms (`log_det` needs an eigensolver — state the
  dependency decision in the PR); each atom needs curvature/sign rules
  plus a hand-checkable test.
- **Sparse jets**: Hessian sparsity from expression structure; done =
  n=128 proving-ground QP under 2 s with identical checksum.
- **Parameter problems**: rebuild-free data updates; done = portfolio
  example re-solved at three return floors without reconstructing
  expressions, objectives matching fresh builds.

## References

- Grant, M. & Boyd, S. "Graph implementations for nonsmooth convex
  programs," in *Recent Advances in Learning and Control* (Springer,
  2008) — the DCP ruleset.
- Diamond, S. & Boyd, S. "CVXPY: A Python-embedded modeling language for
  convex optimization," *JMLR* 17 (2016) — the original whose modeling
  layer this crate ports in miniature.
- Boyd, S. & Vandenberghe, L. *Convex Optimization* (Cambridge, 2004),
  ch. 11 — barrier method, phase I, duality-gap bound m/t.
- Agrawal, A. et al. "A rewriting system for convex optimization
  problems," *J. Control and Decision* 5 (2018) — canonicalization as
  rewriting, the epigraph transforms used here.

License: MIT.
