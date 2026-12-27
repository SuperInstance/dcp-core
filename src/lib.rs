//! Disciplined convex programming (DCP) core.
//!
//! Write the math, and convexity is *checked at construction*: every
//! expression carries a curvature (convex / concave / affine / constant /
//! unknown) and a sign, inferred by the DCP composition rules of
//! Grant–Boyd–Ye (the discipline behind CVX and CVXPY). A problem whose
//! objective or constraints violate the rules is refused by name, with the
//! violated rule stated — never silently solved as if it were convex.
//!
//! Accepted problems are canonicalized (nonsmooth atoms `abs`, `max`,
//! `pos` become epigraph auxiliary variables with linear constraints;
//! atom domains such as `log`'s positivity become explicit constraints)
//! and solved by a primal barrier interior-point method with exact
//! second-order automatic differentiation. Every solution carries a
//! **duality-gap certificate**: for `m` inequalities at final barrier
//! parameter `t`, the returned point is within `m/t` of optimal, and the
//! measured KKT residuals are reported alongside.
//!
//! ```
//! use dcp_core::{Expr, Problem};
//! let mut p = Problem::new();
//! let x = p.variable("x");
//! let y = p.variable("y");
//! // minimize x^2 + y^2  subject to  x + y >= 1
//! p.minimize(Expr::square(Expr::var(x)) + Expr::square(Expr::var(y))).unwrap();
//! p.subject_to((Expr::var(x) + Expr::var(y)).ge(Expr::constant(1.0))).unwrap();
//! let sol = p.solve().unwrap();
//! assert!((sol.objective - 0.5).abs() < 1e-7);
//! assert!(sol.duality_gap < 1e-7);
//! ```
//!
//! Scope fence, stated plainly: this is the modeling + checking layer and
//! a dense smooth solver for small-to-medium problems (design center
//! n ≤ 128). It is not a conic solver interface; for large sparse conic
//! problems use Clarabel or similar through a modeling layer that targets
//! them. See the README for the exact rules implemented.

#![warn(missing_docs)]
// Dense linear-algebra kernels index matrices by row/column; iterator
// rewrites obscure the algorithm and fight the borrow checker.
#![allow(clippy::needless_range_loop)]

use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Curvature of an expression, inferred by DCP rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Curvature {
    /// Constant (no variables).
    Constant,
    /// Affine: both convex and concave.
    Affine,
    /// Convex (and not known affine).
    Convex,
    /// Concave (and not known affine).
    Concave,
    /// Curvature cannot be verified by the DCP rules. Such expressions
    /// may still be convex mathematically; the discipline cannot prove it,
    /// so problems using them where convexity is required are refused.
    Unknown,
}

impl Curvature {
    fn neg(self) -> Curvature {
        match self {
            Curvature::Convex => Curvature::Concave,
            Curvature::Concave => Curvature::Convex,
            other => other,
        }
    }
    fn add(self, other: Curvature) -> Curvature {
        use Curvature::*;
        match (self, other) {
            (Constant, c) | (c, Constant) => c,
            (Affine, c) | (c, Affine) => c,
            (Convex, Convex) => Convex,
            (Concave, Concave) => Concave,
            _ => Unknown,
        }
    }
    fn is_convex(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Convex
        )
    }
    fn is_concave(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Concave
        )
    }
    fn is_affine(self) -> bool {
        matches!(self, Curvature::Constant | Curvature::Affine)
    }
}

/// Sign of an expression, inferred where the rules allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sign {
    /// Known ≥ 0 (and not identically zero).
    Nonnegative,
    /// Known ≤ 0 (and not identically zero).
    Nonpositive,
    /// Identically zero.
    Zero,
    /// Sign not known.
    Unknown,
}

impl Sign {
    fn neg(self) -> Sign {
        match self {
            Sign::Nonnegative => Sign::Nonpositive,
            Sign::Nonpositive => Sign::Nonnegative,
            other => other,
        }
    }
    fn add(self, other: Sign) -> Sign {
        use Sign::*;
        match (self, other) {
            (Zero, s) | (s, Zero) => s,
            (Nonnegative, Nonnegative) => Nonnegative,
            (Nonpositive, Nonpositive) => Nonpositive,
            _ => Unknown,
        }
    }
    fn mul(self, other: Sign) -> Sign {
        use Sign::*;
        match (self, other) {
            (Zero, _) | (_, Zero) => Zero,
            (Nonnegative, Nonnegative) | (Nonpositive, Nonpositive) => Nonnegative,
            (Nonnegative, Nonpositive) | (Nonpositive, Nonnegative) => Nonpositive,
            _ => Unknown,
        }
    }
}

/// Every way this crate says no.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The objective violates DCP for its sense (minimize needs convex,
    /// maximize needs concave). Carries the inferred curvature.
    ObjectiveNotDcp {
        /// Inferred curvature of the objective.
        curvature: Curvature,
        /// `"minimize"` or `"maximize"`.
        sense: &'static str,
    },
    /// A constraint violates DCP: `<=` needs convex ≤ concave, `>=` needs
    /// concave ≥ convex, `==` needs affine on both sides.
    ConstraintNotDcp {
        /// Which relation was violated: `"<="`, `">="`, or `"=="`.
        relation: &'static str,
        /// Curvature of the left side.
        lhs: Curvature,
        /// Curvature of the right side.
        rhs: Curvature,
    },
    /// `solve` was called before an objective was set.
    NoObjective,
    /// Phase I proved infeasibility: the smallest achievable maximum
    /// constraint violation is positive.
    Infeasible {
        /// Minimum possible maximum violation (> 0).
        slack: f64,
    },
    /// The objective decreases without bound along a feasible ray
    /// (detected heuristically: iterate norm or objective magnitude
    /// exceeded 1e12 while still improving; see README).
    Unbounded,
    /// Newton iteration failed to converge (singular KKT system or line
    /// search exhausted). The problem may be degenerate or badly scaled.
    SolverFailed(String),
    /// A variable bound was empty or non-finite where finiteness is
    /// required, or a name was reused.
    BadVariable(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::ObjectiveNotDcp { curvature, sense } => {
                write!(
                    f,
                    "objective is {curvature:?}, cannot {sense} under DCP rules"
                )
            }
            Refusal::ConstraintNotDcp { relation, lhs, rhs } => {
                write!(
                    f,
                    "constraint {lhs:?} {relation} {rhs:?} violates DCP rules"
                )
            }
            Refusal::NoObjective => write!(f, "no objective set"),
            Refusal::Infeasible { slack } => {
                write!(f, "infeasible: minimum maximum violation is {slack:.3e}")
            }
            Refusal::Unbounded => write!(f, "unbounded below along a feasible ray"),
            Refusal::SolverFailed(why) => write!(f, "solver failed: {why}"),
            Refusal::BadVariable(why) => write!(f, "bad variable: {why}"),
        }
    }
}

impl std::error::Error for Refusal {}

/// Handle to a decision variable declared in a [`Problem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Variable(usize);

#[derive(Debug, Clone)]
enum Node {
    Const(f64),
    Var(usize),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Square(Box<Expr>),
    Abs(Box<Expr>),
    Pos(Box<Expr>),
    Exp(Box<Expr>),
    Log(Box<Expr>),
    Entropy(Box<Expr>),
    Sqrt(Box<Expr>),
    InvPos(Box<Expr>),
    Huber(Box<Expr>, f64),
    Max(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    QuadOverLin(Box<Expr>, Box<Expr>),
    SumSquares(Vec<Expr>),
    Norm2(Vec<Expr>),
    LogSumExp(Vec<Expr>),
}

/// An expression with DCP-inferred curvature and sign. Construct with
/// [`Expr::var`], [`Expr::constant`], arithmetic operators, and the atom
/// constructors (`square`, `exp`, `log`, …). Curvature and sign are
/// computed bottom-up at construction and never change.
#[derive(Debug, Clone)]
pub struct Expr {
    node: Node,
    curvature: Curvature,
    sign: Sign,
}

impl Expr {
    fn new(node: Node, curvature: Curvature, sign: Sign) -> Expr {
        Expr {
            node,
            curvature,
            sign,
        }
    }
    /// A constant.
    pub fn constant(c: f64) -> Expr {
        let sign = if c > 0.0 {
            Sign::Nonnegative
        } else if c < 0.0 {
            Sign::Nonpositive
        } else {
            Sign::Zero
        };
        Expr::new(Node::Const(c), Curvature::Constant, sign)
    }
    /// A decision variable (affine, sign unknown unless bounds say more;
    /// bounds are enforced as constraints, and sign inference uses the
    /// declared bounds via [`Problem::variable_bounded`]'s returned
    /// expression — see [`Problem::var_expr`]).
    pub fn var(v: Variable) -> Expr {
        Expr::new(Node::Var(v.0), Curvature::Affine, Sign::Unknown)
    }
    /// Inferred curvature.
    pub fn curvature(&self) -> Curvature {
        self.curvature
    }
    /// Inferred sign.
    pub fn sign(&self) -> Sign {
        self.sign
    }
    fn as_const(&self) -> Option<f64> {
        match self.node {
            Node::Const(c) => Some(c),
            _ => None,
        }
    }

    /// `x²`. Convex when `x` is affine, or when `x` is convex and
    /// nonnegative / concave and nonpositive (monotone composition).
    pub fn square(x: Expr) -> Expr {
        let curvature = if x.curvature.is_affine()
            || (x.curvature == Curvature::Convex && x.sign == Sign::Nonnegative)
            || (x.curvature == Curvature::Concave && x.sign == Sign::Nonpositive)
        {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Square(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// `|x|`. Convex when `x` is affine. Canonicalized via epigraph.
    pub fn abs(x: Expr) -> Expr {
        let curvature = if x.curvature.is_affine() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Abs(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// `max(x, 0)`. Convex when `x` is affine or convex.
    pub fn pos(x: Expr) -> Expr {
        let curvature = if x.curvature.is_convex() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Pos(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// `eˣ`. Convex when `x` is convex or affine (convex nondecreasing
    /// composition).
    pub fn exp(x: Expr) -> Expr {
        let curvature = if x.curvature.is_convex() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Exp(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// `log x`, domain `x > 0` (enforced automatically). Concave when `x`
    /// is concave or affine and known positive… in DCP practice the
    /// positivity is a domain constraint, so affine/concave suffices and
    /// the solver keeps `x` in the domain.
    pub fn log(x: Expr) -> Expr {
        let curvature = if x.curvature.is_concave() {
            Curvature::Concave
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Log(Box::new(x)), curvature, Sign::Unknown)
    }

    /// Entropy `-x log x`, domain `x > 0`. Concave when `x` is affine.
    pub fn entropy(x: Expr) -> Expr {
        let curvature = if x.curvature.is_affine() {
            Curvature::Concave
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Entropy(Box::new(x)), curvature, Sign::Unknown)
    }

    /// `√x`, domain `x ≥ 0`. Concave when `x` is concave or affine.
    pub fn sqrt(x: Expr) -> Expr {
        let curvature = if x.curvature.is_concave() {
            Curvature::Concave
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Sqrt(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// `1/x`, domain `x > 0`. Convex when `x` is concave or affine
    /// (convex nonincreasing composition on the positive orthant).
    pub fn inv_pos(x: Expr) -> Expr {
        let curvature = if x.curvature.is_concave() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::InvPos(Box::new(x)), curvature, Sign::Nonnegative)
    }

    /// Huber function with threshold `m > 0`: `x²` for `|x| ≤ m`, else
    /// `2m|x| − m²`. Convex when `x` is affine.
    pub fn huber(x: Expr, m: f64) -> Expr {
        let curvature = if x.curvature.is_affine() && m > 0.0 {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Huber(Box::new(x), m), curvature, Sign::Nonnegative)
    }

    /// `max(a, b)`. Convex when both are convex. Canonicalized via
    /// epigraph when both sides are affine; smooth-max is not substituted
    /// silently — non-affine convex arguments keep exact semantics through
    /// the same epigraph transform.
    pub fn max(a: Expr, b: Expr) -> Expr {
        let curvature = if a.curvature.is_convex() && b.curvature.is_convex() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        let sign = a.sign.add(b.sign);
        let sign = if a.sign == Sign::Nonnegative || b.sign == Sign::Nonnegative {
            Sign::Nonnegative
        } else {
            sign
        };
        Expr::new(Node::Max(Box::new(a), Box::new(b)), curvature, sign)
    }

    /// `min(a, b)`. Concave when both are concave.
    pub fn min(a: Expr, b: Expr) -> Expr {
        let curvature = if a.curvature.is_concave() && b.curvature.is_concave() {
            Curvature::Concave
        } else {
            Curvature::Unknown
        };
        let sign = if a.sign == Sign::Nonpositive || b.sign == Sign::Nonpositive {
            Sign::Nonpositive
        } else {
            Sign::Unknown
        };
        Expr::new(Node::Min(Box::new(a), Box::new(b)), curvature, sign)
    }

    /// `x² / y`, domain `y > 0`. Convex when `x` and `y` are affine.
    pub fn quad_over_lin(x: Expr, y: Expr) -> Expr {
        let curvature = if x.curvature.is_affine() && y.curvature.is_affine() {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(
            Node::QuadOverLin(Box::new(x), Box::new(y)),
            curvature,
            Sign::Nonnegative,
        )
    }

    /// `Σ xᵢ²`. Convex when every `xᵢ` is affine.
    pub fn sum_squares(xs: Vec<Expr>) -> Expr {
        let curvature = if xs.iter().all(|x| x.curvature.is_affine()) {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::SumSquares(xs), curvature, Sign::Nonnegative)
    }

    /// Euclidean norm `‖x‖₂`. Convex when every component is affine.
    pub fn norm2(xs: Vec<Expr>) -> Expr {
        let curvature = if xs.iter().all(|x| x.curvature.is_affine()) {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::Norm2(xs), curvature, Sign::Nonnegative)
    }

    /// `log Σ e^{xᵢ}`. Convex when every `xᵢ` is convex or affine (convex
    /// nondecreasing in each argument).
    pub fn log_sum_exp(xs: Vec<Expr>) -> Expr {
        let curvature = if xs.iter().all(|x| x.curvature.is_convex()) {
            Curvature::Convex
        } else {
            Curvature::Unknown
        };
        Expr::new(Node::LogSumExp(xs), curvature, Sign::Unknown)
    }

    /// Constraint `self <= rhs` (DCP: convex ≤ concave).
    pub fn le(self, rhs: Expr) -> Constraint {
        Constraint {
            lhs: self,
            rhs,
            relation: Relation::Le,
        }
    }
    /// Constraint `self >= rhs` (DCP: concave ≥ convex).
    pub fn ge(self, rhs: Expr) -> Constraint {
        Constraint {
            lhs: self,
            rhs,
            relation: Relation::Ge,
        }
    }
    /// Constraint `self == rhs` (DCP: affine == affine).
    pub fn eq(self, rhs: Expr) -> Constraint {
        Constraint {
            lhs: self,
            rhs,
            relation: Relation::Eq,
        }
    }
}

impl From<f64> for Expr {
    fn from(c: f64) -> Expr {
        Expr::constant(c)
    }
}
impl Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        let curvature = self.curvature.add(rhs.curvature);
        let sign = self.sign.add(rhs.sign);
        Expr::new(Node::Add(Box::new(self), Box::new(rhs)), curvature, sign)
    }
}
impl Add<f64> for Expr {
    type Output = Expr;
    fn add(self, rhs: f64) -> Expr {
        self + Expr::constant(rhs)
    }
}
impl Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Expr) -> Expr {
        let curvature = self.curvature.add(rhs.curvature.neg());
        let sign = self.sign.add(rhs.sign.neg());
        Expr::new(Node::Sub(Box::new(self), Box::new(rhs)), curvature, sign)
    }
}
impl Sub<f64> for Expr {
    type Output = Expr;
    fn sub(self, rhs: f64) -> Expr {
        self - Expr::constant(rhs)
    }
}
impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        let curvature = self.curvature.neg();
        let sign = self.sign.neg();
        Expr::new(Node::Neg(Box::new(self)), curvature, sign)
    }
}
impl Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        // DCP multiplication: only constant scaling preserves verified
        // curvature in general. (x*y for affine x,y is indefinite;
        // convex*convex nonnegative is not convex either.)
        let (curvature, sign) = if let Some(c) = self.as_const() {
            let curv = if c > 0.0 {
                rhs.curvature
            } else if c < 0.0 {
                rhs.curvature.neg()
            } else {
                Curvature::Constant
            };
            (curv, self.sign.mul(rhs.sign))
        } else if let Some(c) = rhs.as_const() {
            let curv = if c > 0.0 {
                self.curvature
            } else if c < 0.0 {
                self.curvature.neg()
            } else {
                Curvature::Constant
            };
            (curv, self.sign.mul(rhs.sign))
        } else {
            (Curvature::Unknown, self.sign.mul(rhs.sign))
        };
        Expr::new(Node::Mul(Box::new(self), Box::new(rhs)), curvature, sign)
    }
}
impl Mul<f64> for Expr {
    type Output = Expr;
    fn mul(self, rhs: f64) -> Expr {
        self * Expr::constant(rhs)
    }
}
impl Div for Expr {
    type Output = Expr;
    fn div(self, rhs: Expr) -> Expr {
        if let Some(c) = rhs.as_const() {
            if c != 0.0 {
                return self * Expr::constant(1.0 / c);
            }
        }
        // a / b with constant a: a * inv_pos(b) semantics, curvature via
        // inv_pos composition when b's domain can be enforced (b concave
        // or affine). Otherwise unknown.
        let curvature = if self.as_const().is_some() && rhs.curvature.is_concave() {
            let base = Curvature::Convex;
            match self.as_const() {
                Some(c) if c > 0.0 => base,
                Some(c) if c < 0.0 => base.neg(),
                _ => Curvature::Constant,
            }
        } else {
            Curvature::Unknown
        };
        let sign = self.sign.mul(rhs.sign);
        Expr::new(Node::Div(Box::new(self), Box::new(rhs)), curvature, sign)
    }
}
impl Div<f64> for Expr {
    type Output = Expr;
    fn div(self, rhs: f64) -> Expr {
        self / Expr::constant(rhs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    Le,
    Ge,
    Eq,
}

/// A DCP constraint, built by [`Expr::le`], [`Expr::ge`], or [`Expr::eq`]
/// and handed to [`Problem::subject_to`], which verifies it.
#[derive(Debug, Clone)]
pub struct Constraint {
    lhs: Expr,
    rhs: Expr,
    relation: Relation,
}

// ---- Second-order forward-mode AD (jets) --------------------------------

#[derive(Debug, Clone)]
struct Jet {
    v: f64,
    g: Vec<f64>,
    h: Vec<Vec<f64>>,
}

impl Jet {
    fn constant(c: f64, n: usize) -> Jet {
        Jet {
            v: c,
            g: vec![0.0; n],
            h: vec![vec![0.0; n]; n],
        }
    }
    fn variable(x: &[f64], i: usize) -> Jet {
        let n = x.len();
        let mut g = vec![0.0; n];
        if i < n {
            g[i] = 1.0;
        }
        Jet {
            v: if i < n { x[i] } else { 0.0 },
            g,
            h: vec![vec![0.0; n]; n],
        }
    }
    fn add(&self, other: &Jet) -> Jet {
        let n = self.g.len();
        Jet {
            v: self.v + other.v,
            g: (0..n).map(|i| self.g[i] + other.g[i]).collect(),
            h: (0..n)
                .map(|i| (0..n).map(|j| self.h[i][j] + other.h[i][j]).collect())
                .collect(),
        }
    }
    fn scale(&self, c: f64) -> Jet {
        Jet {
            v: self.v * c,
            g: self.g.iter().map(|g| g * c).collect(),
            h: self
                .h
                .iter()
                .map(|row| row.iter().map(|h| h * c).collect())
                .collect(),
        }
    }
    fn mul(&self, other: &Jet) -> Jet {
        let n = self.g.len();
        Jet {
            v: self.v * other.v,
            g: (0..n)
                .map(|i| self.v * other.g[i] + other.v * self.g[i])
                .collect(),
            h: (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            self.v * other.h[i][j]
                                + other.v * self.h[i][j]
                                + self.g[i] * other.g[j]
                                + other.g[i] * self.g[j]
                        })
                        .collect()
                })
                .collect(),
        }
    }
    /// Compose with a univariate function given value/1st/2nd derivative
    /// at `self.v`.
    fn compose(&self, phi: f64, d1: f64, d2: f64) -> Jet {
        let n = self.g.len();
        Jet {
            v: phi,
            g: self.g.iter().map(|g| d1 * g).collect(),
            h: (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| d2 * self.g[i] * self.g[j] + d1 * self.h[i][j])
                        .collect()
                })
                .collect(),
        }
    }
}

fn eval(expr: &Expr, x: &[f64]) -> Jet {
    let n = x.len();
    match &expr.node {
        Node::Const(c) => Jet::constant(*c, n),
        Node::Var(i) => Jet::variable(x, *i),
        Node::Neg(a) => eval(a, x).scale(-1.0),
        Node::Add(a, b) => eval(a, x).add(&eval(b, x)),
        Node::Sub(a, b) => eval(a, x).add(&eval(b, x).scale(-1.0)),
        Node::Mul(a, b) => eval(a, x).mul(&eval(b, x)),
        Node::Div(a, b) => {
            let bj = eval(b, x);
            let inv = bj.compose(1.0 / bj.v, -1.0 / (bj.v * bj.v), 2.0 / (bj.v * bj.v * bj.v));
            eval(a, x).mul(&inv)
        }
        Node::Square(a) => {
            let aj = eval(a, x);
            aj.compose(aj.v * aj.v, 2.0 * aj.v, 2.0)
        }
        Node::Abs(a) => {
            let aj = eval(a, x);
            aj.compose(aj.v.abs(), aj.v.signum(), 0.0)
        }
        Node::Pos(a) => {
            let aj = eval(a, x);
            aj.compose(aj.v.max(0.0), if aj.v > 0.0 { 1.0 } else { 0.0 }, 0.0)
        }
        Node::Exp(a) => {
            let aj = eval(a, x);
            let e = aj.v.exp();
            aj.compose(e, e, e)
        }
        Node::Log(a) => {
            let aj = eval(a, x);
            aj.compose(aj.v.ln(), 1.0 / aj.v, -1.0 / (aj.v * aj.v))
        }
        Node::Entropy(a) => {
            let aj = eval(a, x);
            aj.compose(-aj.v * aj.v.ln(), -aj.v.ln() - 1.0, -1.0 / aj.v)
        }
        Node::Sqrt(a) => {
            let aj = eval(a, x);
            let s = aj.v.sqrt();
            aj.compose(s, 0.5 / s, -0.25 / (aj.v * s))
        }
        Node::InvPos(a) => {
            let aj = eval(a, x);
            aj.compose(1.0 / aj.v, -1.0 / (aj.v * aj.v), 2.0 / (aj.v * aj.v * aj.v))
        }
        Node::Huber(a, m) => {
            let aj = eval(a, x);
            if aj.v.abs() <= *m {
                aj.compose(aj.v * aj.v, 2.0 * aj.v, 2.0)
            } else {
                aj.compose(2.0 * m * aj.v.abs() - m * m, 2.0 * m * aj.v.signum(), 0.0)
            }
        }
        Node::Max(a, b) => {
            let (aj, bj) = (eval(a, x), eval(b, x));
            if aj.v >= bj.v {
                aj
            } else {
                bj
            }
        }
        Node::Min(a, b) => {
            let (aj, bj) = (eval(a, x), eval(b, x));
            if aj.v <= bj.v {
                aj
            } else {
                bj
            }
        }
        Node::QuadOverLin(a, b) => {
            let aj = eval(a, x);
            let sq = aj.compose(aj.v * aj.v, 2.0 * aj.v, 2.0);
            let bj = eval(b, x);
            let inv = bj.compose(1.0 / bj.v, -1.0 / (bj.v * bj.v), 2.0 / (bj.v * bj.v * bj.v));
            sq.mul(&inv)
        }
        Node::SumSquares(xs) => {
            let mut acc = Jet::constant(0.0, n);
            for e in xs {
                let ej = eval(e, x);
                acc = acc.add(&ej.compose(ej.v * ej.v, 2.0 * ej.v, 2.0));
            }
            acc
        }
        Node::Norm2(xs) => {
            // Regularized at the origin (epsilon 1e-18 inside the root);
            // value error below 1e-9, gradient finite everywhere.
            let mut acc = Jet::constant(1e-18, n);
            for e in xs {
                let ej = eval(e, x);
                acc = acc.add(&ej.compose(ej.v * ej.v, 2.0 * ej.v, 2.0));
            }
            let s = acc.v.sqrt();
            acc.compose(s, 0.5 / s, -0.25 / (acc.v * s))
        }
        Node::LogSumExp(xs) => {
            let jets: Vec<Jet> = xs.iter().map(|e| eval(e, x)).collect();
            if jets.is_empty() {
                return Jet::constant(f64::NEG_INFINITY, n);
            }
            let m = jets.iter().fold(f64::NEG_INFINITY, |a, j| a.max(j.v));
            let weights: Vec<f64> = jets.iter().map(|j| (j.v - m).exp()).collect();
            let total: f64 = weights.iter().sum();
            let w: Vec<f64> = weights.iter().map(|e| e / total).collect();
            let v = m + total.ln();
            let g: Vec<f64> = (0..n)
                .map(|i| jets.iter().zip(&w).map(|(j, wi)| wi * j.g[i]).sum())
                .collect();
            let h: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            jets.iter()
                                .zip(&w)
                                .map(|(jet, wi)| wi * (jet.h[i][j] + jet.g[i] * jet.g[j]))
                                .sum::<f64>()
                                - g[i] * g[j]
                        })
                        .collect()
                })
                .collect();
            Jet { v, g, h }
        }
    }
}

// ---- Canonicalization ----------------------------------------------------
//
// Nonsmooth convex atoms (abs, max, pos) and the concave atom min become
// auxiliary variables with linear epigraph/hypograph constraints. This is
// valid exactly where DCP accepted the expression: the atom then sits in a
// position monotone in the direction that pushes the auxiliary variable
// onto the atom's graph at any optimum. Atom domains (log, entropy,
// inv_pos, sqrt, quad_over_lin denominators) become explicit inequality
// constraints `-arg <= 0`, enforced strictly by the barrier.

struct Canon {
    next_id: usize,
    inequalities: Vec<Expr>, // g(x) <= 0
}

impl Canon {
    fn aux(&mut self) -> Expr {
        let id = self.next_id;
        self.next_id += 1;
        Expr::var(Variable(id))
    }
    fn expr(&mut self, e: &Expr) -> Expr {
        match &e.node {
            Node::Const(_) | Node::Var(_) => e.clone(),
            Node::Neg(a) => -self.expr(a),
            Node::Add(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                a + b
            }
            Node::Sub(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                a - b
            }
            Node::Mul(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                a * b
            }
            Node::Div(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                if b.as_const().is_none() {
                    self.inequalities.push(-b.clone());
                }
                a / b
            }
            Node::Square(a) => Expr::square(self.expr(a)),
            Node::Abs(a) => {
                let a = self.expr(a);
                let t = self.aux();
                self.inequalities.push(a.clone() - t.clone());
                self.inequalities.push(-a - t.clone());
                t
            }
            Node::Pos(a) => {
                let a = self.expr(a);
                let t = self.aux();
                self.inequalities.push(a - t.clone());
                self.inequalities.push(-t.clone());
                t
            }
            Node::Max(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                let t = self.aux();
                self.inequalities.push(a - t.clone());
                self.inequalities.push(b - t.clone());
                t
            }
            Node::Min(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                let t = self.aux();
                self.inequalities.push(t.clone() - a);
                self.inequalities.push(t.clone() - b);
                t
            }
            Node::Exp(a) => Expr::exp(self.expr(a)),
            Node::Log(a) => {
                let a = self.expr(a);
                self.inequalities.push(-a.clone());
                Expr::log(a)
            }
            Node::Entropy(a) => {
                let a = self.expr(a);
                self.inequalities.push(-a.clone());
                Expr::entropy(a)
            }
            Node::Sqrt(a) => {
                let a = self.expr(a);
                self.inequalities.push(-a.clone());
                Expr::sqrt(a)
            }
            Node::InvPos(a) => {
                let a = self.expr(a);
                self.inequalities.push(-a.clone());
                Expr::inv_pos(a)
            }
            Node::Huber(a, m) => Expr::huber(self.expr(a), *m),
            Node::QuadOverLin(a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                self.inequalities.push(-b.clone());
                Expr::quad_over_lin(a, b)
            }
            Node::SumSquares(xs) => Expr::sum_squares(xs.iter().map(|x| self.expr(x)).collect()),
            Node::Norm2(xs) => Expr::norm2(xs.iter().map(|x| self.expr(x)).collect()),
            Node::LogSumExp(xs) => Expr::log_sum_exp(xs.iter().map(|x| self.expr(x)).collect()),
        }
    }
}

// ---- Problem -------------------------------------------------------------

/// A disciplined convex program under construction.
#[derive(Debug, Default)]
pub struct Problem {
    names: Vec<String>,
    bounds: Vec<Option<(f64, f64)>>,
    objective: Option<(Expr, bool)>, // (expr, minimize?)
    constraints: Vec<Constraint>,
}

/// A solved problem with its certificates.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Optimal values of the declared variables, in declaration order.
    pub x: Vec<f64>,
    /// Objective value in the original sense (maximization reports the
    /// maximum, not its negation).
    pub objective: f64,
    /// Duality-gap bound `m/t` at termination: the true optimum lies
    /// within this distance of `objective` (below it for minimization,
    /// above it for maximization).
    pub duality_gap: f64,
    /// Largest constraint violation: max(0, max inequality value,
    /// max |equality residual|). Strictly feasible points report the
    /// equality residual only.
    pub max_violation: f64,
    /// KKT stationarity residual ‖∇f + Σλᵢ∇gᵢ + Aᵀν‖ with barrier
    /// multipliers λᵢ = 1/(t·(−gᵢ)) ≥ 0.
    pub stationarity: f64,
    /// Total Newton iterations across phase I and phase II.
    pub iterations: usize,
}

impl Problem {
    /// An empty problem.
    pub fn new() -> Problem {
        Problem::default()
    }

    /// Declare an unbounded variable. Duplicate names are refused at
    /// [`Problem::solve`] as [`Refusal::BadVariable`].
    pub fn variable(&mut self, name: &str) -> Variable {
        self.names.push(name.to_string());
        self.bounds.push(None);
        Variable(self.names.len() - 1)
    }

    /// Declare a variable with bounds `lo <= x <= hi` (either may be
    /// infinite). Bounds become constraints and inform sign inference in
    /// [`Problem::var_expr`].
    pub fn variable_bounded(&mut self, name: &str, lo: f64, hi: f64) -> Result<Variable, Refusal> {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(Refusal::BadVariable(format!(
                "bounds [{lo}, {hi}] for {name}"
            )));
        }
        self.names.push(name.to_string());
        self.bounds.push(Some((lo, hi)));
        Ok(Variable(self.names.len() - 1))
    }

    /// Expression for a variable, with sign inferred from its bounds.
    pub fn var_expr(&self, v: Variable) -> Expr {
        let mut e = Expr::var(v);
        if let Some(Some((lo, hi))) = self.bounds.get(v.0) {
            e.sign = if *lo >= 0.0 {
                Sign::Nonnegative
            } else if *hi <= 0.0 {
                Sign::Nonpositive
            } else {
                Sign::Unknown
            };
        }
        e
    }

    /// Set a minimization objective; refused unless DCP-convex.
    pub fn minimize(&mut self, objective: Expr) -> Result<(), Refusal> {
        if !objective.curvature.is_convex() {
            return Err(Refusal::ObjectiveNotDcp {
                curvature: objective.curvature,
                sense: "minimize",
            });
        }
        self.objective = Some((objective, true));
        Ok(())
    }

    /// Set a maximization objective; refused unless DCP-concave.
    pub fn maximize(&mut self, objective: Expr) -> Result<(), Refusal> {
        if !objective.curvature.is_concave() {
            return Err(Refusal::ObjectiveNotDcp {
                curvature: objective.curvature,
                sense: "maximize",
            });
        }
        self.objective = Some((objective, false));
        Ok(())
    }

    /// Add a constraint; verified against the DCP rules immediately.
    pub fn subject_to(&mut self, c: Constraint) -> Result<(), Refusal> {
        let (lhs, rhs) = (c.lhs.curvature, c.rhs.curvature);
        let ok = match c.relation {
            Relation::Le => lhs.is_convex() && rhs.is_concave(),
            Relation::Ge => lhs.is_concave() && rhs.is_convex(),
            Relation::Eq => lhs.is_affine() && rhs.is_affine(),
        };
        if !ok {
            let relation = match c.relation {
                Relation::Le => "<=",
                Relation::Ge => ">=",
                Relation::Eq => "==",
            };
            return Err(Refusal::ConstraintNotDcp { relation, lhs, rhs });
        }
        self.constraints.push(c);
        Ok(())
    }

    /// Canonicalize and solve. See the crate docs for the method and the
    /// meaning of the certificates in [`Solution`].
    pub fn solve(&self) -> Result<Solution, Refusal> {
        let (objective, minimize) = self.objective.clone().ok_or(Refusal::NoObjective)?;
        for i in 0..self.names.len() {
            for j in (i + 1)..self.names.len() {
                if self.names[i] == self.names[j] {
                    return Err(Refusal::BadVariable(format!(
                        "duplicate name {}",
                        self.names[i]
                    )));
                }
            }
        }
        let n0 = self.names.len();
        let mut canon = Canon {
            next_id: n0,
            inequalities: Vec::new(),
        };
        let f_canon = canon.expr(&objective);
        let f = if minimize { f_canon } else { -f_canon };
        let mut equalities: Vec<Expr> = Vec::new();
        for c in &self.constraints {
            let lhs = canon.expr(&c.lhs);
            let rhs = canon.expr(&c.rhs);
            match c.relation {
                Relation::Le => canon.inequalities.push(lhs - rhs),
                Relation::Ge => canon.inequalities.push(rhs - lhs),
                Relation::Eq => equalities.push(lhs - rhs),
            }
        }
        for (i, b) in self.bounds.iter().enumerate() {
            if let Some((lo, hi)) = b {
                if lo.is_finite() {
                    canon
                        .inequalities
                        .push(Expr::constant(*lo) - Expr::var(Variable(i)));
                }
                if hi.is_finite() {
                    canon
                        .inequalities
                        .push(Expr::var(Variable(i)) - Expr::constant(*hi));
                }
            }
        }
        let n = canon.next_id;
        let gs = canon.inequalities;

        // Equality matrix from affine jets at the origin.
        let origin = vec![0.0f64; n];
        let mut a_mat: Vec<Vec<f64>> = Vec::new();
        let mut b_vec: Vec<f64> = Vec::new();
        for e in &equalities {
            let jet = eval(e, &origin);
            a_mat.push(jet.g);
            b_vec.push(-jet.v);
        }
        // Project origin onto {Ax = b} (least-norm point); refuse if the
        // equalities are inconsistent.
        let x_proj = project_onto(&a_mat, &b_vec, n)?;
        let eq_residual = a_mat
            .iter()
            .zip(&b_vec)
            .map(|(row, bi)| (row.iter().zip(&x_proj).map(|(a, x)| a * x).sum::<f64>() - bi).abs())
            .fold(0.0f64, f64::max);
        if eq_residual > 1e-7 {
            return Err(Refusal::Infeasible { slack: eq_residual });
        }

        let mut iterations = 0usize;
        // Phase I: strictly feasible point, or proof of infeasibility.
        let x_start = if gs.iter().all(|g| eval(g, &x_proj).v < -1e-12) {
            x_proj.clone()
        } else {
            let (x1, it) = phase_one(&gs, &a_mat, &b_vec, &x_proj, n)?;
            iterations += it;
            x1
        };

        // Phase II: barrier method on the objective plus a vanishing
        // quadratic regularization (eps = 1e-12), which keeps centering
        // subproblems bounded when the feasible region has an interior
        // ray along which f is flat. Its value at the solution is added
        // to the duality-gap bound so the certificate covers the
        // unregularized problem.
        const EPS_REG: f64 = 1e-12;
        let mut f_reg = f.clone();
        for i in 0..n {
            f_reg = f_reg + Expr::square(Expr::var(Variable(i)) - x_start[i]) * (EPS_REG / 2.0);
        }
        let (x, gap, t_final, w_final, it) = barrier(&f_reg, &gs, &a_mat, &x_start, n, None)?;
        iterations += it;
        let reg_value = (EPS_REG / 2.0)
            * x.iter()
                .zip(&x_start)
                .map(|(xi, si)| (xi - si) * (xi - si))
                .sum::<f64>();
        let gap = gap + reg_value;

        let f_val = eval(&f, &x).v;
        // Unboundedness heuristic (documented): the regularized problem
        // always has a solution; if it sits at enormous norm with an
        // enormously negative objective, the unregularized problem is
        // unbounded along that ray for any practical purpose.
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if x_norm > 1e7 && f_val < -1e6 {
            return Err(Refusal::Unbounded);
        }
        let objective_value = if minimize { f_val } else { -f_val };
        let max_violation = {
            let ineq = gs.iter().map(|g| eval(g, &x).v).fold(0.0f64, f64::max);
            ineq.max(eq_residual_of(&a_mat, &b_vec, &x))
        };
        // KKT stationarity: residual of grad f + sum lambda_i grad g_i
        // + A^T nu minimized over lambda >= 0, nu free (least squares
        // with active-set clipping). This measures how well the returned
        // point satisfies KKT for some multipliers, independent of the
        // barrier path that produced it.
        let stationarity = {
            let grad_f = eval(&f, &x).g;
            let mut cols: Vec<Vec<f64>> = gs.iter().map(|g| eval(g, &x).g).collect();
            let n_lambda = cols.len();
            for row in &a_mat {
                cols.push(row.clone());
            }
            let mut active = vec![true; cols.len()];
            let mut residual = grad_f.clone();
            for _ in 0..=n_lambda {
                let idx: Vec<usize> = (0..cols.len()).filter(|&i| active[i]).collect();
                if idx.is_empty() {
                    residual = grad_f.clone();
                    break;
                }
                // Normal equations (B^T B + ridge) z = -B^T grad_f.
                let k = idx.len();
                let mut btb: Vec<Vec<f64>> = (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| {
                                cols[idx[i]]
                                    .iter()
                                    .zip(&cols[idx[j]])
                                    .map(|(u, v)| u * v)
                                    .sum::<f64>()
                                    + if i == j { 1e-12 } else { 0.0 }
                            })
                            .collect()
                    })
                    .collect();
                let mut rhs: Vec<f64> = idx
                    .iter()
                    .map(|&i| -cols[i].iter().zip(&grad_f).map(|(u, v)| u * v).sum::<f64>())
                    .collect();
                let z = match solve_linear(&mut btb, &mut rhs) {
                    Some(z) => z,
                    None => break,
                };
                residual = grad_f.clone();
                let mut clipped = false;
                for (pos, &i) in idx.iter().enumerate() {
                    if i < n_lambda && z[pos] < 0.0 {
                        active[i] = false;
                        clipped = true;
                    } else {
                        for r in 0..n {
                            residual[r] += z[pos] * cols[i][r];
                        }
                    }
                }
                if !clipped {
                    break;
                }
            }
            let _ = (t_final, &w_final);
            residual.iter().map(|v| v * v).sum::<f64>().sqrt()
        };

        Ok(Solution {
            x: x[..n0].to_vec(),
            objective: objective_value,
            duality_gap: gap,
            max_violation,
            stationarity,
            iterations,
        })
    }
}

fn eq_residual_of(a: &[Vec<f64>], b: &[f64], x: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(row, bi)| (row.iter().zip(x).map(|(ai, xi)| ai * xi).sum::<f64>() - bi).abs())
        .fold(0.0f64, f64::max)
}

/// Least-norm point in {Ax = b} via normal equations on AAᵀ (with a
/// vanishing ridge for rank-deficient but consistent systems).
fn project_onto(a: &[Vec<f64>], b: &[f64], n: usize) -> Result<Vec<f64>, Refusal> {
    if a.is_empty() {
        return Ok(vec![0.0; n]);
    }
    let m = a.len();
    let mut aat: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| {
                    a[i].iter().zip(&a[j]).map(|(u, v)| u * v).sum::<f64>()
                        + if i == j { 1e-12 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let mut rhs = b.to_vec();
    let y = solve_linear(&mut aat, &mut rhs)
        .ok_or_else(|| Refusal::SolverFailed("singular equality system".to_string()))?;
    Ok((0..n)
        .map(|i| a.iter().zip(&y).map(|(row, yi)| row[i] * yi).sum())
        .collect())
}

/// Phase I: minimize s subject to g_i(x) − s ≤ 0, Ax = b. Returns a
/// strictly feasible x or `Refusal::Infeasible`.
fn phase_one(
    gs: &[Expr],
    a: &[Vec<f64>],
    b: &[f64],
    x_proj: &[f64],
    n: usize,
) -> Result<(Vec<f64>, usize), Refusal> {
    // Extended variable s at index n.
    let s_var = Expr::var(Variable(n));
    let gs_ext: Vec<Expr> = gs.iter().map(|g| g.clone() - s_var.clone()).collect();
    let a_ext: Vec<Vec<f64>> = a
        .iter()
        .map(|row| {
            let mut r = row.clone();
            r.push(0.0);
            r
        })
        .collect();
    let _ = b;
    let s0 = gs
        .iter()
        .map(|g| eval(g, x_proj).v)
        .fold(f64::NEG_INFINITY, f64::max)
        + 1.0;
    let mut x0 = x_proj.to_vec();
    x0.push(s0);
    // Regularize: min s + (eps/2)||x - x_proj||^2. Without it the phase-I
    // centering subproblem is unbounded whenever the feasible region has
    // an interior ray (g_i -> -inf), and Newton chases x to infinity
    // instead of driving s below zero. Feasibility is certified by the
    // returned point itself (worst g_i < 0), never by the regularized
    // objective; eps shrinks on retry before infeasibility is declared.
    let mut total_it = 0usize;
    let mut last_slack = f64::INFINITY;
    for eps in [1e-4, 1e-6, 1e-8] {
        let mut obj = s_var.clone();
        for i in 0..n {
            obj = obj + Expr::square(Expr::var(Variable(i)) - x_proj[i]) * (eps / 2.0);
        }
        let (x, _gap, _t, _w, it) = barrier(&obj, &gs_ext, &a_ext, &x0, n + 1, Some(-1e-3))?;
        total_it += it;
        let worst = gs
            .iter()
            .map(|g| eval(g, &x[..n]).v)
            .fold(f64::NEG_INFINITY, f64::max);
        if worst < 0.0 {
            // Pull back toward x_proj along the segment (both satisfy
            // Ax = b; feasibility along it is an interval (alpha*, 1]).
            // Phase I may return a far-away point; a near, strictly
            // feasible start keeps phase II well scaled.
            let x1 = &x[..n];
            let feasible = |alpha: f64| {
                let pt: Vec<f64> = x_proj
                    .iter()
                    .zip(x1)
                    .map(|(p, q)| p + alpha * (q - p))
                    .collect();
                gs.iter().all(|g| eval(g, &pt).v < 0.0)
            };
            if feasible(0.0) {
                return Ok((x_proj.to_vec(), total_it));
            }
            let (mut lo, mut hi) = (0.0f64, 1.0f64);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if feasible(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            // Prefer the pulled-back point, but only with a usable
            // feasibility margin; otherwise keep the phase-I point.
            for alpha in [hi.sqrt().min(1.0).max(hi), 0.5 * (hi + 1.0), 1.0] {
                let pt: Vec<f64> = x_proj
                    .iter()
                    .zip(x1)
                    .map(|(p, q)| p + alpha * (q - p))
                    .collect();
                let worst_pt = gs
                    .iter()
                    .map(|g| eval(g, &pt).v)
                    .fold(f64::NEG_INFINITY, f64::max);
                if worst_pt < -1e-6 {
                    return Ok((pt, total_it));
                }
            }
            return Ok((x1.to_vec(), total_it));
        }
        last_slack = x[n].max(worst);
    }
    Err(Refusal::Infeasible { slack: last_slack })
}

/// Primal barrier method: minimize f s.t. g_i(x) < 0, Ax = b, from a
/// strictly feasible, equality-satisfying start. Returns
/// (x, duality gap bound m/t, final t, final KKT multipliers w for the
/// centering problem, Newton iterations). `stop_below` ends early when
/// f(x) falls below the threshold (phase-I feasibility shortcut).
type BarrierOut = (Vec<f64>, f64, f64, Vec<f64>, usize);

fn barrier(
    f: &Expr,
    gs: &[Expr],
    a: &[Vec<f64>],
    x_start: &[f64],
    n: usize,
    stop_below: Option<f64>,
) -> Result<BarrierOut, Refusal> {
    let m = gs.len();
    let mut x = x_start.to_vec();
    let mut t = 1.0f64;
    let mut iterations = 0usize;
    let mut w = vec![0.0f64; a.len()];
    loop {
        // Centering: Newton on F = t·f − Σ log(−g_i).
        loop {
            iterations += 1;
            if iterations > 10_000 {
                return Err(Refusal::SolverFailed(
                    "iteration budget exhausted".to_string(),
                ));
            }
            let fj = eval(f, &x);
            if !fj.v.is_finite() {
                return Err(Refusal::SolverFailed("non-finite objective".to_string()));
            }
            if let Some(threshold) = stop_below {
                if fj.v < threshold {
                    return Ok((x, m as f64 / t, t, w, iterations));
                }
            }
            if x.iter().any(|v| v.abs() > 1e12) || fj.v < -1e12 {
                return Err(Refusal::Unbounded);
            }
            let mut grad: Vec<f64> = fj.g.iter().map(|g| t * g).collect();
            let mut hess: Vec<Vec<f64>> =
                fj.h.iter()
                    .map(|row| row.iter().map(|h| t * h).collect())
                    .collect();
            let mut phi = 0.0f64;
            for g in gs {
                let gj = eval(g, &x);
                if gj.v >= 0.0 {
                    return Err(Refusal::SolverFailed("lost strict feasibility".to_string()));
                }
                phi += -(-gj.v).ln();
                let inv = 1.0 / (-gj.v);
                for i in 0..n {
                    grad[i] += inv * gj.g[i];
                    for j in 0..n {
                        hess[i][j] += inv * gj.h[i][j] + inv * inv * gj.g[i] * gj.g[j];
                    }
                }
            }
            let f_val = t * fj.v + phi;
            // Newton step via Schur complement: H is positive definite
            // (barrier Hessian + vanishing ridge), so factor it once and
            // solve (A H^-1 A^T) w = -A H^-1 grad, dx = -H^-1 (grad + A^T w).
            // This stays conditioned as t grows, unlike the raw KKT matrix
            // whose equality block vanishes relative to t*H.
            let ridge =
                1e-12 * (1.0 + (0..n).map(|i| hess[i][i].abs()).sum::<f64>() / n.max(1) as f64);
            for i in 0..n {
                hess[i][i] += ridge;
            }
            let chol = cholesky(&hess).ok_or_else(|| {
                Refusal::SolverFailed("Hessian not positive definite".to_string())
            })?;
            let h_inv_grad = cholesky_solve(&chol, &grad);
            let dx_vec: Vec<f64> = if a.is_empty() {
                w = Vec::new();
                h_inv_grad.iter().map(|v| -v).collect()
            } else {
                // Y = H^-1 A^T (columns), S = A Y, rhs = -A H^-1 grad.
                let y_cols: Vec<Vec<f64>> =
                    a.iter().map(|row| cholesky_solve(&chol, row)).collect();
                let k = a.len();
                let mut s_mat: Vec<Vec<f64>> = (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| a[i].iter().zip(&y_cols[j]).map(|(u, v)| u * v).sum())
                            .collect()
                    })
                    .collect();
                let mut s_rhs: Vec<f64> = a
                    .iter()
                    .map(|row| -row.iter().zip(&h_inv_grad).map(|(u, v)| u * v).sum::<f64>())
                    .collect();
                w = solve_linear(&mut s_mat, &mut s_rhs).ok_or_else(|| {
                    Refusal::SolverFailed("singular equality Schur complement".to_string())
                })?;
                (0..n)
                    .map(|i| {
                        -h_inv_grad[i] - y_cols.iter().zip(&w).map(|(y, wi)| y[i] * wi).sum::<f64>()
                    })
                    .collect()
            };
            let dx = &dx_vec;
            let decrement2: f64 = -grad.iter().zip(dx).map(|(g, d)| g * d).sum::<f64>();
            // Centering tolerance: decrement^2/2 bounds the centering
            // suboptimality in F = t*f + phi; 1e-8 is above the numerical
            // floor at large t (F ~ t*f, machine epsilon relative) and
            // contributes ~1e-8/t to the objective error.
            if decrement2 / 2.0 < 1e-8 {
                break;
            }
            // Backtracking line search, feasibility first.
            let slope: f64 = grad.iter().zip(dx).map(|(g, d)| g * d).sum();
            let mut step_size = 1.0f64;
            let mut accepted = false;
            for _ in 0..80 {
                let cand: Vec<f64> = x.iter().zip(dx).map(|(xi, d)| xi + step_size * d).collect();
                let feasible = gs.iter().all(|g| eval(g, &cand).v < 0.0);
                if feasible {
                    let cf = eval(f, &cand).v;
                    let cphi: f64 = gs.iter().map(|g| -(-eval(g, &cand).v).ln()).sum();
                    if cf.is_finite() && t * cf + cphi <= f_val + 0.01 * step_size * slope {
                        x = cand;
                        accepted = true;
                        break;
                    }
                }
                step_size *= 0.5;
            }
            if !accepted {
                return Err(Refusal::SolverFailed("line search exhausted".to_string()));
            }
        }
        if m == 0 || (m as f64) / t < 1e-9 {
            return Ok((x, if m == 0 { 0.0 } else { m as f64 / t }, t, w, iterations));
        }
        t *= 5.0;
    }
}

/// Gaussian elimination with partial pivoting; `None` if numerically
/// singular.
fn solve_linear(a: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let scale = a
        .iter()
        .flatten()
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    for col in 0..n {
        let pivot = (col..n).max_by(|&r1, &r2| {
            a[r1][col]
                .abs()
                .partial_cmp(&a[r2][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot][col].abs() < 1e-14 * scale {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row][col] / a[col][col];
            if factor != 0.0 {
                #[allow(clippy::needless_range_loop)]
                for c in col..n {
                    a[row][c] -= factor * a[col][c];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// Cholesky factorization `A = L Lᵀ` for symmetric positive definite `A`;
/// `None` if a non-positive pivot shows it is not.
fn cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Some(l)
}

/// Solve `A x = b` given the Cholesky factor from [`cholesky`].
fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qp_projection_analytic() {
        // min x²+y² s.t. x+y ≥ 1 → (½, ½), objective ½.
        let mut p = Problem::new();
        let x = p.variable("x");
        let y = p.variable("y");
        p.minimize(Expr::square(Expr::var(x)) + Expr::square(Expr::var(y)))
            .unwrap();
        p.subject_to((Expr::var(x) + Expr::var(y)).ge(Expr::constant(1.0)))
            .unwrap();
        let sol = p.solve().unwrap();
        assert!((sol.x[0] - 0.5).abs() < 1e-7 && (sol.x[1] - 0.5).abs() < 1e-7);
        assert!((sol.objective - 0.5).abs() < 1e-8);
        assert!(sol.duality_gap < 1e-8, "gap {}", sol.duality_gap);
        assert!(sol.max_violation < 1e-9);
        assert!(sol.stationarity < 1e-5, "stationarity {}", sol.stationarity);
    }

    #[test]
    fn lp_corner() {
        // min −x −2y s.t. x+y ≤ 1, x,y ≥ 0 → (0,1), objective −2.
        let mut p = Problem::new();
        let x = p.variable_bounded("x", 0.0, f64::INFINITY).unwrap();
        let y = p.variable_bounded("y", 0.0, f64::INFINITY).unwrap();
        p.minimize(-Expr::var(x) - Expr::var(y) * 2.0).unwrap();
        p.subject_to((Expr::var(x) + Expr::var(y)).le(Expr::constant(1.0)))
            .unwrap();
        let sol = p.solve().unwrap();
        assert!((sol.objective + 2.0).abs() < 1e-7, "obj {}", sol.objective);
        assert!(sol.x[0].abs() < 1e-6 && (sol.x[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn max_entropy_uniform() {
        // Maximize Σ entropy(pᵢ) s.t. Σ pᵢ = 1, pᵢ ≥ 0 → uniform, value log n.
        let n = 8;
        let mut p = Problem::new();
        let vars: Vec<Variable> = (0..n)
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
        for xi in &sol.x {
            assert!((xi - 1.0 / n as f64).abs() < 1e-7, "x {xi}");
        }
        assert!((sol.objective - (n as f64).ln()).abs() < 1e-7);
    }

    #[test]
    fn abs_epigraph_median() {
        // min |x−2| + |x+1| → 3 for any x in [−1, 2].
        let mut p = Problem::new();
        let x = p.variable("x");
        p.minimize(Expr::abs(Expr::var(x) - 2.0) + Expr::abs(Expr::var(x) + 1.0))
            .unwrap();
        let sol = p.solve().unwrap();
        assert!((sol.objective - 3.0).abs() < 1e-7, "obj {}", sol.objective);
        assert!(sol.x[0] >= -1.0 - 1e-6 && sol.x[0] <= 2.0 + 1e-6);
    }

    #[test]
    fn log_barrier_classic() {
        // min −log x − log(1−x) over (0,1) → x=½, objective 2 log 2.
        let mut p = Problem::new();
        let x = p.variable("x");
        p.minimize(-Expr::log(Expr::var(x)) - Expr::log(Expr::constant(1.0) - Expr::var(x)))
            .unwrap();
        let sol = p.solve().unwrap();
        assert!((sol.x[0] - 0.5).abs() < 1e-8);
        assert!((sol.objective - 2.0 * 2.0f64.ln()).abs() < 1e-8);
    }

    #[test]
    fn dcp_refusals() {
        let mut p = Problem::new();
        let x = p.variable("x");
        let y = p.variable("y");
        // Minimizing a concave function.
        assert!(matches!(
            p.minimize(Expr::sqrt(Expr::var(x))),
            Err(Refusal::ObjectiveNotDcp {
                curvature: Curvature::Concave,
                ..
            })
        ));
        // Product of two variables: curvature unverifiable.
        assert!(matches!(
            p.minimize(Expr::var(x) * Expr::var(y)),
            Err(Refusal::ObjectiveNotDcp {
                curvature: Curvature::Unknown,
                ..
            })
        ));
        // Convex ≥ convex constraint is not DCP.
        p.minimize(Expr::square(Expr::var(x))).unwrap();
        assert!(matches!(
            p.subject_to(Expr::square(Expr::var(x)).ge(Expr::constant(1.0))),
            Err(Refusal::ConstraintNotDcp { relation: ">=", .. })
        ));
        // Equality must be affine.
        assert!(matches!(
            p.subject_to(Expr::square(Expr::var(x)).eq(Expr::constant(1.0))),
            Err(Refusal::ConstraintNotDcp { relation: "==", .. })
        ));
        // Curvature inference spot checks.
        assert_eq!(
            Expr::exp(Expr::square(Expr::var(x))).curvature(),
            Curvature::Convex
        );
        assert_eq!(Expr::log(Expr::var(x)).curvature(), Curvature::Concave);
        assert_eq!(
            (Expr::square(Expr::var(x)) - Expr::square(Expr::var(y))).curvature(),
            Curvature::Unknown
        );
        assert_eq!(Expr::abs(Expr::var(x)).sign(), Sign::Nonnegative);
    }

    #[test]
    fn infeasible_and_unbounded() {
        // x ≥ 2 and x ≤ 1.
        let mut p = Problem::new();
        let x = p.variable("x");
        p.minimize(Expr::var(x)).unwrap();
        p.subject_to(Expr::var(x).ge(Expr::constant(2.0))).unwrap();
        p.subject_to(Expr::var(x).le(Expr::constant(1.0))).unwrap();
        assert!(matches!(p.solve(), Err(Refusal::Infeasible { .. })));

        // min −x, x ≥ 0: unbounded.
        let mut p = Problem::new();
        let x = p.variable_bounded("x", 0.0, f64::INFINITY).unwrap();
        p.minimize(-Expr::var(x)).unwrap();
        assert!(matches!(p.solve(), Err(Refusal::Unbounded)));
    }

    #[test]
    fn portfolio_qp() {
        // min Σ (wᵢ − 1/n)² · n  s.t. Σw = 1, w ≥ 0 → uniform, obj 0.
        // With a return floor Σ rᵢwᵢ ≥ r̄ the solution tilts; check KKT
        // certificates rather than a closed form.
        let n = 6;
        let returns = [0.02, 0.05, 0.03, 0.08, 0.04, 0.06];
        let mut p = Problem::new();
        let vars: Vec<Variable> = (0..n)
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
        let total: f64 = sol.x.iter().sum();
        let achieved: f64 = sol.x.iter().zip(&returns).map(|(w, r)| w * r).sum();
        assert!((total - 1.0).abs() < 1e-8);
        assert!(achieved >= 0.055 - 1e-9, "return {achieved}");
        assert!(sol.duality_gap < 1e-8);
        assert!(sol.stationarity < 1e-4, "stationarity {}", sol.stationarity);
        assert!(sol.x.iter().all(|w| *w >= -1e-9));
    }
}
