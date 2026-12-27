# dcp-core — proving ground

Measured 2026-12-27, `cargo run --release --example proving_ground`
(CARGO_BUILD_JOBS=2). Checksums/gaps/iteration counts are deterministic
and must agree across devices; wall times are single-run.

## ProArt (x86_64, WSL2)

```
qp_simplex n=   8 checksum=1.872883000 gap=5.244e-10 newton_iters=113 wall=0.007s
qp_simplex n=  32 checksum=9.581911778 gap=4.195e-10 newton_iters=127 wall=0.199s
qp_simplex n=  64 checksum=19.906032364 gap=8.389e-10 newton_iters=147 wall=1.479s
qp_simplex n= 128 checksum=41.333054563 gap=3.356e-10 newton_iters=252 wall=30.307s
max_entropy n=   8 objective=2.079441542 log_n=2.079441542 gap=7.864e-10 newton_iters=17 wall=0.001s
max_entropy n=  32 objective=3.465735903 log_n=3.465735903 gap=6.291e-10 newton_iters=18 wall=0.016s
max_entropy n=  64 objective=4.158883083 log_n=4.158883083 gap=2.517e-10 newton_iters=27 wall=0.262s
```

## Thor (aarch64, Jetson AGX Thor)

```
qp_simplex n=   8 checksum=1.872883000 gap=5.244e-10 newton_iters=113 wall=0.028s
qp_simplex n=  32 checksum=9.581911778 gap=4.195e-10 newton_iters=127 wall=0.409s
qp_simplex n=  64 checksum=19.906032364 gap=8.389e-10 newton_iters=147 wall=2.502s
qp_simplex n= 128 checksum=41.333054563 gap=3.356e-10 newton_iters=252 wall=39.478s
max_entropy n=   8 objective=2.079441542 log_n=2.079441542 gap=7.864e-10 newton_iters=17 wall=0.001s
max_entropy n=  32 objective=3.465735903 log_n=3.465735903 gap=6.291e-10 newton_iters=18 wall=0.029s
max_entropy n=  64 objective=4.158883083 log_n=4.158883083 gap=2.517e-10 newton_iters=27 wall=0.309s
```

## Reading the numbers

- Every checksum, gap, and Newton iteration count is identical on both
  devices. Max-entropy objective equals log n to all nine decimals.
- Duality gaps are ≤ 8.4e-10: the certificate, not the iteration count,
  is the accuracy statement.
- Honest loss: dense second-order jets make each Newton step O(n³);
  n=128 QP takes 30 s (ProArt) / 39 s (Thor). This is a modeling and
  checking layer with a dense smooth solver, not a large-scale conic
  solver. Design center n ≤ 64.
