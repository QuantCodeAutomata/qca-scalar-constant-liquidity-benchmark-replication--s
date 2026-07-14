# Experiment 8 Results – EXPLORATORY: General Matrix FBSDE Investigation

> **Note:** This is an exploratory investigation of the open general matrix case.
> Large residuals are expected; this is **not** a replication of a proved theorem.

## Fixed-Point Solver Diagnostics

| Metric | Value |
|---|---|
| SPD failures (final iteration) | 0 |
| FP final residual | 7.2221e-05 |
| Converged | True |
| Divergence events | [] |

## Equilibrium-like Path Diagnostics

| Metric | Value |
|---|---|
| Cov identity residual (Frobenius) | 1.6284e+00 |
| Primal–dual gap | 1.5034e+00 |
| Terminal revelation error | N/A |

## Interpretation

This is a numerical exploration of an open case. No theoretical guarantees are provided.

Large cov identity residuals and primal-dual gaps are characteristic of
the unsolved general matrix case; the exploratory solver provides a feasibility
probe rather than a proved equilibrium.
