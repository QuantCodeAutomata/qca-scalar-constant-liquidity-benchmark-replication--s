# Experiment 5 Results – Scalar Stochastic-Liquidity BSDE/Control

## BSDE Solver Diagnostics

- BSDE terminal residual: `0.000000`
- Finite alpha* fraction: `1.0000`

## Dual Objective Comparison Across Controls

| Control strategy | Dual mean | Dual std |
|---|---|---|
| bsde_star | 0.993264 | 0.098509 |
| alpha_eq_nu | 1.001481 | 0.088833 |
| alpha_eq_0 | 1.026361 | 0.195613 |
| alpha_nu_plus | 1.003602 | 0.059116 |

**Note:** BSDE-derived alpha* should achieve the lowest dual objective.
Terminal condition G_T=0 is enforced by construction.
