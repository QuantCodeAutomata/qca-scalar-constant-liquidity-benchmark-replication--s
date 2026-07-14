# AGENTS.md — Kyle Model Stochastic Liquidity Replication

Persistent memory for AI agents working on this repository.  Update this file
whenever a new pattern, pitfall, or formula is discovered.

---

## 1. Project Overview

This project replicates and extends the **Kyle (1985) model** of strategic
insider trading under asymmetric information, with a focus on the
**stochastic liquidity** generalisation and its scalar constant-liquidity
benchmark.

The central insight of Kyle's model is that a single informed trader
(the *insider*) submits a market order at each instant, the *market maker*
sets a price that is linear in total order flow, and in equilibrium:

* The price process reveals insider information gradually.
* The *price impact* (lambda) and *trading intensity* (beta) are deterministic
  functions of time, even when underlying parameters are stochastic.

The project contains **8 experiments** that progressively generalise the
scalar benchmark to stochastic and multi-dimensional settings, and verifies
the replication via Monte Carlo simulation.

---

## 2. The Eight Experiments

| # | Name | Description |
|---|------|-------------|
| 1 | Scalar ODE benchmark | Solve the Riccati ODE for Σ(t), M(t), λ(t) in the scalar Kyle model and verify closed-form solutions. |
| 2 | Monte Carlo paths | Simulate N_PATHS insider + noise-trader paths and verify price informativeness convergence. |
| 3 | Pricing error & lambda fit | Regress realised price impact against the theoretical λ*(t) schedule. |
| 4 | Information leakage | Track posterior variance Σ(t) and compare with the analytical linear decay. |
| 5 | Stochastic sigma_noise | Replace constant σ with a mean-reverting CIR/OU process; solve for the stochastic M and λ. |
| 6 | Stochastic Sigma_0 | Allow the prior variance to be stochastic; verify martingale property of the price process. |
| 7 | Multi-asset scalar liquidity | Extend to d risky assets with diagonal liquidity; use matrix-valued Riccati ODEs. |
| 8 | Full matrix stochastic liquidity | General SPD liquidity matrix Λ(t); solve the matrix Riccati equation numerically. |

---

## 3. Module Structure

```
src/
  config.py        — shared constants (P0, SIGMA_0, SIGMA_NOISE, T, N_STEPS,
                     N_PATHS, EPS_TERMINAL, RANDOM_SEED, N_DIM)
  matrix_utils.py  — SPD matrix helpers (symmetrize, is_spd, spd_sqrt,
                     spd_inv_sqrt, spd_inv, solve_spd)
  __init__.py

exp/               — one file per experiment (exp1_scalar_ode.py, …)
  __init__.py

tests/             — pytest unit and integration tests
  __init__.py

exploratory/       — Jupyter-style scratch scripts, not imported elsewhere
  __init__.py

data/              — raw or cached input data (.gitkeep placeholder)
results/           — figures, tables, and serialised outputs (.gitkeep)
```

---

## 4. Key Formulas

### Scalar constant-liquidity benchmark

Let σ = SIGMA_NOISE and Σ₀ = SIGMA_0.

**Equilibrium liquidity parameter (M\*):**
```
M* = σ / sqrt(Σ₀)
```

**Price impact coefficient (lambda\*):**
```
λ* = sqrt(Σ₀) / σ
```

Note: M* · λ* = 1, which is a self-consistency check.

**Posterior variance (linear decay):**
```
Σ(t) = Σ₀ · (1 - t/T)
```

**Trading intensity:**
```
β(t) = M* / (T - t)   =   σ / (sqrt(Σ₀) · (T - t))
```

**Optimal insider strategy:**
```
dX(t) = β(t) · (v - P(t)) dt
```

where v is the true asset value and P(t) is the current price.

**Price process (market maker's pricing rule):**
```
dP(t) = λ* · dY(t)
```

where dY = dX + dZ is total order flow (insider + noise trader Z).

### Matrix extension (experiments 7–8)

For d assets with prior covariance **Σ₀** (d×d SPD) and noise covariance
**Σ_noise** (d×d SPD):

```
M* = Σ_noise^{-1/2} · (Σ_noise^{1/2} Σ₀ Σ_noise^{1/2})^{1/2} · Σ_noise^{-1/2}
Λ* = M*^{-1}
```

The matrix Riccati equation for **Σ(t)**:
```
dΣ/dt = -Σ · Λ* · Σ / (T - t)
```
with boundary condition Σ(0) = Σ₀, solution Σ(t) = Σ₀ · (1 - t/T).

---

## 5. Common Patterns Across Experiments

### Time grid construction

Always exclude the terminal point to avoid the 1/(T-t) singularity:

```python
import numpy as np
from src.config import T, N_STEPS, EPS_TERMINAL

t_grid = np.linspace(0.0, T - EPS_TERMINAL, N_STEPS)
dt     = t_grid[1] - t_grid[0]
```

### Seeding the RNG

Use `np.random.default_rng(RANDOM_SEED)` (not the legacy `np.random.seed`)
so that each experiment is independently reproducible without global state:

```python
from src.config import RANDOM_SEED
rng = np.random.default_rng(RANDOM_SEED)
```

### Monte Carlo path layout

Paths are stored in arrays of shape ``(N_STEPS, N_PATHS)`` — time along
axis 0, paths along axis 1.  This layout is cache-friendly for
time-stepping loops.

### SPD matrix operations

Always import from `src.matrix_utils`; never re-implement inline.
After any numerical ODE step, call `symmetrize()` on matrix quantities
to prevent accumulation of asymmetry.  Verify positivity with `is_spd()`
at diagnostic checkpoints.

### Results persistence

Save figures to ``results/`` using descriptive filenames:
``results/exp{N}_{descriptor}.png``.  Serialise numerical arrays with
``np.save`` / ``np.load`` (``results/exp{N}_{descriptor}.npy``).

---

## 6. Numerical Cautions

| Issue | Mitigation |
|-------|-----------|
| 1/(T−t) blowup at t→T | Use `EPS_TERMINAL = 1e-4`; stop grid at `T - EPS_TERMINAL`. |
| Non-symmetric drift accumulation | Call `symmetrize()` after every ODE step on matrix quantities. |
| Loss of positive-definiteness | Check `is_spd()` at step 0, mid-point, and final step in debug mode. |
| Eigenvalue underflow in `spd_sqrt` | All SPD helpers raise `ValueError` if min eigenvalue ≤ 0; catch and inspect. |
| Monte Carlo variance | Use antithetic variates or quasi-random sequences for N_PATHS < 10000. |
| Stochastic σ going negative | CIR process requires 2κθ ≥ σ_vol² (Feller condition); assert at startup. |

---

## 6b. Implemented Experiments (Scalar Benchmarks)

### Experiments 1, 2, 7 — files created

| Module | Runner | Tests |
|--------|--------|-------|
| `src/exp1_scalar_constant.py` | `exp/run_exp1.py` | `tests/test_exp1.py` |
| `src/exp2_scalar_deterministic.py` | `exp/run_exp2.py` | `tests/test_exp2.py` |
| `src/exp7_sensitivity.py` | `exp/run_exp7.py` | `tests/test_exp7.py` |

### Important non-obvious numerical facts discovered

1. **Equilibrium does NOT strictly beat double-speed in expected profit.**
   For any speed factor `s`, the strategy `xdot = s * M* * (v - P_t)/(T - t)`
   with the equilibrium λ* yields the SAME expected profit = σ√Σ₀ (T=1).
   This follows from a direct Itô calculation on the posterior variance ODE
   — all linear "proportional" strategies in this family are equally optimal
   in expected profit under the fixed equilibrium market maker.
   The equilibrium is distinguished by the *market clearing* / *martingale*
   property of prices, not by maximising expected profit among this class.

2. **v = p₀ does NOT give zero insider profit.**
   Even when v = p₀ (no speculative opportunity), the insider profits from
   mean-reversion trading against noise traders (λ* > 0 means prices deviate
   from p₀ due to noise, and the insider exploits those deviations). Expected
   profit only approaches 0 as Σ₀ → 0 *and* λ* → 0 simultaneously.

3. **Exp2 terminal cutoff uses tail-integral threshold.**
   For deterministic time-varying σ(t), use `J_k < eps * I_sigma` as the
   terminal cutoff (not `t_k >= T - eps`). This is more robust to non-uniform
   volatility profiles where the singularity is softer.

4. **Matrix exp7 uses `spd_inv_sqrt` from `matrix_utils`** (not a custom
   `inv_sqrt`). The function name is `spd_inv_sqrt(A)` → returns A^{-1/2}.

5. **Primal-dual gap is machine-zero for all three Exp2 specifications.**
   Both primal and dual collapse to √(Σ₀ · I_σ), verified analytically.

6. **FD convergence for Exp7 is exactly O(ε²)** (central differences).
   At ε ≈ 1e-5 to 1e-4 the absolute error is < 1e-9 for both scalar and
   3×3 matrix cases. Below 1e-5, floating-point cancellation starts to
   dominate.

---

## 7. Dependencies

```
numpy
scipy
matplotlib
seaborn
statsmodels
```

Install with:
```bash
pip install numpy scipy matplotlib seaborn statsmodels
```

No version pinning is enforced; the project targets NumPy ≥ 1.24 and
SciPy ≥ 1.10 for `np.random.default_rng` and `linalg.solve(assume_a=)`.

---

## 8. Testing Conventions

* All tests live under `tests/`; run with `pytest tests/`.
* Unit tests for `matrix_utils` verify: round-trip `spd_sqrt` → `B @ B ≈ A`,
  `spd_inv` → `A @ A_inv ≈ I`, `solve_spd` consistency with `spd_inv`.
* Integration tests for each experiment assert that the Monte Carlo mean of
  the price process at T converges to the true asset value within 3σ / √N.
* Do **not** use mocks for numerical routines; always test real code paths.

---

## 9. Git Conventions

* Commit messages: `exp{N}: short description` for experiment files,
  `src: short description` for shared modules.
* Do not commit generated artefacts under `results/` or `data/`; they are
  listed in `.gitignore`.
* `data/.gitkeep` and `results/.gitkeep` track the empty directories.

---

## 10. Experiments 4, 5, 8 — Stochastic-Liquidity Benchmarks

### Files created

| Module | Runner | Tests |
|--------|--------|-------|
| `src/exp4_stochastic_liquidity.py` | `exp/run_exp4.py` | `tests/test_exp4.py` |
| `src/exp5_bsde_control.py`         | `exp/run_exp5.py` | `tests/test_exp5.py` |
| `exploratory/exp8_matrix_fbsde.py` | `exp/run_exp8.py` | `tests/test_exp8.py` |

---

### Experiment 4 Key Facts (Section 5.4)

sigma dynamics:  d sigma_t = sigma_t m(t) dt + sigma_t nu(t,sigma_t) dW_t
Log-Euler:       log(sigma_{k+1}) = log(sigma_k) + (m_k - 0.5 nu_k^2) dt + nu_k dW_k

A_t  = integral_0^t m(s) ds          (cumulative log-drift)
I_m  = integral_0^T exp(2 A_u) du    (scalar normaliser)

Optimal controls:
  M_t*      = sigma_t * exp(-A_t) * sqrt(I_m / Sigma_0)
  lambda_t* = sigma_t^{-1} * exp(A_t) * sqrt(Sigma_0 / I_m)

KEY IDENTITY (exact, pathwise):
  lambda_t^2 * sigma_t^2 = Sigma_0 * exp(2 A_t) / I_m   ← DETERMINISTIC

  This makes dot_Sigma_t = -Sigma_0 exp(2 A_t)/I_m also deterministic,
  even though sigma_t is stochastic.

Self-consistency: M_t * lambda_t = 1 exactly (algebraic identity, verified by tests).

M_t is a TRUE MARTINGALE:
  M_t = sigma_0 * sqrt(I_m/Sigma_0) * exp(integral_0^t (-0.5 nu_s^2) ds + integral_0^t nu_s dW_s)
  This is the Doléans-Dade exponential martingale.

Function `compute_M_lambda_Sigma` takes an extra `t_grid` argument beyond the spec
outline, needed to compute the cumulative integral for Sigma_grid.

---

### Experiment 5 Key Facts (Section 5.5)

BSDE:  d G_tilde_t = (U_tilde_t^2 / (4 G_tilde_t) - exp(2 A_t)) dt + U_tilde_t dW_t
Terminal: G_tilde_T = 0  (regularised to G_eps = 1e-4)

Optimal control: alpha_t* = nu_t + 0.5 * U_tilde_t / G_tilde_t

Solved numerically via Least-Squares Monte Carlo (LSMC) backward regression:
  - State for regression: (sigma_k, A_k)
  - Features: degree-2 polynomial [1, sigma, A, sigma^2, sigma*A, A^2]
  - Per-step: regress G_{k+1} and G_{k+1}*dW_k on features to get
    continuation value (G_hat) and diffusion coefficient (Z_k = U_tilde)
  - Driver: f_k = Z_k^2 / (4 max(G_hat, G_eps)) - exp(2 A_k)
  - G_k = max(G_hat - f_k * dt, G_eps)

For m=0, nu=const, A_t=0 and exp(2 A_t)=1, so the deterministic
version has G_tilde_t = T - t (linear decay, verified numerically).

Dual objective: g(M) = 0.5 * Sigma_0 * M_0 + 0.5 * integral sigma_t^2 / M_t dt
  Ordering: g(alpha*) <= g(alpha=nu) <= g(alpha=nu+0.1) <= g(alpha=0)

Internal helper `_simulate_M_from_alpha(alpha_paths, M_0, t_grid, dW)` simulates
  M_t via log-Euler: M_{k+1} = M_k * exp(-0.5 alpha_k^2 dt + alpha_k dW_k)

---

### Experiment 8 Key Facts (Open / Exploratory)

Setup: n=2, sigma_t = R(theta_t) @ diag(exp(0.2 W^1_t), exp(0.1 W^2_t)) @ R(theta_t)^T
  R(theta) = 2x2 rotation matrix

sigma_t IS ALWAYS SPD (diagonal entries are log-normal, rotation preserves SPD).

Fixed-point iteration for candidate M_t:
  - Candidate condition: neg_dot_Sigma = M_k^{-1} sigma_k^2 M_k^{-1}
  - M update: M_new = sqrtm(sigma_k^2 @ (neg_dot_Sigma + eps*I)^{-1})
  - Sigma update (forward): Sigma_{k+1} = Proj_SPD(Sigma_k - neg_dot_Sigma * dt)

Numerical safeguards (required for stability):
  - `_project_spd`: eigenvalue floor at eps to keep Sigma on SPD cone
  - `_clamp_M`: Frobenius-norm cap at M_MAX=1e4 to prevent blow-up
  - Early stopping when residual > DIVERGE_THRESH=1e8

Without safeguards, the iteration diverges for stochastic sigma due to
non-commutativity of sigma and M in the matrix case (open problem).
With safeguards, the iteration converges (residual < 1e-4) but the
covariance identity residual ~1.6 and primal-dual gap ~1.5 show the
candidate is NOT a true equilibrium (expected: open case).

Batch 2x2 matrix utilities (all in-module for self-containment):
  `_bmm`, `_batch_inv_2x2`, `_batch_sqrtm_spd`, `_is_spd`, `_symmetrize`

All outputs carry `exploratory: True` to distinguish from proved results.
