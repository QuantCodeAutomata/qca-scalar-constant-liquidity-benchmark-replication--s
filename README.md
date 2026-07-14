# Kyle Scalar Constant-Liquidity Benchmark Replication

A Python research project that replicates and extends the **Kyle (1985)**
continuous-time insider-trading model, from the classical scalar
constant-liquidity benchmark through a fully stochastic, multi-asset
generalisation.

---

## Background

Kyle (1985) establishes that a single informed trader, interacting with
noise traders and a competitive market maker, reveals private information
linearly over time.  In the continuous-time limit the equilibrium is
characterised by:

* A constant **price-impact** coefficient λ\* = √Σ₀ / σ  
* A linearly decaying **posterior variance** Σ(t) = Σ₀(1 − t/T)  
* An **optimal trading intensity** β(t) = σ / (√Σ₀ · (T − t))

This project verifies these closed-form results via Monte Carlo simulation
and extends them to settings with stochastic liquidity and multiple assets.

---

## Experiments

### Experiment 1 — Scalar ODE Benchmark

Numerically solve the Riccati ODE for Σ(t), M(t), and λ(t) in the scalar
Kyle model and compare with the closed-form solutions.

**Verifies:** linear decay Σ(t) = Σ₀(1 − t/T) and constant λ\* = √Σ₀ / σ.

### Experiment 2 — Monte Carlo Path Simulation

Simulate N_PATHS joint realisations of the informed order flow, noise-trader
order flow, and market-maker price process over the time grid [0, T − ε].

**Verifies:** the price P(T) converges in mean-square to the true value v.

### Experiment 3 — Price Impact Estimation

Regress realised price increments ΔP against total order flow ΔY across
time steps and paths, recovering a time-averaged λ estimate.

**Verifies:** estimated λ ≈ λ\* = √Σ₀ / σ within statistical tolerance.

### Experiment 4 — Information Leakage

Track the empirical posterior variance Var[v | ℱₜ] across Monte Carlo paths
and compare with the analytical linear decay.

**Verifies:** the market maker's beliefs follow Σ(t) = Σ₀(1 − t/T).

### Experiment 5 — Stochastic Noise-Trading Volatility

Replace constant σ with a mean-reverting CIR process for σ²(t) and
numerically solve the resulting stochastic Riccati equation for M(t) and
λ(t).

**Verifies:** equilibrium still exists; λ(t) is stochastic but the martingale
property of the price process is preserved.

### Experiment 6 — Stochastic Prior Variance

Allow Σ₀ itself to be uncertain (drawn from an inverse-Gamma prior) and
verify the martingale property and information revelation under this
generalisation.

**Verifies:** the price process remains a martingale; posterior variance
decay adapts to the realised Σ₀.

### Experiment 7 — Multi-Asset Diagonal Liquidity

Extend to d = N_DIM risky assets with a diagonal liquidity matrix Λ\* =
diag(λ₁\*, …, λ_d\*).  Solve the d×d Riccati ODE and simulate joint paths.

**Verifies:** each asset's price-impact coefficient matches its scalar
benchmark, and cross-asset information leakage is zero under diagonal Λ.

### Experiment 8 — Full Matrix Stochastic Liquidity

Implement the general d×d SPD liquidity matrix extension.  The matrix
Riccati equation

```
dΣ/dt = −Σ Λ* Σ / (T − t)
```

is solved numerically using `scipy.integrate.solve_ivp` with the SPD
matrix utilities from `src/matrix_utils.py`.

**Verifies:** eigenvalues of Σ(t) decay at the correct rates; the price
process is a matrix martingale.

---

## Installation

Requires Python ≥ 3.10.

```bash
pip install numpy scipy matplotlib seaborn statsmodels
```

No additional build steps are required; `src/` is used as a local package.

---

## Usage

### Running a single experiment

```bash
# From the repository root
python -m exp.exp1_scalar_ode
```

Or execute the script directly:

```bash
python exp/exp1_scalar_ode.py
```

### Running all experiments sequentially

```bash
for i in $(seq 1 8); do
    python -m exp.exp${i}_*
done
```

### Running the test suite

```bash
pytest tests/ -v
```

### Importing shared modules

```python
from src.config import N_STEPS, N_PATHS, SIGMA_0, SIGMA_NOISE, T
from src.matrix_utils import spd_sqrt, spd_inv, solve_spd
```

---

## Project Structure

```
kyle-liquidity-replication/
│
├── data/                   # Raw / cached input data (tracked via .gitkeep)
│
├── src/                    # Shared library modules
│   ├── __init__.py
│   ├── config.py           # All default parameters (single source of truth)
│   └── matrix_utils.py     # SPD matrix helpers (sqrt, inv, solve, …)
│
├── exp/                    # One module per experiment
│   ├── __init__.py
│   ├── exp1_scalar_ode.py
│   ├── exp2_mc_paths.py
│   ├── exp3_lambda_fit.py
│   ├── exp4_info_leakage.py
│   ├── exp5_stoch_sigma.py
│   ├── exp6_stoch_sigma0.py
│   ├── exp7_multiasset_diag.py
│   └── exp8_matrix_stoch.py
│
├── tests/                  # pytest test suite
│   ├── __init__.py
│   ├── test_matrix_utils.py
│   └── test_experiments.py
│
├── exploratory/            # Scratch scripts and notebooks (not imported)
│   └── __init__.py
│
├── results/                # Figures and numerical outputs (tracked via .gitkeep)
│
├── README.md               # This file
├── AGENTS.md               # AI agent memory: formulas, patterns, cautions
└── .gitignore
```

---

## Key Parameters (`src/config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `P0` | `0.0` | Prior mean of asset value |
| `SIGMA_0` | `1.0` | Prior variance Σ₀ |
| `SIGMA_NOISE` | `1.0` | Noise-trader volatility σ |
| `T` | `1.0` | Trading horizon |
| `N_STEPS` | `2000` | Time-grid discretisation steps |
| `N_PATHS` | `10000` | Monte Carlo paths |
| `EPS_TERMINAL` | `1e-4` | Terminal cutoff (avoids 1/(T−t) blow-up) |
| `RANDOM_SEED` | `42` | Global RNG seed |
| `N_DIM` | `3` | Number of assets (matrix experiments) |

---

## References

* Kyle, A. S. (1985). *Continuous auctions and insider trading.*
  **Econometrica**, 53(6), 1315–1335.
* Back, K. (1992). *Insider trading in continuous time.*
  **Review of Financial Studies**, 5(3), 387–409.
* Collin-Dufresne, P., & Fos, V. (2016). *Insider trading, stochastic
  liquidity, and equilibrium prices.*
  **Econometrica**, 84(4), 1441–1475.

---

## License

MIT License.  See `LICENSE` for details.
