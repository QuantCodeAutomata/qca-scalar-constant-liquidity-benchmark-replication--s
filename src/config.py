"""
Configuration module for the Kyle model stochastic liquidity replication project.

All 8 experiments share this common parameter space.  Import individual
constants directly::

    from src.config import N_STEPS, N_PATHS, SIGMA_0

or access everything via the module::

    import src.config as cfg
    cfg.N_STEPS
"""

# ---------------------------------------------------------------------------
# Kyle Model Scalar Constant-Liquidity Benchmark Parameters
# ---------------------------------------------------------------------------

# Prior distribution of the asset value  v ~ N(P0, SIGMA_0)
P0: float = 0.0           # prior mean
SIGMA_0: float = 1.0      # prior variance  (Σ₀ in the paper)

# Noise-trader order-flow volatility  u ~ N(0, SIGMA_NOISE² · dt)
SIGMA_NOISE: float = 1.0  # noise trading volatility  (σ in the paper)

# Time horizon and discretisation
T: float = 1.0            # trading horizon
N_STEPS: int = 2000       # number of time-grid steps
N_PATHS: int = 10000      # number of Monte Carlo paths

# Numerical safety margin: avoid the 1/(1-t) singularity at t → T
EPS_TERMINAL: float = 1e-4  # terminal cutoff  →  effective horizon = T - EPS_TERMINAL

# Reproducibility
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Multi-Asset (Matrix) Extension Defaults
# ---------------------------------------------------------------------------

# Number of risky assets for the matrix-valued experiments
N_DIM: int = 3            # default dimension  (d in the paper)
