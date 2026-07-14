"""Tests for Experiment 5: Scalar Stochastic-Liquidity BSDE/Control (Section 5.5)."""
import numpy as np
import pytest

from src.exp4_stochastic_liquidity import simulate_sigma_path, compute_A_and_Im
from src.exp5_bsde_control import (
    backward_regression_bsde,
    compute_optimal_control,
    compute_dual_objective_given_control,
    _simulate_M_from_alpha,
)

# ─────────────────────────────────────────────────────────────────────────────
# Small-scale fixture parameters
# ─────────────────────────────────────────────────────────────────────────────

T, N, n_paths = 1.0, 50, 500
nu_val = 0.3
sigma_0, Sigma_0 = 1.0, 1.0
dt = T / N


def _setup():
    rng = np.random.default_rng(10)
    t_grid = np.linspace(0.0, T, N + 1)
    dW = rng.normal(0.0, np.sqrt(dt), (n_paths, N))

    m_func  = lambda t: 0.0
    nu_func = lambda t, s: np.full_like(s, nu_val)

    sigma_paths = simulate_sigma_path(sigma_0, m_func, nu_func, t_grid, dW)
    A_grid, _   = compute_A_and_Im(m_func, t_grid, T)
    nu_paths    = np.full((n_paths, N + 1), nu_val)
    return sigma_paths, nu_paths, A_grid, t_grid, dW


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_backward_bsde_terminal():
    """G_tilde at terminal time should equal G_eps for all paths."""
    sigma_paths, nu_paths, A_grid, t_grid, dW = _setup()
    G_eps = 1e-4
    result = backward_regression_bsde(
        sigma_paths, nu_paths, A_grid, t_grid, dW, G_eps=G_eps, n_basis=5
    )
    G_terminal = result["G_tilde_paths"][:, -1]
    assert np.allclose(G_terminal, G_eps, atol=1e-10), (
        f"G_tilde terminal not equal to G_eps={G_eps}; "
        f"got mean={G_terminal.mean():.2e}"
    )


def test_backward_bsde_positive():
    """G_tilde should remain strictly positive throughout (floor applied)."""
    sigma_paths, nu_paths, A_grid, t_grid, dW = _setup()
    result = backward_regression_bsde(
        sigma_paths, nu_paths, A_grid, t_grid, dW, G_eps=1e-4, n_basis=5
    )
    assert np.all(result["G_tilde_paths"] > 0), "G_tilde went non-positive"


def test_alpha_star_finite():
    """All alpha* values must be finite (no NaN/Inf)."""
    sigma_paths, nu_paths, A_grid, t_grid, dW = _setup()
    result = backward_regression_bsde(
        sigma_paths, nu_paths, A_grid, t_grid, dW, G_eps=1e-4, n_basis=5
    )
    alpha_star = result["alpha_star_paths"]
    assert np.all(np.isfinite(alpha_star)), (
        "alpha* contains non-finite values: "
        f"NaN={np.isnan(alpha_star).sum()}, Inf={np.isinf(alpha_star).sum()}"
    )


def test_dual_objective_ordering():
    """BSDE alpha* should achieve dual objective ≤ the alpha=nu baseline."""
    sigma_paths, nu_paths, A_grid, t_grid, dW = _setup()
    Sigma_grid = np.linspace(Sigma_0, 0.0, N + 1)
    M0 = 1.0

    result = backward_regression_bsde(
        sigma_paths, nu_paths, A_grid, t_grid, dW, G_eps=1e-4, n_basis=5
    )
    alpha_star = result["alpha_star_paths"]

    # BSDE optimal control
    M_star = _simulate_M_from_alpha(alpha_star, M0, t_grid, dW)
    dual_star = compute_dual_objective_given_control(
        sigma_paths, M_star, Sigma_grid, T, dt
    )

    # Baseline: alpha = nu (trivial)
    alpha_nu = np.full_like(alpha_star, nu_val)
    M_nu = _simulate_M_from_alpha(alpha_nu, M0, t_grid, dW)
    dual_nu = compute_dual_objective_given_control(
        sigma_paths, M_nu, Sigma_grid, T, dt
    )

    # Mean dual objective of BSDE star should be ≤ mean of alpha=nu
    # (with some tolerance since this is a numerical approximation)
    assert dual_star.mean() <= dual_nu.mean() + 0.1 * abs(dual_nu.mean()), (
        f"BSDE dual mean {dual_star.mean():.4f} exceeds nu-baseline "
        f"{dual_nu.mean():.4f} by more than 10%"
    )


def test_compute_optimal_control_formula():
    """alpha* = nu + 0.5 * U_tilde / G_tilde, verified against manual computation."""
    rng = np.random.default_rng(20)
    n, m = 100, 30
    G = np.abs(rng.standard_normal((n, m))) + 0.01   # ensure positive
    U = rng.standard_normal((n, m))
    nu = np.full((n, m), nu_val)

    alpha = compute_optimal_control(G, U, nu)
    expected = nu + 0.5 * U / G
    assert np.allclose(alpha, expected, rtol=1e-6)
