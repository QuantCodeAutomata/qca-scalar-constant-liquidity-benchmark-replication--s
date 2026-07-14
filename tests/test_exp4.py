"""Tests for Experiment 4: Scalar Stochastic-Liquidity (Section 5.4)."""
import numpy as np
import pytest

from src.exp4_stochastic_liquidity import (
    simulate_sigma_path,
    compute_A_and_Im,
    compute_M_lambda_Sigma,
    simulate_equilibrium_given_sigma,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures / helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_grid(T=1.0, N=50):
    return np.linspace(0.0, T, N + 1)


def _constant_m(m_val):
    return lambda t: m_val


def _constant_nu(nu_val):
    return lambda t, s: np.full_like(s, nu_val)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_sigma_path_positive():
    """All sigma_t > 0 after log-Euler simulation, for various (m, nu) specs."""
    rng = np.random.default_rng(1)
    T, N, n_paths = 1.0, 100, 500
    t_grid = _make_grid(T, N)
    dt = T / N
    dW = rng.normal(0.0, np.sqrt(dt), (n_paths, N))

    for m_val, nu_val in [(0.0, 0.3), (0.5, 0.2), (-0.2, 0.5)]:
        sigma = simulate_sigma_path(
            sigma_0=1.0,
            m_func=_constant_m(m_val),
            nu_func=_constant_nu(nu_val),
            t_grid=t_grid,
            dW=dW,
        )
        assert sigma.shape == (n_paths, N + 1), "Wrong shape"
        assert np.all(sigma > 0), f"Non-positive sigma for m={m_val}, nu={nu_val}"


def test_A_grid_monotone():
    """A_t is non-decreasing for non-negative m(t) and non-increasing for non-positive."""
    T, N = 1.0, 200
    t_grid = _make_grid(T, N)

    # Positive constant m → A should be strictly increasing
    A_pos, _ = compute_A_and_Im(_constant_m(0.3), t_grid, T)
    assert np.all(np.diff(A_pos) >= -1e-12), "A not monotone for positive m"
    assert A_pos[0] == pytest.approx(0.0)
    assert A_pos[-1] == pytest.approx(0.3 * T, rel=1e-3)

    # Zero m → A should be constant zero
    A_zero, _ = compute_A_and_Im(_constant_m(0.0), t_grid, T)
    assert np.allclose(A_zero, 0.0)

    # Negative m → A should be non-increasing
    A_neg, _ = compute_A_and_Im(_constant_m(-0.2), t_grid, T)
    assert np.all(np.diff(A_neg) <= 1e-12)


def test_A_grid_and_Im_values():
    """For m=const, A_t = m*t and I_m = integral exp(2*m*t) dt = (exp(2mT)-1)/(2m)."""
    T, N = 1.0, 1000
    t_grid = _make_grid(T, N)
    m = 0.4
    A_grid, I_m = compute_A_and_Im(_constant_m(m), t_grid, T)

    # A_t should be m*t
    assert np.allclose(A_grid, m * t_grid, atol=1e-3)

    # I_m analytic: (exp(2mT) - 1) / (2m)
    I_m_analytic = (np.exp(2 * m * T) - 1) / (2 * m)
    assert I_m == pytest.approx(I_m_analytic, rel=1e-3)


def test_covariance_identity_stochastic():
    """lambda_t^2 * sigma_t^2 = Sigma_0 * exp(2*A_t) / I_m is deterministic.

    This means ALL paths give the same product at every time step.
    """
    rng = np.random.default_rng(2)
    T, N, n_paths = 1.0, 100, 300
    t_grid = _make_grid(T, N)
    dt = T / N
    Sigma_0 = 1.0
    dW = rng.normal(0.0, np.sqrt(dt), (n_paths, N))

    m_func = _constant_m(0.2)
    nu_func = _constant_nu(0.25)
    sigma_paths = simulate_sigma_path(1.0, m_func, nu_func, t_grid, dW)
    A_grid, I_m = compute_A_and_Im(m_func, t_grid, T)
    qty = compute_M_lambda_Sigma(sigma_paths, A_grid, I_m, Sigma_0, t_grid)

    lambda_paths = qty["lambda_paths"]
    prod = (lambda_paths ** 2) * (sigma_paths ** 2)   # should be deterministic

    # Expected deterministic value: Sigma_0 * exp(2*A_t) / I_m
    expected = Sigma_0 * np.exp(2.0 * A_grid) / I_m   # (N+1,)

    # Check that every path equals the deterministic expected value
    for path_idx in range(n_paths):
        assert np.allclose(prod[path_idx], expected, rtol=1e-6), (
            f"Covariance identity violated on path {path_idx}"
        )


def test_M_lambda_relationship():
    """M_t * lambda_t = 1 at every time step for every path."""
    rng = np.random.default_rng(3)
    T, N, n_paths = 1.0, 80, 200
    t_grid = _make_grid(T, N)
    dt = T / N
    dW = rng.normal(0.0, np.sqrt(dt), (n_paths, N))

    sigma_paths = simulate_sigma_path(
        1.0, _constant_m(0.1), _constant_nu(0.3), t_grid, dW
    )
    A_grid, I_m = compute_A_and_Im(_constant_m(0.1), t_grid, T)
    qty = compute_M_lambda_Sigma(sigma_paths, A_grid, I_m, Sigma_0=1.0, t_grid=t_grid)

    product = qty["M_paths"] * qty["lambda_paths"]
    assert np.allclose(product, 1.0, rtol=1e-6), (
        "M_t * lambda_t != 1: max deviation = {:.2e}".format(
            np.abs(product - 1.0).max()
        )
    )


def test_terminal_revelation_exp4():
    """Mean |P_T - v| is small relative to prior std sqrt(Sigma_0)."""
    rng = np.random.default_rng(4)
    T, N, n_paths = 1.0, 200, 2000
    t_grid = _make_grid(T, N)
    dt = T / N
    p0, Sigma_0, sigma_0 = 0.0, 1.0, 1.0

    dW = rng.normal(0.0, np.sqrt(dt), (n_paths, N))
    dB = rng.normal(0.0, np.sqrt(dt), (n_paths, N))
    v  = rng.normal(p0, np.sqrt(Sigma_0), n_paths)

    m_func  = _constant_m(0.0)
    nu_func = _constant_nu(0.3)

    sigma_paths = simulate_sigma_path(sigma_0, m_func, nu_func, t_grid, dW)
    A_grid, I_m = compute_A_and_Im(m_func, t_grid, T)
    qty = compute_M_lambda_Sigma(sigma_paths, A_grid, I_m, Sigma_0, t_grid)

    eq = simulate_equilibrium_given_sigma(
        sigma_paths, qty["lambda_paths"], qty["Sigma_grid"],
        v, p0, t_grid, dB, T, eps=1e-8,
    )

    terminal_error = np.abs(eq["P"][:, -1] - v).mean()
    # Revelation error should be significantly smaller than the prior std
    assert terminal_error < 0.5 * np.sqrt(Sigma_0), (
        f"Terminal revelation error {terminal_error:.4f} too large "
        f"(prior std = {np.sqrt(Sigma_0):.4f})"
    )
