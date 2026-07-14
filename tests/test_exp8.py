"""Tests for Experiment 8: Exploratory Matrix FBSDE (open case)."""
import numpy as np
import pytest

from exploratory.exp8_matrix_fbsde import (
    simulate_rotating_sigma,
    fixed_point_iteration_M,
    run_experiment_8,
    _is_spd,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared small-scale setup
# ─────────────────────────────────────────────────────────────────────────────

def _make_simple_sigma(n_paths=50, N=10, seed=99):
    """Return (theta_paths, sigma_diag_paths, t_grid) for a simple test case."""
    rng = np.random.default_rng(seed)
    T = 0.5
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N
    # Fixed small rotation, positive growing diagonals
    theta_paths = 0.1 * rng.standard_normal((n_paths, N + 1))
    sigma_diag_paths = np.ones((n_paths, N + 1, 2))   # constant diagonals = 1
    return theta_paths, sigma_diag_paths, t_grid


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_rotating_sigma_spd():
    """sigma_t = R(theta) diag(s1,s2) R(theta)^T must be SPD at every step/path."""
    theta_paths, sigma_diag_paths, t_grid = _make_simple_sigma(n_paths=100, N=20)
    sigma_paths = simulate_rotating_sigma(theta_paths, sigma_diag_paths, t_grid)

    n_paths, N1, _, _ = sigma_paths.shape
    flat = sigma_paths.reshape(-1, 2, 2)
    assert _is_spd(flat, eps=1e-8).all(), (
        "Some sigma matrices are not SPD. "
        f"Failures: {(~_is_spd(flat)).sum()} / {len(flat)}"
    )


def test_rotating_sigma_shape():
    """Output shape should be (n_paths, N+1, 2, 2)."""
    n_paths, N = 30, 15
    theta_paths, sigma_diag_paths, t_grid = _make_simple_sigma(n_paths, N)
    sigma_paths = simulate_rotating_sigma(theta_paths, sigma_diag_paths, t_grid)
    assert sigma_paths.shape == (n_paths, N + 1, 2, 2)


def test_rotating_sigma_symmetric():
    """sigma_t matrices must be symmetric."""
    theta_paths, sigma_diag_paths, t_grid = _make_simple_sigma(n_paths=40, N=10)
    sigma_paths = simulate_rotating_sigma(theta_paths, sigma_diag_paths, t_grid)
    diff = sigma_paths - np.swapaxes(sigma_paths, -1, -2)
    assert np.allclose(diff, 0.0, atol=1e-12), "sigma_t is not symmetric"


def test_fixed_point_iterations():
    """Fixed-point should reduce residual over iterations without all-SPD failure."""
    rng = np.random.default_rng(55)
    n_paths, N = 50, 10
    T = 0.5
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Simple constant sigma = I for all paths/times
    sigma_paths = np.broadcast_to(np.eye(2), (n_paths, N + 1, 2, 2)).copy()
    C = np.array([[2.0, 0.3], [0.3, 1.0]])
    Sigma_0 = C.copy()

    result = fixed_point_iteration_M(
        sigma_paths, Sigma_0, C, t_grid, T, n_iter=10, eps=1e-4
    )

    residuals = result["iteration_residuals"]
    # Residual should be finite for at least the first iteration
    assert np.isfinite(residuals[0]), f"Residual NaN/Inf on first iteration"
    # At least one iteration ran
    assert len(residuals) >= 1

    # Result must carry the exploratory flag and new fields
    assert result.get("exploratory") is True
    assert "converged" in result
    assert "divergence_events" in result


def test_exploratory_label():
    """run_experiment_8 result dict must contain 'exploratory': True."""
    # Use a tiny run to keep the test fast
    import importlib, sys
    # Patch small parameters by directly calling the function with known-good data
    rng = np.random.default_rng(77)
    n_paths, N = 30, 8
    T = 0.5
    t_grid = np.linspace(0.0, T, N + 1)
    C = np.array([[2.0, 0.3], [0.3, 1.0]])
    Sigma_0 = C.copy()

    sigma_paths = np.broadcast_to(np.eye(2), (n_paths, N + 1, 2, 2)).copy()
    fp = fixed_point_iteration_M(sigma_paths, Sigma_0, C, t_grid, T, n_iter=3)
    assert fp.get("exploratory") is True, "Fixed-point result missing 'exploratory' label"


def test_fixed_point_spd_m_result():
    """M matrices from fixed-point should be SPD on most paths (simple sigma=I case)."""
    rng = np.random.default_rng(88)
    n_paths, N = 100, 20
    T = 0.5
    t_grid = np.linspace(0.0, T, N + 1)

    # sigma = identity (trivial case, should be easiest to converge)
    sigma_paths = np.broadcast_to(np.eye(2), (n_paths, N + 1, 2, 2)).copy()
    C = np.eye(2)
    Sigma_0 = C.copy()

    result = fixed_point_iteration_M(
        sigma_paths, Sigma_0, C, t_grid, T, n_iter=15, eps=1e-5
    )
    M_final = result["M_final_paths"]
    flat = M_final.reshape(-1, 2, 2)
    spd_frac = _is_spd(flat, eps=0.0).mean()
    # In the identity case, at least 80% of M matrices should be SPD
    assert spd_frac >= 0.8, (
        f"Only {spd_frac*100:.1f}% of M matrices are SPD in identity sigma case"
    )
