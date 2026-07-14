"""Tests for Experiment 3: constant matrix-volatility benchmark (Section 5.3)."""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.matrix_utils import is_spd, spd_inv, symmetrize
from src.exp3_matrix_constant import (
    check_revelation_multiasset,
    compute_matrix_equilibrium_params,
    compute_matrix_primal_dual,
    simulate_matrix_constant_case,
    verify_matrix_covariance_identity,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def diagonal_2d():
    """Diagonal 2×2 test case."""
    C = np.diag([2.0, 1.0])
    sigma = np.diag([1.0, 0.5])
    p0 = np.zeros(2)
    return p0, C, sigma


@pytest.fixture()
def noncommuting_2d():
    """Non-commuting 2×2 SPD test case."""
    C = np.array([[2.0, 0.5], [0.5, 1.0]])
    sigma = np.array([[1.0, 0.3], [0.3, 0.8]])
    p0 = np.zeros(2)
    return p0, C, sigma


@pytest.fixture()
def random_3d():
    """Random 3×3 SPD test case."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((3, 3))
    C = symmetrize(A @ A.T) + 3 * np.eye(3)
    B = rng.standard_normal((3, 3))
    sigma = symmetrize(B @ B.T) + 3 * np.eye(3)
    p0 = np.zeros(3)
    return p0, C, sigma


# ---------------------------------------------------------------------------
# Parameter tests
# ---------------------------------------------------------------------------

def test_matrix_params_M_star_spd(diagonal_2d, noncommuting_2d, random_3d):
    """M* must be SPD for all test cases."""
    for p0, C, sigma in [diagonal_2d, noncommuting_2d, random_3d]:
        params = compute_matrix_equilibrium_params(C, sigma, T=1.0)
        assert is_spd(params["M_star"]), f"M* not SPD for n={C.shape[0]}"


def test_Lambda_is_inverse_M_star(diagonal_2d, noncommuting_2d):
    """Lambda = inv(M*), so Lambda @ M* = I within tolerance."""
    for p0, C, sigma in [diagonal_2d, noncommuting_2d]:
        params = compute_matrix_equilibrium_params(C, sigma, T=1.0)
        M_star = params["M_star"]
        Lambda = params["Lambda"]
        n = M_star.shape[0]
        product = Lambda @ M_star
        err = np.max(np.abs(product - np.eye(n)))
        assert err < 1e-10, f"Lambda @ M* != I, max err = {err:.2e}"


def test_covariance_identity_diagonal(diagonal_2d):
    """For diagonal case: C = T * Lambda @ sigma^2 @ Lambda."""
    p0, C, sigma = diagonal_2d
    T = 1.0
    params = compute_matrix_equilibrium_params(C, sigma, T)
    cov_check = verify_matrix_covariance_identity(params["Lambda"], sigma, T, C)
    assert cov_check["frob_residual"] < 1e-10, (
        f"Covariance identity Frobenius error = {cov_check['frob_residual']:.2e}"
    )


def test_covariance_identity_noncommuting(noncommuting_2d):
    """Covariance identity holds for non-commuting 2×2 matrices."""
    p0, C, sigma = noncommuting_2d
    T = 1.0
    params = compute_matrix_equilibrium_params(C, sigma, T)
    cov_check = verify_matrix_covariance_identity(params["Lambda"], sigma, T, C)
    assert cov_check["frob_residual"] < 1e-10, (
        f"Covariance identity Frobenius error = {cov_check['frob_residual']:.2e}"
    )


def test_Lambda_spd(diagonal_2d, noncommuting_2d, random_3d):
    """Lambda must be SPD."""
    for p0, C, sigma in [diagonal_2d, noncommuting_2d, random_3d]:
        params = compute_matrix_equilibrium_params(C, sigma, T=1.0)
        assert is_spd(params["Lambda"]), "Lambda not SPD"


# ---------------------------------------------------------------------------
# Primal-dual tests
# ---------------------------------------------------------------------------

def test_primal_dual_diagonal(diagonal_2d):
    """Primal ≈ dual for diagonal 2×2 case."""
    p0, C, sigma = diagonal_2d
    result = compute_matrix_primal_dual(C, sigma, T=1.0)
    assert result["gap"] < 1e-10, f"Primal-dual gap = {result['gap']:.2e}"
    assert result["primal"] > 0, "Primal value should be positive"


def test_primal_dual_noncommuting(noncommuting_2d):
    """Primal ≈ dual for non-commuting 2×2 case."""
    p0, C, sigma = noncommuting_2d
    result = compute_matrix_primal_dual(C, sigma, T=1.0)
    assert result["gap"] < 1e-10, f"Primal-dual gap = {result['gap']:.2e}"


def test_primal_dual_random_3d(random_3d):
    """Primal ≈ dual for random 3×3 case."""
    p0, C, sigma = random_3d
    result = compute_matrix_primal_dual(C, sigma, T=1.0)
    assert result["gap"] < 1e-8, f"Primal-dual gap = {result['gap']:.2e}"


def test_primal_scales_with_T(diagonal_2d):
    """Primal value scales correctly with T."""
    p0, C, sigma = diagonal_2d
    pd1 = compute_matrix_primal_dual(C, sigma, T=1.0)
    pd2 = compute_matrix_primal_dual(C, sigma, T=2.0)
    # Primal = T * tr(sqrt(sigma @ C/T @ sigma)) = sqrt(T) * tr(sqrt(sigma @ C @ sigma))
    # Ratio should be sqrt(2) ≈ 1.4142
    ratio = pd2["primal"] / pd1["primal"]
    assert abs(ratio - np.sqrt(2.0)) < 1e-8, f"T-scaling error: ratio = {ratio:.6f}"


# ---------------------------------------------------------------------------
# Simulation tests
# ---------------------------------------------------------------------------

def test_simulation_shapes(diagonal_2d):
    """Simulation output arrays have correct shapes."""
    p0, C, sigma = diagonal_2d
    N, n_paths = 100, 200
    sim = simulate_matrix_constant_case(p0, C, sigma, T=1.0, N=N, n_paths=n_paths, seed=0, eps=1e-4)
    n = 2
    assert sim["X"].shape == (n_paths, N + 1, n)
    assert sim["Y"].shape == (n_paths, N + 1, n)
    assert sim["P"].shape == (n_paths, N + 1, n)
    assert sim["v"].shape == (n_paths, n)


def test_initial_price_equals_prior_mean(diagonal_2d):
    """P[0] = p0 for all paths."""
    p0, C, sigma = diagonal_2d
    sim = simulate_matrix_constant_case(p0, C, sigma, T=1.0, N=100, n_paths=500, seed=0, eps=1e-4)
    assert np.allclose(sim["P"][:, 0, :], p0), "Initial price should equal prior mean"


def test_terminal_revelation_diagonal(diagonal_2d):
    """Mean L2 revelation error should be small (< 0.5) for N=500."""
    p0, C, sigma = diagonal_2d
    sim = simulate_matrix_constant_case(p0, C, sigma, T=1.0, N=500, n_paths=2000, seed=42, eps=1e-4)
    rev = check_revelation_multiasset(sim["P"][:, -1, :], sim["v"])
    assert rev["mean_l2_error"] < 0.5, f"Mean L2 revelation error = {rev['mean_l2_error']:.4f}"


def test_terminal_revelation_noncommuting(noncommuting_2d):
    """Mean L2 revelation error < 0.5 for non-commuting case."""
    p0, C, sigma = noncommuting_2d
    sim = simulate_matrix_constant_case(p0, C, sigma, T=1.0, N=500, n_paths=2000, seed=42, eps=1e-4)
    rev = check_revelation_multiasset(sim["P"][:, -1, :], sim["v"])
    assert rev["mean_l2_error"] < 0.5, f"Mean L2 revelation error = {rev['mean_l2_error']:.4f}"


def test_strategy_formula_equivalence(diagonal_2d):
    """Bridge and general-formula strategies agree at midpoint."""
    p0, C, sigma = diagonal_2d
    sim = simulate_matrix_constant_case(p0, C, sigma, T=1.0, N=500, n_paths=2000, seed=42, eps=1e-4)
    # strategy_equiv_err should be small
    assert sim["strategy_equiv_err"] < 0.5, (
        f"Strategy equivalence error = {sim['strategy_equiv_err']:.4f}"
    )


# ---------------------------------------------------------------------------
# Revelation function tests
# ---------------------------------------------------------------------------

def test_revelation_perfect():
    """check_revelation_multiasset with P_T = v should give zero error."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal((1000, 2))
    rev = check_revelation_multiasset(v, v)
    assert rev["mean_l2_error"] == 0.0
    assert rev["max_l2_error"] == 0.0


def test_revelation_known_error():
    """check_revelation_multiasset with known offset gives predictable result."""
    v = np.zeros((100, 2))
    P_T = np.ones((100, 2))  # offset 1 in each component -> L2 = sqrt(2)
    rev = check_revelation_multiasset(P_T, v)
    assert abs(rev["mean_l2_error"] - np.sqrt(2)) < 1e-10


# ---------------------------------------------------------------------------
# Scalar recovery: diagonal case with n=1 analog
# ---------------------------------------------------------------------------

def test_scalar_recovery_via_1d_diag():
    """1×1 diagonal case recovers scalar benchmark."""
    C = np.array([[1.0]])
    sigma = np.array([[1.0]])
    T = 1.0
    params = compute_matrix_equilibrium_params(C, sigma, T)
    # Scalar: M* = sigma/sqrt(Sigma_0) = 1/1 = 1
    assert abs(params["M_star"][0, 0] - 1.0) < 1e-10
    # Scalar: Lambda = sqrt(Sigma_0)/sigma = 1
    assert abs(params["Lambda"][0, 0] - 1.0) < 1e-10
    # Primal = Dual = T * sqrt(1) = 1
    pd = compute_matrix_primal_dual(C, sigma, T)
    assert abs(pd["primal"] - 1.0) < 1e-10
    assert abs(pd["dual"] - 1.0) < 1e-10
