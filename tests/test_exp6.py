"""Tests for Experiment 6: common-eigenbasis multidimensional stochastic-liquidity (Section 5.6)."""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.matrix_utils import is_spd, symmetrize
from src.exp6_common_eigenbasis import (
    assemble_matrix_depth,
    simulate_eigenbasis_case,
    verify_common_basis,
    verify_eigenbasis_equivalence,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def basis_n2():
    """Random orthogonal 2×2 basis."""
    rng = np.random.default_rng(10)
    A = rng.standard_normal((2, 2))
    V, _ = np.linalg.qr(A)
    Sigma_0_diag = np.array([2.0, 0.5])
    sigma_0_diag = np.array([1.0, 0.8])
    m_diag = np.array([0.1, 0.0])
    nu_diag = np.zeros(2)
    p0 = np.zeros(2)
    return V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag


@pytest.fixture()
def basis_n3():
    """Random orthogonal 3×3 basis for stochastic case."""
    rng = np.random.default_rng(11)
    A = rng.standard_normal((3, 3))
    V, _ = np.linalg.qr(A)
    Sigma_0_diag = np.array([3.0, 1.0, 0.5])
    sigma_0_diag = np.array([1.2, 1.0, 0.7])
    m_diag = np.array([0.1, 0.0, 0.2])
    nu_diag = np.array([0.2, 0.15, 0.1])
    p0 = np.zeros(3)
    return V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag


# ---------------------------------------------------------------------------
# Basis verification tests
# ---------------------------------------------------------------------------

def test_V_orthogonal(basis_n2):
    """V.T @ V should be identity."""
    V, *_ = basis_n2
    n = V.shape[0]
    err = np.max(np.abs(V.T @ V - np.eye(n)))
    assert err < 1e-12, f"V not orthogonal, max err = {err:.2e}"


def test_common_basis_verification(basis_n2):
    """verify_common_basis should return True for a correctly constructed basis."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    C = V @ np.diag(Sigma_0_diag) @ V.T
    # Dummy sigma_t_diag_paths (not checked internally)
    sigma_t_diag_paths = np.ones((2, 100))
    assert verify_common_basis(V, C, Sigma_0_diag, sigma_t_diag_paths)


def test_common_basis_fails_wrong_C(basis_n2):
    """verify_common_basis should fail if C does not match the basis."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    n = V.shape[0]
    C_wrong = np.eye(n) * 999.0  # wrong C
    sigma_t_diag_paths = np.ones((n, 10))
    assert not verify_common_basis(V, C_wrong, Sigma_0_diag, sigma_t_diag_paths)


# ---------------------------------------------------------------------------
# Matrix assembly tests
# ---------------------------------------------------------------------------

def test_matrix_assembly_shape(basis_n2):
    """Assembled M_t* has shape (N+1, n, n)."""
    V, *_ = basis_n2
    n = 2
    N = 50
    M_diag_paths = np.ones((n, N + 1))  # constant depth 1 per coord
    M_matrix = assemble_matrix_depth(V, M_diag_paths, n, N)
    assert M_matrix.shape == (N + 1, n, n)


def test_matrix_assembly_identity_basis():
    """With V=I and M_diag all ones, assembled M_t* = I."""
    n = 3
    V = np.eye(n)
    N = 10
    M_diag_paths = np.ones((n, N + 1))
    M_matrix = assemble_matrix_depth(V, M_diag_paths, n, N)
    for k in range(N + 1):
        err = np.max(np.abs(M_matrix[k] - np.eye(n)))
        assert err < 1e-12, f"M_matrix[{k}] != I with V=I and uniform depth"


def test_matrix_assembly_spd(basis_n2):
    """Assembled M_t* should be SPD at each time step."""
    V, *_ = basis_n2
    n = 2
    N = 20
    M_diag_paths = np.random.default_rng(0).uniform(0.5, 2.0, (n, N + 1))
    M_matrix = assemble_matrix_depth(V, M_diag_paths, n, N)
    for k in range(N + 1):
        assert is_spd(M_matrix[k]), f"M_matrix[{k}] not SPD"


# ---------------------------------------------------------------------------
# Simulation tests
# ---------------------------------------------------------------------------

def test_simulation_det_n2_shapes(basis_n2):
    """Deterministic n=2 simulation has correct output shapes."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    n = 2
    N, n_paths = 50, 100
    sim = simulate_eigenbasis_case(
        n, V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag,
        T=1.0, N=N, n_paths=n_paths, seed=0, eps=1e-4, mode="deterministic",
    )
    assert sim["xi_eig"].shape == (n_paths, N + 1, n)
    assert sim["P_eig"].shape == (n_paths, N + 1, n)
    assert sim["v_eig"].shape == (n_paths, n)
    assert sim["v_orig"].shape == (n_paths, n)


def test_eigenbasis_equivalence_det(basis_n2):
    """Eigenbasis and original-basis representations should agree."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    n = 2
    sim = simulate_eigenbasis_case(
        n, V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag,
        T=1.0, N=100, n_paths=200, seed=0, eps=1e-4, mode="deterministic",
    )
    equiv = verify_eigenbasis_equivalence(sim, V)
    # Discrepancy should be machine-zero since it's just a basis transform
    assert equiv["max_discrepancy"] < 1e-10, (
        f"Eigenbasis equivalence max discrepancy = {equiv['max_discrepancy']:.2e}"
    )


def test_revelation_det_n2(basis_n2):
    """Terminal revelation error should be small for deterministic case with sufficient N."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    n = 2
    sim = simulate_eigenbasis_case(
        n, V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag,
        T=1.0, N=500, n_paths=1000, seed=42, eps=1e-4, mode="deterministic",
    )
    assert sim["revelation_error_mean"] < 1.0, (
        f"Revelation L2 error = {sim['revelation_error_mean']:.4f}"
    )


def test_revelation_stoch_n3(basis_n3):
    """Terminal revelation error finite and positive for stochastic case."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n3
    n = 3
    sim = simulate_eigenbasis_case(
        n, V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag,
        T=1.0, N=200, n_paths=500, seed=7, eps=1e-4, mode="stochastic_growth",
    )
    # Should be finite
    assert np.isfinite(sim["revelation_error_mean"])
    assert sim["revelation_error_mean"] >= 0.0


def test_covariance_matrix_spd(basis_n2):
    """Assembled covariance matrix should be SPD at t=0."""
    V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag = basis_n2
    n = 2
    sim = simulate_eigenbasis_case(
        n, V, p0, Sigma_0_diag, sigma_0_diag, m_diag, nu_diag,
        T=1.0, N=100, n_paths=100, seed=0, eps=1e-4, mode="deterministic",
    )
    # Sigma_matrix at t=0 should be C = V diag(Sigma_0) V.T
    Sigma_0 = sim["Sigma_matrix"][0]
    assert is_spd(Sigma_0), "Sigma_matrix at t=0 is not SPD"
    # Also check it matches C
    C_expected = symmetrize(V @ np.diag(Sigma_0_diag) @ V.T)
    err = np.max(np.abs(Sigma_0 - C_expected))
    assert err < 1e-10, f"Sigma(0) != C, max err = {err:.2e}"
