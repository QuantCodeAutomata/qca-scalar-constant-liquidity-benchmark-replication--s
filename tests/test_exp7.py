"""Tests for Experiment 7: Sensitivity derivative verification (Proposition 4.7)."""

import numpy as np
import pytest

from src.exp7_sensitivity import (
    scalar_optimal_value,
    scalar_M0_star,
    scalar_det_liquidity_value,
    finite_difference_scalar,
    matrix_optimal_value,
    matrix_M0_star,
    finite_difference_directional_matrix,
)
from src.matrix_utils import is_spd, symmetrize


# ---------------------------------------------------------------------------
# Scalar: FD matches analytical derivative
# ---------------------------------------------------------------------------

class TestScalarFD:

    @pytest.mark.parametrize("Sigma_0", [0.25, 0.5, 1.0, 2.0, 4.0])
    def test_fd_matches_analytical_small_eps(self, Sigma_0):
        """Central FD at eps=1e-4 should match 0.5*M_0* to < 1e-6."""
        sigma, T = 1.0, 1.0
        res = finite_difference_scalar(Sigma_0, sigma, T, [1e-4])
        assert res["abs_errors"][0] < 1e-6

    def test_analytical_derivative_formula(self):
        """Analytical = 0.5 * sigma / sqrt(Sigma_0)."""
        Sigma_0, sigma = 2.0, 1.5
        res = finite_difference_scalar(Sigma_0, sigma, 1.0, [1e-5])
        expected = 0.5 * scalar_M0_star(Sigma_0, sigma)
        assert res["analytical_deriv"] == pytest.approx(expected, rel=1e-12)

    def test_fd_returns_correct_shape(self):
        eps_values = [1e-1, 1e-2, 1e-3, 1e-4]
        res = finite_difference_scalar(1.0, 1.0, 1.0, eps_values)
        assert len(res["fd_deriv"]) == 4
        assert len(res["abs_errors"]) == 4
        assert len(res["eps_values"]) == 4

    def test_fd_is_positive(self):
        """G* = T*sigma*sqrt(Sigma_0) is increasing in Sigma_0, so derivative > 0."""
        res = finite_difference_scalar(1.0, 1.0, 1.0, [1e-4])
        assert res["fd_deriv"][0] > 0.0


# ---------------------------------------------------------------------------
# Scalar: second-order convergence of FD error
# ---------------------------------------------------------------------------

class TestScalarFDConvergence:

    def test_error_decreases_with_eps(self):
        """Smaller eps should give smaller FD error (until rounding noise floor)."""
        eps_values = [1e-1, 1e-2, 1e-3, 1e-4]
        res = finite_difference_scalar(1.0, 1.0, 1.0, eps_values)
        errors = res["abs_errors"]
        # At minimum, the first three should be strictly decreasing
        assert errors[0] > errors[1] > errors[2]

    def test_second_order_convergence(self):
        """Central FD has O(eps^2) error: halving eps should quarter the error."""
        eps_values = [1e-2, 5e-3, 2.5e-3]
        res = finite_difference_scalar(1.0, 1.0, 1.0, eps_values)
        e0, e1 = res["abs_errors"][0], res["abs_errors"][1]
        # Ratio should be ~4 for halving eps
        ratio = e0 / e1
        assert ratio == pytest.approx(4.0, rel=0.5)


# ---------------------------------------------------------------------------
# Scalar optimal value function
# ---------------------------------------------------------------------------

class TestScalarOptimalValue:

    def test_standard(self):
        assert scalar_optimal_value(1.0, 1.0, 1.0) == pytest.approx(1.0)

    def test_scales_with_sqrt_Sigma0(self):
        sigma, T = 1.0, 1.0
        v1 = scalar_optimal_value(1.0, sigma, T)
        v4 = scalar_optimal_value(4.0, sigma, T)
        assert v4 == pytest.approx(2.0 * v1, rel=1e-12)

    def test_scales_linearly_with_T(self):
        Sigma_0, sigma = 1.0, 1.0
        v1 = scalar_optimal_value(Sigma_0, sigma, 1.0)
        v2 = scalar_optimal_value(Sigma_0, sigma, 2.0)
        assert v2 == pytest.approx(2.0 * v1, rel=1e-12)

    def test_positive(self):
        assert scalar_optimal_value(0.5, 2.0, 0.5) > 0.0


# ---------------------------------------------------------------------------
# Scalar M0_star
# ---------------------------------------------------------------------------

class TestScalarM0Star:

    def test_standard(self):
        assert scalar_M0_star(1.0, 1.0) == pytest.approx(1.0)

    def test_formula(self):
        Sigma_0, sigma = 4.0, 2.0
        assert scalar_M0_star(Sigma_0, sigma) == pytest.approx(sigma / np.sqrt(Sigma_0))

    def test_inverse_of_lambda_star(self):
        from src.exp1_scalar_constant import compute_equilibrium_params
        for Sigma_0, sigma in [(1.0, 1.0), (2.0, 3.0), (0.5, 0.5)]:
            p = compute_equilibrium_params(0.0, Sigma_0, sigma, 1.0)
            assert scalar_M0_star(Sigma_0, sigma) == pytest.approx(p["M_star"], rel=1e-12)


# ---------------------------------------------------------------------------
# Matrix: M0_star is SPD
# ---------------------------------------------------------------------------

class TestMatrixM0StarSPD:

    @pytest.fixture
    def matrices(self):
        rng = np.random.default_rng(42)
        d = 3
        A = rng.normal(size=(d, d))
        C = symmetrize(A @ A.T) + d * np.eye(d)
        B = rng.normal(size=(d, d))
        sigma_mat = symmetrize(B @ B.T) + d * np.eye(d)
        return C, sigma_mat

    def test_M0_star_is_spd(self, matrices):
        C, sigma_mat = matrices
        M = matrix_M0_star(C, sigma_mat)
        assert is_spd(M)

    def test_M0_star_is_symmetric(self, matrices):
        C, sigma_mat = matrices
        M = matrix_M0_star(C, sigma_mat)
        assert np.allclose(M, M.T, atol=1e-12)

    def test_M0_star_shape(self, matrices):
        C, sigma_mat = matrices
        M = matrix_M0_star(C, sigma_mat)
        d = C.shape[0]
        assert M.shape == (d, d)

    def test_scalar_case_matches(self):
        """1×1 matrix case should reduce to the scalar formula."""
        Sigma_0, sigma = 2.0, 1.5
        C = np.array([[Sigma_0]])
        sigma_mat = np.array([[sigma]])
        M = matrix_M0_star(C, sigma_mat)
        expected = scalar_M0_star(Sigma_0, sigma)
        assert M[0, 0] == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# Matrix: optimal value is positive
# ---------------------------------------------------------------------------

class TestMatrixOptimalValue:

    @pytest.fixture
    def matrices(self):
        rng = np.random.default_rng(7)
        d = 3
        A = rng.normal(size=(d, d))
        C = symmetrize(A @ A.T) + d * np.eye(d)
        B = rng.normal(size=(d, d))
        sigma_mat = symmetrize(B @ B.T) + d * np.eye(d)
        return C, sigma_mat

    def test_positive(self, matrices):
        C, sigma_mat = matrices
        G = matrix_optimal_value(C, sigma_mat, T=1.0)
        assert G > 0.0

    def test_scalar_case_matches(self):
        Sigma_0, sigma, T = 1.5, 2.0, 1.0
        C = np.array([[Sigma_0]])
        sigma_mat = np.array([[sigma]])
        G_mat = matrix_optimal_value(C, sigma_mat, T)
        G_scalar = scalar_optimal_value(Sigma_0, sigma, T)
        assert G_mat == pytest.approx(G_scalar, rel=1e-10)

    def test_increases_with_C(self, matrices):
        """Scaling C up by a factor should increase G*."""
        C, sigma_mat = matrices
        G1 = matrix_optimal_value(C, sigma_mat, T=1.0)
        G2 = matrix_optimal_value(2.0 * C, sigma_mat, T=1.0)
        assert G2 > G1


# ---------------------------------------------------------------------------
# Matrix: FD matches analytical derivative
# ---------------------------------------------------------------------------

class TestMatrixFD:

    @pytest.fixture(scope="class")
    def setup(self):
        rng = np.random.default_rng(0)
        d = 3
        A = rng.normal(size=(d, d))
        C = symmetrize(A @ A.T) + d * np.eye(d)
        B = rng.normal(size=(d, d))
        sigma_mat = symmetrize(B @ B.T) + d * np.eye(d)
        H = symmetrize(np.eye(d))  # identity direction
        return C, sigma_mat, H

    def test_fd_matches_analytical_small_eps(self, setup):
        C, sigma_mat, H = setup
        res = finite_difference_directional_matrix(C, sigma_mat, T=1.0, H=H, eps_values=[1e-4])
        if res["spd_ok"][0]:
            assert res["abs_errors"][0] < 1e-6

    def test_analytical_is_half_trace_M_H(self, setup):
        C, sigma_mat, H = setup
        M0 = matrix_M0_star(C, sigma_mat)
        expected = 0.5 * np.trace(M0 @ H)
        res = finite_difference_directional_matrix(C, sigma_mat, T=1.0, H=H, eps_values=[1e-5])
        assert res["analytical_deriv"] == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("eps", [1e-2, 1e-3, 1e-4, 1e-5])
    def test_error_decreases_towards_zero(self, setup, eps):
        C, sigma_mat, H = setup
        res = finite_difference_directional_matrix(C, sigma_mat, T=1.0, H=H, eps_values=[eps])
        if res["spd_ok"][0]:
            assert res["abs_errors"][0] < 0.01  # loose bound

    def test_multiple_H_directions(self, setup):
        C, sigma_mat, _ = setup
        rng = np.random.default_rng(123)
        d = C.shape[0]
        for _ in range(3):
            H = symmetrize(rng.normal(size=(d, d)))
            res = finite_difference_directional_matrix(
                C, sigma_mat, T=1.0, H=H, eps_values=[1e-4]
            )
            if res["spd_ok"][0]:
                assert res["abs_errors"][0] < 1e-5

    def test_scalar_case_matrix_vs_scalar(self):
        """1×1 matrix FD should match the scalar FD."""
        Sigma_0, sigma, T = 1.0, 1.0, 1.0
        C = np.array([[Sigma_0]])
        sigma_mat = np.array([[sigma]])
        H = np.array([[1.0]])
        eps_values = [1e-4, 1e-5]

        mat_res = finite_difference_directional_matrix(C, sigma_mat, T, H, eps_values)
        sc_res = finite_difference_scalar(Sigma_0, sigma, T, eps_values)

        for fd_m, fd_s, ok in zip(mat_res["fd_deriv"], sc_res["fd_deriv"], mat_res["spd_ok"]):
            if ok:
                assert fd_m == pytest.approx(fd_s, rel=1e-8)


# ---------------------------------------------------------------------------
# Scalar deterministic liquidity value
# ---------------------------------------------------------------------------

class TestScalarDetLiquidityValue:

    def test_constant_sigma_matches_scalar(self):
        from src.exp2_scalar_deterministic import sigma_constant
        Sigma_0, sigma0, T, N = 1.0, 1.0, 1.0, 4000
        fn = sigma_constant(sigma0)
        G_det = scalar_det_liquidity_value(Sigma_0, fn, T, N)
        G_scalar = scalar_optimal_value(Sigma_0, sigma0, T)
        assert G_det == pytest.approx(G_scalar, rel=1e-4)

    def test_positive(self):
        from src.exp2_scalar_deterministic import sigma_sinusoidal
        fn = sigma_sinusoidal(1.0, 0.3, 1.0)
        assert scalar_det_liquidity_value(1.0, fn, 1.0, 2000) > 0.0
