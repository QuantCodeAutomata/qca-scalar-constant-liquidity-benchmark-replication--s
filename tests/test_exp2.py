"""Tests for Experiment 2: Scalar deterministic time-varying liquidity."""

import numpy as np
import pytest

from src.exp2_scalar_deterministic import (
    compute_I_sigma,
    compute_tail_integrals,
    sigma_constant,
    sigma_sinusoidal,
    sigma_linear_trend,
    simulate_equilibrium_path_det,
    compute_primal_dual_values_det,
    run_diagnostics_det,
)
from src.exp1_scalar_constant import (
    compute_primal_value,
    compute_equilibrium_params,
)


# ---------------------------------------------------------------------------
# I_sigma numerical vs analytic
# ---------------------------------------------------------------------------

class TestISigmaNumerical:

    def test_constant_sigma_analytic(self):
        """For sigma(t) = c, I_sigma = c^2 * T."""
        c, T, N = 2.5, 1.0, 4000
        fn = sigma_constant(c)
        I = compute_I_sigma(fn, T, N)
        assert I == pytest.approx(c ** 2 * T, rel=1e-6)

    def test_sinusoidal_sigma_analytic(self):
        """For sigma(t) = s*(1 + a*sin), integral of sin over full period = 0,
        so I_sigma = s^2 * integral(1 + a*sin)^2 dt = s^2*T*(1 + a^2/2)."""
        s, a, T, N = 1.0, 0.5, 2.0, 8000   # T = 2 = full period
        fn = sigma_sinusoidal(s, a, T)
        I = compute_I_sigma(fn, T, N)
        # integral_0^T (1 + a*sin(2*pi*t/T))^2 dt
        # = T * (1 + a^2/2)
        expected = s ** 2 * T * (1.0 + a ** 2 / 2.0)
        assert I == pytest.approx(expected, rel=1e-4)

    def test_linear_sigma_analytic(self):
        """For sigma(t) = s*(1 + b*t/T), I_sigma = s^2 * T * (1 + b + b^2/3)."""
        s, b, T, N = 1.0, 0.5, 1.0, 8000
        fn = sigma_linear_trend(s, b, T)
        I = compute_I_sigma(fn, T, N)
        # integral_0^T (1 + b*t/T)^2 dt = T*(1 + b + b^2/3)
        expected = s ** 2 * T * (1.0 + b + b ** 2 / 3.0)
        assert I == pytest.approx(expected, rel=1e-4)

    def test_positive(self):
        for fn in [sigma_constant(1.0), sigma_sinusoidal(1.0, 0.5, 1.0)]:
            assert compute_I_sigma(fn, 1.0, 100) > 0.0


# ---------------------------------------------------------------------------
# Tail integrals boundary conditions
# ---------------------------------------------------------------------------

class TestTailIntegrals:

    def test_J0_equals_I_sigma(self):
        """J[0] = I_sigma."""
        fn = sigma_sinusoidal(1.0, 0.4, 1.0)
        T, N = 1.0, 500
        t_grid = np.linspace(0.0, T, N + 1)
        J = compute_tail_integrals(fn, t_grid, T)
        I = compute_I_sigma(fn, T, N)
        assert J[0] == pytest.approx(I, rel=1e-4)

    def test_JN_is_zero(self):
        """J[-1] = 0."""
        fn = sigma_constant(1.5)
        T, N = 1.0, 200
        t_grid = np.linspace(0.0, T, N + 1)
        J = compute_tail_integrals(fn, t_grid, T)
        assert J[-1] == pytest.approx(0.0, abs=1e-14)

    def test_monotone_decreasing(self):
        fn = sigma_linear_trend(1.0, 0.3, 1.0)
        T, N = 1.0, 200
        t_grid = np.linspace(0.0, T, N + 1)
        J = compute_tail_integrals(fn, t_grid, T)
        assert np.all(np.diff(J) <= 1e-14)

    def test_constant_sigma_analytic(self):
        """For constant sigma, J_k = sigma^2 * (T - t_k)."""
        c, T, N = 2.0, 1.0, 1000
        fn = sigma_constant(c)
        t_grid = np.linspace(0.0, T, N + 1)
        J = compute_tail_integrals(fn, t_grid, T)
        expected = c ** 2 * (T - t_grid)
        assert np.allclose(J, expected, rtol=1e-4)


# ---------------------------------------------------------------------------
# Constant sigma recovers Exp 1 formulas
# ---------------------------------------------------------------------------

class TestConstantSigmaRecovery:
    """Exp2 with constant sigma(t) = sigma0 should match Exp1 formulas."""

    @pytest.mark.parametrize("Sigma_0,sigma0", [(1.0, 1.0), (2.0, 1.5), (0.5, 0.8)])
    def test_primal_matches_exp1(self, Sigma_0, sigma0):
        T, N = 1.0, 2000
        fn = sigma_constant(sigma0)
        pd = compute_primal_dual_values_det(fn, Sigma_0, T, N)
        exp1_primal = compute_primal_value(Sigma_0, sigma0, T)
        assert pd["primal"] == pytest.approx(exp1_primal, rel=1e-4)

    @pytest.mark.parametrize("Sigma_0,sigma0", [(1.0, 1.0), (2.0, 1.5)])
    def test_M_star_matches_exp1(self, Sigma_0, sigma0):
        T, N = 1.0, 2000
        fn = sigma_constant(sigma0)
        pd = compute_primal_dual_values_det(fn, Sigma_0, T, N)
        exp1_params = compute_equilibrium_params(0.0, Sigma_0, sigma0, T)
        assert pd["M_star"] == pytest.approx(exp1_params["M_star"], rel=1e-4)


# ---------------------------------------------------------------------------
# Primal = Dual (tight duality) for deterministic case
# ---------------------------------------------------------------------------

class TestPrimalDualEqualityDet:

    @pytest.mark.parametrize("spec", ["constant", "sinusoidal", "linear"])
    def test_primal_equals_dual(self, spec):
        T, N, Sigma_0 = 1.0, 2000, 1.0
        if spec == "constant":
            fn = sigma_constant(1.0)
        elif spec == "sinusoidal":
            fn = sigma_sinusoidal(1.0, 0.5, T)
        else:
            fn = sigma_linear_trend(1.0, 0.3, T)

        pd = compute_primal_dual_values_det(fn, Sigma_0, T, N)
        assert pd["primal"] == pytest.approx(pd["dual"], rel=1e-10)
        assert pd["gap"] < 1e-9

    def test_value_equals_sqrt_Sigma0_I_sigma(self):
        T, N, Sigma_0 = 1.0, 2000, 1.0
        sigma0 = 1.5
        fn = sigma_constant(sigma0)
        I = compute_I_sigma(fn, T, N)
        pd = compute_primal_dual_values_det(fn, Sigma_0, T, N)
        expected = np.sqrt(Sigma_0 * I)
        assert pd["primal"] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Posterior covariance path
# ---------------------------------------------------------------------------

class TestCovariancePathDet:

    def test_Sigma_path_starts_at_Sigma0(self):
        Sigma_0 = 1.5
        fn = sigma_constant(1.0)
        sim = simulate_equilibrium_path_det(
            0.0, Sigma_0, fn, T=1.0, N=200, n_paths=10, seed=0, eps=1e-4
        )
        assert sim["Sigma_path"][0] == pytest.approx(Sigma_0, rel=1e-10)

    def test_Sigma_path_ends_near_zero(self):
        fn = sigma_constant(1.0)
        sim = simulate_equilibrium_path_det(
            0.0, 1.0, fn, T=1.0, N=200, n_paths=10, seed=0, eps=1e-4
        )
        assert sim["Sigma_path"][-1] < 1e-10

    def test_Sigma_path_monotone_decreasing(self):
        fn = sigma_sinusoidal(1.0, 0.3, 1.0)
        sim = simulate_equilibrium_path_det(
            0.0, 1.0, fn, T=1.0, N=500, n_paths=10, seed=0, eps=1e-4
        )
        assert np.all(np.diff(sim["Sigma_path"]) <= 1e-12)

    def test_constant_sigma_covariance_path_analytic(self):
        """For constant sigma, Sigma_t* = Sigma_0 * (T - t) / T (matches Exp1)."""
        Sigma_0, sigma0, T, N = 1.0, 1.0, 1.0, 500
        fn = sigma_constant(sigma0)
        sim = simulate_equilibrium_path_det(
            0.0, Sigma_0, fn, T=T, N=N, n_paths=5, seed=0, eps=1e-4
        )
        t_grid = sim["t_grid"]
        expected = Sigma_0 * (1.0 - t_grid / T)
        assert np.allclose(sim["Sigma_path"], expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Terminal revelation
# ---------------------------------------------------------------------------

class TestRevelationDet:

    @pytest.mark.parametrize("spec_name,fn_args", [
        ("constant", {}),
        ("sinusoidal", {"a": 0.4}),
        ("linear", {"b": 0.3}),
    ])
    def test_mean_terminal_abs_error_small(self, spec_name, fn_args):
        T, Sigma_0 = 1.0, 1.0
        if spec_name == "constant":
            fn = sigma_constant(1.0)
        elif spec_name == "sinusoidal":
            fn = sigma_sinusoidal(1.0, fn_args["a"], T)
        else:
            fn = sigma_linear_trend(1.0, fn_args["b"], T)

        sim = simulate_equilibrium_path_det(
            0.0, Sigma_0, fn, T=T, N=2000, n_paths=3000, seed=42, eps=1e-4
        )
        mean_abs_err = np.mean(np.abs(sim["terminal_error"]))
        assert mean_abs_err < 0.15, f"[{spec_name}] Mean |P_T - v| = {mean_abs_err:.4f}"


# ---------------------------------------------------------------------------
# Simulation structure
# ---------------------------------------------------------------------------

class TestSimStructureDet:

    @pytest.fixture(scope="class")
    def sim(self):
        fn = sigma_sinusoidal(1.0, 0.3, 1.0)
        return simulate_equilibrium_path_det(
            0.0, 1.0, fn, T=1.0, N=100, n_paths=20, seed=5, eps=1e-4
        )

    def test_Y_equals_X_plus_Z(self, sim):
        diff = sim["Y"] - (sim["X"] + sim["Z"])
        assert np.allclose(diff, 0.0, atol=1e-14)

    def test_P_equals_p0_plus_xi(self, sim):
        diff = sim["P"] - (0.0 + sim["xi"])
        assert np.allclose(diff, 0.0, atol=1e-14)

    def test_shapes_consistent(self, sim):
        n, N = 20, 100
        assert sim["X"].shape == (n, N + 1)
        assert sim["v"].shape == (n,)
        assert sim["Sigma_path"].shape == (N + 1,)

    def test_wealth_positive_mean(self, sim):
        """Equilibrium insider should earn positive expected profit."""
        assert np.mean(sim["wealth"]) > 0.0
