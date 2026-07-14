"""Tests for Experiment 1: Scalar constant-liquidity Kyle model benchmark."""

import numpy as np
import pytest

from src.exp1_scalar_constant import (
    compute_equilibrium_params,
    compute_primal_value,
    compute_dual_value,
    compute_posterior_covariance_path,
    compute_wealth,
    verify_covariance_identity,
    simulate_scalar_constant_case,
    run_off_equilibrium_strategies,
)


# ---------------------------------------------------------------------------
# Equilibrium parameter formulas
# ---------------------------------------------------------------------------

class TestEquilibriumParams:
    """M* = sigma / sqrt(Sigma_0),  lambda* = sqrt(Sigma_0) / sigma."""

    def test_standard_case(self):
        p = compute_equilibrium_params(0.0, 1.0, 1.0, 1.0)
        assert p["M_star"] == pytest.approx(1.0)
        assert p["lambda_star"] == pytest.approx(1.0)

    def test_product_is_one(self):
        for Sigma_0, sigma in [(1.0, 1.0), (2.0, 3.0), (0.5, 0.25), (4.0, 2.0)]:
            p = compute_equilibrium_params(0.0, Sigma_0, sigma, 1.0)
            assert p["M_star"] * p["lambda_star"] == pytest.approx(1.0, rel=1e-12)

    def test_M_star_formula(self):
        Sigma_0, sigma = 4.0, 2.0
        p = compute_equilibrium_params(0.0, Sigma_0, sigma, 1.0)
        assert p["M_star"] == pytest.approx(sigma / np.sqrt(Sigma_0))

    def test_lambda_star_formula(self):
        Sigma_0, sigma = 4.0, 2.0
        p = compute_equilibrium_params(0.0, Sigma_0, sigma, 1.0)
        assert p["lambda_star"] == pytest.approx(np.sqrt(Sigma_0) / sigma)

    @pytest.mark.parametrize("Sigma_0,sigma", [
        (1.0, 1.0), (0.25, 0.5), (9.0, 3.0), (0.01, 2.0),
    ])
    def test_multiple_params(self, Sigma_0, sigma):
        p = compute_equilibrium_params(0.0, Sigma_0, sigma, 1.0)
        assert p["M_star"] == pytest.approx(sigma / np.sqrt(Sigma_0), rel=1e-10)
        assert p["lambda_star"] == pytest.approx(np.sqrt(Sigma_0) / sigma, rel=1e-10)
        assert p["M_star"] * p["lambda_star"] == pytest.approx(1.0, rel=1e-10)

    def test_p0_does_not_affect_params(self):
        p1 = compute_equilibrium_params(0.0, 1.0, 1.0, 1.0)
        p2 = compute_equilibrium_params(5.0, 1.0, 1.0, 1.0)
        assert p1["M_star"] == p2["M_star"]
        assert p1["lambda_star"] == p2["lambda_star"]


# ---------------------------------------------------------------------------
# Primal = Dual (tight duality)
# ---------------------------------------------------------------------------

class TestPrimalDualEquality:
    """For T = 1 and any (sigma, Sigma_0), primal == dual == sigma*sqrt(Sigma_0)."""

    @pytest.mark.parametrize("Sigma_0,sigma", [
        (1.0, 1.0), (2.0, 1.0), (1.0, 2.0), (0.5, 3.0), (4.0, 0.5),
    ])
    def test_primal_equals_dual(self, Sigma_0, sigma):
        T = 1.0
        primal = compute_primal_value(Sigma_0, sigma, T)
        dual = compute_dual_value(Sigma_0, sigma, T)
        assert primal == pytest.approx(dual, rel=1e-12)

    def test_T1_closed_form(self):
        Sigma_0, sigma, T = 1.0, 1.0, 1.0
        expected = sigma * np.sqrt(Sigma_0)
        assert compute_primal_value(Sigma_0, sigma, T) == pytest.approx(expected)
        assert compute_dual_value(Sigma_0, sigma, T) == pytest.approx(expected)

    def test_primal_scales_with_T(self):
        """Primal = T * sigma * sqrt(Sigma_0) should scale linearly with T."""
        Sigma_0, sigma = 1.0, 1.0
        for T in [0.5, 1.0, 2.0]:
            assert compute_primal_value(Sigma_0, sigma, T) == pytest.approx(
                T * sigma * np.sqrt(Sigma_0), rel=1e-12
            )


# ---------------------------------------------------------------------------
# Covariance identity
# ---------------------------------------------------------------------------

class TestCovarianceIdentity:
    """lambda*^2 * sigma^2 * T = Sigma_0   (holds exactly for T = 1)."""

    def test_identity_T1(self):
        Sigma_0, sigma, T, N = 1.0, 1.0, 1.0, 2000
        p = compute_equilibrium_params(0.0, Sigma_0, sigma, T)
        res = verify_covariance_identity(p["lambda_star"], sigma, T, Sigma_0, N)
        assert res["abs_error"] == pytest.approx(0.0, abs=1e-14)

    @pytest.mark.parametrize("Sigma_0,sigma", [(1.0, 1.0), (2.0, 3.0), (4.0, 0.5)])
    def test_identity_various_params(self, Sigma_0, sigma):
        T, N = 1.0, 1000
        p = compute_equilibrium_params(0.0, Sigma_0, sigma, T)
        res = verify_covariance_identity(p["lambda_star"], sigma, T, Sigma_0, N)
        # computed = lambda*^2 * sigma^2 * T;  theoretical = Sigma_0
        assert res["computed"] == pytest.approx(res["theoretical"], rel=1e-12)


# ---------------------------------------------------------------------------
# Simulation shapes
# ---------------------------------------------------------------------------

class TestSimulateShapes:

    @pytest.fixture(scope="class")
    def sim(self):
        return simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=100, n_paths=50, seed=0, eps=1e-4,
        )

    def test_X_shape(self, sim):
        assert sim["X"].shape == (50, 101)

    def test_Z_shape(self, sim):
        assert sim["Z"].shape == (50, 101)

    def test_Y_shape(self, sim):
        assert sim["Y"].shape == (50, 101)

    def test_xi_shape(self, sim):
        assert sim["xi"].shape == (50, 101)

    def test_P_shape(self, sim):
        assert sim["P"].shape == (50, 101)

    def test_v_shape(self, sim):
        assert sim["v"].shape == (50,)

    def test_wealth_shape(self, sim):
        assert sim["wealth"].shape == (50,)

    def test_dZ_shape(self, sim):
        assert sim["dZ"].shape == (50, 100)

    def test_t_grid_shape(self, sim):
        assert sim["t_grid"].shape == (101,)

    def test_initial_conditions(self, sim):
        assert np.all(sim["X"][:, 0] == 0.0)
        assert np.all(sim["Z"][:, 0] == 0.0)
        assert np.all(sim["Y"][:, 0] == 0.0)
        assert np.all(sim["xi"][:, 0] == 0.0)

    def test_Y_equals_X_plus_Z(self, sim):
        diff = sim["Y"] - (sim["X"] + sim["Z"])
        assert np.allclose(diff, 0.0, atol=1e-14)

    def test_P_equals_p0_plus_xi(self, sim):
        p0 = 0.0
        diff = sim["P"] - (p0 + sim["xi"])
        assert np.allclose(diff, 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# Terminal revelation
# ---------------------------------------------------------------------------

class TestTerminalRevelation:

    def test_mean_abs_terminal_error_small(self):
        sim = simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=2000, n_paths=5000, seed=42, eps=1e-4,
        )
        mean_abs_err = np.mean(np.abs(sim["terminal_error"]))
        assert mean_abs_err < 0.1, f"Mean |P_T - v| = {mean_abs_err:.4f} is too large"

    def test_terminal_mean_error_near_zero(self):
        """E[P_T - v] should be close to zero (unbiased)."""
        sim = simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=2000, n_paths=10000, seed=42, eps=1e-4,
        )
        mean_err = np.mean(sim["terminal_error"])
        assert abs(mean_err) < 0.05, f"Mean P_T - v = {mean_err:.4f} is biased"


# ---------------------------------------------------------------------------
# Posterior covariance
# ---------------------------------------------------------------------------

class TestPosteriorCovariancePath:

    def test_shape(self):
        path = compute_posterior_covariance_path(1.0, 1.0, 100)
        assert path.shape == (101,)

    def test_initial_value(self):
        Sigma_0 = 2.5
        path = compute_posterior_covariance_path(Sigma_0, 1.0, 100)
        assert path[0] == pytest.approx(Sigma_0)

    def test_terminal_value(self):
        path = compute_posterior_covariance_path(1.0, 1.0, 100)
        assert path[-1] == pytest.approx(0.0, abs=1e-14)

    def test_linear_decay(self):
        Sigma_0, T, N = 1.5, 1.0, 200
        path = compute_posterior_covariance_path(Sigma_0, T, N)
        t_grid = np.linspace(0.0, T, N + 1)
        expected = Sigma_0 * (1.0 - t_grid / T)
        assert np.allclose(path, expected, atol=1e-14)

    def test_monotone_decreasing(self):
        path = compute_posterior_covariance_path(1.0, 1.0, 50)
        assert np.all(np.diff(path) <= 0.0)


# ---------------------------------------------------------------------------
# Wealth
# ---------------------------------------------------------------------------

class TestWealth:

    def test_positive_expected_wealth(self):
        """Insider should profit on average when prior is informative."""
        sim = simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=1000, n_paths=5000, seed=7, eps=1e-4,
        )
        assert np.mean(sim["wealth"]) > 0.0

    def test_wealth_approximately_primal(self):
        """MC mean wealth should be close to the analytic primal value."""
        sim = simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=2000, n_paths=10000, seed=42, eps=1e-4,
        )
        primal = compute_primal_value(1.0, 1.0, 1.0)
        mc_mean = np.mean(sim["wealth"])
        # Allow 5% relative tolerance for MC noise
        assert mc_mean == pytest.approx(primal, rel=0.05)

    def test_wealth_shape(self):
        n_paths = 30
        sim = simulate_scalar_constant_case(
            p0=0.0, Sigma_0=1.0, sigma=1.0, T=1.0,
            N=50, n_paths=n_paths, seed=1, eps=1e-4,
        )
        assert sim["wealth"].shape == (n_paths,)


# ---------------------------------------------------------------------------
# Off-equilibrium strategies
# ---------------------------------------------------------------------------

class TestOffEquilibriumStrategies:

    @pytest.fixture(scope="class")
    def setup(self):
        p0, Sigma_0, sigma, T = 0.0, 1.0, 1.0, 1.0
        sim = simulate_scalar_constant_case(
            p0=p0, Sigma_0=Sigma_0, sigma=sigma, T=T,
            N=1000, n_paths=5000, seed=42, eps=1e-4,
        )
        params = compute_equilibrium_params(p0, Sigma_0, sigma, T)
        off_eq = run_off_equilibrium_strategies(
            sim, params["lambda_star"], p0, Sigma_0, sigma, T
        )
        return {"off_eq": off_eq, "sim_mean": float(np.mean(sim["wealth"]))}

    def test_equilibrium_beats_zero_trading(self, setup):
        off_eq = setup["off_eq"]
        assert off_eq["zero"]["mean"] == pytest.approx(0.0, abs=1e-10)
        assert off_eq["equilibrium"]["mean"] > off_eq["zero"]["mean"]

    def test_equilibrium_beats_half_speed(self, setup):
        off_eq = setup["off_eq"]
        assert off_eq["equilibrium"]["mean"] > off_eq["half_speed"]["mean"]

    def test_equilibrium_and_double_speed_similar(self, setup):
        """Equilibrium and double-speed have the same expected profit in
        the continuous-time limit (both = sigma*sqrt(Sigma_0)).
        In discrete time they should agree within a few percent."""
        off_eq = setup["off_eq"]
        eq_mean = off_eq["equilibrium"]["mean"]
        ds_mean = off_eq["double_speed"]["mean"]
        # Both should be close to primal value = 1; difference < 5%
        assert abs(eq_mean - ds_mean) < 0.05 * max(abs(eq_mean), abs(ds_mean), 1e-6)

    def test_all_strategies_present(self, setup):
        keys = set(setup["off_eq"].keys())
        expected = {"equilibrium", "half_speed", "double_speed", "det_linear", "zero"}
        assert expected.issubset(keys)

    def test_zero_trading_exactly_zero(self, setup):
        off_eq = setup["off_eq"]
        assert off_eq["zero"]["mean"] == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Edge case: zero position → zero wealth
# ---------------------------------------------------------------------------

class TestEdgeCaseZeroPosition:
    """When the insider never trades (X = 0), wealth is exactly zero."""

    def test_zero_wealth_when_no_trading(self):
        """compute_wealth with X = 0 everywhere gives Pi_T = 0 for any v, P."""
        n_paths, N = 100, 50
        X_zero = np.zeros((n_paths, N + 1))
        P_any = np.random.default_rng(0).normal(size=(n_paths, N + 1))
        v_any = np.random.default_rng(1).normal(size=n_paths)
        wealth = compute_wealth(X_zero, P_any, v_any, dt=0.02)
        assert np.all(wealth == 0.0)

    def test_positive_wealth_grows_with_Sigma_0(self):
        """More prior uncertainty → higher insider profit."""
        p0, sigma, T, N, n_paths, seed = 0.0, 1.0, 1.0, 1000, 3000, 42
        mean_wealth = {}
        for S0 in [0.25, 1.0, 4.0]:
            sim = simulate_scalar_constant_case(
                p0=p0, Sigma_0=S0, sigma=sigma, T=T,
                N=N, n_paths=n_paths, seed=seed, eps=1e-4,
            )
            mean_wealth[S0] = float(np.mean(sim["wealth"]))
        assert mean_wealth[0.25] < mean_wealth[1.0] < mean_wealth[4.0]
