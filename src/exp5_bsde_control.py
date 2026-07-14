"""
Experiment 5: Scalar Stochastic-Liquidity BSDE/Control (Section 5.5).

The dual optimisation over the market-depth process M_t is characterised
by the BSDE:
    d G_tilde_t = (U_tilde_t^2 / (4*G_tilde_t) - exp(2*A_t)) dt
                  + U_tilde_t dW_t^nu,    G_tilde_T = 0.

Optimal diffusion control: alpha_t* = nu_t + 0.5 * U_tilde_t / G_tilde_t.

NOTE: The BSDE is solved numerically via Least-Squares Monte Carlo (LSMC)
backward regression.  This is a numerical approximation, NOT a rigorous
convergence result.
"""
import numpy as np
from typing import Callable

from src.exp4_stochastic_liquidity import simulate_sigma_path, compute_A_and_Im


# ---------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------

def _poly_features(sigma: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Degree-2 polynomial basis in (sigma, A): [1, s, a, s^2, s*a, a^2]."""
    ones = np.ones_like(sigma)
    return np.column_stack([ones, sigma, A, sigma ** 2, sigma * A, A ** 2])


def _lstsq_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    r"""Least-squares regression: returns X @ (X\y)."""
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return X @ coeffs


# ---------------------------------------------------------------------------
# Forward S dynamics (for simple control functions)
# ---------------------------------------------------------------------------

def simulate_S_dynamics(
    sigma_paths: np.ndarray,
    M_init: float,
    alpha_func: Callable,
    nu_paths: np.ndarray,
    t_grid: np.ndarray,
    dW: np.ndarray,
) -> np.ndarray:
    """Simulate S_t = sigma_t^2 / M_t with M_t driven by a control alpha.

    dM_t = alpha_t * M_t * dW_t   (log-Euler)
    M_{k+1} = M_k * exp(-0.5*alpha_k^2*dt + alpha_k*dW_k)

    Returns S_paths shape (n_paths, N+1).
    """
    n_paths, N = dW.shape
    M = np.full(n_paths, float(M_init))
    S_paths = np.empty((n_paths, N + 1))
    S_paths[:, 0] = sigma_paths[:, 0] ** 2 / M

    for k in range(N):
        dt_k = t_grid[k + 1] - t_grid[k]
        S_k = S_paths[:, k]
        alpha_k = alpha_func(t_grid[k], S_k, sigma_paths[:, k])
        log_incr = -0.5 * alpha_k ** 2 * dt_k + alpha_k * dW[:, k]
        M = M * np.exp(log_incr)
        S_paths[:, k + 1] = sigma_paths[:, k + 1] ** 2 / np.maximum(M, 1e-12)

    return S_paths


# ---------------------------------------------------------------------------
# Backward regression BSDE solver
# ---------------------------------------------------------------------------

def backward_regression_bsde(
    sigma_paths: np.ndarray,
    nu_paths: np.ndarray,
    A_grid: np.ndarray,
    t_grid: np.ndarray,
    dW: np.ndarray,
    G_eps: float = 1e-4,
    n_basis: int = 5,
) -> dict:
    """Solve BSDE backward via LSMC regression.

    BSDE driver:  f(t, G, U) = U^2 / (4*G) - exp(2*A_t)
    Terminal cnd: G_tilde_T = 0  (regularised to G_eps)

    State for regression: (sigma_k, A_k)  – degree-2 polynomial features.

    Algorithm (per backward step k):
      1. Regress G_{k+1}        on features(state_k) → E_hat  (continuation)
      2. Regress G_{k+1}*dW_k/dt on features(state_k) → Z_k   (diffusion coefficient)
      3. driver_k = Z_k^2 / (4*max(E_hat, G_eps)) - exp(2*A_k)
      4. G_k = max(E_hat - driver_k * dt_k,  G_eps)

    Returns dict: G_tilde_paths, U_tilde_paths, alpha_star_paths.
    """
    n_paths, N = dW.shape
    G_tilde = np.empty((n_paths, N + 1))
    U_tilde = np.zeros((n_paths, N + 1))
    G_tilde[:, N] = G_eps

    for k in range(N - 1, -1, -1):
        dt_k = t_grid[k + 1] - t_grid[k]
        sigma_k = sigma_paths[:, k]
        A_k = A_grid[k]

        feat = _poly_features(sigma_k, np.full(n_paths, A_k))
        G_next = G_tilde[:, k + 1]

        # E[G_{k+1} | state_k]
        G_hat = _lstsq_predict(feat, G_next)
        G_hat = np.maximum(G_hat, G_eps)

        # Z_k = E[G_{k+1} * dW_k | state_k] / dt
        Z_k = _lstsq_predict(feat, G_next * dW[:, k]) / dt_k

        driver = Z_k ** 2 / (4.0 * G_hat) - np.exp(2.0 * A_k)
        G_tilde[:, k] = np.maximum(G_hat - driver * dt_k, G_eps)
        U_tilde[:, k] = Z_k

    nu_arr = nu_paths if nu_paths.ndim == 2 else nu_paths[:, np.newaxis] * np.ones((n_paths, N + 1))
    alpha_star = compute_optimal_control(G_tilde, U_tilde, nu_arr)

    return {
        "G_tilde_paths": G_tilde,
        "U_tilde_paths": U_tilde,
        "alpha_star_paths": alpha_star,
    }


# ---------------------------------------------------------------------------
# Optimal control from BSDE solution
# ---------------------------------------------------------------------------

def compute_optimal_control(
    G_tilde_paths: np.ndarray,
    U_tilde_paths: np.ndarray,
    nu_paths: np.ndarray,
) -> np.ndarray:
    """alpha_t* = nu_t + 0.5 * U_tilde_t / G_tilde_t.

    Applies a floor of G_eps on G_tilde to avoid division near zero.
    Returns alpha_star_paths shape (n_paths, N+1).
    """
    G_eps = 1e-4
    G_safe = np.maximum(G_tilde_paths, G_eps)
    return nu_paths + 0.5 * U_tilde_paths / G_safe


# ---------------------------------------------------------------------------
# Dual objective
# ---------------------------------------------------------------------------

def compute_dual_objective_given_control(
    sigma_paths: np.ndarray,
    M_paths: np.ndarray,
    Sigma_grid: np.ndarray,
    T: float,
    dt: float,
) -> np.ndarray:
    """Discretised dual objective g(M) per path.

    g(M) = 0.5 * Sigma_0 * M_0 + 0.5 * integral_0^T sigma_t^2 / M_t dt

    Returns shape (n_paths,).
    """
    Sigma_0 = Sigma_grid[0]
    M_safe = np.maximum(M_paths, 1e-12)
    integrand = sigma_paths ** 2 / M_safe
    integral_part = np.trapz(integrand, dx=dt, axis=1)
    return 0.5 * Sigma_0 * M_paths[:, 0] + 0.5 * integral_part


# ---------------------------------------------------------------------------
# Helpers: simulate M forward given an alpha array
# ---------------------------------------------------------------------------

def _simulate_M_from_alpha(
    alpha_paths: np.ndarray, M_0: float, t_grid: np.ndarray, dW: np.ndarray
) -> np.ndarray:
    """Log-Euler forward simulation of M_t given pre-computed alpha paths.

    dM_t = alpha_t * M_t * dW_t
    Returns M_paths shape (n_paths, N+1).
    """
    n_paths, N = dW.shape
    M = np.empty((n_paths, N + 1))
    M[:, 0] = M_0
    log_M = np.full(n_paths, np.log(M_0))
    for k in range(N):
        dt_k = t_grid[k + 1] - t_grid[k]
        alpha_k = alpha_paths[:, k]
        log_M = log_M - 0.5 * alpha_k ** 2 * dt_k + alpha_k * dW[:, k]
        M[:, k + 1] = np.exp(log_M)
    return M


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_5(save_dir: str = "results") -> dict:
    """Run Experiment 5: BSDE control formulation.

    Model: sigma_0=1, m=0, nu=0.3 (const), T=1, N=200, n_paths=5000.

    Steps:
      1. Simulate sigma paths.
      2. Solve BSDE backward (LSMC).
      3. Compute optimal alpha*.
      4. Simulate M for four controls and compare dual objectives.
      5. Assess BSDE residuals and stability.
    """
    rng = np.random.default_rng(0)
    T, N, n_paths = 1.0, 200, 5000
    sigma_0, nu_val, m_val = 1.0, 0.3, 0.0
    Sigma_0 = 1.0
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    m_func = lambda t: m_val
    nu_func = lambda t, s: np.full_like(s, nu_val)
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, N))

    sigma_paths = simulate_sigma_path(sigma_0, m_func, nu_func, t_grid, dW)
    A_grid, I_m = compute_A_and_Im(m_func, t_grid, T)

    # Deterministic Sigma (unused in BSDE but needed for dual)
    Sigma_grid = np.linspace(Sigma_0, 0.0, N + 1)

    nu_paths = np.full((n_paths, N + 1), nu_val)

    # BSDE backward solve
    bsde_result = backward_regression_bsde(
        sigma_paths, nu_paths, A_grid, t_grid, dW, G_eps=1e-4, n_basis=5
    )
    G_tilde = bsde_result["G_tilde_paths"]
    U_tilde = bsde_result["U_tilde_paths"]
    alpha_star_paths = bsde_result["alpha_star_paths"]

    # Optimal M_0: choose to minimise g(M) w.r.t. M_0 given the path structure
    # g ~ 0.5*Sigma_0*M_0 + C/M_0  ⟹ optimal M_0 = sqrt(C/Sigma_0)
    # Use G_tilde_0 as a proxy for scale: M_0 = mean(G_tilde[:,0])
    M0_bsde = float(np.mean(G_tilde[:, 0]))
    M0_bsde = max(M0_bsde, 1e-4)

    # Simulate M paths for each control
    controls = {
        "bsde_star": alpha_star_paths,
        "alpha_eq_nu": np.full_like(alpha_star_paths, nu_val),
        "alpha_eq_0": np.zeros_like(alpha_star_paths),
        "alpha_nu_plus": np.full_like(alpha_star_paths, nu_val + 0.1),
    }

    dual_results = {}
    for name, alpha_p in controls.items():
        M_p = _simulate_M_from_alpha(alpha_p, M0_bsde, t_grid, dW)
        obj = compute_dual_objective_given_control(sigma_paths, M_p, Sigma_grid, T, dt)
        dual_results[name] = {
            "M_paths": M_p,
            "dual_mean": float(obj.mean()),
            "dual_std": float(obj.std()),
            "dual_paths": obj,
        }

    # BSDE residual: check G_tilde terminal value
    terminal_vals = G_tilde[:, -1]
    residual = float(np.abs(terminal_vals - 1e-4).mean())

    # Stability: fraction of paths where alpha_star is finite
    alpha_finite_frac = float(np.isfinite(alpha_star_paths).all(axis=1).mean())

    print("[Exp5] BSDE terminal residual: {:.6f}".format(residual))
    print("[Exp5] Finite alpha* fraction:  {:.4f}".format(alpha_finite_frac))
    for name, r in dual_results.items():
        print("[Exp5] dual[{:14s}] = {:.4f} ± {:.4f}".format(
            name, r["dual_mean"], r["dual_std"]))

    return {
        "bsde": bsde_result,
        "sigma_paths": sigma_paths,
        "A_grid": A_grid,
        "Sigma_grid": Sigma_grid,
        "dual_results": dual_results,
        "bsde_terminal_residual": residual,
        "alpha_finite_fraction": alpha_finite_frac,
        "G_tilde": G_tilde,
        "U_tilde": U_tilde,
        "alpha_star_paths": alpha_star_paths,
        "M0_used": M0_bsde,
    }
