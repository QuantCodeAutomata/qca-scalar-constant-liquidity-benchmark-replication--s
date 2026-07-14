"""
Experiment 4: Scalar Stochastic-Liquidity with Deterministic Growth (Section 5.4).

Key insight: lambda_t^2 * sigma_t^2 = Sigma_0 * exp(2*A_t) / I_m is DETERMINISTIC,
even though lambda_t and sigma_t individually are stochastic. M_t is a true martingale.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from typing import Callable


def simulate_sigma_path(
    sigma_0: float,
    m_func: Callable,
    nu_func: Callable,
    t_grid: np.ndarray,
    dW: np.ndarray,
) -> np.ndarray:
    """Log-Euler scheme for d sigma_t = sigma_t m(t) dt + sigma_t nu(t,sigma_t) dW_t.

    log(sigma_{k+1}) = log(sigma_k) + (m_k - 0.5*nu_k^2)*dt_k + nu_k*dW_k
    Guarantees positivity. Returns shape (n_paths, N+1).
    """
    n_paths, N = dW.shape
    sigma = np.empty((n_paths, N + 1))
    sigma[:, 0] = sigma_0
    log_s = np.full(n_paths, np.log(sigma_0))
    for k in range(N):
        dt_k = t_grid[k + 1] - t_grid[k]
        m_k = m_func(t_grid[k])
        nu_k = nu_func(t_grid[k], sigma[:, k])
        log_s = log_s + (m_k - 0.5 * nu_k ** 2) * dt_k + nu_k * dW[:, k]
        sigma[:, k + 1] = np.exp(log_s)
    return sigma


def compute_A_and_Im(
    m_func: Callable, t_grid: np.ndarray, T: float
) -> tuple:
    """Compute A_t = integral_0^t m(s) ds and I_m = integral_0^T exp(2*A_u) du.

    Returns (A_grid, I_m) with A_grid shape (N+1,).
    """
    N = len(t_grid) - 1
    dt_vals = np.diff(t_grid)
    m_vals = np.array([m_func(t_grid[k]) for k in range(N)])
    A_grid = np.zeros(N + 1)
    A_grid[1:] = np.cumsum(m_vals * dt_vals)
    I_m = np.trapz(np.exp(2.0 * A_grid), t_grid)
    return A_grid, I_m


def compute_M_lambda_Sigma(
    sigma_paths: np.ndarray,
    A_grid: np.ndarray,
    I_m: float,
    Sigma_0: float,
    t_grid: np.ndarray,
) -> dict:
    """Compute Section 5.4 optimal quantities for each path.

    M_t*      = sigma_t * exp(-A_t) * sqrt(I_m / Sigma_0)          (stochastic)
    lambda_t* = sigma_t^{-1} * exp(A_t) * sqrt(Sigma_0 / I_m)      (stochastic)
    dot_Sigma_t* = -Sigma_0 * exp(2*A_t) / I_m                      (deterministic)
    Sigma_t*  = Sigma_0 * (1 - (1/I_m) * integral_0^t exp(2*A_s) ds) (deterministic)

    Key identity: lambda_t^2 * sigma_t^2 = Sigma_0 * exp(2*A_t) / I_m  (deterministic)
    """
    exp_neg_A = np.exp(-A_grid)
    exp_pos_A = np.exp(A_grid)
    sqrt_ratio = np.sqrt(I_m / Sigma_0)
    sqrt_inv_ratio = np.sqrt(Sigma_0 / I_m)

    M_paths = sigma_paths * exp_neg_A[np.newaxis, :] * sqrt_ratio
    lambda_paths = (1.0 / sigma_paths) * exp_pos_A[np.newaxis, :] * sqrt_inv_ratio

    dot_Sigma_grid = -Sigma_0 * np.exp(2.0 * A_grid) / I_m
    cum_int = np.zeros(len(t_grid))
    cum_int[1:] = cumulative_trapezoid(np.exp(2.0 * A_grid), t_grid)
    Sigma_grid = Sigma_0 * (1.0 - cum_int / I_m)
    Sigma_grid = np.maximum(Sigma_grid, 0.0)

    return {
        "M_paths": M_paths,
        "lambda_paths": lambda_paths,
        "Sigma_grid": Sigma_grid,
        "dot_Sigma_grid": dot_Sigma_grid,
    }


def simulate_equilibrium_given_sigma(
    sigma_paths: np.ndarray,
    lambda_paths: np.ndarray,
    Sigma_grid: np.ndarray,
    v: np.ndarray,
    p0: float,
    t_grid: np.ndarray,
    dB: np.ndarray,
    T: float,
    eps: float,
) -> dict:
    """Simulate Kyle equilibrium given sigma and optimal lambda.

    dZ_k   = sigma_k * dB_k                              (noise trader flow)
    dX_k   = (sigma_k^2 * lambda_k / (Sigma_k + eps)) * (v - P_k) * dt  (insider)
    dY_k   = dX_k + dZ_k                                 (total order flow)
    dxi_k  = lambda_k * dY_k                             (price impact)
    P_k    = p0 + xi_k

    Returns dict with X, Z, Y, xi, P arrays of shape (n_paths, N+1).
    """
    n_paths, N = dB.shape
    X = np.zeros((n_paths, N + 1))
    Z = np.zeros((n_paths, N + 1))
    xi = np.zeros((n_paths, N + 1))

    for k in range(N):
        dt_k = t_grid[k + 1] - t_grid[k]
        sigma_k = sigma_paths[:, k]
        lambda_k = lambda_paths[:, k]
        Sigma_k = max(Sigma_grid[k], eps)

        dZ_k = sigma_k * dB[:, k]
        beta_k = sigma_k ** 2 * lambda_k / Sigma_k
        P_k = p0 + xi[:, k]
        dX_k = beta_k * (v - P_k) * dt_k

        Z[:, k + 1] = Z[:, k] + dZ_k
        X[:, k + 1] = X[:, k] + dX_k
        dY_k = dX_k + dZ_k
        xi[:, k + 1] = xi[:, k] + lambda_k * dY_k

    Y = X + Z
    P = p0 + xi
    return {"X": X, "Z": Z, "Y": Y, "xi": xi, "P": P}


def diagnostics_martingale(
    M_paths: np.ndarray, t_grid: np.ndarray, n_bins: int = 5
) -> dict:
    """Empirical martingale diagnostics.

    For each consecutive time pair (s, t), bin paths by M_s and verify that
    the conditional mean E[M_t | M_s ≈ c] ≈ c (martingale property).
    Returns dict with time_pairs, conditional_means, expected_values.
    """
    N = len(t_grid) - 1
    checkpoints = [0, N // 4, N // 2, 3 * N // 4, N]
    time_pairs = [(checkpoints[i], checkpoints[i + 1]) for i in range(len(checkpoints) - 1)]

    results = {"time_pairs": time_pairs, "conditional_means": [], "expected_values": []}
    for s_idx, t_idx in time_pairs:
        M_s = M_paths[:, s_idx]
        M_t = M_paths[:, t_idx]
        percentiles = np.percentile(M_s, np.linspace(0, 100, n_bins + 1))
        percentiles[0] -= 1e-10
        bin_ids = np.digitize(M_s, percentiles[1:-1])
        cond_means, expected = [], []
        for b in range(n_bins):
            mask = bin_ids == b
            if mask.sum() > 1:
                cond_means.append(float(M_t[mask].mean()))
                expected.append(float(M_s[mask].mean()))
        results["conditional_means"].append(cond_means)
        results["expected_values"].append(expected)
    return results


def compute_primal_dual_stochastic(
    dot_Sigma_grid: np.ndarray,
    sigma_paths: np.ndarray,
    M_paths: np.ndarray,
    Sigma_grid: np.ndarray,
    T: float,
    dt: float,
) -> dict:
    """Compute primal and dual objectives (per-path, then summarised).

    Primal integrand: sqrt(-sigma_t^2 * dot_Sigma_t)
      = sigma_t * sqrt(-dot_Sigma_t)     (sigma_t > 0)
    Dual: g(M) = 0.5*Sigma_0*M_0 + 0.5 * integral sigma_t^2/M_t dt

    Returns dict: primal_paths, primal_mean, primal_std,
                  dual_paths, dual_mean, dual_std.
    """
    # Primal: shape (n_paths, N+1)
    integrand_primal = sigma_paths * np.sqrt(np.maximum(-dot_Sigma_grid, 0.0))[np.newaxis, :]
    primal_paths = np.trapz(integrand_primal, dx=dt, axis=1)

    # Dual
    Sigma_0 = Sigma_grid[0]
    M_0 = M_paths[:, 0]
    integrand_dual = sigma_paths ** 2 / np.maximum(M_paths, 1e-10)
    dual_paths = 0.5 * Sigma_0 * M_0 + 0.5 * np.trapz(integrand_dual, dx=dt, axis=1)

    return {
        "primal_paths": primal_paths,
        "primal_mean": float(primal_paths.mean()),
        "primal_std": float(primal_paths.std()),
        "dual_paths": dual_paths,
        "dual_mean": float(dual_paths.mean()),
        "dual_std": float(dual_paths.std()),
    }


def run_experiment_4(save_dir: str = "results") -> dict:
    """Run Experiment 4 for three sigma-dynamics specifications.

    Case 1: m=0,        nu=0.3 (constant vol, no drift)
    Case 2: m=0.2,      nu=0.2 (positive drift)
    Case 3: m=0.5*t/T,  nu=0.1 (linear growth)

    Common params: p0=0, Sigma_0=1, sigma_0=1, T=1, N=2000, n_paths=10000.
    """
    rng = np.random.default_rng(42)
    T, N, n_paths = 1.0, 2000, 10000
    p0, Sigma_0, sigma_0 = 0.0, 1.0, 1.0
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    specs = [
        {"name": "m0_nu03", "m": 0.0, "nu": 0.3},
        {"name": "m02_nu02", "m": 0.2, "nu": 0.2},
        {"name": "mlin_nu01", "m": "linear", "nu": 0.1},
    ]

    # Draw fundamental values v ~ N(p0, Sigma_0) once per path
    v = rng.normal(p0, np.sqrt(Sigma_0), size=n_paths)

    # Pre-draw BM increments (shared across cases for comparability)
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, N))
    dB = rng.normal(0.0, np.sqrt(dt), size=(n_paths, N))

    all_results = {}
    for spec in specs:
        m_val = spec["m"]
        nu_val = spec["nu"]

        if m_val == "linear":
            m_func = lambda t, _T=T: 0.5 * t / _T
        else:
            m_func = lambda t, _m=m_val: _m

        nu_func = lambda t, s, _nu=nu_val: np.full_like(s, _nu)

        sigma_paths = simulate_sigma_path(sigma_0, m_func, nu_func, t_grid, dW)
        A_grid, I_m = compute_A_and_Im(m_func, t_grid, T)
        qty = compute_M_lambda_Sigma(sigma_paths, A_grid, I_m, Sigma_0, t_grid)

        M_paths = qty["M_paths"]
        lambda_paths = qty["lambda_paths"]
        Sigma_grid = qty["Sigma_grid"]
        dot_Sigma_grid = qty["dot_Sigma_grid"]

        eq = simulate_equilibrium_given_sigma(
            sigma_paths, lambda_paths, Sigma_grid, v, p0, t_grid, dB, T, eps=1e-8
        )

        mg_diag = diagnostics_martingale(M_paths, t_grid, n_bins=5)
        pd_obj = compute_primal_dual_stochastic(
            dot_Sigma_grid, sigma_paths, M_paths, Sigma_grid, T, dt
        )

        terminal_error = float(np.abs(eq["P"][:, -1] - v).mean())

        all_results[spec["name"]] = {
            "A_grid": A_grid,
            "I_m": I_m,
            "Sigma_grid": Sigma_grid,
            "dot_Sigma_grid": dot_Sigma_grid,
            "sigma_paths_sample": sigma_paths[:5],
            "M_paths_sample": M_paths[:5],
            "lambda_paths_sample": lambda_paths[:5],
            "martingale_diagnostics": mg_diag,
            "primal_dual": pd_obj,
            "terminal_revelation_error": terminal_error,
            # Store full paths needed for tests
            "sigma_paths": sigma_paths,
            "M_paths": M_paths,
            "lambda_paths": lambda_paths,
        }
        print(
            f"[Exp4] {spec['name']:12s}  I_m={I_m:.4f}  "
            f"primal={pd_obj['primal_mean']:.4f}  dual={pd_obj['dual_mean']:.4f}  "
            f"term_err={terminal_error:.4f}"
        )

    return all_results
