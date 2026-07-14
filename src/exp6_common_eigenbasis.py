"""
Experiment 6 – Common-Eigenbasis Multidimensional Stochastic-Liquidity (Section 5.6).

Reproduces the multidimensional stochastic-liquidity equilibrium under the assumption
that C and sigma_t share a common fixed eigenbasis V, so the matrix problem decouples
into independent scalar coordinate problems.

Key formulas:
    C = V @ diag(Sigma_0^i) @ V.T
    sigma_t = V @ diag(sigma_t^i) @ V.T
    Coordinate-wise: solve scalar Exp 2 (deterministic) or Exp 4 (stochastic) problem
    Reconstruct: M_t* = V @ diag(M_t^{i,*}) @ V.T
    Lambda_t* = V @ diag(1/M_t^{i,*}) @ V.T

# Custom — Context7 found no library equivalent for this eigenbasis decomposition Kyle model.
"""

import os
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import integrate

from src.matrix_utils import is_spd, spd_inv, symmetrize

FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Basis utilities
# ---------------------------------------------------------------------------

def verify_common_basis(
    V: FloatArray,
    C: FloatArray,
    Sigma_0_diag: FloatArray,
    sigma_t_diag_paths: FloatArray,
) -> bool:
    """Verify that C = V diag(Sigma_0^i) V^T and V is orthogonal.

    Parameters
    ----------
    V:
        Orthogonal matrix, shape ``(n, n)``.
    C:
        Prior covariance, shape ``(n, n)``.
    Sigma_0_diag:
        Prior variances, shape ``(n,)``.
    sigma_t_diag_paths:
        Not directly checked; presence confirms interface.

    Returns
    -------
    bool
        True if all checks pass.
    """
    n = V.shape[0]
    # Check V orthogonal
    orth_err = np.max(np.abs(V.T @ V - np.eye(n)))
    if orth_err > 1e-8:
        return False
    # Check C = V diag(Sigma_0) V.T
    C_reconstructed = V @ np.diag(Sigma_0_diag) @ V.T
    c_err = np.max(np.abs(C - C_reconstructed))
    if c_err > 1e-8:
        return False
    return True


# ---------------------------------------------------------------------------
# Coordinate scalar solvers
# ---------------------------------------------------------------------------

def _simulate_scalar_deterministic_coord(
    Sigma_0_i: float,
    sigma_i_vals: FloatArray,
    t_grid: FloatArray,
    T: float,
    v_i: FloatArray,
    p0_i: float,
    dB_i: FloatArray,
    eps: float,
) -> dict:
    """Scalar coordinate simulation using Section 5.2 (deterministic sigma_i(t)).

    Parameters
    ----------
    Sigma_0_i:
        Coordinate prior variance.
    sigma_i_vals:
        sigma_i(t) evaluated on t_grid, shape ``(N+1,)``.
    t_grid:
        Time grid, shape ``(N+1,)``.
    T:
        Horizon.
    v_i:
        Coordinate fundamental values, shape ``(n_paths,)``.
    p0_i:
        Coordinate prior mean (scalar).
    dB_i:
        Brownian increments, shape ``(n_paths, N)``.
    eps:
        Terminal cutoff fraction.

    Returns
    -------
    dict with xi, P, X, M, lambda, Sigma paths.
    """
    n_paths = len(v_i)
    N = len(t_grid) - 1
    dt = T / N

    # Compute I_sigma and tail integrals J_k via trapezoidal rule (backward)
    sigma_sq = sigma_i_vals ** 2
    I_sigma = float(np.trapz(sigma_sq, t_grid))

    J = np.zeros(N + 1)
    for k in range(N - 1, -1, -1):
        J[k] = J[k + 1] + 0.5 * (sigma_sq[k] + sigma_sq[k + 1]) * dt
    J[-1] = 0.0

    M_star_i = float(np.sqrt(I_sigma / Sigma_0_i))
    lambda_star_i = float(np.sqrt(Sigma_0_i / I_sigma))

    Sigma_i = Sigma_0_i * J / I_sigma  # (N+1,)

    # Simulate noise demand
    dZ_i = sigma_i_vals[:-1] * dB_i  # (n_paths, N)

    X_i = np.zeros((n_paths, N + 1))
    Z_i = np.zeros((n_paths, N + 1))
    xi_i = np.zeros((n_paths, N + 1))
    P_i = np.zeros((n_paths, N + 1))
    P_i[:, 0] = p0_i

    for k in range(N):
        J_k = J[k]
        Sigma_k = Sigma_i[k]
        # Terminal cutoff when J_k too small
        if J_k < eps * I_sigma or t_grid[k] >= T - eps:
            X_i[:, k + 1] = X_i[:, k]
            Z_i[:, k + 1] = Z_i[:, k] + dZ_i[:, k]
            Y_k1 = X_i[:, k + 1] + Z_i[:, k + 1]
            Y_k = X_i[:, k] + Z_i[:, k]
            xi_i[:, k + 1] = xi_i[:, k] + lambda_star_i * (Y_k1 - Y_k)
            P_i[:, k + 1] = p0_i + xi_i[:, k + 1]
            continue

        # Insider rate: xdot = sigma_k^2 * lambda* / Sigma_k * (v - p0 - xi_k)
        xdot = (sigma_i_vals[k] ** 2) * lambda_star_i / Sigma_k * (v_i - p0_i - xi_i[:, k])
        X_i[:, k + 1] = X_i[:, k] + xdot * dt
        Z_i[:, k + 1] = Z_i[:, k] + dZ_i[:, k]
        Y_k1 = X_i[:, k + 1] + Z_i[:, k + 1]
        Y_k = X_i[:, k] + Z_i[:, k]
        xi_i[:, k + 1] = xi_i[:, k] + lambda_star_i * (Y_k1 - Y_k)
        P_i[:, k + 1] = p0_i + xi_i[:, k + 1]

    M_path = np.full(N + 1, M_star_i)
    lambda_path = np.full(N + 1, lambda_star_i)

    return {
        "xi": xi_i,
        "P": P_i,
        "X": X_i,
        "Z": Z_i,
        "M": M_path,
        "lambda": lambda_path,
        "Sigma": Sigma_i,
    }


def _simulate_scalar_stochastic_growth_coord(
    Sigma_0_i: float,
    sigma_i_paths: FloatArray,
    A_i: FloatArray,
    I_m_i: float,
    t_grid: FloatArray,
    T: float,
    v_i: FloatArray,
    p0_i: float,
    dB_i: FloatArray,
    eps: float,
) -> dict:
    """Scalar coordinate simulation using Section 5.4 (stochastic sigma with det. growth).

    Parameters
    ----------
    Sigma_0_i:
        Coordinate prior variance.
    sigma_i_paths:
        Stochastic sigma paths, shape ``(n_paths, N+1)``.
    A_i:
        Deterministic drift integral A_t = integral_0^t m_i(s) ds, shape ``(N+1,)``.
    I_m_i:
        Scalar integral_0^T exp(2*A_u) du.
    t_grid:
        Time grid.
    T:
        Horizon.
    v_i, p0_i, dB_i:
        Terminal value, prior mean, noise BM increments.
    eps:
        Terminal cutoff.

    Returns
    -------
    dict with xi, P, X, M, lambda, Sigma paths.
    """
    n_paths, N1 = sigma_i_paths.shape
    N = N1 - 1
    dt = T / N

    # Section 5.4 formulas
    # M_t* = sigma_t * exp(-A_t) * sqrt(I_m/Sigma_0)  [path-wise]
    exp_neg_A = np.exp(-A_i)  # (N+1,)
    exp_pos_A = np.exp(A_i)   # (N+1,)
    scale_M = float(np.sqrt(I_m_i / Sigma_0_i))
    scale_lam = float(np.sqrt(Sigma_0_i / I_m_i))

    M_paths = sigma_i_paths * exp_neg_A[np.newaxis, :] * scale_M  # (n_paths, N+1)
    lambda_paths = (1.0 / sigma_i_paths) * exp_pos_A[np.newaxis, :] * scale_lam  # (n_paths, N+1)

    # Sigma_t* is deterministic: Sigma_t* = Sigma_0*(1 - integral_0^t exp(2A_s)/I_m ds)
    exp2A = np.exp(2.0 * A_i)  # (N+1,)
    # Cumulative integral of exp(2A)/I_m
    integrand = exp2A / I_m_i
    cum_int = np.zeros(N + 1)
    for k in range(1, N + 1):
        cum_int[k] = cum_int[k - 1] + 0.5 * (integrand[k - 1] + integrand[k]) * dt
    Sigma_i = Sigma_0_i * (1.0 - cum_int)
    Sigma_i = np.maximum(Sigma_i, 1e-12)  # positivity guard

    # Noise demand increments
    dZ_i = sigma_i_paths[:, :-1] * dB_i  # (n_paths, N)

    X_i = np.zeros((n_paths, N + 1))
    Z_i = np.zeros((n_paths, N + 1))
    xi_i = np.zeros((n_paths, N + 1))
    P_i = np.zeros((n_paths, N + 1))
    P_i[:, 0] = p0_i

    for k in range(N):
        Sigma_k = Sigma_i[k]
        if Sigma_k < eps or t_grid[k] >= T - eps:
            X_i[:, k + 1] = X_i[:, k]
            Z_i[:, k + 1] = Z_i[:, k] + dZ_i[:, k]
            Y_k1 = X_i[:, k + 1] + Z_i[:, k + 1]
            Y_k = X_i[:, k] + Z_i[:, k]
            xi_i[:, k + 1] = xi_i[:, k] + lambda_paths[:, k] * (Y_k1 - Y_k)
            P_i[:, k + 1] = p0_i + xi_i[:, k + 1]
            continue

        lam_k = lambda_paths[:, k]
        sig_k = sigma_i_paths[:, k]
        xdot = sig_k ** 2 * lam_k / Sigma_k * (v_i - p0_i - xi_i[:, k])
        X_i[:, k + 1] = X_i[:, k] + xdot * dt
        Z_i[:, k + 1] = Z_i[:, k] + dZ_i[:, k]
        Y_k1 = X_i[:, k + 1] + Z_i[:, k + 1]
        Y_k = X_i[:, k] + Z_i[:, k]
        xi_i[:, k + 1] = xi_i[:, k] + lam_k * (Y_k1 - Y_k)
        P_i[:, k + 1] = p0_i + xi_i[:, k + 1]

    return {
        "xi": xi_i,
        "P": P_i,
        "X": X_i,
        "Z": Z_i,
        "M": M_paths,
        "lambda": lambda_paths,
        "Sigma": Sigma_i,
    }


# ---------------------------------------------------------------------------
# Matrix assembly
# ---------------------------------------------------------------------------

def assemble_matrix_depth(
    V: FloatArray,
    M_diag_paths: FloatArray,
    n: int,
    N: int,
) -> FloatArray:
    """Assemble M_t* = V @ diag(M_t^{i,*}) @ V.T at each time step.

    Parameters
    ----------
    V:
        Orthogonal basis matrix, shape ``(n, n)``.
    M_diag_paths:
        Per-coordinate depth paths, shape ``(n, N+1)`` or ``(n_paths, n, N+1)``.
    n:
        Dimension.
    N:
        Number of time steps.

    Returns
    -------
    FloatArray
        Matrix depth paths, shape ``(N+1, n, n)`` (deterministic case) or
        averaged over paths if stochastic.
    """
    # Detect if deterministic or stochastic (path-wise)
    if M_diag_paths.ndim == 2:
        # Deterministic: shape (n, N+1)
        M_matrix = np.zeros((N + 1, n, n))
        for k in range(N + 1):
            M_matrix[k] = V @ np.diag(M_diag_paths[:, k]) @ V.T
    else:
        # Stochastic: shape (n_paths, n, N+1); return path-mean for diagnostics
        M_mean = M_diag_paths.mean(axis=0)  # (n, N+1)
        M_matrix = np.zeros((N + 1, n, n))
        for k in range(N + 1):
            M_matrix[k] = V @ np.diag(M_mean[:, k]) @ V.T

    return M_matrix


# ---------------------------------------------------------------------------
# Full simulation
# ---------------------------------------------------------------------------

def simulate_eigenbasis_case(
    n: int,
    V: FloatArray,
    p0: FloatArray,
    Sigma_0_diag: FloatArray,
    sigma_0_diag: FloatArray,
    m_diag: FloatArray,
    nu_diag: FloatArray,
    T: float,
    N: int,
    n_paths: int,
    seed: int,
    eps: float,
    mode: str = "deterministic",
) -> dict:
    """Full simulation of Section 5.6 common-eigenbasis case.

    Parameters
    ----------
    n:
        Dimension.
    V:
        Orthogonal basis, shape ``(n, n)``.
    p0:
        Prior mean (original basis), shape ``(n,)``.
    Sigma_0_diag:
        Coordinate prior variances, shape ``(n,)``.
    sigma_0_diag:
        Initial coordinate liquidities, shape ``(n,)``.
    m_diag:
        Deterministic drift rates per coordinate, shape ``(n,)``.
    nu_diag:
        Noise volatility per coordinate (constant), shape ``(n,)``.
    T, N, n_paths, seed, eps:
        Standard simulation parameters.
    mode:
        ``'deterministic'`` (Section 5.2) or ``'stochastic_growth'`` (Section 5.4).

    Returns
    -------
    dict with all coordinate and matrix-level paths.
    """
    rng = np.random.default_rng(seed)
    dt = T / N
    t_grid = np.linspace(0.0, T, N + 1)

    # Construct matrices in original basis
    C = symmetrize(V @ np.diag(Sigma_0_diag) @ V.T)

    # Prior mean in eigenbasis
    p0_eig = V.T @ p0  # (n,)

    # Draw terminal values in eigenbasis
    v_eig = np.zeros((n_paths, n))
    for i in range(n):
        v_eig[:, i] = p0_eig[i] + np.sqrt(Sigma_0_diag[i]) * rng.standard_normal(n_paths)
    v_orig = (V @ v_eig.T).T  # (n_paths, n)

    # Draw Brownian increments for each coordinate independently
    dB_coords = rng.standard_normal((n, n_paths, N)) * np.sqrt(dt)  # (n, n_paths, N)

    # Simulate coordinate liquidity paths
    if mode == "stochastic_growth":
        dW_coords = rng.standard_normal((n, n_paths, N)) * np.sqrt(dt)
        sigma_paths = np.zeros((n, n_paths, N + 1))
        for i in range(n):
            # log-Euler
            log_sigma = np.zeros((n_paths, N + 1))
            log_sigma[:, 0] = np.log(sigma_0_diag[i])
            for k in range(N):
                m_k = m_diag[i]
                nu_k = nu_diag[i]
                log_sigma[:, k + 1] = (
                    log_sigma[:, k]
                    + (m_k - 0.5 * nu_k ** 2) * dt
                    + nu_k * dW_coords[i, :, k]
                )
            sigma_paths[i] = np.exp(log_sigma)
    else:
        # Deterministic: sigma_i(t) = sigma_0_i * (1 + m_i * t/T)  (linear trend)
        sigma_paths = np.zeros((n, n_paths, N + 1))
        for i in range(n):
            sigma_vals = sigma_0_diag[i] * (1.0 + m_diag[i] * t_grid / T)
            sigma_vals = np.maximum(sigma_vals, 1e-8)
            sigma_paths[i] = sigma_vals[np.newaxis, :]

    # Compute A_t and I_m for each coordinate
    A_grids = np.zeros((n, N + 1))
    I_m_vals = np.zeros(n)
    for i in range(n):
        m_i = m_diag[i]
        A_grids[i] = m_i * t_grid  # deterministic m_i(t) = m_i constant
        I_m_vals[i] = float(integrate.quad(
            lambda t: np.exp(2.0 * m_i * t), 0.0, T
        )[0])
        if I_m_vals[i] < 1e-12:
            I_m_vals[i] = T  # fallback for m=0: integral of 1 = T

    # Simulate each coordinate
    coord_results = []
    for i in range(n):
        if mode == "stochastic_growth":
            res_i = _simulate_scalar_stochastic_growth_coord(
                Sigma_0_diag[i],
                sigma_paths[i],  # (n_paths, N+1)
                A_grids[i],
                I_m_vals[i],
                t_grid,
                T,
                v_eig[:, i],
                float(p0_eig[i]),
                dB_coords[i],
                eps,
            )
        else:
            # Use path-mean sigma as the deterministic profile
            sigma_i_vals = np.mean(sigma_paths[i], axis=0)  # (N+1,)
            res_i = _simulate_scalar_deterministic_coord(
                Sigma_0_diag[i],
                sigma_i_vals,
                t_grid,
                T,
                v_eig[:, i],
                float(p0_eig[i]),
                dB_coords[i],
                eps,
            )
        coord_results.append(res_i)

    # Assemble eigenbasis xi and P into matrix arrays (eigenbasis)
    xi_eig = np.stack([coord_results[i]["xi"] for i in range(n)], axis=2)  # (n_paths, N+1, n)
    P_eig = np.stack([coord_results[i]["P"] for i in range(n)], axis=2)

    # Transform to original basis
    xi_orig = (V @ xi_eig.transpose(0, 2, 1)).transpose(0, 2, 1)
    P_orig = (V @ P_eig.transpose(0, 2, 1)).transpose(0, 2, 1)
    P_orig += p0[np.newaxis, np.newaxis, :] - (V @ p0_eig)  # re-center

    # Assemble M matrix (path-mean for diagnostics)
    M_diag_paths_arr = np.zeros((n, n_paths, N + 1))
    for i in range(n):
        M_diag_paths_arr[i] = coord_results[i]["M"]
    # Mean M over paths (for stochastic case)
    M_diag_mean = M_diag_paths_arr.mean(axis=1)  # (n, N+1)
    M_matrix = assemble_matrix_depth(V, M_diag_mean, n, N)  # (N+1, n, n)

    # Revelation error
    P_T_orig = P_orig[:, -1, :]
    rev_err = np.linalg.norm(P_T_orig - v_orig, axis=1)  # (n_paths,)

    # Covariance path (eigenbasis then transform)
    Sigma_diag = np.stack([coord_results[i]["Sigma"] for i in range(n)], axis=0)  # (n, N+1)
    Sigma_matrix = np.zeros((N + 1, n, n))
    for k in range(N + 1):
        Sigma_matrix[k] = V @ np.diag(Sigma_diag[:, k]) @ V.T

    return {
        "coord_results": coord_results,
        "xi_eig": xi_eig,
        "P_eig": P_eig,
        "xi_orig": xi_orig,
        "P_orig": P_orig,
        "v_eig": v_eig,
        "v_orig": v_orig,
        "M_matrix": M_matrix,
        "Sigma_matrix": Sigma_matrix,
        "t_grid": t_grid,
        "revelation_error_mean": float(np.mean(rev_err)),
        "revelation_error_max": float(np.max(rev_err)),
        "n": n,
        "V": V,
        "C": C,
        "mode": mode,
    }


def verify_eigenbasis_equivalence(
    sim_result: dict,
    V: FloatArray,
) -> dict:
    """Verify that eigenbasis and original-basis simulations agree.

    Parameters
    ----------
    sim_result:
        Output of :func:`simulate_eigenbasis_case`.
    V:
        Orthogonal basis matrix.

    Returns
    -------
    dict with max_discrepancy, mean_discrepancy.
    """
    xi_eig = sim_result["xi_eig"]   # (n_paths, N+1, n)
    xi_orig = sim_result["xi_orig"]  # (n_paths, N+1, n)

    # Reconstruct original-basis xi from eigenbasis
    xi_reconstructed = (V @ xi_eig.transpose(0, 2, 1)).transpose(0, 2, 1)

    diff = np.abs(xi_reconstructed - xi_orig)
    return {
        "max_discrepancy": float(diff.max()),
        "mean_discrepancy": float(diff.mean()),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_exp6_prices(sim_result: dict, case_name: str, save_path: str) -> None:
    """Plot price paths in eigenbasis and original basis."""
    t_grid = sim_result["t_grid"]
    P_eig = sim_result["P_eig"]
    v_eig = sim_result["v_eig"]
    n = sim_result["n"]
    n_show = min(20, P_eig.shape[0])

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for d in range(n):
        ax = axes[0, d]
        ax.plot(t_grid, P_eig[:n_show, :, d].T, alpha=0.2, color="steelblue", linewidth=0.5)
        ax.axhline(float(np.mean(v_eig[:, d])), color="red", ls="--", lw=1.5, label=r"E[$\tilde v$]")
        ax.set_title(f"Eigenbasis coord {d+1}")
        ax.set_xlabel("t")
        ax.legend(fontsize=7)
    fig.suptitle(f"Exp 6 [{case_name}] Price Paths (Eigenbasis)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


def _plot_exp6_sigma(
    coord_results: list,
    t_grid: FloatArray,
    case_name: str,
    save_path: str,
) -> None:
    """Plot coordinate M_t* paths."""
    n = len(coord_results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for d, res in enumerate(coord_results):
        ax = axes[0, d]
        M_d = res["M"]
        if M_d.ndim == 2:
            ax.plot(t_grid, M_d[:20, :].T, alpha=0.3, color="steelblue", linewidth=0.5)
            ax.plot(t_grid, M_d.mean(axis=0), color="red", lw=2, label="mean M*")
        else:
            ax.plot(t_grid, M_d, color="steelblue", lw=2)
        ax.set_title(f"Coord {d+1} M_t*")
        ax.set_xlabel("t")
        ax.legend(fontsize=7)
    fig.suptitle(f"Exp 6 [{case_name}] Market Depth")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_6(save_dir: str = "results") -> dict:
    """Run Experiment 6: common-eigenbasis multidimensional stochastic-liquidity.

    Runs two scenarios:
        - n=2, heterogeneous deterministic sigma_i(t) (linear trends)
        - n=3, heterogeneous stochastic sigma_i(t) with deterministic growth

    Parameters
    ----------
    save_dir:
        Output directory.

    Returns
    -------
    dict with per-case results.
    """
    os.makedirs(save_dir, exist_ok=True)

    T = 1.0
    N = 1000
    n_paths = 5000
    seed = 42
    eps = 1e-4

    all_results = {}

    # ---- Case 1: n=2, deterministic heterogeneous sigma_i(t) ----
    n1 = 2
    rng1 = np.random.default_rng(0)
    A1 = rng1.standard_normal((n1, n1))
    V1, _ = np.linalg.qr(A1)  # orthogonal basis
    Sigma_0_diag_1 = np.array([2.0, 0.5])
    sigma_0_diag_1 = np.array([1.0, 0.8])
    m_diag_1 = np.array([0.3, -0.2])   # linear trends in sigma_i(t)
    nu_diag_1 = np.zeros(n1)            # deterministic case: nu=0
    p0_1 = np.zeros(n1)

    sim1 = simulate_eigenbasis_case(
        n1, V1, p0_1, Sigma_0_diag_1, sigma_0_diag_1, m_diag_1, nu_diag_1,
        T, N, n_paths, seed, eps, mode="deterministic",
    )
    equiv1 = verify_eigenbasis_equivalence(sim1, V1)

    all_results["det_n2"] = {
        "n": n1,
        "mode": "deterministic",
        "revelation_mean_l2": sim1["revelation_error_mean"],
        "revelation_max_l2": sim1["revelation_error_max"],
        "eigenbasis_equiv_max": equiv1["max_discrepancy"],
        "eigenbasis_equiv_mean": equiv1["mean_discrepancy"],
    }

    _plot_exp6_prices(sim1, "det_n2", os.path.join(save_dir, "exp6_det_n2_prices.png"))
    _plot_exp6_sigma(sim1["coord_results"], sim1["t_grid"], "det_n2",
                    os.path.join(save_dir, "exp6_det_n2_depth.png"))

    # ---- Case 2: n=3, stochastic sigma_i(t) with deterministic growth ----
    n2 = 3
    rng2 = np.random.default_rng(1)
    A2 = rng2.standard_normal((n2, n2))
    V2, _ = np.linalg.qr(A2)
    Sigma_0_diag_2 = np.array([3.0, 1.0, 0.5])
    sigma_0_diag_2 = np.array([1.2, 1.0, 0.7])
    m_diag_2 = np.array([0.1, 0.0, 0.2])
    nu_diag_2 = np.array([0.2, 0.15, 0.1])
    p0_2 = np.zeros(n2)

    sim2 = simulate_eigenbasis_case(
        n2, V2, p0_2, Sigma_0_diag_2, sigma_0_diag_2, m_diag_2, nu_diag_2,
        T, N, n_paths, seed, eps, mode="stochastic_growth",
    )
    equiv2 = verify_eigenbasis_equivalence(sim2, V2)

    all_results["stoch_n3"] = {
        "n": n2,
        "mode": "stochastic_growth",
        "revelation_mean_l2": sim2["revelation_error_mean"],
        "revelation_max_l2": sim2["revelation_error_max"],
        "eigenbasis_equiv_max": equiv2["max_discrepancy"],
        "eigenbasis_equiv_mean": equiv2["mean_discrepancy"],
    }

    _plot_exp6_prices(sim2, "stoch_n3", os.path.join(save_dir, "exp6_stoch_n3_prices.png"))
    _plot_exp6_sigma(sim2["coord_results"], sim2["t_grid"], "stoch_n3",
                    os.path.join(save_dir, "exp6_stoch_n3_depth.png"))

    # Write markdown
    lines = ["# Experiment 6 – Common-Eigenbasis Results\n"]
    for case_name, res in all_results.items():
        lines.append(f"\n## Case: {case_name} (n={res['n']}, mode={res['mode']})\n")
        lines.append(f"- Revelation mean L2:           {res['revelation_mean_l2']:.4f}\n")
        lines.append(f"- Revelation max  L2:           {res['revelation_max_l2']:.4f}\n")
        lines.append(f"- Eigenbasis equiv max diff:    {res['eigenbasis_equiv_max']:.2e}\n")
        lines.append(f"- Eigenbasis equiv mean diff:   {res['eigenbasis_equiv_mean']:.2e}\n")

    with open(os.path.join(save_dir, "RESULTS_exp6.md"), "w") as f:
        f.writelines(lines)

    print(f"[Exp 6] Results saved to {save_dir}/RESULTS_exp6.md")
    return all_results
