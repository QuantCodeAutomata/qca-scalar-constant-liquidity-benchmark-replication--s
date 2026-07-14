"""
Experiment 3 – Constant-Volatility Multi-Asset Matrix Benchmark (Section 5.3).

Reproduces the closed-form matrix equilibrium for a multidimensional Kyle model
with constant positive-definite liquidity matrix sigma.

Key formulas (paper Section 5.3, T=1 base case, general T implemented):
    sigma_C_sigma = sigma @ C @ sigma
    M* = sigma @ inv_sqrt(sigma_C_sigma) @ sigma
    Lambda = inv(M*) = sigma^{-1} @ sqrt(sigma_C_sigma) @ sigma^{-1}
    Sigma_t* = C * (1 - t/T)
    dX_t = (Lambda^{-1} (v-p0) - Y_t) / (T-t) dt
    Primal = Dual = tr(sqrt(sigma @ C/T @ sigma)) * T

# Custom — Context7 found no library equivalent for this matrix Kyle primal-dual equilibrium.
"""

import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from src.matrix_utils import (
    is_spd,
    solve_spd,
    spd_inv,
    spd_inv_sqrt,
    spd_sqrt,
    symmetrize,
)

FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Parameter construction
# ---------------------------------------------------------------------------

def compute_matrix_equilibrium_params(
    C: FloatArray,
    sigma_mat: FloatArray,
    T: float,
) -> dict:
    """Compute the matrix equilibrium parameters from Section 5.3.

    Parameters
    ----------
    C:
        Prior covariance matrix, SPD, shape ``(n, n)``.
    sigma_mat:
        Constant liquidity matrix, SPD, shape ``(n, n)``.
    T:
        Horizon.

    Returns
    -------
    dict with keys:
        n, M_star, Lambda, sqrt_sigma_C_sigma, sigma_C_sigma,
        identity_check_frob, identity_check_spec
    """
    assert is_spd(C), "Prior covariance C must be SPD."
    assert is_spd(sigma_mat), "Liquidity matrix sigma must be SPD."

    n = C.shape[0]

    # sigma_C_sigma = sigma @ C @ sigma  (SPD because sigma and C are SPD)
    sigma_C_sigma = symmetrize(sigma_mat @ C @ sigma_mat)
    assert is_spd(sigma_C_sigma), "sigma @ C @ sigma must be SPD."

    sqrt_scs = spd_sqrt(sigma_C_sigma)        # sqrt(sigma C sigma)
    inv_sqrt_scs = spd_inv_sqrt(sigma_C_sigma) # (sigma C sigma)^{-1/2}

    # M* = sigma @ (sigma C sigma)^{-1/2} @ sigma
    M_star = symmetrize(sigma_mat @ inv_sqrt_scs @ sigma_mat)
    assert is_spd(M_star), "M* must be SPD."

    # Lambda = (M*)^{-1} = sigma^{-1} @ sqrt(sigma C sigma) @ sigma^{-1}
    # Computed directly as spd_inv(M*)
    Lambda = spd_inv(M_star)
    assert is_spd(Lambda), "Lambda must be SPD."

    # Covariance identity check: T * Lambda @ sigma^2 @ Lambda should equal C
    sigma2 = symmetrize(sigma_mat @ sigma_mat)
    integral = symmetrize(T * Lambda @ sigma2 @ Lambda)
    frob_err = np.linalg.norm(integral - C, "fro")
    spec_err = np.max(np.abs(np.linalg.eigvalsh(integral - C)))

    return {
        "n": n,
        "M_star": M_star,
        "Lambda": Lambda,
        "sqrt_sigma_C_sigma": sqrt_scs,
        "sigma_C_sigma": sigma_C_sigma,
        "identity_check_frob": float(frob_err),
        "identity_check_spec": float(spec_err),
    }


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------

def simulate_matrix_constant_case(
    p0: FloatArray,
    C: FloatArray,
    sigma_mat: FloatArray,
    T: float,
    N: int,
    n_paths: int,
    seed: int,
    eps: float,
) -> dict:
    """Simulate the Section 5.3 multidimensional constant-volatility equilibrium.

    Parameters
    ----------
    p0:
        Prior mean vector, shape ``(n,)``.
    C:
        Prior covariance, SPD, shape ``(n, n)``.
    sigma_mat:
        Constant liquidity matrix, SPD, shape ``(n, n)``.
    T:
        Horizon.
    N:
        Number of time steps.
    n_paths:
        Monte Carlo path count.
    seed:
        RNG seed.
    eps:
        Terminal cutoff; stop explicit simulation at t >= T - eps.

    Returns
    -------
    dict with simulation arrays and diagnostics.
    """
    params = compute_matrix_equilibrium_params(C, sigma_mat, T)
    M_star = params["M_star"]
    Lambda = params["Lambda"]
    n = params["n"]

    rng = np.random.default_rng(seed)
    dt = T / N
    t_grid = np.linspace(0.0, T, N + 1)

    # Draw terminal values: v ~ N(p0, C)
    L_C = np.linalg.cholesky(C)
    v = p0 + (L_C @ rng.standard_normal((n, n_paths))).T  # (n_paths, n)

    # Draw Brownian increments for noise demand
    dB = rng.standard_normal((n_paths, N, n)) * np.sqrt(dt)  # (n_paths, N, n)
    dZ = (sigma_mat @ dB.transpose(0, 2, 1)).transpose(0, 2, 1)  # (n_paths, N, n)

    # Storage
    X = np.zeros((n_paths, N + 1, n))
    Z = np.zeros((n_paths, N + 1, n))
    Y = np.zeros((n_paths, N + 1, n))
    xi = np.zeros((n_paths, N + 1, n))
    P = np.zeros((n_paths, N + 1, n))
    P[:, 0, :] = p0

    # Pre-compute M*^{-1} = Lambda (insider's "bridge numerator" matrix)
    Lambda_inv = M_star  # Lambda^{-1} = M*

    # Strategy formula: xdot_k = (Lambda^{-1}(v-p0) - Y_k) / (T - t_k)
    # where Lambda^{-1} = M*
    numerator_fixed = (Lambda_inv @ (v - p0).T).T  # (n_paths, n)

    for k in range(N):
        t_k = t_grid[k]
        time_left = T - t_k
        if time_left < eps:
            # Terminal cutoff: freeze at current value
            X[:, k + 1, :] = X[:, k, :]
            Z[:, k + 1, :] = Z[:, k, :] + dZ[:, k, :]
            Y[:, k + 1, :] = X[:, k + 1, :] + Z[:, k + 1, :]
            xi[:, k + 1, :] = xi[:, k, :] + (Lambda @ (Y[:, k + 1, :] - Y[:, k, :]).T).T
            P[:, k + 1, :] = p0 + xi[:, k + 1, :]
            continue

        # Insider rate: xdot = (M*(v-p0) - Y_k) / (T - t_k)
        xdot = (numerator_fixed - Y[:, k, :]) / time_left  # (n_paths, n)

        # Update paths
        X[:, k + 1, :] = X[:, k, :] + xdot * dt
        Z[:, k + 1, :] = Z[:, k, :] + dZ[:, k, :]
        Y[:, k + 1, :] = X[:, k + 1, :] + Z[:, k + 1, :]
        dY = Y[:, k + 1, :] - Y[:, k, :]
        xi[:, k + 1, :] = xi[:, k, :] + (Lambda @ dY.T).T
        P[:, k + 1, :] = p0 + xi[:, k + 1, :]

    # Covariance path: Sigma_t* = C * (1 - t/T)
    Sigma_path = np.array([C * (1.0 - t / T) for t in t_grid])  # (N+1, n, n)

    # Terminal revelation error
    revelation_error = np.linalg.norm(P[:, -1, :] - v, axis=1)  # (n_paths,)

    # Verify strategy equivalence with general formula
    # xdot_k_alt = sigma^2 @ Lambda @ inv(Sigma_k) @ (v - p0 - xi_k)
    # Check at a mid-point
    k_mid = N // 2
    Sigma_mid = Sigma_path[k_mid]
    Sigma_mid_inv = spd_inv(symmetrize(Sigma_mid + 1e-12 * np.eye(n)))
    sigma2 = symmetrize(sigma_mat @ sigma_mat)
    xdot_alt_mid = (sigma2 @ Lambda @ Sigma_mid_inv @ (v - p0 - xi[:, k_mid, :]).T).T
    xdot_bridge_mid = (numerator_fixed - Y[:, k_mid, :]) / (T - t_grid[k_mid])
    strategy_equiv_err = float(np.mean(np.linalg.norm(xdot_alt_mid - xdot_bridge_mid, axis=1)))

    return {
        "X": X,
        "Z": Z,
        "Y": Y,
        "xi": xi,
        "P": P,
        "v": v,
        "p0": p0,
        "C": C,
        "sigma_mat": sigma_mat,
        "T": T,
        "N": N,
        "dt": dt,
        "t_grid": t_grid,
        "Sigma_path": Sigma_path,
        "M_star": M_star,
        "Lambda": Lambda,
        "revelation_error_mean": float(np.mean(revelation_error)),
        "revelation_error_max": float(np.max(revelation_error)),
        "strategy_equiv_err": strategy_equiv_err,
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def verify_matrix_covariance_identity(
    Lambda: FloatArray,
    sigma_mat: FloatArray,
    T: float,
    C: FloatArray,
) -> dict:
    """Verify C = T * Lambda @ sigma^2 @ Lambda for constant matrices.

    Parameters
    ----------
    Lambda:
        Price-impact matrix.
    sigma_mat:
        Liquidity matrix.
    T:
        Horizon.
    C:
        Prior covariance (target).

    Returns
    -------
    dict with computed_integral, theoretical_C, frob_residual, spec_residual.
    """
    sigma2 = symmetrize(sigma_mat @ sigma_mat)
    integral = symmetrize(T * Lambda @ sigma2 @ Lambda)
    residual = integral - C
    return {
        "computed_integral": integral,
        "theoretical_C": C,
        "frob_residual": float(np.linalg.norm(residual, "fro")),
        "spec_residual": float(np.max(np.abs(np.linalg.eigvalsh(residual)))),
    }


def compute_matrix_primal_dual(
    C: FloatArray,
    sigma_mat: FloatArray,
    T: float,
) -> dict:
    """Compute primal and dual objectives for the constant matrix benchmark.

    Dual:
        g(M*) = 0.5 * tr(C @ M*) + 0.5 * T * tr(sigma^2 @ Lambda)
    Primal:
        integral_0^T tr(sqrt(sigma @ (C/T) @ sigma)) dt
        = T * tr(sqrt(sigma @ C/T @ sigma))
        = tr(sqrt(sigma @ C @ sigma)) * T / sqrt(T)  -- simplifies to:
        = T * tr(spd_sqrt(sigma @ (C/T) @ sigma))

    Both equal tr(sqrt(sigma @ C @ sigma)) when T=1.

    Parameters
    ----------
    C, sigma_mat, T:
        Model inputs.

    Returns
    -------
    dict with primal, dual, gap, M_star, Lambda.
    """
    params = compute_matrix_equilibrium_params(C, sigma_mat, T)
    M_star = params["M_star"]
    Lambda = params["Lambda"]
    n = params["n"]
    sigma2 = symmetrize(sigma_mat @ sigma_mat)

    # Dual objective
    dual = 0.5 * np.trace(C @ M_star) + 0.5 * T * np.trace(sigma2 @ Lambda)

    # Primal: integral_0^T tr(sqrt(-sigma dot_Sigma* sigma)) dt
    # dot_Sigma_t* = -C/T  (derivative of C*(1-t/T))
    # so: -sigma @ dot_Sigma* @ sigma = sigma @ C/T @ sigma
    inner = symmetrize(sigma_mat @ (C / T) @ sigma_mat)
    sqrt_inner = spd_sqrt(inner)
    primal = T * np.trace(sqrt_inner)

    return {
        "primal": float(primal),
        "dual": float(dual),
        "gap": float(abs(primal - dual)),
        "M_star": M_star,
        "Lambda": Lambda,
    }


def check_revelation_multiasset(
    P_T: FloatArray,
    v: FloatArray,
) -> dict:
    """Check full revelation: P_T ≈ v component-wise and in L2 norm.

    Parameters
    ----------
    P_T:
        Terminal price array, shape ``(n_paths, n)``.
    v:
        Terminal fundamental values, shape ``(n_paths, n)``.

    Returns
    -------
    dict with mean_l2_error, max_l2_error, component_rmse.
    """
    diff = P_T - v
    l2_err = np.linalg.norm(diff, axis=1)
    return {
        "mean_l2_error": float(np.mean(l2_err)),
        "max_l2_error": float(np.max(l2_err)),
        "component_rmse": float(np.sqrt(np.mean(diff ** 2))),
    }


def compute_innovation_diagnostics(
    xi_paths: FloatArray,
    M_star: FloatArray,
    sigma_mat: FloatArray,
    dt: float,
    n: int,
    N: int,
) -> dict:
    """Construct innovation process and check its covariance structure.

    B_hat_t = sum_k sigma^{-1} @ M* @ d_xi_k should approximate an n-dimensional
    BM with covariance I*t, consistent with the Brownian motion driving the
    market maker's information process.

    Parameters
    ----------
    xi_paths:
        Price innovation paths, shape ``(n_paths, N+1, n)``.
    M_star, sigma_mat:
        Model matrices.
    dt:
        Time step.
    n, N:
        Dimension and time steps.

    Returns
    -------
    dict with empirical_cov_mid, empirical_cov_final, theoretical_cov_mid, theoretical_cov_final.
    """
    sigma_inv = spd_inv(sigma_mat)
    sigma_inv_M = sigma_inv @ M_star  # sigma^{-1} @ M*

    # Compute d_xi increments
    d_xi = np.diff(xi_paths, axis=1)  # (n_paths, N, n)

    # Construct B_hat increments: sigma^{-1} M* d_xi
    dB_hat = (sigma_inv_M @ d_xi.transpose(0, 2, 1)).transpose(0, 2, 1)  # (n_paths, N, n)

    # Cumulative sum to get B_hat paths
    B_hat = np.cumsum(dB_hat, axis=1)  # (n_paths, N, n)

    # Empirical covariance at t_mid and t_final
    k_mid = N // 2
    t_mid = k_mid * dt
    t_final = N * dt

    cov_mid = np.cov(B_hat[:, k_mid - 1, :].T)
    cov_final = np.cov(B_hat[:, -1, :].T)

    return {
        "empirical_cov_mid": cov_mid,
        "empirical_cov_final": cov_final,
        "theoretical_cov_mid": np.eye(n) * t_mid,
        "theoretical_cov_final": np.eye(n) * t_final,
        "frob_err_mid": float(np.linalg.norm(cov_mid - np.eye(n) * t_mid, "fro")),
        "frob_err_final": float(np.linalg.norm(cov_final - np.eye(n) * t_final, "fro")),
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_price_paths_multiasset(
    t_grid: FloatArray,
    P: FloatArray,
    v: FloatArray,
    case_name: str,
    save_path: str,
) -> None:
    """Plot first few price paths for each asset dimension."""
    n_paths, N1, n = P.shape
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    n_show = min(30, n_paths)
    for d in range(n):
        ax = axes[0, d]
        ax.plot(t_grid, P[:n_show, :, d].T, alpha=0.15, color="steelblue", linewidth=0.5)
        ax.axhline(np.mean(v[:, d]), color="red", linestyle="--", linewidth=1.5, label=r"E[$\tilde{v}$]")
        ax.set_title(f"Asset {d+1} Price Paths")
        ax.set_xlabel("t")
        ax.set_ylabel(f"P_t[{d+1}]")
        ax.legend(fontsize=7)
    fig.suptitle(f"Exp 3 [{case_name}] – Price Paths")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


def _plot_covariance_decay(
    t_grid: FloatArray,
    C: FloatArray,
    T: float,
    case_name: str,
    save_path: str,
) -> None:
    """Plot diagonal entries of theoretical Sigma_t* = C*(1-t/T)."""
    n = C.shape[0]
    Sigma_diag = np.array([np.diag(C) * (1 - t / T) for t in t_grid])
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in range(n):
        ax.plot(t_grid, Sigma_diag[:, d], label=f"Σ*[{d+1},{d+1}]")
    ax.set_title(f"Exp 3 [{case_name}] – Posterior Covariance Diagonal")
    ax.set_xlabel("t")
    ax.set_ylabel("Covariance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test-case factory
# ---------------------------------------------------------------------------

def _make_diagonal_case(n: int = 2) -> tuple:
    """Diagonal C and sigma for sanity check."""
    C = np.diag([2.0, 1.0][:n] if n == 2 else [float(n - i) for i in range(n)])
    sigma_mat = np.diag([1.0, 0.5][:n] if n == 2 else [0.5 + 0.5 * i / n for i in range(n)])
    p0 = np.zeros(n)
    return p0, C, sigma_mat


def _make_noncommuting_case() -> tuple:
    """Non-commuting 2×2 SPD C and sigma."""
    C = np.array([[2.0, 0.5], [0.5, 1.0]])
    sigma_mat = np.array([[1.0, 0.3], [0.3, 0.8]])
    p0 = np.zeros(2)
    return p0, C, sigma_mat


def _make_random_spd_case(n: int, rng: np.random.Generator) -> tuple:
    """Random n×n SPD matrices."""
    A = rng.standard_normal((n, n))
    C = symmetrize(A @ A.T) + n * np.eye(n)
    B = rng.standard_normal((n, n))
    sigma_mat = symmetrize(B @ B.T) + n * np.eye(n)
    p0 = np.zeros(n)
    return p0, C, sigma_mat


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_3(save_dir: str = "results") -> dict:
    """Run Experiment 3: constant matrix-volatility benchmark.

    Runs three test cases:
        - Case 1: n=2, diagonal C and sigma
        - Case 2: n=2, non-commuting C and sigma
        - Case 3: n=3, random SPD matrices

    Saves figures to *save_dir* and writes a RESULTS section.

    Parameters
    ----------
    save_dir:
        Directory for saving figures and markdown summary.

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

    cases = {
        "diag_n2": _make_diagonal_case(n=2),
        "noncommuting_n2": _make_noncommuting_case(),
        "random_n3": _make_random_spd_case(3, np.random.default_rng(7)),
    }

    all_results = {}

    for case_name, (p0, C, sigma_mat) in cases.items():
        n = C.shape[0]

        # Parameters
        params = compute_matrix_equilibrium_params(C, sigma_mat, T)

        # Primal / dual
        pd = compute_matrix_primal_dual(C, sigma_mat, T)

        # Simulation
        sim = simulate_matrix_constant_case(p0, C, sigma_mat, T, N, n_paths, seed, eps)

        # Revelation check
        rev = check_revelation_multiasset(sim["P"][:, -1, :], sim["v"])

        # Innovation diagnostics
        innov = compute_innovation_diagnostics(
            sim["xi"], params["M_star"], sigma_mat, sim["dt"], n, N
        )

        # Covariance identity
        cov_id = verify_matrix_covariance_identity(params["Lambda"], sigma_mat, T, C)

        all_results[case_name] = {
            "n": n,
            "primal": pd["primal"],
            "dual": pd["dual"],
            "gap": pd["gap"],
            "identity_frob": cov_id["frob_residual"],
            "identity_spec": cov_id["spec_residual"],
            "revelation_mean_l2": rev["mean_l2_error"],
            "revelation_max_l2": rev["max_l2_error"],
            "strategy_equiv_err": sim["strategy_equiv_err"],
            "innov_frob_mid": innov["frob_err_mid"],
            "innov_frob_final": innov["frob_err_final"],
            "M_star_is_spd": is_spd(params["M_star"]),
            "Lambda_is_spd": is_spd(params["Lambda"]),
        }

        # Plots
        _plot_price_paths_multiasset(
            sim["t_grid"], sim["P"], sim["v"], case_name,
            os.path.join(save_dir, f"exp3_{case_name}_prices.png"),
        )
        _plot_covariance_decay(
            sim["t_grid"], C, T, case_name,
            os.path.join(save_dir, f"exp3_{case_name}_covdecay.png"),
        )

    # Write markdown summary
    lines = ["# Experiment 3 – Constant Matrix Benchmark Results\n"]
    for case_name, res in all_results.items():
        lines.append(f"\n## Case: {case_name} (n={res['n']})\n")
        lines.append(f"- Primal objective:         {res['primal']:.8f}\n")
        lines.append(f"- Dual objective:           {res['dual']:.8f}\n")
        lines.append(f"- Primal-dual gap:          {res['gap']:.2e}\n")
        lines.append(f"- Cov. identity Frob error: {res['identity_frob']:.2e}\n")
        lines.append(f"- Cov. identity Spec error: {res['identity_spec']:.2e}\n")
        lines.append(f"- Revelation mean L2:       {res['revelation_mean_l2']:.4f}\n")
        lines.append(f"- Revelation max  L2:       {res['revelation_max_l2']:.4f}\n")
        lines.append(f"- Strategy equiv error:     {res['strategy_equiv_err']:.2e}\n")
        lines.append(f"- Innovation Frob (mid):    {res['innov_frob_mid']:.4f}\n")
        lines.append(f"- Innovation Frob (final):  {res['innov_frob_final']:.4f}\n")
        lines.append(f"- M* is SPD:                {res['M_star_is_spd']}\n")
        lines.append(f"- Lambda is SPD:            {res['Lambda_is_spd']}\n")

    with open(os.path.join(save_dir, "RESULTS_exp3.md"), "w") as f:
        f.writelines(lines)

    print(f"[Exp 3] Results saved to {save_dir}/RESULTS_exp3.md")
    return all_results
