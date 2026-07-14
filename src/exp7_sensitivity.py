"""Experiment 7: Sensitivity derivative verification (Proposition 4.7).

Verifies that the gradient of the optimal value function G* with respect to
the prior covariance C (or Sigma_0 in the scalar case) equals one half times
the optimal market-impact operator M_0*:

    dG*/dC [H]  =  0.5 * tr(M_0* H)          (matrix case)
    dG*/dSigma_0  =  0.5 * M_0*              (scalar, T = 1)

Finite-difference approximations are compared with these analytical formulas
at multiple perturbation sizes to verify second-order accuracy in eps.
"""

import os
from typing import Callable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.matrix_utils import spd_inv_sqrt, is_spd, symmetrize
from src.exp2_scalar_deterministic import compute_I_sigma


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------

def scalar_optimal_value(Sigma_0: float, sigma: float, T: float) -> float:
    """Compute G*(Sigma_0) = T * sigma * sqrt(Sigma_0).

    Parameters
    ----------
    Sigma_0:
        Prior variance (scalar).
    sigma:
        Noise-trader volatility (constant).
    T:
        Trading horizon.

    Returns
    -------
    float
        T * sigma * sqrt(Sigma_0).
    """
    return T * sigma * np.sqrt(Sigma_0)


def scalar_M0_star(Sigma_0: float, sigma: float) -> float:
    """Compute M_0* = sigma / sqrt(Sigma_0) for the scalar benchmark.

    Parameters
    ----------
    Sigma_0:
        Prior variance.
    sigma:
        Noise-trader volatility.

    Returns
    -------
    float
        Optimal market-impact rate sigma / sqrt(Sigma_0).
    """
    return sigma / np.sqrt(Sigma_0)


def scalar_det_liquidity_value(
    Sigma_0: float, sigma_func: Callable, T: float, N: int
) -> float:
    """Compute G*(Sigma_0) = sqrt(Sigma_0 * I_sigma) for deterministic liquidity.

    Parameters
    ----------
    Sigma_0:
        Prior variance.
    sigma_func:
        Callable returning sigma(t).
    T:
        Trading horizon.
    N:
        Number of quadrature sub-intervals.

    Returns
    -------
    float
        sqrt(Sigma_0 * I_sigma).
    """
    I_sigma = compute_I_sigma(sigma_func, T, N)
    return float(np.sqrt(Sigma_0 * I_sigma))


def finite_difference_scalar(
    Sigma_0: float,
    sigma: float,
    T: float,
    eps_values: list,
) -> dict:
    """Finite-difference verification of dG*/dSigma_0 = 0.5 * M_0* (T = 1).

    Computes the central-difference approximation
        [G*(Sigma_0 + eps) - G*(Sigma_0 - eps)] / (2 * eps)
    and compares it with the analytical derivative 0.5 * M_0* (for T = 1).

    Parameters
    ----------
    Sigma_0:
        Base prior variance.
    sigma:
        Noise-trader volatility.
    T:
        Trading horizon.
    eps_values:
        List of perturbation sizes.

    Returns
    -------
    dict
        Keys ``eps_values``, ``fd_deriv``, ``analytical_deriv``,
              ``abs_errors``.
    """
    analytical = 0.5 * scalar_M0_star(Sigma_0, sigma)   # valid at T = 1

    fd_derivs = []
    abs_errors = []
    for eps in eps_values:
        G_plus = scalar_optimal_value(Sigma_0 + eps, sigma, T)
        G_minus = scalar_optimal_value(Sigma_0 - eps, sigma, T)
        fd = (G_plus - G_minus) / (2.0 * eps)
        fd_derivs.append(float(fd))
        abs_errors.append(abs(fd - analytical))

    return {
        "eps_values": list(eps_values),
        "fd_deriv": fd_derivs,
        "analytical_deriv": float(analytical),
        "abs_errors": abs_errors,
    }


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------

def matrix_M0_star(C: np.ndarray, sigma_mat: np.ndarray) -> np.ndarray:
    """Compute M* = sigma @ inv_sqrt(sigma @ C @ sigma) @ sigma.

    Parameters
    ----------
    C:
        Prior covariance matrix, SPD, shape ``(d, d)``.
    sigma_mat:
        Noise-trader diffusion matrix, symmetric SPD, shape ``(d, d)``.

    Returns
    -------
    np.ndarray
        Optimal market-impact matrix M*, shape ``(d, d)``.
    """
    inner = symmetrize(sigma_mat @ C @ sigma_mat)
    inner_inv_sqrt = spd_inv_sqrt(inner)
    M = sigma_mat @ inner_inv_sqrt @ sigma_mat
    return symmetrize(M)


def matrix_optimal_value(
    C: np.ndarray, sigma_mat: np.ndarray, T: float
) -> float:
    """Compute G*(C) for the constant-matrix Kyle model.

    G*(C) = 0.5 * tr(C @ M*) + 0.5 * T * tr(sigma^2 @ inv(M*))

    At the optimum both terms contribute equally and G*(C) = tr(sqrt(sigma C sigma)).

    Parameters
    ----------
    C:
        Prior covariance matrix, SPD, shape ``(d, d)``.
    sigma_mat:
        Noise-trader diffusion matrix, symmetric, shape ``(d, d)``.
    T:
        Trading horizon.

    Returns
    -------
    float
        Scalar value of the dual objective at M*.
    """
    M = matrix_M0_star(C, sigma_mat)
    # inv(M*): since M* = sigma @ (sigma C sigma)^{-1/2} @ sigma,
    # inv(M*) = inv(sigma) @ (sigma C sigma)^{1/2} @ inv(sigma).
    # Use eigendecomposition for numerical stability.
    M_sym = symmetrize(M)
    eigvals, eigvecs = np.linalg.eigh(M_sym)
    if np.any(eigvals <= 0.0):
        raise ValueError("M* is not positive-definite; cannot compute inv(M*).")
    M_inv = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    M_inv = symmetrize(M_inv)

    sigma2 = symmetrize(sigma_mat @ sigma_mat)
    term1 = 0.5 * np.trace(C @ M)
    term2 = 0.5 * T * np.trace(sigma2 @ M_inv)
    return float(term1 + term2)


def finite_difference_directional_matrix(
    C: np.ndarray,
    sigma_mat: np.ndarray,
    T: float,
    H: np.ndarray,
    eps_values: list,
) -> dict:
    """Finite-difference directional derivative of G* along H.

    Computes [G*(C + eps*H) - G*(C - eps*H)] / (2*eps) and compares with
    the analytical result 0.5 * tr(M_0* @ H).

    Parameters
    ----------
    C:
        Base prior covariance matrix, SPD.
    sigma_mat:
        Noise-trader diffusion matrix.
    T:
        Trading horizon.
    H:
        Symmetric perturbation direction matrix.
    eps_values:
        List of perturbation sizes.

    Returns
    -------
    dict
        Keys ``eps_values``, ``fd_deriv``, ``analytical_deriv``,
              ``abs_errors``, ``spd_ok`` (bool mask for valid eps values).
    """
    M0 = matrix_M0_star(C, sigma_mat)
    analytical = 0.5 * float(np.trace(M0 @ H))

    fd_derivs = []
    abs_errors = []
    spd_ok = []
    for eps in eps_values:
        C_plus = symmetrize(C + eps * H)
        C_minus = symmetrize(C - eps * H)
        ok = is_spd(C_plus) and is_spd(C_minus)
        spd_ok.append(ok)
        if ok:
            G_plus = matrix_optimal_value(C_plus, sigma_mat, T)
            G_minus = matrix_optimal_value(C_minus, sigma_mat, T)
            fd = (G_plus - G_minus) / (2.0 * eps)
        else:
            fd = float("nan")
        fd_derivs.append(float(fd))
        abs_errors.append(abs(fd - analytical) if ok else float("nan"))

    return {
        "eps_values": list(eps_values),
        "fd_deriv": fd_derivs,
        "analytical_deriv": float(analytical),
        "abs_errors": abs_errors,
        "spd_ok": spd_ok,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_fd_errors(fd_result: dict, title: str, save_path: str) -> None:
    """Log-log plot of absolute FD error vs perturbation size."""
    eps_arr = np.array(fd_result["eps_values"])
    err_arr = np.array(fd_result["abs_errors"], dtype=float)
    ok = np.isfinite(err_arr) & (err_arr > 0)

    fig, ax = plt.subplots(figsize=(7, 4))
    if np.any(ok):
        ax.loglog(eps_arr[ok], err_arr[ok], "o-", color="steelblue", label="FD error")
        # Reference O(eps^2) line
        ref = err_arr[ok][0] * (eps_arr[ok] / eps_arr[ok][0]) ** 2
        ax.loglog(eps_arr[ok], ref, "--", color="gray", label=r"$O(\varepsilon^2)$")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel("Absolute error")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_experiment_7(save_dir: str = "results") -> dict:
    """Run Experiment 7 for scalar and matrix benchmarks.

    Tests the sensitivity formula dG*/dC [H] = 0.5 * tr(M_0* H) at multiple
    perturbation sizes and for several H directions.

    Parameters
    ----------
    save_dir:
        Output directory.

    Returns
    -------
    dict
        Comprehensive results dict with keys ``scalar`` and ``matrix``.
    """
    os.makedirs(save_dir, exist_ok=True)

    # ------------------------------------------------------------------ scalar
    Sigma_0, sigma, T = 1.0, 1.0, 1.0
    eps_values = [1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 1e-5, 1e-6]

    scalar_fd = finite_difference_scalar(Sigma_0, sigma, T, eps_values)

    _plot_fd_errors(
        scalar_fd,
        title="Exp 7 – scalar FD error vs analytic derivative",
        save_path=os.path.join(save_dir, "exp7_scalar_fd_error.png"),
    )

    # Different Sigma_0 values to test
    scalar_multi = {}
    for S0 in [0.5, 1.0, 2.0, 4.0]:
        scalar_multi[f"Sigma0={S0}"] = finite_difference_scalar(S0, sigma, T, eps_values)

    # ------------------------------------------------------------------ matrix
    rng = np.random.default_rng(0)
    d = 3
    A = rng.normal(size=(d, d))
    C = symmetrize(A @ A.T) + d * np.eye(d)    # guaranteed SPD

    B = rng.normal(size=(d, d))
    sigma_mat = symmetrize(B @ B.T) + d * np.eye(d)

    # Test multiple perturbation directions H
    matrix_results = {}
    H_directions = {
        "identity": np.eye(d),
        "random_sym": symmetrize(rng.normal(size=(d, d))),
        "rank1": np.outer(rng.normal(size=d), rng.normal(size=d)),
    }
    # Symmetrize H_directions
    H_directions = {k: symmetrize(v) for k, v in H_directions.items()}

    for h_name, H in H_directions.items():
        res = finite_difference_directional_matrix(C, sigma_mat, T, H, eps_values)
        matrix_results[h_name] = res
        _plot_fd_errors(
            res,
            title=f"Exp 7 – matrix FD error (H = {h_name})",
            save_path=os.path.join(save_dir, f"exp7_matrix_fd_{h_name}.png"),
        )

    # ---- RESULTS summary ----
    results_md = os.path.join(save_dir, "RESULTS_exp7.md")
    with open(results_md, "w") as fh:
        fh.write("# Experiment 7 Results – Sensitivity Derivative Verification\n\n")
        fh.write("## Scalar benchmark\n\n")
        fh.write(f"Analytical dG*/dSigma_0 = {scalar_fd['analytical_deriv']:.6f}\n\n")
        fh.write("| eps | FD deriv | Abs error |\n|---|---|---|\n")
        for eps, fd, err in zip(scalar_fd["eps_values"], scalar_fd["fd_deriv"], scalar_fd["abs_errors"]):
            fh.write(f"| {eps:.1e} | {fd:.8f} | {err:.2e} |\n")

        fh.write("\n## Matrix benchmark\n\n")
        for h_name, res in matrix_results.items():
            fh.write(f"### H = {h_name}\n\n")
            fh.write(f"Analytical = {res['analytical_deriv']:.6f}\n\n")
            fh.write("| eps | FD deriv | Abs error |\n|---|---|---|\n")
            for eps, fd, err, ok in zip(
                res["eps_values"], res["fd_deriv"], res["abs_errors"], res["spd_ok"]
            ):
                fh.write(f"| {eps:.1e} | {fd:.8f} | {err:.2e} |\n")

    results = {
        "scalar": {
            "fd_result": scalar_fd,
            "multi_Sigma0": scalar_multi,
        },
        "matrix": {
            "C": C,
            "sigma_mat": sigma_mat,
            "M0_star": matrix_M0_star(C, sigma_mat),
            "H_results": matrix_results,
        },
    }
    return results
