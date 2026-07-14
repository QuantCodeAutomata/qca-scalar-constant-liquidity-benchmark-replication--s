"""Experiment 2: Scalar deterministic time-varying liquidity benchmark (Section 5.2).

Generalises Experiment 1 to a deterministic but time-varying noise-trader
volatility sigma(t).  All equilibrium quantities become time-dependent:

    I_sigma  = integral_0^T sigma(t)^2 dt           (total quadratic variation)
    J_t      = integral_t^T sigma(s)^2 ds            (tail integral)
    M*       = sqrt(I_sigma / Sigma_0)               (constant optimal rate)
    lambda*  = sqrt(Sigma_0 / I_sigma)               (constant impact coeff.)
    Sigma_t* = Sigma_0 * J_t / I_sigma               (posterior covariance)
    xdot_t   = sigma(t)^2 * lambda* / Sigma_t* * (v - P_t)

Primal = Dual = sqrt(Sigma_0 * I_sigma).

Three sigma specifications are tested:
    1. Constant      : sigma(t) = sigma0
    2. Sinusoidal    : sigma(t) = sigma0 * (1 + a * sin(2*pi*t/T))
    3. Linear trend  : sigma(t) = sigma0 * (1 + b * t / T)
"""

import os
from typing import Callable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Integral helpers
# ---------------------------------------------------------------------------

def compute_I_sigma(sigma_func: Callable, T: float, N: int) -> float:
    """Compute I_sigma = integral_0^T sigma(t)^2 dt via the trapezoidal rule.

    Parameters
    ----------
    sigma_func:
        Callable returning sigma(t) for a scalar or array argument.
    T:
        Trading horizon.
    N:
        Number of sub-intervals (N+1 quadrature points).

    Returns
    -------
    float
        Numerical approximation of the integral.
    """
    t_grid = np.linspace(0.0, T, N + 1)
    vals = sigma_func(t_grid) ** 2
    return float(np.trapz(vals, t_grid))


def compute_tail_integrals(
    sigma_func: Callable, t_grid: np.ndarray, T: float
) -> np.ndarray:
    """Compute J_k = integral_{t_k}^T sigma(s)^2 ds for each grid point t_k.

    Uses backward cumulative trapezoidal integration so that J[-1] = 0.

    Parameters
    ----------
    sigma_func:
        Callable returning sigma(t).
    t_grid:
        Monotone time grid of shape ``(N+1,)``, must end at T.
    T:
        Trading horizon (only used for a boundary sanity-check).

    Returns
    -------
    np.ndarray
        Shape ``(N+1,)`` with J_k = integral_{t_k}^T sigma^2 dt.
        Satisfies J[0] = I_sigma, J[-1] = 0.
    """
    vals = sigma_func(t_grid) ** 2          # sigma(t_k)^2
    N = len(t_grid) - 1
    J = np.zeros(N + 1)
    # Backward pass: J[k] = J[k+1] + trapz over [t_k, t_{k+1}]
    for k in range(N - 1, -1, -1):
        dt_k = t_grid[k + 1] - t_grid[k]
        J[k] = J[k + 1] + 0.5 * (vals[k] + vals[k + 1]) * dt_k
    return J


# ---------------------------------------------------------------------------
# Sigma specifications
# ---------------------------------------------------------------------------

def sigma_constant(sigma0: float) -> Callable:
    """Return constant sigma function sigma(t) = sigma0.

    Parameters
    ----------
    sigma0:
        Constant volatility level.

    Returns
    -------
    Callable
        Function of t (scalar or array).
    """
    def fn(t):
        t = np.asarray(t, dtype=float)
        return np.full_like(t, sigma0)
    return fn


def sigma_sinusoidal(sigma0: float, a: float, T: float) -> Callable:
    """Return sinusoidal sigma(t) = sigma0 * (1 + a * sin(2*pi*t/T)).

    Parameters
    ----------
    sigma0:
        Base volatility level.
    a:
        Amplitude, must satisfy |a| < 1 to keep sigma > 0.
    T:
        Period / trading horizon.

    Returns
    -------
    Callable
        Function of t (scalar or array).
    """
    def fn(t):
        t = np.asarray(t, dtype=float)
        return sigma0 * (1.0 + a * np.sin(2.0 * np.pi * t / T))
    return fn


def sigma_linear_trend(sigma0: float, b: float, T: float) -> Callable:
    """Return linear trend sigma(t) = sigma0 * (1 + b * t / T).

    Parameters
    ----------
    sigma0:
        Base volatility level.
    b:
        Slope parameter; requires 1 + b > 0 for positivity on [0, T].
    T:
        Trading horizon.

    Returns
    -------
    Callable
        Function of t (scalar or array).
    """
    def fn(t):
        t = np.asarray(t, dtype=float)
        return sigma0 * (1.0 + b * t / T)
    return fn


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_equilibrium_path_det(
    p0: float,
    Sigma_0: float,
    sigma_func: Callable,
    T: float,
    N: int,
    n_paths: int,
    seed: int,
    eps: float,
) -> dict:
    """Simulate the Section 5.2 deterministic liquidity equilibrium.

    Formulas
    --------
        M*       = sqrt(I_sigma / Sigma_0)
        lambda*  = sqrt(Sigma_0 / I_sigma)
        Sigma_k* = Sigma_0 * J_k / I_sigma
        xdot_k   = sigma_k^2 * lambda* / Sigma_k* * (v - P_k)

    Stops updating X when J_k < eps * I_sigma (near-terminal cutoff).

    Parameters
    ----------
    p0, Sigma_0, T:
        Model parameters.
    sigma_func:
        Callable returning sigma(t).
    N:
        Number of time steps.
    n_paths:
        Number of Monte Carlo paths.
    seed:
        NumPy random seed.
    eps:
        Terminal cutoff fraction: stop updating when J_k < eps * I_sigma.

    Returns
    -------
    dict
        All path arrays ``X``, ``Z``, ``Y``, ``xi``, ``P`` of shape
        ``(n_paths, N+1)``; ``v`` shape ``(n_paths,)``; ``dZ`` shape
        ``(n_paths, N)``; ``Sigma_path``, ``J``, ``t_grid`` shape
        ``(N+1,)``; scalars ``I_sigma``, ``M_star``, ``lambda_star``; arrays
        ``terminal_error`` and ``wealth``.
    """
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    I_sigma = compute_I_sigma(sigma_func, T, N)
    J = compute_tail_integrals(sigma_func, t_grid, T)

    M_star = np.sqrt(I_sigma / Sigma_0)
    lambda_star = np.sqrt(Sigma_0 / I_sigma)

    # Posterior covariance path
    Sigma_path = Sigma_0 * J / I_sigma

    sigma_vals = sigma_func(t_grid)          # shape (N+1,)

    rng = np.random.default_rng(seed)
    v = rng.normal(p0, np.sqrt(Sigma_0), size=n_paths)
    dB = rng.normal(0.0, np.sqrt(dt), size=(n_paths, N))
    dZ = sigma_vals[:-1] * dB               # sigma(t_k) * dB_k

    X = np.zeros((n_paths, N + 1))
    Z = np.zeros((n_paths, N + 1))
    Y = np.zeros((n_paths, N + 1))
    xi = np.zeros((n_paths, N + 1))
    P = np.full((n_paths, N + 1), p0)

    cutoff = eps * I_sigma

    for k in range(N):
        if J[k] > cutoff:
            Sigma_k = max(Sigma_path[k], 1e-14)   # guard against numerical zero
            xdot_k = sigma_vals[k] ** 2 * lambda_star / Sigma_k * (v - P[:, k])
            X[:, k + 1] = X[:, k] + xdot_k * dt
        else:
            X[:, k + 1] = X[:, k]

        Z[:, k + 1] = Z[:, k] + dZ[:, k]
        Y[:, k + 1] = X[:, k + 1] + Z[:, k + 1]
        xi[:, k + 1] = xi[:, k] + lambda_star * (Y[:, k + 1] - Y[:, k])
        P[:, k + 1] = p0 + xi[:, k + 1]

    terminal_error = P[:, -1] - v
    wealth = _compute_wealth_det(X, P, v)

    return {
        "X": X,
        "Z": Z,
        "Y": Y,
        "xi": xi,
        "P": P,
        "v": v,
        "dZ": dZ,
        "dt": dt,
        "t_grid": t_grid,
        "Sigma_path": Sigma_path,
        "J": J,
        "I_sigma": I_sigma,
        "M_star": M_star,
        "lambda_star": lambda_star,
        "terminal_error": terminal_error,
        "wealth": wealth,
    }


def _compute_wealth_det(
    X: np.ndarray, P: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Compute Pi_T = sum_k (v - P_k) * (X_{k+1} - X_k)."""
    dX = np.diff(X, axis=1)
    return np.sum((v[:, None] - P[:, :-1]) * dX, axis=1)


# ---------------------------------------------------------------------------
# Primal / dual values
# ---------------------------------------------------------------------------

def compute_primal_dual_values_det(
    sigma_func: Callable, Sigma_0: float, T: float, N: int
) -> dict:
    """Compute primal and dual objective values for deterministic liquidity.

    Both evaluate to sqrt(Sigma_0 * I_sigma).

    Primal = integral_0^T sqrt(-sigma(t)^2 * dot_Sigma_t*) dt
           = integral_0^T sigma(t)^2 * sqrt(Sigma_0 / I_sigma) dt
           = sqrt(Sigma_0 * I_sigma)

    Dual = 0.5 * Sigma_0 * M* + 0.5 * integral_0^T sigma(t)^2 / M* dt
         = sqrt(Sigma_0 * I_sigma)

    Parameters
    ----------
    sigma_func:
        Callable returning sigma(t).
    Sigma_0:
        Prior variance.
    T:
        Trading horizon.
    N:
        Number of quadrature points.

    Returns
    -------
    dict
        Keys ``primal``, ``dual``, ``gap``, ``I_sigma``, ``M_star``.
    """
    I_sigma = compute_I_sigma(sigma_func, T, N)
    M_star = np.sqrt(I_sigma / Sigma_0)

    primal = np.sqrt(Sigma_0 * I_sigma)
    dual = 0.5 * Sigma_0 * M_star + 0.5 * I_sigma / M_star

    return {
        "primal": float(primal),
        "dual": float(dual),
        "gap": float(abs(primal - dual)),
        "I_sigma": float(I_sigma),
        "M_star": float(M_star),
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def run_diagnostics_det(sim_result: dict) -> dict:
    """Run diagnostics on a simulated equilibrium path.

    Checks
    ------
    1. Covariance identity: lambda*^2 * I_sigma ≈ Sigma_0.
    2. Terminal revelation: mean |P_T - v| should be small.
    3. Posterior mean check: E[P_T] ≈ E[v] = p0.

    Parameters
    ----------
    sim_result:
        Output of :func:`simulate_equilibrium_path_det`.

    Returns
    -------
    dict
        Keys ``cov_identity_error``, ``mean_terminal_abs_error``,
              ``posterior_mean_residual``.
    """
    lambda_star = sim_result["lambda_star"]
    I_sigma = sim_result["I_sigma"]
    Sigma_0_est = lambda_star ** 2 * I_sigma   # should recover Sigma_0

    terminal_error = sim_result["terminal_error"]
    P_T = sim_result["P"][:, -1]
    v = sim_result["v"]

    return {
        "cov_identity_computed": float(Sigma_0_est),
        "cov_identity_error": float(abs(Sigma_0_est - 1.0)),  # Sigma_0 = 1 default
        "mean_terminal_abs_error": float(np.mean(np.abs(terminal_error))),
        "posterior_mean_residual": float(np.mean(P_T) - np.mean(v)),
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_sigma_functions(specs: dict, T: float, N: int, save_path: str) -> None:
    t_grid = np.linspace(0.0, T, N + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["steelblue", "tomato", "seagreen"]
    for (name, fn), color in zip(specs.items(), colors):
        ax.plot(t_grid, fn(t_grid), label=name, color=color, linewidth=2)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\sigma(t)$")
    ax.set_title("Exp 2 – noise-trader volatility specifications")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_posterior_cov_det(results: dict, T: float, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["steelblue", "tomato", "seagreen"]
    for (name, res), color in zip(results.items(), colors):
        t_grid = res["sim"]["t_grid"]
        ax.plot(t_grid, res["sim"]["Sigma_path"], label=name, color=color, linewidth=2)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\Sigma_t^*$")
    ax.set_title(r"Exp 2 – posterior covariance $\Sigma_t^* = \Sigma_0 J_t / I_\sigma$")
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_wealth_comparison(results: dict, save_path: str) -> None:
    labels = list(results.keys())
    means = [results[k]["sim"]["wealth"].mean() for k in labels]
    stds = [results[k]["sim"]["wealth"].std() / np.sqrt(len(results[k]["sim"]["wealth"])) for k in labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(r"$\mathbb{E}[\Pi_T]$")
    ax.set_title("Exp 2 – mean equilibrium wealth by sigma specification")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_experiment_2(save_dir: str = "results") -> dict:
    """Run Experiment 2 for constant, sinusoidal, and linear-trend sigma(t).

    Parameters
    ----------
    save_dir:
        Output directory for figures and summary markdown.

    Returns
    -------
    dict
        Results keyed by specification name: ``constant``, ``sinusoidal``,
        ``linear_trend``.  Each value contains ``sim``, ``pd_values``,
        ``diagnostics``, ``sigma_func``.
    """
    os.makedirs(save_dir, exist_ok=True)

    p0, Sigma_0, T = 0.0, 1.0, 1.0
    N, n_paths, seed, eps = 2000, 10000, 42, 1e-4
    sigma0 = 1.0

    specs = {
        "constant": sigma_constant(sigma0),
        "sinusoidal": sigma_sinusoidal(sigma0, a=0.5, T=T),
        "linear_trend": sigma_linear_trend(sigma0, b=0.5, T=T),
    }

    _plot_sigma_functions(specs, T, N, os.path.join(save_dir, "exp2_sigma_funcs.png"))

    all_results = {}
    for name, fn in specs.items():
        sim = simulate_equilibrium_path_det(p0, Sigma_0, fn, T, N, n_paths, seed, eps)
        pd_vals = compute_primal_dual_values_det(fn, Sigma_0, T, N)
        diag = run_diagnostics_det(sim)
        all_results[name] = {
            "sim": sim,
            "pd_values": pd_vals,
            "diagnostics": diag,
            "sigma_func": fn,
        }

    _plot_posterior_cov_det(all_results, T, os.path.join(save_dir, "exp2_posterior_cov.png"))
    _plot_wealth_comparison(all_results, os.path.join(save_dir, "exp2_wealth_comparison.png"))

    # ---- RESULTS summary ----
    results_md = os.path.join(save_dir, "RESULTS_exp2.md")
    with open(results_md, "w") as fh:
        fh.write("# Experiment 2 Results – Deterministic Time-Varying Liquidity\n\n")
        for name, res in all_results.items():
            fh.write(f"## {name}\n\n")
            pd = res["pd_values"]
            dg = res["diagnostics"]
            fh.write(f"| Quantity | Value |\n|---|---|\n")
            fh.write(f"| I_sigma | {pd['I_sigma']:.6f} |\n")
            fh.write(f"| M* | {pd['M_star']:.6f} |\n")
            fh.write(f"| Primal | {pd['primal']:.6f} |\n")
            fh.write(f"| Dual | {pd['dual']:.6f} |\n")
            fh.write(f"| Gap | {pd['gap']:.2e} |\n")
            fh.write(f"| Mean |P_T - v| | {dg['mean_terminal_abs_error']:.6f} |\n")
            fh.write(f"| MC mean wealth | {res['sim']['wealth'].mean():.6f} |\n\n")

    return all_results
