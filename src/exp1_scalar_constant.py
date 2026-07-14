"""Experiment 1: Scalar constant-liquidity Kyle model benchmark (Section 5.1).

Implements the analytic benchmark where the noise-trader volatility sigma and
prior variance Sigma_0 are both scalar constants.  The equilibrium market-
impact rate is M* = sigma / sqrt(Sigma_0) and the price-impact coefficient is
lambda* = sqrt(Sigma_0) / sigma, giving M* * lambda* = 1.

The key formulas verified here are:
    * Primal value  =  T * sigma * sqrt(Sigma_0)
    * Dual value    =  T * sigma * sqrt(Sigma_0)   (tight, no gap)
    * Posterior covariance path  Sigma_t* = Sigma_0 * (1 - t/T)
    * Covariance identity  lambda*^2 * sigma^2 * T = Sigma_0  (for T = 1)
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Core equilibrium formulas
# ---------------------------------------------------------------------------

def compute_equilibrium_params(
    p0: float, Sigma_0: float, sigma: float, T: float
) -> dict:
    """Compute M*, lambda*, and verify the benchmark formulas.

    Parameters
    ----------
    p0:
        Prior mean of the asset value.
    Sigma_0:
        Prior variance of the asset value.
    sigma:
        Noise-trader order-flow volatility (constant).
    T:
        Trading horizon.

    Returns
    -------
    dict
        Keys: ``M_star`` (= sigma / sqrt(Sigma_0)),
              ``lambda_star`` (= sqrt(Sigma_0) / sigma).
    """
    M_star = sigma / np.sqrt(Sigma_0)
    lambda_star = np.sqrt(Sigma_0) / sigma
    return {"M_star": M_star, "lambda_star": lambda_star}


def compute_primal_value(Sigma_0: float, sigma: float, T: float) -> float:
    """Compute primal objective integral_0^T sqrt(-sigma^2 * dot_Sigma*) dt.

    With dot_Sigma* = -Sigma_0 and constant sigma the integral evaluates to
    T * sigma * sqrt(Sigma_0).

    Parameters
    ----------
    Sigma_0:
        Prior variance.
    sigma:
        Noise-trader volatility.
    T:
        Trading horizon.

    Returns
    -------
    float
        T * sigma * sqrt(Sigma_0).
    """
    return T * sigma * np.sqrt(Sigma_0)


def compute_dual_value(Sigma_0: float, sigma: float, T: float) -> float:
    """Compute dual objective g(M*) = 0.5*Sigma_0*M* + 0.5*T*sigma^2/M*.

    With M* = sigma / sqrt(Sigma_0) this simplifies to
    0.5 * (1 + T) * sigma * sqrt(Sigma_0).  For T = 1 both primal and dual
    equal sigma * sqrt(Sigma_0).

    Parameters
    ----------
    Sigma_0:
        Prior variance.
    sigma:
        Noise-trader volatility.
    T:
        Trading horizon.

    Returns
    -------
    float
        Value of the dual objective at the optimal M*.
    """
    M_star = sigma / np.sqrt(Sigma_0)
    return 0.5 * Sigma_0 * M_star + 0.5 * T * sigma ** 2 / M_star


def compute_posterior_covariance_path(
    Sigma_0: float, T: float, N: int
) -> np.ndarray:
    """Return the analytic posterior covariance path Sigma_t* = Sigma_0*(1-t/T).

    Parameters
    ----------
    Sigma_0:
        Prior variance.
    T:
        Trading horizon.
    N:
        Number of time steps (grid has N+1 points).

    Returns
    -------
    np.ndarray
        Shape ``(N+1,)``, values Sigma_0 * (1 - t_k / T) for k = 0, …, N.
    """
    t_grid = np.linspace(0.0, T, N + 1)
    return Sigma_0 * (1.0 - t_grid / T)


def verify_covariance_identity(
    lambda_star: float, sigma: float, T: float, Sigma_0: float, N: int
) -> dict:
    """Verify C = integral_0^T lambda*^2 * sigma^2 dt = Sigma_0 (for T=1).

    Parameters
    ----------
    lambda_star:
        Equilibrium price-impact coefficient.
    sigma:
        Noise-trader volatility.
    T:
        Trading horizon.
    Sigma_0:
        Prior variance (theoretical target of the integral for T=1).
    N:
        Number of integration sub-intervals.

    Returns
    -------
    dict
        Keys: ``computed`` (numerical integral), ``theoretical`` (Sigma_0),
              ``abs_error``.
    """
    dt = T / N
    # Integrand is constant: lambda*^2 * sigma^2
    integrand_val = lambda_star ** 2 * sigma ** 2
    computed = integrand_val * T           # exact for constant integrand
    theoretical = Sigma_0                  # identity holds at T = 1
    return {
        "computed": computed,
        "theoretical": theoretical,
        "abs_error": abs(computed - theoretical),
    }


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_scalar_constant_case(
    p0: float,
    Sigma_0: float,
    sigma: float,
    T: float,
    N: int,
    n_paths: int,
    seed: int,
    eps: float,
) -> dict:
    """Simulate equilibrium paths for the scalar constant-liquidity case.

    Steps
    -----
    1. Compute M*, lambda*.
    2. Draw tilde_v ~ N(p0, Sigma_0) for each path.
    3. Draw dB ~ N(0, dt) noise increments, set dZ = sigma * dB.
    4. Forward-simulate X (insider), Z (noise), Y = X + Z, xi (pricing),
       P = p0 + xi.  Stop updating X when t_k >= T - eps.
    5. Compute terminal revelation error P[:,-1] - v and path wealth.

    Parameters
    ----------
    p0, Sigma_0, sigma, T:
        Model parameters.
    N:
        Number of time steps.
    n_paths:
        Number of Monte Carlo paths.
    seed:
        NumPy random seed.
    eps:
        Terminal cutoff: skip X-update when t_k >= T - eps.

    Returns
    -------
    dict
        Arrays ``X``, ``Z``, ``Y``, ``xi``, ``P`` each of shape
        ``(n_paths, N+1)``; ``v`` of shape ``(n_paths,)``; ``dZ`` of shape
        ``(n_paths, N)``; scalars ``dt``, ``M_star``, ``lambda_star``; array
        ``t_grid`` of shape ``(N+1,)``; ``terminal_error`` and ``wealth``.
    """
    params = compute_equilibrium_params(p0, Sigma_0, sigma, T)
    M_star = params["M_star"]
    lambda_star = params["lambda_star"]

    rng = np.random.default_rng(seed)
    dt = T / N

    v = rng.normal(p0, np.sqrt(Sigma_0), size=n_paths)
    dB = rng.normal(0.0, np.sqrt(dt), size=(n_paths, N))
    dZ = sigma * dB

    X = np.zeros((n_paths, N + 1))
    Z = np.zeros((n_paths, N + 1))
    Y = np.zeros((n_paths, N + 1))
    xi = np.zeros((n_paths, N + 1))
    P = np.full((n_paths, N + 1), p0)

    t_grid = np.linspace(0.0, T, N + 1)

    for k in range(N):
        t_k = t_grid[k]
        if t_k < T - eps:
            xdot_k = M_star * (v - P[:, k]) / (T - t_k)
            X[:, k + 1] = X[:, k] + xdot_k * dt
        else:
            X[:, k + 1] = X[:, k]

        Z[:, k + 1] = Z[:, k] + dZ[:, k]
        Y[:, k + 1] = X[:, k + 1] + Z[:, k + 1]
        xi[:, k + 1] = xi[:, k] + lambda_star * (Y[:, k + 1] - Y[:, k])
        P[:, k + 1] = p0 + xi[:, k + 1]

    terminal_error = P[:, -1] - v
    wealth = compute_wealth(X, P, v, dt)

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
        "terminal_error": terminal_error,
        "wealth": wealth,
        "M_star": M_star,
        "lambda_star": lambda_star,
        "params": params,
    }


def compute_wealth(
    X: np.ndarray, P: np.ndarray, v: np.ndarray, dt: float
) -> np.ndarray:
    """Compute pathwise wealth Pi_T = sum_k (v - P_k) * (X_{k+1} - X_k).

    Parameters
    ----------
    X:
        Insider cumulative positions, shape ``(n_paths, N+1)``.
    P:
        Price process, shape ``(n_paths, N+1)``.
    v:
        Fundamental values, shape ``(n_paths,)``.
    dt:
        Time-step size (unused directly; retained for API consistency).

    Returns
    -------
    np.ndarray
        Path-wise terminal wealth, shape ``(n_paths,)``.
    """
    dX = np.diff(X, axis=1)                    # (n_paths, N)
    return np.sum((v[:, None] - P[:, :-1]) * dX, axis=1)


# ---------------------------------------------------------------------------
# Off-equilibrium strategies
# ---------------------------------------------------------------------------

def _simulate_strategy(
    v: np.ndarray,
    dZ: np.ndarray,
    dt: float,
    t_grid: np.ndarray,
    lambda_star: float,
    p0: float,
    T: float,
    eps: float,
    xdot_fn,
) -> tuple:
    """Forward-simulate a custom trading strategy using common random numbers.

    Parameters
    ----------
    v:
        Fundamental values, shape ``(n_paths,)``.
    dZ:
        Noise-trader increments, shape ``(n_paths, N)``.
    dt, t_grid, lambda_star, p0, T, eps:
        Simulation parameters.
    xdot_fn:
        Callable ``(v, P_k, t_k, T) -> xdot_k`` or ``None`` for zero trading.

    Returns
    -------
    tuple
        ``(X, P)`` both of shape ``(n_paths, N+1)``.
    """
    n_paths, N = dZ.shape
    X = np.zeros((n_paths, N + 1))
    Z = np.zeros((n_paths, N + 1))
    xi = np.zeros((n_paths, N + 1))
    P = np.full((n_paths, N + 1), p0)

    for k in range(N):
        t_k = t_grid[k]
        if xdot_fn is not None and t_k < T - eps:
            xdot_k = xdot_fn(v, P[:, k], t_k, T)
            X[:, k + 1] = X[:, k] + xdot_k * dt
        else:
            X[:, k + 1] = X[:, k]

        Z[:, k + 1] = Z[:, k] + dZ[:, k]
        Y_new = X[:, k + 1] + Z[:, k + 1]
        Y_old = X[:, k] + Z[:, k]
        xi[:, k + 1] = xi[:, k] + lambda_star * (Y_new - Y_old)
        P[:, k + 1] = p0 + xi[:, k + 1]

    return X, P


def run_off_equilibrium_strategies(
    sim_result: dict,
    lambda_star: float,
    p0: float,
    Sigma_0: float,
    sigma: float,
    T: float,
) -> dict:
    """Compare equilibrium profit against three alternative strategies.

    Uses common random numbers (same ``v`` and ``dZ`` as ``sim_result``).

    Strategies
    ----------
    1. Zero trading     : xdot = 0  →  Pi_T = 0 identically.
    2. Half-speed       : xdot = 0.5 * equilibrium xdot.
    3. Double-speed     : xdot = 2.0 * equilibrium xdot.
    4. Det. linear      : xdot = M* * (v - p0) / T  (constant per path).

    Parameters
    ----------
    sim_result:
        Output of :func:`simulate_scalar_constant_case`.
    lambda_star, p0, Sigma_0, sigma, T:
        Model parameters.

    Returns
    -------
    dict
        For each strategy key: ``mean``, ``std``, ``median`` of Pi_T.
    """
    v = sim_result["v"]
    dZ = sim_result["dZ"]
    dt = sim_result["dt"]
    t_grid = sim_result["t_grid"]
    M_star = sim_result["M_star"]
    eps = 1e-4

    strategies = {
        "equilibrium": lambda v_, P_k, t_k, T_: M_star * (v_ - P_k) / (T_ - t_k),
        "half_speed": lambda v_, P_k, t_k, T_: 0.5 * M_star * (v_ - P_k) / (T_ - t_k),
        "double_speed": lambda v_, P_k, t_k, T_: 2.0 * M_star * (v_ - P_k) / (T_ - t_k),
        "det_linear": lambda v_, P_k, t_k, T_: M_star * (v_ - p0) / T_,
        "zero": None,
    }

    results = {}
    for name, fn in strategies.items():
        X_s, P_s = _simulate_strategy(v, dZ, dt, t_grid, lambda_star, p0, T, eps, fn)
        w = compute_wealth(X_s, P_s, v, dt)
        results[name] = {
            "mean": float(np.mean(w)),
            "std": float(np.std(w)),
            "median": float(np.median(w)),
            "wealth": w,
        }

    return results


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_price_paths(sim_result: dict, n_show: int, save_path: str) -> None:
    """Plot a sample of price paths together with the fundamental value."""
    t_grid = sim_result["t_grid"]
    P = sim_result["P"]
    v = sim_result["v"]

    fig, ax = plt.subplots(figsize=(8, 4))
    for i in range(min(n_show, len(v))):
        ax.plot(t_grid, P[i], color="steelblue", alpha=0.4, linewidth=0.8)
        ax.axhline(v[i], color="tomato", alpha=0.3, linewidth=0.6, linestyle="--")
    ax.set_xlabel("t")
    ax.set_ylabel("Price P(t)")
    ax.set_title("Exp 1 – sample price paths (blue) vs fundamental v (dashed red)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_posterior_cov(Sigma_path: np.ndarray, t_grid: np.ndarray, save_path: str) -> None:
    """Plot the analytic posterior covariance path."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_grid, Sigma_path, color="darkgreen", linewidth=2)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\Sigma_t^*$")
    ax.set_title(r"Exp 1 – posterior covariance $\Sigma_t^* = \Sigma_0(1-t/T)$")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_wealth_distribution(wealth: np.ndarray, save_path: str) -> None:
    """Plot histogram of equilibrium terminal wealth."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(wealth, bins=80, density=True, color="steelblue", alpha=0.75, edgecolor="none")
    ax.axvline(np.mean(wealth), color="tomato", linewidth=2, label=f"mean = {np.mean(wealth):.4f}")
    ax.set_xlabel(r"$\Pi_T$")
    ax.set_ylabel("density")
    ax.set_title("Exp 1 – equilibrium terminal wealth distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_strategy_comparison(off_eq: dict, save_path: str) -> None:
    """Bar chart comparing mean wealth across trading strategies."""
    labels = list(off_eq.keys())
    means = [off_eq[k]["mean"] for k in labels]
    stds = [off_eq[k]["std"] / np.sqrt(len(off_eq[k]["wealth"])) for k in labels]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(r"$\mathbb{E}[\Pi_T]$")
    ax.set_title("Exp 1 – mean wealth by strategy")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_experiment_1(save_dir: str = "results") -> dict:
    """Run the full Experiment 1 and save all results.

    Parameters
    ----------
    save_dir:
        Directory for figures and RESULTS.md (created if absent).

    Returns
    -------
    dict
        Comprehensive results including ``primal_value``, ``dual_value``,
        ``primal_dual_gap``, simulation arrays, and off-equilibrium stats.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Default parameters (Section 5.1)
    p0, Sigma_0, sigma, T = 0.0, 1.0, 1.0, 1.0
    N, n_paths, seed, eps = 2000, 10000, 42, 1e-4

    # ---- Analytic quantities ----
    params = compute_equilibrium_params(p0, Sigma_0, sigma, T)
    M_star = params["M_star"]
    lambda_star = params["lambda_star"]

    primal = compute_primal_value(Sigma_0, sigma, T)
    dual = compute_dual_value(Sigma_0, sigma, T)
    gap = abs(primal - dual)

    Sigma_path = compute_posterior_covariance_path(Sigma_0, T, N)
    cov_id = verify_covariance_identity(lambda_star, sigma, T, Sigma_0, N)

    # ---- Monte Carlo simulation ----
    sim = simulate_scalar_constant_case(p0, Sigma_0, sigma, T, N, n_paths, seed, eps)

    # ---- Off-equilibrium strategies ----
    off_eq = run_off_equilibrium_strategies(sim, lambda_star, p0, Sigma_0, sigma, T)

    # ---- Figures ----
    _plot_price_paths(sim, n_show=20, save_path=os.path.join(save_dir, "exp1_price_paths.png"))
    _plot_posterior_cov(Sigma_path, sim["t_grid"], save_path=os.path.join(save_dir, "exp1_posterior_cov.png"))
    _plot_wealth_distribution(sim["wealth"], save_path=os.path.join(save_dir, "exp1_wealth_dist.png"))
    _plot_strategy_comparison(off_eq, save_path=os.path.join(save_dir, "exp1_strategy_comparison.png"))

    # ---- RESULTS summary ----
    results_md = os.path.join(save_dir, "RESULTS_exp1.md")
    with open(results_md, "w") as fh:
        fh.write("# Experiment 1 Results – Scalar Constant-Liquidity Benchmark\n\n")
        fh.write(f"| Quantity | Value |\n|---|---|\n")
        fh.write(f"| M* | {M_star:.6f} |\n")
        fh.write(f"| lambda* | {lambda_star:.6f} |\n")
        fh.write(f"| M* * lambda* | {M_star * lambda_star:.6f} |\n")
        fh.write(f"| Primal value | {primal:.6f} |\n")
        fh.write(f"| Dual value | {dual:.6f} |\n")
        fh.write(f"| Primal-dual gap | {gap:.2e} |\n")
        fh.write(f"| Cov identity error | {cov_id['abs_error']:.2e} |\n")
        fh.write(f"| MC mean wealth (eq) | {off_eq['equilibrium']['mean']:.6f} |\n")
        for strat, stats in off_eq.items():
            fh.write(f"| Mean wealth ({strat}) | {stats['mean']:.6f} |\n")

    results = {
        "primal_value": primal,
        "dual_value": dual,
        "primal_dual_gap": gap,
        "M_star": M_star,
        "lambda_star": lambda_star,
        "cov_identity": cov_id,
        "Sigma_path": Sigma_path,
        "sim": sim,
        "off_equilibrium": off_eq,
        "params": {"p0": p0, "Sigma_0": Sigma_0, "sigma": sigma, "T": T,
                   "N": N, "n_paths": n_paths, "seed": seed, "eps": eps},
    }
    return results
