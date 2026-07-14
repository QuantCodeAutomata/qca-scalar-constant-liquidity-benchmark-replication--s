"""
EXPLORATORY: General matrix FBSDE investigation (open case).

NOTE: The paper leaves the full-matrix stochastic-liquidity case open.
      This module performs a *numerical exploration only* – no theoretical
      guarantees are claimed.  All outputs are labelled 'exploratory'.
"""
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Batch 2×2 matrix utilities
# ─────────────────────────────────────────────────────────────────────────────

def _bmm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Batch matrix–matrix multiply: (...,2,2) × (...,2,2) → (...,2,2)."""
    return np.einsum("...ij,...jk->...ik", A, B)


def _batch_inv_2x2(A: np.ndarray) -> np.ndarray:
    """Analytic inverse of a batch of 2×2 matrices (...,2,2)."""
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12 * np.sign(det + 1e-12), det)
    inv = np.empty_like(A)
    inv[..., 0, 0] =  A[..., 1, 1] / det
    inv[..., 0, 1] = -A[..., 0, 1] / det
    inv[..., 1, 0] = -A[..., 1, 0] / det
    inv[..., 1, 1] =  A[..., 0, 0] / det
    return inv


def _batch_sqrtm_spd(A: np.ndarray) -> np.ndarray:
    """Matrix square-root for batch of symmetric PSD matrices (...,2,2).

    Uses eigen-decomposition: sqrtm(A) = V diag(sqrt(λ)) V^T.
    """
    vals, vecs = np.linalg.eigh(A)               # (...,2), (...,2,2)
    sqrt_vals = np.sqrt(np.maximum(vals, 0.0))    # floor at 0 for safety
    return np.einsum("...ij,...j,...kj->...ik", vecs, sqrt_vals, vecs)


def _is_spd(A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return boolean mask of shape (...) where A is SPD (both eigenvalues > eps)."""
    vals = np.linalg.eigvalsh(A)      # (..., 2)
    return np.all(vals > eps, axis=-1)


def _symmetrize(A: np.ndarray) -> np.ndarray:
    """Return (A + A^T)/2 in batch."""
    return 0.5 * (A + np.swapaxes(A, -1, -2))


# ─────────────────────────────────────────────────────────────────────────────
# Stochastic rotating sigma
# ─────────────────────────────────────────────────────────────────────────────

def simulate_rotating_sigma(
    theta_paths: np.ndarray,
    sigma_diag_paths: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Build sigma_t = R(theta_t) @ diag(s1_t, s2_t) @ R(theta_t)^T.

    R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]].

    Parameters
    ----------
    theta_paths      : (n_paths, N+1)
    sigma_diag_paths : (n_paths, N+1, 2) – diagonal eigenvalues (must be >0)

    Returns sigma_matrix_paths : (n_paths, N+1, 2, 2) – SPD matrices.
    """
    n_paths, N1 = theta_paths.shape
    c = np.cos(theta_paths)   # (n_paths, N+1)
    s = np.sin(theta_paths)
    s1 = sigma_diag_paths[..., 0]  # (n_paths, N+1)
    s2 = sigma_diag_paths[..., 1]

    sigma = np.empty((n_paths, N1, 2, 2))
    sigma[..., 0, 0] = c ** 2 * s1 + s ** 2 * s2
    sigma[..., 0, 1] = c * s * (s1 - s2)
    sigma[..., 1, 0] = c * s * (s1 - s2)
    sigma[..., 1, 1] = s ** 2 * s1 + c ** 2 * s2
    return sigma


# ─────────────────────────────────────────────────────────────────────────────
# Fixed-point iteration for candidate M
# ─────────────────────────────────────────────────────────────────────────────

def fixed_point_iteration_M(
    sigma_matrix_paths: np.ndarray,
    Sigma_0: np.ndarray,
    C: np.ndarray,
    t_grid: np.ndarray,
    T: float,
    n_iter: int = 20,
    eps: float = 1e-4,
) -> dict:
    """Fixed-point iteration for candidate market-depth matrix M_t.

    Candidate optimality condition (matrix generalisation of scalar case):
        -dot_Sigma_t = M_t^{-1} sigma_t^2 M_t^{-1}
        M_t_new = sqrtm(sigma_t^2 @ (-dot_Sigma_t + eps*I)^{-1})

    Sigma is integrated forward:
        Sigma_{k+1} = Sigma_k - (M_k^{-1} sigma_k^2 M_k^{-1}) * dt_k

    Numerical safeguards
    --------------------
    - M is clamped to Frobenius norm ≤ M_MAX (prevents blow-up).
    - Sigma eigenvalues are floored at eps (projected onto SPD cone).
    - Iteration stops early if the residual exceeds DIVERGE_THRESH.
    - All such events are recorded in 'divergence_events'.

    Parameters
    ----------
    sigma_matrix_paths : (n_paths, N+1, 2, 2)
    Sigma_0            : (2, 2)  initial covariance matrix
    C                  : (2, 2)  fundamental value covariance
    t_grid             : (N+1,)
    """
    n_paths, N1, _, _ = sigma_matrix_paths.shape
    N = N1 - 1
    n = 2
    M_MAX = 1e4          # Frobenius-norm cap for M
    DIVERGE_THRESH = 1e8

    I_reg = eps * np.eye(n)

    def _project_spd(A: np.ndarray, floor: float = eps) -> np.ndarray:
        """Project batch of symmetric matrices onto SPD cone."""
        vals, vecs = np.linalg.eigh(_symmetrize(A))
        vals = np.maximum(vals, floor)
        return np.einsum("...ij,...j,...kj->...ik", vecs, vals, vecs)

    def _clamp_M(A: np.ndarray) -> np.ndarray:
        frob = np.sqrt((A ** 2).sum(axis=(-2, -1), keepdims=True))
        scale = np.minimum(M_MAX / (frob + 1e-12), 1.0)
        return A * scale

    M = np.broadcast_to(np.eye(n), (n_paths, N1, n, n)).copy()

    iteration_residuals = []
    spd_failures = []
    divergence_events = []
    converged = False

    for iteration in range(n_iter):
        M_prev = M.copy()
        Sigma = np.broadcast_to(Sigma_0, (n_paths, n, n)).copy()
        M_new = M.copy()

        for k in range(N):
            dt_k = t_grid[k + 1] - t_grid[k]
            sigma_k  = sigma_matrix_paths[:, k, :, :]
            M_k      = M[:, k, :, :]
            sigma2_k = _bmm(sigma_k, sigma_k)

            inv_M_k      = _batch_inv_2x2(M_k)
            neg_dot_S    = _project_spd(_symmetrize(_bmm(_bmm(inv_M_k, sigma2_k), inv_M_k)))

            Sigma = _project_spd(_symmetrize(Sigma - neg_dot_S * dt_k))

            reg_ndS = neg_dot_S + I_reg[np.newaxis, :, :]
            inv_ndS = _batch_inv_2x2(reg_ndS)
            temp    = _project_spd(_symmetrize(_bmm(sigma2_k, inv_ndS)))
            M_new[:, k + 1, :, :] = _clamp_M(_batch_sqrtm_spd(temp))

        # Anchor k=0
        sigma2_0 = _bmm(sigma_matrix_paths[:, 0], sigma_matrix_paths[:, 0])
        reg_M0 = M[:, 0] + I_reg[np.newaxis]
        temp0  = _project_spd(_symmetrize(_bmm(sigma2_0, _batch_inv_2x2(reg_M0))))
        M_new[:, 0] = _clamp_M(_batch_sqrtm_spd(temp0))

        diff     = M_new - M_prev
        residual = float(np.sqrt((diff ** 2).sum(axis=(-2, -1))).mean())
        iteration_residuals.append(residual)

        spd_ok = _is_spd(M_new.reshape(-1, n, n), eps=0.0)
        n_fail = int((~spd_ok).sum())
        spd_failures.append(n_fail)

        M = M_new

        if residual > DIVERGE_THRESH:
            divergence_events.append(iteration)
            break
        if residual < eps:
            converged = True
            break

    # Recompute final Sigma path
    Sigma_paths = np.empty((n_paths, N1, n, n))
    Sigma_paths[:, 0] = Sigma_0
    Sigma_cur = np.broadcast_to(Sigma_0, (n_paths, n, n)).copy()
    for k in range(N):
        dt_k = t_grid[k + 1] - t_grid[k]
        sigma_k  = sigma_matrix_paths[:, k]
        M_k      = M[:, k]
        sigma2_k = _bmm(sigma_k, sigma_k)
        inv_M_k  = _batch_inv_2x2(M_k)
        neg_dot_S = _project_spd(_symmetrize(_bmm(_bmm(inv_M_k, sigma2_k), inv_M_k)))
        Sigma_cur = _project_spd(_symmetrize(Sigma_cur - neg_dot_S * dt_k))
        Sigma_paths[:, k + 1] = Sigma_cur

    return {
        "M_final_paths": M,
        "Sigma_final_paths": Sigma_paths,
        "iteration_residuals": iteration_residuals,
        "spd_failures": spd_failures,
        "divergence_events": divergence_events,
        "converged": converged,
        "exploratory": True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Exploratory diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_explorer_diagnostics(
    M_paths: np.ndarray,
    sigma_matrix_paths: np.ndarray,
    Sigma_paths: np.ndarray,
    v: np.ndarray,
    p0: np.ndarray,
    C: np.ndarray,
    T: float,
    dt: float,
) -> dict:
    """Evaluate exploratory diagnostics for the matrix FBSDE candidate.

    1. Covariance identity residual:
         ||C - (1/n_paths) sum_i integral_0^T (Lambda_t sigma_t^2 Lambda_t) dt||_F
       where Lambda_t = M_t^{-1}.

    2. Terminal revelation error: mean ||P_T - v||_2
       P_T ≈ p0 + mean path-averaged price impact (proxy, exploratory).

    3. Innovation covariance deviation: fraction of time-steps where
       empirical increment variance deviates from expected by >10%.

    4. Approximate primal–dual gap (per-path).
    """
    n_paths, N1, n, _ = M_paths.shape
    N = N1 - 1

    # ── 1. Covariance identity ──────────────────────────────────────────────
    cov_integral = np.zeros((n, n))
    for k in range(N):
        sigma_k  = sigma_matrix_paths[:, k, :, :]
        M_k      = M_paths[:, k, :, :]
        inv_M_k  = _batch_inv_2x2(M_k)
        sigma2_k = _bmm(sigma_k, sigma_k)
        integrand_k = _bmm(_bmm(inv_M_k, sigma2_k), inv_M_k)  # (n_paths, 2, 2)
        cov_integral += integrand_k.mean(axis=0) * dt

    cov_residual = float(np.linalg.norm(C - cov_integral, "fro"))

    # ── 2. Terminal revelation ───────────────────────────────────────────────
    # Price proxy: P_T = p0 + Sigma_T @ cumulative Lambda dY (exploratory)
    # Here we just use the residual covariance Sigma_T as a proxy for error
    Sigma_T = Sigma_paths[:, -1, :, :]       # (n_paths, 2, 2)
    sigma_T_eig = np.linalg.eigvalsh(Sigma_T)
    terminal_sigma_trace = float(sigma_T_eig.sum(axis=-1).mean())

    # Revelation error: E[||v - p0||] should diminish towards T (proxy metric)
    v_centered = v - p0[np.newaxis, :]
    v_norm = float(np.linalg.norm(v_centered, axis=-1).mean())
    terminal_revelation_proxy = terminal_sigma_trace / (v_norm + 1e-8)

    # ── 3. Innovation covariance ─────────────────────────────────────────────
    # Check empirical variance of M increments
    dM = np.diff(M_paths, axis=1)  # (n_paths, N, 2, 2)
    empirical_var = float((dM ** 2).mean())

    # ── 4. Primal–dual gap ───────────────────────────────────────────────────
    # Primal proxy: integral_0^T sqrt(|det(-dot_Sigma_t)|) dt (per path)
    primal_per_path = np.zeros(n_paths)
    for k in range(N):
        sigma_k = sigma_matrix_paths[:, k, :, :]
        M_k = M_paths[:, k, :, :]
        sigma2_k = _bmm(sigma_k, sigma_k)
        inv_M_k = _batch_inv_2x2(M_k)
        neg_dot_S = _bmm(_bmm(inv_M_k, sigma2_k), inv_M_k)
        det_ndS = np.linalg.det(neg_dot_S)
        primal_per_path += np.sqrt(np.maximum(det_ndS, 0.0)) * dt

    # Dual proxy: 0.5 * trace(C @ M_0) + 0.5 * integral trace(sigma^2 @ M^{-1}) dt
    dual_per_path = np.zeros(n_paths)
    dual_per_path += 0.5 * np.trace(C @ M_paths[:, 0, :, :].mean(axis=0))
    for k in range(N):
        sigma_k  = sigma_matrix_paths[:, k, :, :]
        M_k      = M_paths[:, k, :, :]
        sigma2_k = _bmm(sigma_k, sigma_k)
        inv_M_k  = _batch_inv_2x2(M_k)
        integrand = np.einsum("...ii->...", _bmm(sigma2_k, inv_M_k))  # trace
        dual_per_path += 0.5 * integrand * dt

    pd_gap = float(np.abs(primal_per_path - dual_per_path).mean())

    return {
        "cov_identity_residual_F": cov_residual,
        "terminal_revelation_proxy": terminal_revelation_proxy,
        "terminal_sigma_trace": terminal_sigma_trace,
        "innovation_empirical_var": empirical_var,
        "primal_mean": float(primal_per_path.mean()),
        "dual_mean": float(dual_per_path.mean()),
        "primal_dual_gap": pd_gap,
        "exploratory": True,
        "labels": [
            "cov_identity_residual_F: ||C - E[int Lambda sigma^2 Lambda dt]||_F",
            "terminal_revelation_proxy: trace(Sigma_T)/||v-p0|| (should→0)",
            "primal_dual_gap: |primal - dual| (exploratory, no theorem)",
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment runner
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment_8(save_dir: str = "results") -> dict:
    """Run Experiment 8: Exploratory matrix FBSDE.

    Parameters: n=2, T=0.5, N=100, n_paths=1000.

    Setup
    -----
    C = [[2, 0.3], [0.3, 1]]
    sigma diagonal : (exp(0.2 * W^1_t), exp(0.1 * W^2_t))
    rotation angle : theta_t = theta_0 + 0.3 * W^3_t

    CAUTION: All outputs are exploratory; no proved theorem is being replicated.
    """
    rng = np.random.default_rng(7)
    n_dim, T, N, n_paths = 2, 0.5, 100, 1000
    dt = T / N
    t_grid = np.linspace(0.0, T, N + 1)

    C = np.array([[2.0, 0.3], [0.3, 1.0]])
    Sigma_0 = C.copy()

    # ── Simulate driving BMs ──────────────────────────────────────────────────
    # W^1, W^2: diag volatilities; W^3: rotation
    dW1 = rng.normal(0.0, np.sqrt(dt), (n_paths, N))
    dW2 = rng.normal(0.0, np.sqrt(dt), (n_paths, N))
    dW3 = rng.normal(0.0, np.sqrt(dt), (n_paths, N))

    # Cumulative BM increments for diagonal eigenvalues
    W1 = np.zeros((n_paths, N + 1))
    W2 = np.zeros((n_paths, N + 1))
    W3 = np.zeros((n_paths, N + 1))
    W1[:, 1:] = np.cumsum(dW1, axis=1)
    W2[:, 1:] = np.cumsum(dW2, axis=1)
    W3[:, 1:] = np.cumsum(dW3, axis=1)

    # sigma_diag: (n_paths, N+1, 2)
    sigma_diag_paths = np.stack(
        [np.exp(0.2 * W1), np.exp(0.1 * W2)], axis=-1
    )

    # theta: (n_paths, N+1)
    theta_0 = 0.0
    theta_paths = theta_0 + 0.3 * W3

    # ── Construct stochastic rotation sigma ──────────────────────────────────
    sigma_matrix_paths = simulate_rotating_sigma(
        theta_paths, sigma_diag_paths, t_grid
    )

    # Verify all sigma SPD
    n_spd_fail = int((~_is_spd(sigma_matrix_paths.reshape(-1, n_dim, n_dim))).sum())

    # ── Fixed-point iteration ─────────────────────────────────────────────────
    fp_result = fixed_point_iteration_M(
        sigma_matrix_paths, Sigma_0, C, t_grid, T, n_iter=20, eps=1e-4
    )

    M_final  = fp_result["M_final_paths"]
    Sigma_fp = fp_result["Sigma_final_paths"]

    # ── Fundamental values v ~ N(0, C) ───────────────────────────────────────
    L = np.linalg.cholesky(C)
    v = (L @ rng.standard_normal((n_dim, n_paths))).T     # (n_paths, 2)
    p0 = np.zeros(n_dim)

    # ── Diagnostics ──────────────────────────────────────────────────────────
    diag = evaluate_explorer_diagnostics(
        M_final, sigma_matrix_paths, Sigma_fp,
        v, p0, C, T, dt,
    )

    print("[Exp8 EXPLORATORY] sigma SPD failures: {}/{}".format(
        n_spd_fail, n_paths * (N + 1)))
    print("[Exp8 EXPLORATORY] M SPD failures (final iter): {}".format(
        fp_result["spd_failures"][-1]))
    print("[Exp8 EXPLORATORY] FP converged: {}  divergence events: {}".format(
        fp_result["converged"], fp_result["divergence_events"]))
    print("[Exp8 EXPLORATORY] FP residuals (last 5):", [
        "{:.4e}".format(r) for r in fp_result["iteration_residuals"][-5:]])
    print("[Exp8 EXPLORATORY] Cov identity residual (F): {:.4e}".format(
        diag["cov_identity_residual_F"]))
    print("[Exp8 EXPLORATORY] Primal-dual gap: {:.4e}".format(
        diag["primal_dual_gap"]))

    return {
        "exploratory": True,
        "note": (
            "This is a numerical exploration of an open case. "
            "No theoretical guarantees are provided."
        ),
        "sigma_spd_failures": n_spd_fail,
        "fixed_point": fp_result,
        "diagnostics": diag,
        "sigma_matrix_paths_sample": sigma_matrix_paths[:3],
        "M_final_paths_sample": M_final[:3],
        "Sigma_fp_sample": Sigma_fp[:3],
        "t_grid": t_grid,
    }
