import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exploratory.exp8_matrix_fbsde import run_experiment_8

if __name__ == "__main__":
    results = run_experiment_8(save_dir="results")
    print("Experiment 8 (EXPLORATORY) completed.")
    diag = results["diagnostics"]
    fp   = results["fixed_point"]
    print(f"  Cov identity residual (F) : {diag['cov_identity_residual_F']:.4e}")
    print(f"  Primal–dual gap           : {diag['primal_dual_gap']:.4e}")
    print(f"  FP SPD failures (last)    : {fp['spd_failures'][-1]}")
    print(f"  FP final residual         : {fp['iteration_residuals'][-1]:.4e}")
    print(f"  FP converged              : {fp['converged']}")
    print(f"  FP divergence events      : {fp['divergence_events']}")
    print(f"  NOTE: {results['note']}")

    # Save RESULTS_exp8.md
    os.makedirs("results", exist_ok=True)
    with open("results/RESULTS_exp8.md", "w") as f:
        f.write("# Experiment 8 Results – EXPLORATORY: General Matrix FBSDE Investigation\n\n")
        f.write("> **Note:** This is an exploratory investigation of the open general matrix case.\n")
        f.write("> Large residuals are expected; this is **not** a replication of a proved theorem.\n\n")
        f.write("## Fixed-Point Solver Diagnostics\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| SPD failures (final iteration) | {fp['spd_failures'][-1]} |\n")
        f.write(f"| FP final residual | {fp['iteration_residuals'][-1]:.4e} |\n")
        f.write(f"| Converged | {fp['converged']} |\n")
        f.write(f"| Divergence events | {fp['divergence_events']} |\n\n")
        f.write("## Equilibrium-like Path Diagnostics\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| Cov identity residual (Frobenius) | {diag['cov_identity_residual_F']:.4e} |\n")
        f.write(f"| Primal–dual gap | {diag['primal_dual_gap']:.4e} |\n")
        f.write(f"| Terminal revelation error | {diag.get('terminal_revelation_error', 'N/A')} |\n\n")
        f.write("## Interpretation\n\n")
        f.write(f"{results['note']}\n\n")
        f.write("Large cov identity residuals and primal-dual gaps are characteristic of\n")
        f.write("the unsolved general matrix case; the exploratory solver provides a feasibility\n")
        f.write("probe rather than a proved equilibrium.\n")

    # Plot fixed-point residuals
    iters = fp['iteration_residuals']
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(1, len(iters) + 1), iters, marker='o', markersize=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Residual (log scale)")
    ax.set_title("Exp 8 (EXPLORATORY): Fixed-point iteration residuals")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/exp8_fp_residuals.png", dpi=100)
    plt.close(fig)

    print("  Saved results/RESULTS_exp8.md and results/exp8_fp_residuals.png")
