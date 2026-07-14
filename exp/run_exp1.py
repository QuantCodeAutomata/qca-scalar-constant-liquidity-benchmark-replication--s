"""Run Experiment 1: Scalar constant-liquidity benchmark."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp1_scalar_constant import run_experiment_1

if __name__ == "__main__":
    results = run_experiment_1(save_dir="results")
    print("Experiment 1 completed.")
    print(f"Primal value:      {results['primal_value']:.6f}")
    print(f"Dual value:        {results['dual_value']:.6f}")
    print(f"Primal-dual gap:   {results['primal_dual_gap']:.2e}")
    print(f"M*:                {results['M_star']:.6f}")
    print(f"lambda*:           {results['lambda_star']:.6f}")
    print(f"M* * lambda*:      {results['M_star'] * results['lambda_star']:.6f}")
    print(
        f"MC mean wealth:    "
        f"{results['off_equilibrium']['equilibrium']['mean']:.6f}"
    )
    print(
        f"Cov identity err:  "
        f"{results['cov_identity']['abs_error']:.2e}"
    )
