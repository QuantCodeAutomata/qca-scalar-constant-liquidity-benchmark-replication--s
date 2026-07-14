"""Run Experiment 3: Constant matrix-volatility benchmark (Section 5.3)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp3_matrix_constant import run_experiment_3

if __name__ == "__main__":
    results = run_experiment_3(save_dir="results")
    print("Experiment 3 completed.")
    for case_name, res in results.items():
        print(
            f"  {case_name}: primal={res['primal']:.6f}  dual={res['dual']:.6f}"
            f"  gap={res['gap']:.2e}  rev={res['revelation_mean_l2']:.4f}"
        )
