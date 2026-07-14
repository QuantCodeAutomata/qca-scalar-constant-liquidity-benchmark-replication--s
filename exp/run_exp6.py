"""Run Experiment 6: Common-eigenbasis multidimensional stochastic-liquidity (Section 5.6)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp6_common_eigenbasis import run_experiment_6

if __name__ == "__main__":
    results = run_experiment_6(save_dir="results")
    print("Experiment 6 completed.")
    for case_name, res in results.items():
        print(
            f"  {case_name}: revelation_L2={res['revelation_mean_l2']:.4f}"
            f"  equiv_max={res['eigenbasis_equiv_max']:.2e}"
        )
