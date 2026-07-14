"""Run Experiment 2: Scalar deterministic time-varying liquidity benchmark."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp2_scalar_deterministic import run_experiment_2

if __name__ == "__main__":
    results = run_experiment_2(save_dir="results")
    print("Experiment 2 completed.")
    for spec_name, res in results.items():
        pd = res["pd_values"]
        dg = res["diagnostics"]
        print(f"\n--- {spec_name} ---")
        print(f"  I_sigma:           {pd['I_sigma']:.6f}")
        print(f"  M*:                {pd['M_star']:.6f}")
        print(f"  Primal:            {pd['primal']:.6f}")
        print(f"  Dual:              {pd['dual']:.6f}")
        print(f"  Primal-dual gap:   {pd['gap']:.2e}")
        print(f"  Mean |P_T - v|:    {dg['mean_terminal_abs_error']:.6f}")
        print(f"  MC mean wealth:    {res['sim']['wealth'].mean():.6f}")
