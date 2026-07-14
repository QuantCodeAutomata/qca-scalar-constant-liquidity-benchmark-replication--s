"""Run Experiment 7: Sensitivity derivative verification (Proposition 4.7)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp7_sensitivity import run_experiment_7

if __name__ == "__main__":
    results = run_experiment_7(save_dir="results")
    print("Experiment 7 completed.")

    scalar = results["scalar"]["fd_result"]
    print("\n--- Scalar benchmark ---")
    print(f"Analytical dG*/dSigma_0 = {scalar['analytical_deriv']:.8f}")
    print(f"{'eps':>10}  {'FD deriv':>14}  {'Abs error':>12}")
    for eps, fd, err in zip(scalar["eps_values"], scalar["fd_deriv"], scalar["abs_errors"]):
        print(f"{eps:>10.1e}  {fd:>14.8f}  {err:>12.2e}")

    print("\n--- Matrix benchmark ---")
    for h_name, res in results["matrix"]["H_results"].items():
        print(f"\n  H = {h_name}:  analytical = {res['analytical_deriv']:.6f}")
        for eps, fd, err, ok in zip(
            res["eps_values"], res["fd_deriv"], res["abs_errors"], res["spd_ok"]
        ):
            flag = "" if ok else " [NOT SPD]"
            print(f"    eps={eps:.1e}  fd={fd:.6f}  err={err:.2e}{flag}")
