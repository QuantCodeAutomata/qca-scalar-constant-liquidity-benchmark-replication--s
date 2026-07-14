import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp5_bsde_control import run_experiment_5

if __name__ == "__main__":
    results = run_experiment_5(save_dir="results")
    print("Experiment 5 completed.")
    dual = results["dual_results"]
    for name, r in dual.items():
        print(f"  {name:16s}: dual = {r['dual_mean']:.4f} ± {r['dual_std']:.4f}")
    print(f"  BSDE terminal residual : {results['bsde_terminal_residual']:.6f}")
    print(f"  Finite alpha* fraction : {results['alpha_finite_fraction']:.4f}")

    # Save RESULTS_exp5.md
    os.makedirs("results", exist_ok=True)
    with open("results/RESULTS_exp5.md", "w") as f:
        f.write("# Experiment 5 Results – Scalar Stochastic-Liquidity BSDE/Control\n\n")
        f.write("## BSDE Solver Diagnostics\n\n")
        f.write(f"- BSDE terminal residual: `{results['bsde_terminal_residual']:.6f}`\n")
        f.write(f"- Finite alpha* fraction: `{results['alpha_finite_fraction']:.4f}`\n\n")
        f.write("## Dual Objective Comparison Across Controls\n\n")
        f.write("| Control strategy | Dual mean | Dual std |\n")
        f.write("|---|---|---|\n")
        for name, r in dual.items():
            f.write(f"| {name} | {r['dual_mean']:.6f} | {r['dual_std']:.6f} |\n")
        f.write("\n**Note:** BSDE-derived alpha* should achieve the lowest dual objective.\n")
        f.write("Terminal condition G_T=0 is enforced by construction.\n")

    # Bar chart of dual objectives
    names = list(dual.keys())
    means = [dual[n]['dual_mean'] for n in names]
    stds  = [dual[n]['dual_std']  for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, means, yerr=stds, capsize=4, color=['steelblue', 'gray', 'gray', 'gray'])
    ax.set_ylabel("Dual objective value")
    ax.set_title("Exp 5: Dual objective by control strategy")
    ax.set_xticklabels(names, rotation=15)
    fig.tight_layout()
    fig.savefig("results/exp5_dual_comparison.png", dpi=100)
    plt.close(fig)

    print("  Saved results/RESULTS_exp5.md and results/exp5_dual_comparison.png")
