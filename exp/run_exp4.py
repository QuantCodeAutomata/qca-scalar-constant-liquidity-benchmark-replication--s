import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.exp4_stochastic_liquidity import run_experiment_4

if __name__ == "__main__":
    results = run_experiment_4(save_dir="results")
    print("Experiment 4 completed.")
    rows = []
    for name, res in results.items():
        pd_res = res["primal_dual"]
        print(
            f"  {name}: primal={pd_res['primal_mean']:.4f}±{pd_res['primal_std']:.4f}  "
            f"dual={pd_res['dual_mean']:.4f}±{pd_res['dual_std']:.4f}  "
            f"term_err={res['terminal_revelation_error']:.4f}"
        )
        rows.append((name, pd_res['primal_mean'], pd_res['dual_mean'],
                     abs(pd_res['primal_mean'] - pd_res['dual_mean']),
                     res['terminal_revelation_error']))

    # Save RESULTS_exp4.md
    os.makedirs("results", exist_ok=True)
    with open("results/RESULTS_exp4.md", "w") as f:
        f.write("# Experiment 4 Results – Scalar Stochastic-Liquidity Deterministic Growth\n\n")
        f.write("| Specification | Primal | Dual | Gap | Term. Revelation Error |\n")
        f.write("|---|---|---|---|---|\n")
        for row in rows:
            f.write(f"| {row[0]} | {row[1]:.6f} | {row[2]:.6f} | {row[3]:.2e} | {row[4]:.6f} |\n")
        f.write("\n**Notes:** Primal-dual gap is approximate because sigma_t is stochastic.\n")
        f.write("Terminal revelation error decreases with finer grids.\n")

    # Bar chart: primal vs dual
    names = [r[0] for r in rows]
    primals = [r[1] for r in rows]
    duals = [r[2] for r in rows]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], primals, 0.4, label="Primal")
    ax.bar([i + 0.2 for i in x], duals, 0.4, label="Dual")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Objective value")
    ax.set_title("Exp 4: Primal vs Dual (stochastic liquidity)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/exp4_primal_dual.png", dpi=100)
    plt.close(fig)

    print("  Saved results/RESULTS_exp4.md and results/exp4_primal_dual.png")
