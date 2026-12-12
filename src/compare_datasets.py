"""
Cross-dataset comparison: what is common across NHANES, BRFSS and Vertebral?

    python src/compare_datasets.py      # run after run_experiments.py (and run_bias_variance.py)

Reads results/metrics_*.csv, importance_*.csv and bv_models_*.csv and writes
  results/cross_dataset_summary.csv   one row per task: best model, lift over chance,
                                      LogReg vs tree vs ensembles, overfitting gaps, top features
  figures/cross_dataset_lift.png      PR-AUC / prevalence for every model on every task
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluate as ev  # noqa: E402,F401  (sets the shared plot style)
from evaluate import MODEL_COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"


def main():
    files = sorted(RES.glob("metrics_*.csv"))
    if not files:
        raise SystemExit("no results/metrics_*.csv yet: run src/run_experiments.py first")
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m["lift"] = m.test_pr_auc / m.prevalence_test
    rows = []
    for task, d in m.groupby("task", sort=False):
        d = d[d.model != "Baseline"]
        best = d.sort_values("test_pr_auc", ascending=False).iloc[0]
        by_model = d.groupby("model").test_pr_auc.max()
        none = d[d.strategy == "none"].set_index("model")
        row = {
            "task": task, "prevalence": round(best.prevalence_test, 3),
            "best_model": f"{best.model} ({best.strategy})",
            "best_pr_auc": round(best.test_pr_auc, 3), "best_lift": round(best.lift, 2),
            "best_roc_auc": round(best.test_roc_auc, 3),
            "logreg_pr_auc": round(by_model.get("LogReg", np.nan), 3),
            "tree_pr_auc": round(by_model.get("DecisionTree", np.nan), 3),
            "bagged_pr_auc": round(by_model.get("BaggedTrees", np.nan), 3),
            "rf_pr_auc": round(by_model.get("RandomForest", np.nan), 3),
            "tree_gap": round(none.pr_auc_gap.get("DecisionTree", np.nan), 3),
            "bagged_gap": round(none.pr_auc_gap.get("BaggedTrees", np.nan), 3),
            "rf_gap": round(none.pr_auc_gap.get("RandomForest", np.nan), 3),
        }
        imp = RES / f"importance_{task}.csv"
        if imp.exists():
            row["top5_features"] = ", ".join(pd.read_csv(imp).feature.head(5))
        bv = RES / f"bv_models_{task}.csv"
        if bv.exists():
            b = pd.read_csv(bv).set_index("model")
            for mdl in ["DecisionTree", "BaggedTrees", "LogReg"]:
                if mdl in b.index:
                    row[f"{mdl}_variance_share"] = round(b.variance[mdl] / b.expected_error[mdl], 3)
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "cross_dataset_summary.csv", index=False)
    print(summ.to_string(index=False))

    # figure: lift over chance, best strategy per model, one group per task
    piv = (m[m.model != "Baseline"].groupby(["task", "model"]).lift.max().unstack())
    models = [c for c in MODEL_COLORS if c in piv.columns]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(piv)), 4))
    w = 0.8 / len(models)
    for i, mdl in enumerate(models):
        ax.bar(np.arange(len(piv)) + i * w - 0.4 + w / 2, piv[mdl], w,
               color=MODEL_COLORS[mdl], label=mdl)
    ax.axhline(1, color="#6b6b6b", lw=1, ls="--")
    ax.text(-0.48, 1.04, "chance", color="#6b6b6b", fontsize=8, ha="left", va="bottom")
    ax.set_xticks(np.arange(len(piv)), [t.replace("_", "\n") for t in piv.index], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="PR-AUC ÷ prevalence (lift over chance)",
           title="Same models, different datasets: does the ranking hold?")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "cross_dataset_lift.png")
    plt.close(fig)
    print(f"\nsaved {RES / 'cross_dataset_summary.csv'} and {FIG / 'cross_dataset_lift.png'}")


if __name__ == "__main__":
    main()
