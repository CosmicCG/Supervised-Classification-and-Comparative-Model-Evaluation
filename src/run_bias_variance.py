"""
Bootstrap bias-variance experiments (uses our own code in src/bagging.py).

    python src/run_bias_variance.py                    # every task whose data file exists
    python src/run_bias_variance.py --task nhanes_arthritis --B 30

For each task, on the TRAINING split only (the test set stays untouched):
  1. bias^2 and variance of every model (strategy "none")
       -> results/bv_models_<task>.csv, figures/bv_models_<task>.png
  2. bias^2 and variance vs tree depth, single tree vs our bagged trees
       -> results/bv_depth_<task>.csv, figures/bv_depth_<task>.png
Large tasks (BRFSS) are subsampled to --max-n rows so the run stays a few minutes.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from bagging import bootstrap_bias_variance  # noqa: E402
from models import MODEL_NAMES, SEED, make_pipeline  # noqa: E402
from run_experiments import PROC, TASKS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, None]


def run_task(key, cfg, B, max_n):
    t0 = time.time()
    df = pd.read_csv(PROC / cfg["file"]).dropna(subset=[cfg["target"]])
    X, y = df[cfg["features"]], df[cfg["target"]].astype(int)
    cat = cfg["categorical"]
    num = [c for c in cfg["features"] if c not in cat]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    if len(X_tr) > max_n:
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=max_n, stratify=y_tr,
                                            random_state=SEED)
    X_tr, y_tr = X_tr.reset_index(drop=True), y_tr.reset_index(drop=True)
    print(f"\n=== {key}: bias-variance on {len(X_tr):,} training rows, B={B} ===")

    rows = []
    for name in MODEL_NAMES:
        r = bootstrap_bias_variance(lambda: make_pipeline(name, num, cat), X_tr, y_tr, B=B)
        rows.append({"task": key, "model": name, **r})
        print(f"  {name:12s} bias2={r['bias2']:.4f}  variance={r['variance']:.4f}  "
              f"error={r['expected_error']:.4f}  unique={r['unique_fraction']:.3f}")
    bv = pd.DataFrame(rows)
    bv.round(5).to_csv(RES / f"bv_models_{key}.csv", index=False)
    ev.plot_bv_models(bv, f"Bias-variance by model\n{cfg['label']}", FIG / f"bv_models_{key}.png")

    rows = []
    for depth in DEPTHS:
        for model in ["DecisionTree", "BaggedTrees"]:
            def factory(model=model, depth=depth):
                p = make_pipeline(model, num, cat)
                return p.set_params(model__max_depth=depth, model__min_samples_leaf=1,
                                    **({"model__n_estimators": 25} if model == "BaggedTrees" else {}))
            r = bootstrap_bias_variance(factory, X_tr, y_tr, B=B)
            rows.append({"task": key, "model": model, "max_depth": depth,
                         "depth_label": "full" if depth is None else str(depth), **r})
    dd = pd.DataFrame(rows)
    dd.round(5).to_csv(RES / f"bv_depth_{key}.csv", index=False)
    ev.plot_bv_depth(dd, cfg["label"], FIG / f"bv_depth_{key}.png")
    print(f"  done ({time.time() - t0:.0f}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS))
    p.add_argument("--B", type=int, default=50, help="number of bootstrap samples")
    p.add_argument("--max-n", type=int, default=20_000)
    a = p.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    keys = [a.task] if a.task else [k for k in TASKS if (PROC / TASKS[k]["file"]).exists()
                                    and not k.endswith(("_no_nsaid", "_with_walking"))]
    for k in keys:
        run_task(k, TASKS[k], a.B, a.max_n)


if __name__ == "__main__":
    main()
