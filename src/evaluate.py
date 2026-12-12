"""Metrics + figures shared by all experiments."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,  # noqa: E402
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, validation_curve  # noqa: E402

# Validated categorical palette (fixed order, one colour per model, never cycled)
MODEL_COLORS = {"LogReg": "#2a78d6", "DecisionTree": "#eb6834", "KNN": "#1baf7a",
                "NaiveBayes": "#eda100", "RandomForest": "#e87ba4", "BaggedTrees": "#7d5fc9",
                "Baseline": "#8a8a8a"}
MODEL_STYLES = {"LogReg": "-", "DecisionTree": "--", "KNN": "-.",
                "NaiveBayes": ":", "RandomForest": "-", "BaggedTrees": "--", "Baseline": ":"}
TRAIN_COLOR, TEST_COLOR = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e3"

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11,
    "legend.frameon": False, "figure.dpi": 130,
})


def scores(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximizes F1. Always chosen on TRAINING data (out-of-fold), never on test."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def tune_threshold(pipe_factory, X_tr, y_tr, folds: int = 5) -> tuple[float, np.ndarray]:
    """Out-of-fold probabilities on the training set -> best-F1 threshold."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    oof = cross_val_predict(pipe_factory(), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    return best_f1_threshold(y_tr, oof), oof


def evaluate(pipe, X_tr, y_tr, X_te, y_te, threshold=None) -> tuple[dict, np.ndarray]:
    """Fit, then score on train AND test (the gap is the overfitting signal).

    Metrics are reported at the default 0.5 cut-off AND, if given, at a tuned threshold
    (columns ending in _tuned). The tuned threshold must come from training data only.
    """
    pipe.fit(X_tr, y_tr)
    p_tr = pipe.predict_proba(X_tr)[:, 1]
    p_te = pipe.predict_proba(X_te)[:, 1]
    tr, te = scores(y_tr, p_tr), scores(y_te, p_te)
    row = {f"test_{k}": v for k, v in te.items()}
    if threshold is not None:
        tt = scores(y_te, p_te, threshold)
        row["threshold_tuned"] = threshold
        row.update({f"test_{k}_tuned": tt[k] for k in
                    ["accuracy", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]})
    row.update({"train_f1": tr["f1"], "train_pr_auc": tr["pr_auc"],
                "pr_auc_gap": tr["pr_auc"] - te["pr_auc"]})
    return row, p_te


def plot_pr_curves(y_te, probas: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_te, p)
        ap = average_precision_score(y_te, p)
        ax.plot(rec, prec, color=MODEL_COLORS[name], ls=MODEL_STYLES[name],
                label=f"{name}  (PR-AUC {ap:.2f})")
    base = np.mean(y_te)
    ax.axhline(base, color=MUTED, lw=1, ls="--")
    ax.text(0.98, base - 0.015, f"no-skill = prevalence {base:.2f}", color=MUTED,
            ha="right", va="top", fontsize=8)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title=title)
    ax.legend(loc="lower left" if base > 0.5 else "upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_validation_curve(pipe, X, y, param, values, xlabel, title, path: Path) -> pd.DataFrame:
    """Train vs cross-validated PR-AUC while one complexity knob changes."""
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    tr, va = validation_curve(pipe, X, y, param_name=param, param_range=values, cv=cv,
                              scoring="average_precision", n_jobs=-1)
    df = pd.DataFrame({"value": values, "train_pr_auc": tr.mean(1), "cv_pr_auc": va.mean(1),
                       "cv_sd": va.std(1)})
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(values, df.train_pr_auc, color=TRAIN_COLOR, marker="o", ms=4, label="Train")
    ax.plot(values, df.cv_pr_auc, color=TEST_COLOR, marker="s", ms=4, ls="--", label="Cross-validated")
    ax.fill_between(values, df.cv_pr_auc - df.cv_sd, df.cv_pr_auc + df.cv_sd,
                    color=TEST_COLOR, alpha=0.12, lw=0)
    best = df.loc[df.cv_pr_auc.idxmax()]
    ax.axvline(best.value, color=MUTED, lw=1, ls=":")
    ax.text(best.value, ax.get_ylim()[0], f" best = {best.value:g} ", color=MUTED, fontsize=8, va="bottom",
            ha="right" if best.value > np.median(values) else "left")
    ax.set(xlabel=xlabel, ylabel="PR-AUC", title=title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return df


def permutation_table(pipe, X_te, y_te, n_repeats=10) -> pd.DataFrame:
    r = permutation_importance(pipe, X_te, y_te, scoring="average_precision",
                               n_repeats=n_repeats, random_state=42, n_jobs=-1)
    return (pd.DataFrame({"feature": X_te.columns, "importance": r.importances_mean,
                          "sd": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(df: pd.DataFrame, title: str, path: Path, top=15) -> None:
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.8, 0.32 * len(d) + 1.2))
    ax.barh(d.feature, d.importance, xerr=d.sd, color=MODEL_COLORS["RandomForest"],
            height=0.6, error_kw={"ecolor": MUTED, "lw": 1})
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Drop in PR-AUC when feature is shuffled", title=title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc_curves(y_te, probas: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], ls=MODEL_STYLES[name],
                label=f"{name}  (ROC-AUC {roc_auc_score(y_te, p):.2f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="random guess (0.50)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
           xlim=(0, 1), ylim=(0, 1.02), title=title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusions(y_te, proba, threshold: float, model: str, title: str, path: Path) -> None:
    """Same model, two cut-offs: the default 0.5 vs the threshold tuned on training data."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for ax, (thr, lab) in zip(axes, [(0.5, "cut-off 0.5"), (threshold, f"tuned cut-off {threshold:.2f}")]):
        cm = confusion_matrix(y_te, (proba >= thr).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.6)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12, color=INK)
        rec = cm[1, 1] / max(cm[1].sum(), 1)
        prec = cm[1, 1] / max(cm[:, 1].sum(), 1)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred no", "pred yes"],
               yticklabels=["true no", "true yes"],
               title=f"{lab}\nrecall {rec:.2f} · precision {prec:.2f}")
        ax.grid(False)
    fig.suptitle(f"{model}: {title}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_bv_models(df: pd.DataFrame, title: str, path: Path) -> None:
    """Stacked bars: bias^2 + variance = expected squared error, one bar per model."""
    d = df.sort_values("expected_error", ascending=False)
    # one badly calibrated model (e.g. Naive Bayes) can dwarf the rest: cap the axis, label it
    med = d.expected_error.median()
    cap = d.expected_error[d.expected_error <= 4 * med].max() * 1.45
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(d) + 1.9))
    ax.barh(d.model, d.bias2.clip(upper=cap), color="#2a78d6", height=0.6, label="bias²")
    ax.barh(d.model, d.variance.where(d.bias2 < cap, 0), left=d.bias2.clip(upper=cap),
            color="#eb6834", height=0.6, label="variance")
    for y, (b, v, e) in enumerate(zip(d.bias2, d.variance, d.expected_error)):
        if e > cap:
            ax.text(cap, y, f" off scale: error {e:.2f}, {v / e:.0%} variance ", va="center",
                    ha="right", fontsize=8, color="white")
        else:
            ax.text(e, y, f"  {e:.3f} · {v / e:.0%} variance", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, cap)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Expected squared error of predicted probability (bootstrap, out-of-bag)",
           title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_bv_depth(df: pd.DataFrame, title: str, path: Path) -> None:
    """Bias^2 and variance vs tree depth, single tree vs our bagged trees."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharex=True)
    x = df.depth_label.unique()
    xs = np.arange(len(x))
    for model, color in [("DecisionTree", MODEL_COLORS["DecisionTree"]),
                         ("BaggedTrees", MODEL_COLORS["BaggedTrees"])]:
        d = df[df.model == model].set_index("depth_label").loc[x]
        axes[0].plot(xs, d.bias2, color=color, marker="o", ms=4, label=model)
        axes[1].plot(xs, d.variance, color=color, marker="o", ms=4, label=model)
    axes[0].set(ylabel="bias²", title="Bias²")
    axes[1].set(ylabel="variance", title="Variance")
    for ax in axes:
        ax.set_xticks(xs, x)
        ax.set_xlabel("Tree max_depth")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
