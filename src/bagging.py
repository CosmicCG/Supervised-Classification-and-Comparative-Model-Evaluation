"""
Our own code: bagged decision trees + a bootstrap estimate of bias and variance.

Both follow the Oct 8 / Oct 20 lectures:

BaggedTrees
    Draw B bootstrap samples (n draws WITH replacement from n training examples),
    fit one decision tree per sample, and average the trees' predicted
    probabilities. A bootstrap sample holds about 1 - 1/e = 63.2% of the distinct
    examples; the rest are "out of bag" (OOB) for that tree. We record the average
    unique fraction (unique_fraction_) and an OOB probability for every training
    example (oob_proba_) so the report can show both.
    Only the base learner (one tree) comes from scikit-learn; the resampling,
    the aggregation and the OOB bookkeeping are written here.

bootstrap_bias_variance
    For b = 1..B: draw a bootstrap sample, train a fresh model on it, and predict
    the examples it left out. Each example x then has a set of predictions p_b(x).
      main prediction   m(x)      = mean_b p_b(x)
      bias^2(x)                   = (m(x) - y)^2
      variance(x)                 = mean_b (p_b(x) - m(x))^2
      expected error(x)           = mean_b (p_b(x) - y)^2 = bias^2(x) + variance(x)
    We assume noise = 0 (one label per person), exactly as in class.
    Squared error on the predicted probability is used because it splits exactly
    into bias^2 + variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier


class BaggedTrees(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=50, max_depth=None, min_samples_leaf=1,
                 class_weight=None, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = len(y)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.array([0, 1])
        self.estimators_ = []
        oob_sum, oob_cnt, uniq = np.zeros(n), np.zeros(n), []
        while len(self.estimators_) < self.n_estimators:
            idx = rng.integers(0, n, n)                 # bootstrap sample
            if np.unique(y[idx]).size < 2:              # need both classes to fit a tree
                continue
            tree = DecisionTreeClassifier(max_depth=self.max_depth,
                                          min_samples_leaf=self.min_samples_leaf,
                                          class_weight=self.class_weight,
                                          random_state=int(rng.integers(1 << 31)))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            in_bag = np.zeros(n, dtype=bool)
            in_bag[idx] = True
            uniq.append(in_bag.mean())
            oob = ~in_bag
            if oob.any():
                oob_sum[oob] += tree.predict_proba(X[oob])[:, 1]
                oob_cnt[oob] += 1
        self.unique_fraction_ = float(np.mean(uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            self.oob_proba_ = oob_sum / oob_cnt         # NaN if never out of bag
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = np.mean([t.predict_proba(X)[:, 1] for t in self.estimators_], axis=0)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def bootstrap_bias_variance(make_model, X: pd.DataFrame, y: pd.Series, B: int = 50,
                            seed: int = 42) -> dict:
    """Bootstrap bias^2 / variance of the predicted probability (noise assumed 0).

    make_model: a function returning a fresh, unfitted model (e.g. a pipeline).
    Every example is scored only by models that did NOT see it (out of bag).
    """
    y = np.asarray(y).astype(float)
    n = len(y)
    rng = np.random.default_rng(seed)
    P = np.full((B, n), np.nan)
    uniq = []
    b = 0
    while b < B:
        idx = rng.integers(0, n, n)
        if np.unique(y[idx]).size < 2:
            continue
        in_bag = np.zeros(n, dtype=bool)
        in_bag[idx] = True
        oob = np.flatnonzero(~in_bag)
        model = make_model() if callable(make_model) else clone(make_model)
        model.fit(X.iloc[idx], y[idx].astype(int))
        P[b, oob] = model.predict_proba(X.iloc[oob])[:, 1]
        uniq.append(in_bag.mean())
        b += 1

    seen = (~np.isnan(P)).sum(axis=0) >= 2          # need 2+ predictions per example
    Pm, ym = P[:, seen], y[seen]
    m = np.nanmean(Pm, axis=0)
    bias2 = (m - ym) ** 2
    var = np.nanmean((Pm - m) ** 2, axis=0)
    err = np.nanmean((Pm - ym) ** 2, axis=0)
    pos = ym == 1
    return {
        "bias2": bias2.mean(), "variance": var.mean(), "expected_error": err.mean(),
        "bias2_positives": bias2[pos].mean(), "variance_positives": var[pos].mean(),
        "examples_scored": int(seen.sum()), "B": B,
        "unique_fraction": float(np.mean(uniq)),
    }
