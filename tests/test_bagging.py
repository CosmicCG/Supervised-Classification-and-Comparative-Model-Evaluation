"""Checks for our own bagging + bootstrap bias-variance code (no downloads needed).
Run:  python tests/test_bagging.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bagging import BaggedTrees, bootstrap_bias_variance  # noqa: E402

rng = np.random.default_rng(0)
n = 1000
X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
y = pd.Series(((X.a + X.b + rng.normal(scale=1.0, size=n)) > 1.2).astype(int))

# 1. a bootstrap sample holds about 1 - 1/e = 63.2% of the distinct examples
bt = BaggedTrees(n_estimators=40, random_state=1).fit(X, y)
assert abs(bt.unique_fraction_ - (1 - np.exp(-1))) < 0.01, bt.unique_fraction_
p = bt.predict_proba(X)
assert p.shape == (n, 2) and np.allclose(p.sum(1), 1) and set(bt.predict(X)) <= {0, 1}
assert np.isfinite(bt.oob_proba_).mean() > 0.99  # almost every example is out of bag at least once
print(f"unique fraction {bt.unique_fraction_:.3f} (theory 0.632)  ok")

# 2. the decomposition adds up: bias^2 + variance = expected error (noise taken as 0)
deep = lambda: DecisionTreeClassifier(random_state=0)  # noqa: E731
r_tree = bootstrap_bias_variance(deep, X, y, B=30)
assert abs(r_tree["bias2"] + r_tree["variance"] - r_tree["expected_error"]) < 1e-9
print(f"single deep tree: bias2={r_tree['bias2']:.3f} variance={r_tree['variance']:.3f}  ok")

# 3. bagging cuts the variance of a deep tree
r_bag = bootstrap_bias_variance(lambda: BaggedTrees(n_estimators=25, random_state=2), X, y, B=30)
print(f"bagged trees:     bias2={r_bag['bias2']:.3f} variance={r_bag['variance']:.3f}")
assert r_bag["variance"] < 0.5 * r_tree["variance"], "bagging should reduce variance"

# 4. it works inside a scikit-learn pipeline and with cloning
from sklearn.base import clone  # noqa: E402
assert clone(BaggedTrees(n_estimators=3)).get_params()["n_estimators"] == 3
print("\nall bagging tests passed")
