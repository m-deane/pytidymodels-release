"""
Review fix #12: PFI on a CatBoost regressor.

``adapted_score`` used to treat any estimator with a ``classes_`` attribute as
a classifier. ``CatBoostRegressor`` exposes ``classes_ == []``, so the PFI
baseline was scored with ``accuracy_score`` on continuous targets and failed
with "continuous is not supported". Classifier detection now reads the
declared estimator type, then a non-empty ``classes_``.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from py_sensitivity.engines._common import _is_classifier, adapted_score


@pytest.fixture
def regression_frame():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    df["y"] = 2.0 * df["x1"] - 1.0 * df["x2"] + rng.normal(size=n) * 0.3
    return df


class _RegressorWithEmptyClasses(RegressorMixin, BaseEstimator):
    """A real (least-squares) regressor exposing ``classes_ = []`` like CatBoost."""

    def fit(self, X, y):
        self._lr = LinearRegression().fit(X, y)
        self.classes_ = []
        return self

    def predict(self, X):
        return self._lr.predict(X)


class _UntypedRegressorWithEmptyClasses:
    """No sklearn base classes and no ``_estimator_type``: only ``classes_ == []``."""

    def fit(self, X, y):
        self._lr = LinearRegression().fit(X, y)
        self.classes_ = []
        return self

    def predict(self, X):
        return self._lr.predict(X)


@pytest.mark.parametrize("est_cls", [_RegressorWithEmptyClasses, _UntypedRegressorWithEmptyClasses])
def test_empty_classes_regressor_scored_by_r2(regression_frame, est_cls):
    X = regression_frame[["x1", "x2", "x3"]].to_numpy()
    y = regression_frame["y"].to_numpy()
    est = est_cls().fit(X, y)
    assert _is_classifier(est) is False
    score = adapted_score(est, X, y)
    expected = LinearRegression().fit(X, y).score(X, y)
    assert score == pytest.approx(expected)


def test_real_classifier_still_detected(regression_frame):
    X = regression_frame[["x1", "x2", "x3"]].to_numpy()
    labels = (regression_frame["y"] > 0).astype(int).to_numpy()
    clf = LogisticRegression().fit(X, labels)
    assert _is_classifier(clf) is True
    assert 0.5 < adapted_score(clf, X, labels) <= 1.0


def test_pfi_on_catboost_regressor(regression_frame):
    pytest.importorskip("catboost")
    from py_parsnip import boost_tree

    fit = boost_tree(trees=50).set_engine("catboost").fit(regression_frame, "y ~ x1 + x2 + x3")
    est = fit.fit_data["model"]
    assert type(est).__name__ == "CatBoostRegressor"
    assert len(est.classes_) == 0  # the attribute that fooled the old check
    assert _is_classifier(est) is False

    res = fit.sensitivity(method="pfi", data=regression_frame, target="y")
    scores = res.scores.set_index("feature")
    assert np.isfinite(scores["importance"]).all()
    # x1 (coef 2) > x2 (coef 1) > x3 (noise)
    assert scores.loc["x1", "rank"] == 1
    assert scores.loc["x2", "rank"] == 2
    assert scores.loc["x1", "importance"] > 0.5
    assert abs(scores.loc["x3", "importance"]) < 0.1


def test_catboost_classifier_detected():
    catboost = pytest.importorskip("catboost")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    labels = (X[:, 0] > 0).astype(int)
    clf = catboost.CatBoostClassifier(iterations=20, verbose=0, random_seed=0).fit(X, labels)
    assert _is_classifier(clf) is True
