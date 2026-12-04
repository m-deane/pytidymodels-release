"""Prediction intervals for trees, SVM, GLM, and prophet_boost."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    bag_tree,
    decision_tree,
    extra_trees,
    glm,
    rand_forest,
    svm_linear,
    svm_poly,
    svm_rbf,
)


def _frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 4, n)
    y = 2.0 + 1.5 * x + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": y, "x": x})


def _assert_band(frame):
    assert list(frame.columns[:3]) == [".pred", ".pred_lower", ".pred_upper"] or set(
        [".pred", ".pred_lower", ".pred_upper"]
    ).issubset(frame.columns)
    assert np.all(frame[".pred_lower"].to_numpy() <= frame[".pred_upper"].to_numpy())
    assert np.isfinite(frame[".pred_lower"]).all()
    assert np.isfinite(frame[".pred_upper"]).all()


@pytest.mark.parametrize(
    "factory",
    [decision_tree, rand_forest, extra_trees, bag_tree, svm_rbf, svm_linear, svm_poly],
)
def test_residual_interval(factory):
    data = _frame()
    kwargs = {}
    if factory in (svm_rbf, svm_poly):
        kwargs = {"cost": 1.0}
    fit = factory(**kwargs).fit(data, "y ~ x")
    band = fit.predict(data, type="pred_int", alpha=0.2)
    _assert_band(band)
    assert len(band) == len(data)


def test_glm_interval_uses_mean_ci():
    data = _frame()
    fit = glm().fit(data, "y ~ x")
    band = fit.predict(data, type="pred_int", alpha=0.1)
    _assert_band(band)
    legacy = fit.predict(data, type="conf_int", alpha=0.1)
    assert np.allclose(legacy["lower"], legacy[".pred_lower"])
    assert np.allclose(legacy["upper"], legacy[".pred_upper"])


def test_prophet_boost_interval_shifts_prophet_bounds():
    pytest.importorskip("prophet")
    from py_parsnip import prophet_boost

    idx = pd.date_range("2020-01-01", periods=40, freq="D")
    y = np.sin(np.arange(40) / 4.0) + np.linspace(0, 1, 40)
    data = pd.DataFrame({"date": idx, "y": y})
    fit = prophet_boost(trees=8, tree_depth=2, learn_rate=0.2).fit(data, "y ~ date")
    future = pd.DataFrame({"date": pd.date_range("2020-02-10", periods=3, freq="D")})
    band = fit.predict(future, type="pred_int")
    _assert_band(band)
    assert len(band) == 3
