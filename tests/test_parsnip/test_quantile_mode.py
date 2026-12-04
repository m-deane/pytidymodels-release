"""Mode ``quantile regression``: one column per level, regression mode unchanged."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg, quantile_reg
from py_yardstick.metrics import pinball_loss


def _hetero(n=280, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    noise = rng.normal(0, 0.2 + 0.3 * x)
    y = 2.0 * x + noise
    return pd.DataFrame({"x": x, "y": y})


def _assert_ordered(pred):
    low = pred[".pred_q0.1"].to_numpy()
    mid = pred[".pred_q0.5"].to_numpy()
    high = pred[".pred_q0.9"].to_numpy()
    ordered = (low <= mid + 1e-8) & (mid <= high + 1e-8)
    assert ordered.mean() >= 0.95
    assert np.allclose(pred[".pred"], mid)


def test_set_mode_requires_levels_and_rejects_them_elsewhere():
    with pytest.raises(ValueError, match="quantile_levels"):
        linear_reg().set_mode("quantile regression")
    with pytest.raises(ValueError, match="quantile regression"):
        linear_reg().set_mode("regression", quantile_levels=[0.5])


def test_unsupported_engine_names_supported_engines():
    data = _hetero(n=40)
    spec = linear_reg().set_mode("quantile regression", quantile_levels=[0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="lightgbm") as exc:
        spec.fit(data, "y ~ x")
    message = str(exc.value)
    assert "xgboost" in message
    assert "catboost" in message
    assert "quantile_reg" in message

    tree = (
        boost_tree(trees=5)
        .set_engine("hist_gradient")
        .set_mode("quantile regression", quantile_levels=[0.1, 0.5, 0.9])
    )
    with pytest.raises(ValueError, match="hist_gradient"):
        tree.fit(data, "y ~ x")


def test_regression_mode_columns_stay_point_predictions():
    pytest.importorskip("lightgbm")
    data = _hetero(n=80)
    fit = boost_tree(trees=20).set_engine("lightgbm").fit(data, "y ~ x")
    pred = fit.predict(data)
    assert list(pred.columns) == [".pred"]


def test_regression_quantiles_arg_keeps_alpha_column_names():
    pytest.importorskip("lightgbm")
    data = _hetero(n=80)
    fit = boost_tree(trees=15, quantiles=[0.1, 0.5, 0.9]).set_engine("lightgbm").fit(data, "y ~ x")
    pred = fit.predict(data)
    assert ".pred_q10" in pred.columns
    assert ".pred_q0.1" not in pred.columns
    assert ".pred" in pred.columns


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost", "catboost"])
def test_boost_tree_quantile_mode_is_ordered(engine):
    pytest.importorskip(engine)
    data = _hetero()
    spec = (
        boost_tree(trees=30, tree_depth=3, learn_rate=0.1)
        .set_engine(engine)
        .set_mode("quantile regression", quantile_levels=[0.1, 0.5, 0.9])
    )
    fit = spec.fit(data, "y ~ x")
    pred = fit.predict(data)
    assert list(pred.columns) == [".pred", ".pred_q0.1", ".pred_q0.5", ".pred_q0.9"]
    _assert_ordered(pred)
    for level, column in ((0.1, ".pred_q0.1"), (0.5, ".pred_q0.5"), (0.9, ".pred_q0.9")):
        scored = pinball_loss(data["y"], pred[column], quantile=level)
        assert scored["metric"].iloc[0] == "pinball_loss"
        assert float(scored["value"].iloc[0]) >= 0.0


def test_quantile_reg_mode_returns_level_columns():
    data = _hetero(n=80, seed=3)
    spec = quantile_reg(penalty=0.01).set_mode(
        "quantile regression", quantile_levels=[0.1, 0.5, 0.9]
    )
    fit = spec.fit(data, "y ~ x")
    pred = fit.predict(data)
    assert list(pred.columns) == [".pred", ".pred_q0.1", ".pred_q0.5", ".pred_q0.9"]
    _assert_ordered(pred)

    single = quantile_reg(quantile=0.5).fit(data, "y ~ x")
    single_pred = single.predict(data)
    assert list(single_pred.columns) == [".pred"]
