"""
Tests for multi-quantile boosting monotonicity (F-084).

Independent per-quantile boosters can produce non-monotone predictions, so
.pred_lower could exceed .pred_upper (an inverted interval). The xgboost and
lightgbm engines sort/clip per-row quantile predictions to be monotonically
non-decreasing in the quantile level. These tests verify that contract on a
noisy dataset designed to provoke crossing.

Requires: xgboost / lightgbm (skipped gracefully when absent).
"""

import importlib

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree

_xgboost_available = importlib.util.find_spec("xgboost") is not None
_lightgbm_available = importlib.util.find_spec("lightgbm") is not None


@pytest.fixture
def noisy_data():
    """Noisy heteroscedastic data that tends to provoke quantile crossing.

    Small, shallow trees on noisy data make independently-fit quantile models
    likely to cross somewhere, which is exactly what the fix must repair.
    """
    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.uniform(-3, 3, n)
    x2 = rng.uniform(-3, 3, n)
    x3 = rng.normal(0, 1, n)
    # heteroscedastic noise scaled by |x1|
    noise = rng.normal(0, 1, n) * (1 + np.abs(x1))
    y = 2.0 * x1 - 1.5 * x2 + 0.5 * x3 + noise
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


def _assert_monotone(preds, quantiles):
    """Assert every assembled quantile column is non-decreasing per row."""
    from py_parsnip.engines.base_ts_engine import _alpha_to_col_name

    sorted_q = sorted(quantiles)
    cols = [_alpha_to_col_name(q) for q in sorted_q]
    # All standardized quantile columns must be present
    for c in cols:
        assert c in preds.columns, f"missing quantile column {c}"

    mat = preds[cols].to_numpy()
    # Each row monotonically non-decreasing across ascending quantile levels
    diffs = np.diff(mat, axis=1)
    assert (diffs >= -1e-9).all(), "quantile predictions are not monotone (crossing)"

    # .pred_lower / .pred_upper must form a valid (non-inverted) interval
    assert ".pred_lower" in preds.columns
    assert ".pred_upper" in preds.columns
    assert (preds[".pred_lower"] <= preds[".pred_upper"] + 1e-9).all()


@pytest.mark.skipif(not _xgboost_available, reason="xgboost not installed")
class TestXGBoostQuantileMonotone:
    def test_multi_quantile_monotone(self, noisy_data):
        quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
        spec = boost_tree(
            engine="xgboost",
            quantiles=quantiles,
            trees=15,
            tree_depth=2,
            learn_rate=0.3,
        )
        fit = spec.fit(noisy_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(noisy_data, type="quantile")
        _assert_monotone(preds, quantiles)

    def test_single_quantile_unchanged(self, noisy_data):
        """A single-quantile model must still predict (no crossing possible)."""
        spec = boost_tree(
            engine="xgboost",
            quantiles=[0.5],
            trees=15,
            tree_depth=2,
            learn_rate=0.3,
        )
        fit = spec.fit(noisy_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(noisy_data, type="quantile")
        assert ".pred" in preds.columns
        assert len(preds) == len(noisy_data)


@pytest.mark.skipif(not _lightgbm_available, reason="lightgbm not installed")
class TestLightGBMQuantileMonotone:
    def test_multi_quantile_monotone(self, noisy_data):
        quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
        spec = boost_tree(
            engine="lightgbm",
            quantiles=quantiles,
            trees=15,
            tree_depth=2,
            learn_rate=0.3,
        )
        fit = spec.fit(noisy_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(noisy_data, type="quantile")
        _assert_monotone(preds, quantiles)

    def test_single_quantile_unchanged(self, noisy_data):
        spec = boost_tree(
            engine="lightgbm",
            quantiles=[0.5],
            trees=15,
            tree_depth=2,
            learn_rate=0.3,
        )
        fit = spec.fit(noisy_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(noisy_data, type="quantile")
        assert ".pred" in preds.columns
        assert len(preds) == len(noisy_data)
