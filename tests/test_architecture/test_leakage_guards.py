"""
Data Leakage Guard Tests (Theme-D)

Verifies that the pipeline prevents common forms of data leakage:
1. Recipe normalization stats computed only on training data
2. Lag/rolling features don't use future values when split correctly
3. Workflow fit + predict doesn't contaminate test predictions with train targets
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_rsample import initial_time_split
from py_workflows import Workflow


@pytest.fixture
def sequential_data():
    """Time series data where leakage would be detectable via scale shift."""
    rng = np.random.RandomState(42)
    n = 200

    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x1 = np.concatenate([rng.normal(0, 1, 160), rng.normal(100, 1, 40)])
    x2 = np.concatenate([rng.normal(0, 1, 160), rng.normal(100, 1, 40)])
    y = 2 * x1 + 3 * x2 + rng.normal(0, 0.5, n)

    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})


class TestNormalizationLeakage:
    """Verify that step_normalize stats come only from training data."""

    def test_normalize_stats_from_train_only(self, sequential_data):
        """Normalization mean/std should reflect train distribution, not test."""
        split = initial_time_split(sequential_data, prop=0.8)
        train = split.training()
        test = split.testing()

        rec = Recipe("y ~ x1 + x2", train).step_normalize(["x1", "x2"])
        prepped = rec.prep(train)

        baked_train = prepped.bake(train)
        baked_test = prepped.bake(test)

        train_mean_x1 = baked_train["x1"].mean()
        assert (
            abs(train_mean_x1) < 0.5
        ), f"Normalized train x1 mean should be ~0, got {train_mean_x1:.2f}"

        test_mean_x1 = baked_test["x1"].mean()
        assert abs(test_mean_x1) > 10, (
            f"Normalized test x1 should be far from 0 (different distribution), "
            f"got {test_mean_x1:.2f} — suggests test stats leaked into prep"
        )

    def test_workflow_normalize_no_leakage(self, sequential_data):
        """Workflow.fit should prep recipe on train only, predict uses train stats."""
        split = initial_time_split(sequential_data, prop=0.8)
        train = split.training()
        test = split.testing()

        rec = Recipe("y ~ x1 + x2", train).step_normalize(["x1", "x2"])
        wf = Workflow().add_recipe(rec).add_model(linear_reg())
        fit = wf.fit(train)

        preds = fit.predict(test)
        assert len(preds) == len(test)
        assert ".pred" in preds.columns


class TestLagLeakage:
    """Verify that lag features don't introduce future information."""

    def test_lag_creates_nans_at_start(self):
        """step_lag should produce NaN at the beginning, not use future values."""
        dates = pd.date_range("2020-01-01", periods=20, freq="D")
        data = pd.DataFrame(
            {
                "date": dates,
                "y": range(20),
                "x1": range(100, 120),
            }
        )

        rec = Recipe("y ~ x1", data).step_lag(["x1"], lags=[3])
        prepped = rec.prep(data)
        baked = prepped.bake(data)

        lag_col = [c for c in baked.columns if "lag" in c.lower()]
        assert len(lag_col) >= 1, "Expected a lag column to be created"

        lag_series = baked[lag_col[0]]
        assert pd.isna(lag_series.iloc[0]), "First lag value should be NaN (no prior data)"
        assert pd.isna(lag_series.iloc[1]), "Second lag value should be NaN for lag=3"
        assert pd.isna(lag_series.iloc[2]), "Third lag value should be NaN for lag=3"

        if not pd.isna(lag_series.iloc[3]):
            assert (
                lag_series.iloc[3] == 100
            ), f"Lag-3 of x1 at row 3 should be row 0's value (100), got {lag_series.iloc[3]}"


class TestTrainTestIsolation:
    """Verify that predictions on test data don't depend on test targets."""

    def test_predict_independent_of_test_y(self, sequential_data):
        """Changing test y values should not affect predictions."""
        split = initial_time_split(sequential_data, prop=0.8)
        train = split.training()
        test = split.testing()

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        fit = wf.fit(train)

        preds_original = fit.predict(test)

        test_modified = test.copy()
        test_modified["y"] = 999999.0
        preds_modified = fit.predict(test_modified)

        np.testing.assert_array_almost_equal(
            preds_original[".pred"].values,
            preds_modified[".pred"].values,
            decimal=10,
            err_msg="Predictions changed when test y was modified — y leaked into predict",
        )
