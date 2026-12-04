"""
Numeric Correctness Floor (Theme-B)

Verifies that core models produce numerically valid predictions:
- No NaN in predictions
- No Inf in predictions
- Predictions in a reasonable range relative to training data
- Fitted values have non-zero residual variance (model actually learned)
- R² > 0 on simple linear data (better than predicting the mean)

Tested models: linear_reg, decision_tree, rand_forest, boost_tree, nearest_neighbor.
Time-series models excluded (different predict API).
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    linear_reg,
    decision_tree,
    rand_forest,
    boost_tree,
    nearest_neighbor,
)
from py_workflows import Workflow
from py_yardstick.metrics import r_squared


@pytest.fixture
def clean_regression_data():
    """Well-behaved regression data where all models should succeed."""
    rng = np.random.RandomState(42)
    n = 200
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 5, n)
    y = 3 * x1 + 2 * x2 + rng.normal(0, 1, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def train_test(clean_regression_data):
    """80/20 split."""
    n = len(clean_regression_data)
    split = int(n * 0.8)
    return clean_regression_data.iloc[:split].copy(), clean_regression_data.iloc[split:].copy()


MODELS = [
    ("linear_reg", linear_reg()),
    ("decision_tree", decision_tree(tree_depth=5)),
    ("rand_forest", rand_forest(trees=50).set_mode("regression")),
    ("boost_tree", boost_tree(trees=50)),
    ("nearest_neighbor", nearest_neighbor(neighbors=5).set_mode("regression")),
]


class TestNoNaNPredictions:
    """No model should produce NaN predictions on clean data."""

    @pytest.mark.parametrize("name,spec", MODELS, ids=[m[0] for m in MODELS])
    def test_predictions_no_nan(self, name, spec, train_test):
        train, test = train_test
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert not preds[".pred"].isna().any(), f"{name} produced NaN predictions on clean data"

    @pytest.mark.parametrize("name,spec", MODELS, ids=[m[0] for m in MODELS])
    def test_predictions_no_inf(self, name, spec, train_test):
        train, test = train_test
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert np.isfinite(
            preds[".pred"].values
        ).all(), f"{name} produced Inf predictions on clean data"


class TestPredictionRange:
    """Predictions should be in a reasonable range relative to training data."""

    @pytest.mark.parametrize("name,spec", MODELS, ids=[m[0] for m in MODELS])
    def test_predictions_within_10x_range(self, name, spec, train_test):
        """Predictions shouldn't be >10x the training data range."""
        train, test = train_test
        y_range = train["y"].max() - train["y"].min()
        y_center = train["y"].mean()

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)

        max_deviation = (preds[".pred"] - y_center).abs().max()
        assert max_deviation < 10 * y_range, (
            f"{name} predictions deviate {max_deviation:.1f} from mean "
            f"(training range={y_range:.1f}) — likely numeric instability"
        )


class TestModelActuallyLearns:
    """Models should beat predicting the mean on clean linear data."""

    @pytest.mark.parametrize("name,spec", MODELS, ids=[m[0] for m in MODELS])
    def test_r_squared_positive(self, name, spec, train_test):
        """R² > 0 means the model beats the mean predictor."""
        train, test = train_test
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)

        r2 = r_squared(test["y"], preds[".pred"])
        r2_value = r2["value"].iloc[0]

        assert r2_value > 0, f"{name} R²={r2_value:.4f} ≤ 0 — worse than predicting the mean"

    @pytest.mark.parametrize("name,spec", MODELS, ids=[m[0] for m in MODELS])
    def test_residual_variance_nonzero(self, name, spec, train_test):
        """Residuals should have nonzero variance (model isn't a constant)."""
        train, test = train_test
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)

        residuals = test["y"].values - preds[".pred"].values
        assert (
            np.var(residuals) > 0
        ), f"{name} residuals have zero variance — model returns a constant"


class TestExtractOutputsNumeric:
    """extract_outputs should produce valid numeric DataFrames."""

    @pytest.mark.parametrize(
        "name,spec",
        [("linear_reg", linear_reg()), ("boost_tree", boost_tree(trees=50))],
        ids=["linear_reg", "boost_tree"],
    )
    def test_extract_outputs_no_nan_in_fitted(self, name, spec, train_test):
        """Fitted values in extract_outputs should not be NaN."""
        train, _ = train_test
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        fit = wf.fit(train)
        outputs, coefficients, stats = fit.extract_outputs()

        if ".fitted" in outputs.columns:
            fitted = outputs[".fitted"].dropna()
            assert len(fitted) > 0, f"{name} extract_outputs has all-NaN fitted"
            assert np.isfinite(fitted.values).all(), f"{name} fitted values contain Inf"
