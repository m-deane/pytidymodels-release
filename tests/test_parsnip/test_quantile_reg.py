"""
Tests for quantile_reg (Quantile Regression) specification.

Verifies:
- ModelSpec creation and defaults
- Fit on tabular regression data (sklearn QuantileRegressor)
- Three-DataFrame extract_outputs() contract
- predict() returns .pred column
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import quantile_reg, ModelSpec, ModelFit

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tabular_data():
    """Small deterministic tabular regression dataset."""
    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 5, n)
    # Heteroscedastic noise
    noise = rng.normal(0, 1 + 0.3 * x1, n)
    y = 5.0 + 2.0 * x1 + 1.0 * x2 + noise
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestQuantileRegSpec:
    """Test quantile_reg() model specification."""

    def test_default_spec(self):
        spec = quantile_reg()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "quantile_reg"
        assert spec.engine == "sklearn"
        assert spec.mode == "regression"

    def test_quantile_stored(self):
        spec = quantile_reg(quantile=0.9)
        assert spec.args["quantile"] == 0.9

    def test_default_quantile_is_median(self):
        spec = quantile_reg()
        assert spec.args["quantile"] == 0.5

    def test_penalty_stored(self):
        spec = quantile_reg(penalty=0.1)
        assert spec.args["penalty"] == 0.1

    def test_spec_immutability(self):
        spec1 = quantile_reg(quantile=0.5)
        spec2 = spec1.set_args(quantile=0.9)
        assert spec1.args["quantile"] == 0.5
        assert spec2.args["quantile"] == 0.9


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestQuantileRegFit:
    """Test quantile_reg fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns
        assert len(preds) == len(tabular_data)

    def test_predict_values_numeric(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        pred_col = ".pred" if ".pred" in preds.columns else "prediction"
        assert preds[pred_col].notna().all()
        assert preds[pred_col].dtype.kind == "f"

    def test_upper_quantile_larger_than_lower(self, tabular_data):
        """Predictions from q=0.9 should on average exceed q=0.1."""
        train = tabular_data.iloc[:60]
        test = tabular_data.iloc[60:]
        predictors = test[["x1", "x2"]]

        fit_low = quantile_reg(quantile=0.1).fit(train, "y ~ x1 + x2")
        fit_high = quantile_reg(quantile=0.9).fit(train, "y ~ x1 + x2")

        preds_low = fit_low.predict(predictors)
        preds_high = fit_high.predict(predictors)
        pred_col_low = ".pred" if ".pred" in preds_low.columns else "prediction"
        pred_col_high = ".pred" if ".pred" in preds_high.columns else "prediction"
        assert preds_high[pred_col_high].mean() > preds_low[pred_col_low].mean()

    def test_extract_outputs_three_dataframes(self, tabular_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) == len(tabular_data)
        assert "actual" in outputs.columns or "actuals" in outputs.columns
        assert "fitted" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "pinball_loss", "quantile", "n_obs"))

    def test_extract_outputs_coefficients_structure(self, tabular_data):
        spec = quantile_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        assert isinstance(coefficients, pd.DataFrame)
