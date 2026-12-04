"""
Tests for bayesian_ridge model specification.

Verifies:
- ModelSpec creation and defaults
- Fit on tabular regression data
- Three-DataFrame extract_outputs() contract
- predict() returns .pred column
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import bayesian_ridge, ModelSpec, ModelFit

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tabular_data():
    """Small deterministic tabular regression dataset."""
    rng = np.random.default_rng(42)
    n = 50
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestBayesianRidgeSpec:
    """Test bayesian_ridge() model specification."""

    def test_default_spec(self):
        spec = bayesian_ridge()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "bayesian_ridge"
        assert spec.engine == "sklearn"
        assert spec.mode == "regression"

    def test_custom_priors(self):
        spec = bayesian_ridge(alpha_1=1e-4, lambda_1=1e-4)
        assert spec.args["alpha_1"] == 1e-4
        assert spec.args["lambda_1"] == 1e-4

    def test_spec_immutability(self):
        spec1 = bayesian_ridge(alpha_1=1e-6)
        spec2 = spec1.set_args(alpha_1=1e-4)
        assert spec1.args["alpha_1"] == 1e-6
        assert spec2.args["alpha_1"] == 1e-4


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestBayesianRidgeFit:
    """Test bayesian_ridge fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns
        assert len(preds) == len(tabular_data)

    def test_predict_values_numeric(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        pred_col = ".pred" if ".pred" in preds.columns else "prediction"
        assert preds[pred_col].notna().all()
        assert preds[pred_col].dtype.kind == "f"

    def test_extract_outputs_three_dataframes(self, tabular_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_columns(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        # Must contain observation-level info
        assert "actual" in outputs.columns or "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert len(outputs) == len(tabular_data)

    def test_extract_outputs_stats_has_metric(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        # Should include at least one performance metric
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "r_squared", "n_obs"))

    def test_extract_outputs_coefficients_structure(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        # coefficients may be empty for some engines but must be a DataFrame
        assert isinstance(coefficients, pd.DataFrame)
        if len(coefficients) > 0:
            assert "term" in coefficients.columns or "variable" in coefficients.columns
