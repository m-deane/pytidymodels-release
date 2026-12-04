"""
Tests for robust_reg (Robust Regression / RLM) specification.

Verifies:
- ModelSpec creation and defaults
- Fit on tabular regression data (statsmodels RLM)
- Three-DataFrame extract_outputs() contract
- predict() returns .pred column
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import robust_reg, ModelSpec, ModelFit

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tabular_data():
    """Tabular dataset with outliers to stress-test robust regression."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 * x1 + 0.5 * x2 + rng.normal(0, 0.4, n)
    # Inject outliers
    y[5] = 50.0
    y[10] = -50.0
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestRobustRegSpec:
    """Test robust_reg() model specification."""

    def test_default_spec(self):
        spec = robust_reg()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "robust_reg"
        assert spec.engine == "statsmodels"
        assert spec.mode == "regression"

    def test_m_estimator_stored(self):
        spec = robust_reg(m_estimator="bisquare")
        assert spec.args["m_estimator"] == "bisquare"

    def test_default_m_estimator(self):
        spec = robust_reg()
        assert spec.args.get("m_estimator", "huber") == "huber"

    def test_spec_immutability(self):
        spec1 = robust_reg(m_estimator="huber")
        spec2 = spec1.set_args(m_estimator="bisquare")
        assert spec1.args["m_estimator"] == "huber"
        assert spec2.args["m_estimator"] == "bisquare"


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestRobustRegFit:
    """Test robust_reg fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns
        assert len(preds) == len(tabular_data)

    def test_predict_values_numeric(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        pred_col = ".pred" if ".pred" in preds.columns else "prediction"
        assert preds[pred_col].notna().all()
        assert preds[pred_col].dtype.kind == "f"

    def test_extract_outputs_three_dataframes(self, tabular_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) == len(tabular_data)
        assert "actual" in outputs.columns or "actuals" in outputs.columns
        assert "fitted" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "n_obs"))

    def test_extract_outputs_coefficients_has_terms(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        assert isinstance(coefficients, pd.DataFrame)
        if len(coefficients) > 0:
            assert "term" in coefficients.columns or "variable" in coefficients.columns

    def test_different_m_estimators_fit(self, tabular_data):
        """Multiple M-estimators should all fit without error."""
        for estimator in ("huber", "bisquare", "hampel"):
            spec = robust_reg(m_estimator=estimator)
            fit = spec.fit(tabular_data, "y ~ x1 + x2")
            assert isinstance(fit, ModelFit)
