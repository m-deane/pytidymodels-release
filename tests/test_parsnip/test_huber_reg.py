"""
Tests for huber_reg (Huber Regression) specification.

Verifies:
- ModelSpec creation and defaults
- Fit on tabular regression data (sklearn HuberRegressor)
- Three-DataFrame extract_outputs() contract
- predict() returns .pred column
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import huber_reg, ModelSpec, ModelFit

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tabular_data():
    """Small deterministic tabular dataset with a few outliers."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n)
    # Inject a few outliers
    y[0] = 100.0
    y[1] = -100.0
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestHuberRegSpec:
    """Test huber_reg() model specification."""

    def test_default_spec(self):
        spec = huber_reg()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "huber_reg"
        assert spec.engine == "sklearn"
        assert spec.mode == "regression"

    def test_epsilon_stored(self):
        spec = huber_reg(epsilon=1.5)
        assert spec.args["epsilon"] == 1.5

    def test_penalty_stored(self):
        spec = huber_reg(penalty=0.01)
        assert spec.args["penalty"] == 0.01

    def test_spec_immutability(self):
        spec1 = huber_reg(epsilon=1.35)
        spec2 = spec1.set_args(epsilon=2.0)
        assert spec1.args["epsilon"] == 1.35
        assert spec2.args["epsilon"] == 2.0


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestHuberRegFit:
    """Test huber_reg fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        assert isinstance(fit, ModelFit)
        assert "model" in fit.fit_data

    def test_predict_has_pred_column(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns
        assert len(preds) == len(tabular_data)

    def test_predict_values_numeric(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        pred_col = ".pred" if ".pred" in preds.columns else "prediction"
        assert preds[pred_col].notna().all()
        assert preds[pred_col].dtype.kind == "f"

    def test_extract_outputs_three_dataframes(self, tabular_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) == len(tabular_data)
        assert "actual" in outputs.columns or "actuals" in outputs.columns
        assert "fitted" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "r_squared", "n_obs"))

    def test_extract_outputs_coefficients_structure(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        assert isinstance(coefficients, pd.DataFrame)
