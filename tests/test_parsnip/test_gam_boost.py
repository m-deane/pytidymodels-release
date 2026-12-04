"""
Tests for gam_boost (GAM + XGBoost hybrid) specification.

Requires: pygam and xgboost (skipped gracefully when either is absent).

Verifies:
- ModelSpec creation and defaults
- Fit on tabular regression data (the standard/non-time-series path)
- Three-DataFrame extract_outputs() contract
- predict() returns .pred column
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

# Both pygam and xgboost are needed; skip if either is missing
if importlib.util.find_spec("pygam") is None:
    pytest.skip(
        'pygam is not installed. Install with: pip install "py-tidymodels[gam]"',
        allow_module_level=True,
    )
if importlib.util.find_spec("xgboost") is None:
    pytest.skip("xgboost not installed", allow_module_level=True)

from py_parsnip import gam_boost, ModelSpec, ModelFit  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tabular_data():
    """Small deterministic tabular dataset for GAM+XGBoost."""
    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.uniform(-3, 3, n)
    x2 = rng.uniform(-3, 3, n)
    # Non-linear response to exercise GAM
    y = np.sin(x1) + 0.5 * x2**2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


class TestGAMBoostSpec:
    """Test gam_boost() model specification."""

    def test_default_spec(self):
        spec = gam_boost()
        assert isinstance(spec, ModelSpec)
        assert spec.model_type == "gam_boost"
        assert spec.engine == "hybrid_gam_xgboost"
        assert spec.mode == "regression"

    def test_trees_stored(self):
        spec = gam_boost(trees=50)
        assert spec.args["trees"] == 50

    def test_n_splines_stored(self):
        spec = gam_boost(n_splines=15)
        assert spec.args["n_splines"] == 15

    def test_learn_rate_stored(self):
        spec = gam_boost(learn_rate=0.1)
        assert spec.args["learn_rate"] == 0.1

    def test_spec_immutability(self):
        spec1 = gam_boost(trees=100)
        spec2 = spec1.set_args(trees=50)
        assert spec1.args["trees"] == 100
        assert spec2.args["trees"] == 50


# ---------------------------------------------------------------------------
# Fit / predict / extract_outputs tests
# ---------------------------------------------------------------------------


class TestGAMBoostFit:
    """Test gam_boost fit, predict, and extract_outputs."""

    def test_fit_returns_model_fit(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        assert isinstance(fit, ModelFit)
        assert "gam_model" in fit.fit_data or "model" in fit.fit_data

    def test_predict_has_pred_column(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        assert isinstance(preds, pd.DataFrame)
        # Engines may return '.pred' or 'prediction'; both are acceptable
        assert ".pred" in preds.columns or "prediction" in preds.columns
        assert len(preds) == len(tabular_data)

    def test_predict_values_numeric(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        preds = fit.predict(tabular_data[["x1", "x2"]])
        pred_col = ".pred" if ".pred" in preds.columns else "prediction"
        assert preds[pred_col].notna().all()
        assert preds[pred_col].dtype.kind == "f"

    def test_extract_outputs_three_dataframes(self, tabular_data):
        """Three-DataFrame contract: (outputs, coefficients, stats) all DataFrames."""
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        result = fit.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_outputs_has_rows(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert len(outputs) == len(tabular_data)
        assert "actual" in outputs.columns or "actuals" in outputs.columns
        assert "fitted" in outputs.columns

    def test_extract_outputs_stats_has_metric(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, _, stats = fit.extract_outputs()
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert len(stats) > 0
        metrics = stats["metric"].tolist()
        assert any(m in metrics for m in ("rmse", "mae", "r_squared", "n_obs"))

    def test_extract_outputs_coefficients_is_dataframe(self, tabular_data):
        spec = gam_boost(trees=10, n_splines=5)
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        assert isinstance(coefficients, pd.DataFrame)
