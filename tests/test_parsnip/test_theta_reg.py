"""
Tests for theta_reg model specification

Tests cover:
- Model specification creation
- Fitting with different parameters
- Prediction
- Extract outputs with three-DataFrame structure
"""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

pytest.importorskip("statsforecast")

from py_parsnip import theta_reg  # noqa: E402


@pytest.fixture
def sample_ts_data():
    """Create sample time series data."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(50, 70, n)
    noise = np.random.normal(0, 1, n)
    y = trend + noise
    return pd.DataFrame({"date": dates, "sales": y})


@pytest.fixture
def sample_ts_data_seasonal():
    """Create sample time series with seasonality."""
    np.random.seed(42)
    n = 120  # 10 monthly cycles
    dates = pd.date_range("2020-01-01", periods=n, freq="ME")
    trend = np.linspace(50, 70, n)
    seasonality = 5 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = np.random.normal(0, 1, n)
    y = trend + seasonality + noise
    return pd.DataFrame({"date": dates, "sales": y})


class TestThetaSpec:
    """Test theta_reg() model specification."""

    def test_default_spec(self):
        spec = theta_reg()
        assert spec.model_type == "theta_reg"
        assert spec.engine == "statsforecast"
        assert spec.mode == "regression"
        assert spec.args["decomposition_type"] == "multiplicative"
        assert spec.args["seasonal_period"] is None

    def test_spec_with_seasonal(self):
        spec = theta_reg(seasonal_period=12)
        assert spec.args["seasonal_period"] == 12

    def test_spec_additive(self):
        spec = theta_reg(decomposition_type="additive")
        assert spec.args["decomposition_type"] == "additive"

    def test_spec_with_seasonal_and_decomposition(self):
        spec = theta_reg(seasonal_period=7, decomposition_type="additive")
        assert spec.args["seasonal_period"] == 7
        assert spec.args["decomposition_type"] == "additive"

    def test_invalid_decomposition_type_raises(self):
        with pytest.raises(ValueError, match="decomposition_type must be one of"):
            theta_reg(decomposition_type="Additive")

    def test_invalid_decomposition_type_misspelling_raises(self):
        with pytest.raises(ValueError, match="decomposition_type must be one of"):
            theta_reg(decomposition_type="additve")


class TestThetaFit:
    """Test fitting Theta models."""

    def test_fit_basic(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        assert fit is not None
        assert fit.spec.model_type == "theta_reg"
        assert "model" in fit.fit_data
        assert fit.fit_data["n_obs"] == len(sample_ts_data)

    def test_fit_with_seasonality(self, sample_ts_data_seasonal):
        spec = theta_reg(seasonal_period=12, decomposition_type="additive")
        fit = spec.fit(sample_ts_data_seasonal, formula="sales ~ date")
        assert fit is not None

    def test_fit_stores_fitted_values(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")
        assert "fitted" in fit.fit_data
        assert "residuals" in fit.fit_data
        assert len(fit.fit_data["fitted"]) == len(sample_ts_data)


class TestThetaPredict:
    """Test Theta predictions."""

    def test_predict_basic(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        last_date = sample_ts_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=10, freq="D")
        future = pd.DataFrame({"date": future_dates})

        preds = fit.predict(future)
        assert preds is not None
        assert ".pred" in preds.columns
        assert len(preds) == 10
        assert not preds[".pred"].isna().any()

    def test_predict_horizon_5(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        last_date = sample_ts_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=5, freq="D")
        future = pd.DataFrame({"date": future_dates})
        preds = fit.predict(future)
        assert len(preds) == 5


class TestThetaExtractOutputs:
    """Test Theta extract_outputs."""

    def test_extract_outputs_structure(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        assert isinstance(outputs, pd.DataFrame)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns

        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_model_type(self, sample_ts_data):
        spec = theta_reg()
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()
        model_type_row = stats[stats["metric"] == "model_type"]
        assert model_type_row.iloc[0]["value"] == "theta_reg"
