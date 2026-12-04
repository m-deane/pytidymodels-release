"""
Tests for tbats_reg model specification

Tests cover:
- Model specification creation
- Fitting with different seasonal periods
- Prediction (forecast)
- Extract outputs with three-DataFrame structure
- Short series handling
- Multiple seasonal periods
"""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

pytest.importorskip("statsforecast")

from py_parsnip import tbats_reg  # noqa: E402


@pytest.fixture
def sample_ts_data():
    """Create sample time series data with weekly seasonality."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(50, 70, n)
    seasonality = 5 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = np.random.normal(0, 1, n)
    y = trend + seasonality + noise
    return pd.DataFrame({"date": dates, "sales": y})


@pytest.fixture
def sample_ts_data_short():
    """Create short time series data."""
    np.random.seed(42)
    n = 30
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    y = np.cumsum(np.random.randn(n)) + 50
    return pd.DataFrame({"date": dates, "sales": y})


class TestTBATSSpec:
    """Test tbats_reg() model specification."""

    def test_default_spec(self):
        spec = tbats_reg()
        assert spec.model_type == "tbats_reg"
        assert spec.engine == "statsforecast"
        assert spec.mode == "regression"
        assert spec.args["seasonal_period"] is None

    def test_spec_with_seasonal_period(self):
        spec = tbats_reg(seasonal_period=[7])
        assert spec.args["seasonal_period"] == [7]

    def test_spec_multi_seasonal(self):
        spec = tbats_reg(seasonal_period=[7, 365])
        assert spec.args["seasonal_period"] == [7, 365]

    def test_spec_integer_seasonal_normalized(self):
        spec = tbats_reg(seasonal_period=7)
        assert spec.args["seasonal_period"] == [7]

    def test_spec_with_options(self):
        spec = tbats_reg(
            seasonal_period=[7],
            use_box_cox=False,
            use_trend=False,
            use_arma_errors=True,
            use_damped_trend=True,
        )
        assert spec.args["use_box_cox"] is False
        assert spec.args["use_trend"] is False
        assert spec.args["use_arma_errors"] is True
        assert spec.args["use_damped_trend"] is True

    def test_spec_set_engine(self):
        spec = tbats_reg(seasonal_period=[7])
        assert spec.engine == "statsforecast"


class TestTBATSFit:
    """Test fitting TBATS models."""

    def test_fit_basic(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        assert fit is not None
        assert fit.spec.model_type == "tbats_reg"
        assert fit.fit_data is not None
        assert "model" in fit.fit_data
        assert fit.fit_data["n_obs"] == len(sample_ts_data)

    def test_fit_no_seasonality(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[1])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")
        assert fit is not None
        assert fit.fit_data["n_obs"] == len(sample_ts_data)

    def test_fit_with_arma_errors(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7], use_arma_errors=True)
        fit = spec.fit(sample_ts_data, formula="sales ~ date")
        assert fit is not None

    def test_fit_short_series(self, sample_ts_data_short):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data_short, formula="sales ~ date")
        assert fit is not None
        assert fit.fit_data["n_obs"] == len(sample_ts_data_short)

    def test_fit_stores_fitted_values(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")
        assert "fitted" in fit.fit_data
        assert "residuals" in fit.fit_data
        assert len(fit.fit_data["fitted"]) == len(sample_ts_data)
        assert len(fit.fit_data["residuals"]) == len(sample_ts_data)


class TestTBATSPredict:
    """Test TBATS predictions."""

    def test_predict_basic(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        # Create future data
        last_date = sample_ts_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=10, freq="D")
        future = pd.DataFrame({"date": future_dates})

        preds = fit.predict(future)
        assert preds is not None
        assert ".pred" in preds.columns
        assert len(preds) == 10
        assert not preds[".pred"].isna().any()

    def test_predict_different_horizons(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        for h in [1, 5, 20]:
            last_date = sample_ts_data["date"].max()
            future_dates = pd.date_range(last_date + timedelta(days=1), periods=h, freq="D")
            future = pd.DataFrame({"date": future_dates})
            preds = fit.predict(future)
            assert len(preds) == h


class TestTBATSExtractOutputs:
    """Test TBATS extract_outputs."""

    def test_extract_outputs_structure(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        # Outputs DataFrame
        assert isinstance(outputs, pd.DataFrame)
        assert "date" in outputs.columns
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns
        assert "model" in outputs.columns

        # Coefficients DataFrame
        assert isinstance(coefficients, pd.DataFrame)
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns

        # Stats DataFrame
        assert isinstance(stats, pd.DataFrame)
        assert "metric" in stats.columns
        assert "value" in stats.columns

    def test_extract_outputs_metrics(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        # Check train metrics exist
        train_stats = stats[stats["split"] == "train"]
        metric_names = train_stats["metric"].tolist()
        assert "rmse" in metric_names
        assert "mae" in metric_names

    def test_extract_outputs_model_info(self, sample_ts_data):
        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(sample_ts_data, formula="sales ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        model_type_row = stats[stats["metric"] == "model_type"]
        assert len(model_type_row) == 1
        assert model_type_row.iloc[0]["value"] == "tbats_reg"
