"""
Tests for croston_reg model specification

Tests cover:
- Model specification creation with different methods
- Fitting with intermittent demand data (lots of zeros)
- Prediction
- Extract outputs with three-DataFrame structure
- All three variants: classic, optimized, sba
"""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

pytest.importorskip("statsforecast")

from py_parsnip import croston_reg  # noqa: E402


@pytest.fixture
def intermittent_demand_data():
    """Create intermittent demand data with many zeros."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    # Intermittent demand: ~80% zeros
    demand = np.zeros(n)
    non_zero_idx = np.random.choice(n, size=20, replace=False)
    demand[non_zero_idx] = np.random.poisson(5, size=20).astype(float)
    return pd.DataFrame({"date": dates, "demand": demand})


@pytest.fixture
def sparse_demand_data():
    """Create very sparse demand data."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    # Very sparse: demand every ~10 periods
    demand = np.zeros(n)
    demand[::10] = np.random.poisson(3, size=10).astype(float)
    return pd.DataFrame({"date": dates, "demand": demand})


class TestCrostonSpec:
    """Test croston_reg() model specification."""

    def test_default_spec(self):
        spec = croston_reg()
        assert spec.model_type == "croston_reg"
        assert spec.engine == "statsforecast"
        assert spec.mode == "regression"
        assert spec.args["method"] == "classic"

    def test_spec_optimized(self):
        spec = croston_reg(method="optimized")
        assert spec.args["method"] == "optimized"

    def test_spec_sba(self):
        spec = croston_reg(method="sba")
        assert spec.args["method"] == "sba"

    def test_spec_invalid_method(self):
        with pytest.raises(ValueError, match="method must be one of"):
            croston_reg(method="invalid")


class TestCrostonFit:
    """Test fitting Croston models."""

    def test_fit_classic(self, intermittent_demand_data):
        spec = croston_reg(method="classic")
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        assert fit is not None
        assert fit.spec.model_type == "croston_reg"
        assert "model" in fit.fit_data
        assert fit.fit_data["n_obs"] == len(intermittent_demand_data)

    def test_fit_optimized(self, intermittent_demand_data):
        spec = croston_reg(method="optimized")
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        assert fit is not None

    def test_fit_sba(self, intermittent_demand_data):
        spec = croston_reg(method="sba")
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        assert fit is not None

    def test_fit_stores_training_data(self, intermittent_demand_data):
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        assert "y_train" in fit.fit_data
        assert "fitted" in fit.fit_data
        assert "residuals" in fit.fit_data
        assert len(fit.fit_data["y_train"]) == len(intermittent_demand_data)

    def test_fit_sparse_demand(self, sparse_demand_data):
        spec = croston_reg()
        fit = spec.fit(sparse_demand_data, formula="demand ~ date")
        assert fit is not None


class TestCrostonPredict:
    """Test Croston predictions."""

    def test_predict_basic(self, intermittent_demand_data):
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        last_date = intermittent_demand_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=10, freq="D")
        future = pd.DataFrame({"date": future_dates})

        preds = fit.predict(future)
        assert preds is not None
        assert ".pred" in preds.columns
        assert len(preds) == 10
        assert not preds[".pred"].isna().any()

    def test_predict_non_negative(self, intermittent_demand_data):
        """Croston should predict non-negative demand."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        last_date = intermittent_demand_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=10, freq="D")
        future = pd.DataFrame({"date": future_dates})

        preds = fit.predict(future)
        assert (preds[".pred"] >= 0).all()

    def test_predict_constant_forecast(self, intermittent_demand_data):
        """Croston produces flat forecasts (no trend)."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        last_date = intermittent_demand_data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=10, freq="D")
        future = pd.DataFrame({"date": future_dates})

        preds = fit.predict(future)
        # Croston produces constant forecasts
        assert len(preds[".pred"].unique()) == 1


class TestCrostonExtractOutputs:
    """Test Croston extract_outputs."""

    def test_extract_outputs_structure(self, intermittent_demand_data):
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        outputs, coefficients, stats = fit.extract_outputs()

        assert isinstance(outputs, pd.DataFrame)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns

        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_extract_outputs_zero_fraction(self, intermittent_demand_data):
        """Check that zero_fraction statistic is reported."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        outputs, coefficients, stats = fit.extract_outputs()
        zf_row = stats[stats["metric"] == "zero_fraction"]
        assert len(zf_row) == 1
        assert zf_row.iloc[0]["value"] > 0  # Should have many zeros

    def test_extract_outputs_method(self, intermittent_demand_data):
        """Check method is recorded in stats."""
        spec = croston_reg(method="sba")
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")

        outputs, coefficients, stats = fit.extract_outputs()
        method_row = stats[stats["metric"] == "method"]
        assert len(method_row) == 1
        assert method_row.iloc[0]["value"] == "sba"


class TestCrostonConfInt:
    """Test Croston prediction intervals (F-085)."""

    def _future(self, data, periods=10):
        last_date = data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=periods, freq="D")
        return pd.DataFrame({"date": future_dates})

    def test_conf_int_returns_interval_columns(self, intermittent_demand_data):
        """type='conf_int' must expose .pred_lower and .pred_upper."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        future = self._future(intermittent_demand_data)

        preds = fit.predict(future, type="conf_int")
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert len(preds) == len(future)

    def test_conf_int_lower_le_pred_le_upper(self, intermittent_demand_data):
        """Interval must bracket the point forecast monotonically."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        future = self._future(intermittent_demand_data)

        preds = fit.predict(future, type="conf_int")
        assert (preds[".pred_lower"] <= preds[".pred"]).all()
        assert (preds[".pred"] <= preds[".pred_upper"]).all()

    def test_conf_int_no_nans(self, intermittent_demand_data):
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        future = self._future(intermittent_demand_data)

        preds = fit.predict(future, type="conf_int")
        assert not preds[".pred_lower"].isna().any()
        assert not preds[".pred_upper"].isna().any()

    def test_numeric_still_supported(self, intermittent_demand_data):
        """type='numeric' remains the default and unchanged."""
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        future = self._future(intermittent_demand_data)

        preds = fit.predict(future, type="numeric")
        assert ".pred" in preds.columns
        assert ".pred_lower" not in preds.columns
        assert ".pred_upper" not in preds.columns

    def test_invalid_type_rejected(self, intermittent_demand_data):
        spec = croston_reg()
        fit = spec.fit(intermittent_demand_data, formula="demand ~ date")
        future = self._future(intermittent_demand_data)

        with pytest.raises(ValueError, match="croston_reg supports"):
            fit.predict(future, type="quantile")


class TestCrostonAlpha:
    """Regression tests: croston_reg(alpha=...) must actually control the SES
    smoothing used by method='classic'/'sba' (previously a dead parameter)."""

    def test_alpha_changes_fitted_values_classic(self, intermittent_demand_data):
        fit_a = croston_reg(method="classic", alpha=0.05).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        fit_b = croston_reg(method="classic", alpha=0.95).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        assert not np.allclose(fit_a.fit_data["fitted"], fit_b.fit_data["fitted"], equal_nan=True)

    def test_alpha_changes_forecast_classic(self, intermittent_demand_data):
        future = self._future_from(intermittent_demand_data)
        fit_a = croston_reg(method="classic", alpha=0.05).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        fit_b = croston_reg(method="classic", alpha=0.95).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        preds_a = fit_a.predict(future)[".pred"].values
        preds_b = fit_b.predict(future)[".pred"].values
        assert not np.allclose(preds_a, preds_b)

    def test_alpha_changes_fitted_values_sba(self, intermittent_demand_data):
        fit_a = croston_reg(method="sba", alpha=0.05).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        fit_b = croston_reg(method="sba", alpha=0.95).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        assert not np.allclose(fit_a.fit_data["fitted"], fit_b.fit_data["fitted"], equal_nan=True)

    def test_alpha_changes_forecast_sba(self, intermittent_demand_data):
        future = self._future_from(intermittent_demand_data)
        fit_a = croston_reg(method="sba", alpha=0.05).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        fit_b = croston_reg(method="sba", alpha=0.95).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        preds_a = fit_a.predict(future)[".pred"].values
        preds_b = fit_b.predict(future)[".pred"].values
        assert not np.allclose(preds_a, preds_b)

    def test_alpha_none_reproduces_default_behavior(self, intermittent_demand_data):
        """alpha=None must be byte-identical to statsforecast's own hardcoded
        alpha=0.1 default (no regression in the untouched default path)."""
        from statsforecast.models import CrostonClassic

        y = intermittent_demand_data["demand"].values.astype(float)
        reference = CrostonClassic()
        reference.fit(y)
        reference_fitted = reference.predict_in_sample()["fitted"]

        fit_default = croston_reg(method="classic", alpha=None).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        assert np.allclose(fit_default.fit_data["fitted"], reference_fitted, equal_nan=True)

    def test_alpha_out_of_range_raises(self, intermittent_demand_data):
        with pytest.raises(ValueError, match="alpha must be in"):
            croston_reg(method="classic", alpha=1.5).fit(
                intermittent_demand_data, formula="demand ~ date"
            )

    def test_alpha_zero_raises(self, intermittent_demand_data):
        with pytest.raises(ValueError, match="alpha must be in"):
            croston_reg(method="classic", alpha=0.0).fit(
                intermittent_demand_data, formula="demand ~ date"
            )

    def test_alpha_optimized_warns_and_ignored(self, intermittent_demand_data):
        with pytest.warns(UserWarning, match="ignored"):
            fit = croston_reg(method="optimized", alpha=0.3).fit(
                intermittent_demand_data, formula="demand ~ date"
            )
        # effective alpha recorded as None (not applied) despite the request
        assert fit.fit_data["alpha"] is None
        assert fit.fit_data["alpha_requested"] == 0.3

    def test_alpha_recorded_in_stats(self, intermittent_demand_data):
        fit = croston_reg(method="classic", alpha=0.37).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        _, _, stats = fit.extract_outputs()
        alpha_row = stats[stats["metric"] == "alpha"]
        assert len(alpha_row) == 1
        assert alpha_row.iloc[0]["value"] == pytest.approx(0.37)

    def test_alpha_none_recorded_as_nan_in_stats(self, intermittent_demand_data):
        fit = croston_reg(method="classic", alpha=None).fit(
            intermittent_demand_data, formula="demand ~ date"
        )
        _, _, stats = fit.extract_outputs()
        alpha_row = stats[stats["metric"] == "alpha"]
        assert len(alpha_row) == 1
        assert pd.isna(alpha_row.iloc[0]["value"])

    @staticmethod
    def _future_from(data, periods=10):
        last_date = data["date"].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=periods, freq="D")
        return pd.DataFrame({"date": future_dates})
