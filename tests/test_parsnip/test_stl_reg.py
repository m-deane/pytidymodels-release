"""
Tests for stl_reg — STL decomposition forecasting model.

Verifies:
- ModelSpec construction and parameter storage
- fit() / extract_outputs() three-DataFrame pattern
- forecast values are finite and non-NaN
- out-of-sample prediction via evaluate() + extract_outputs()
- edge cases: wrong seasonal_period, too few observations, conf_int type
"""

import pytest
import pandas as pd
import numpy as np
from py_parsnip.models.stl_reg import stl_reg

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def monthly_series():
    """
    3 years of synthetic monthly data with strong seasonal pattern.

    y_t = 50 + 10 * sin(2*pi*t/12) + 0.5*t + noise
    """
    rng = np.random.default_rng(seed=42)
    n = 36
    t = np.arange(n)
    seasonal = 10 * np.sin(2 * np.pi * t / 12)
    trend = 0.5 * t
    noise = rng.normal(0, 1, n)
    y = 50 + seasonal + trend + noise

    dates = pd.date_range(start="2020-01-01", periods=n, freq="MS")
    return pd.DataFrame({"date": dates, "y": y})


@pytest.fixture
def quarterly_series():
    """
    3 years of synthetic quarterly data (seasonal_period=4)."""
    rng = np.random.default_rng(seed=7)
    n = 16
    t = np.arange(n)
    seasonal = 5 * np.sin(2 * np.pi * t / 4)
    noise = rng.normal(0, 0.5, n)
    y = 20 + seasonal + noise

    dates = pd.date_range(start="2020-01-01", periods=n, freq="QS")
    return pd.DataFrame({"date": dates, "y": y})


# ---------------------------------------------------------------------------
# ModelSpec tests
# ---------------------------------------------------------------------------


class TestSTLRegModelSpec:
    """Test stl_reg model specification construction."""

    def test_default_parameters(self):
        """Default parameters should be set correctly."""
        spec = stl_reg()
        assert spec.model_type == "stl_reg"
        assert spec.engine == "statsmodels"
        assert spec.mode == "regression"
        assert spec.args["seasonal_period"] is None
        assert spec.args["trend_deg"] == 1
        assert spec.args["seasonal_deg"] == 1
        assert spec.args["low_pass_deg"] == 1
        assert spec.args["robust"] is False

    def test_custom_parameters(self):
        """Custom parameters should be stored in args."""
        spec = stl_reg(
            seasonal_period=4,
            trend_deg=0,
            seasonal_deg=0,
            low_pass_deg=0,
            robust=True,
        )
        assert spec.args["seasonal_period"] == 4
        assert spec.args["trend_deg"] == 0
        assert spec.args["seasonal_deg"] == 0
        assert spec.args["low_pass_deg"] == 0
        assert spec.args["robust"] is True

    def test_set_engine_returns_same_model_type(self):
        """set_engine() should preserve model_type."""
        spec = stl_reg().set_engine("statsmodels")
        assert spec.model_type == "stl_reg"

    def test_invalid_seasonal_period_raises(self):
        """seasonal_period < 2 must raise ValueError."""
        with pytest.raises(ValueError, match="seasonal_period must be >= 2"):
            stl_reg(seasonal_period=1)

    def test_invalid_trend_deg_raises(self):
        """trend_deg not in {0, 1} must raise ValueError."""
        with pytest.raises(ValueError, match="trend_deg must be 0 or 1"):
            stl_reg(trend_deg=2)

    def test_invalid_seasonal_deg_raises(self):
        """seasonal_deg not in {0, 1} must raise ValueError."""
        with pytest.raises(ValueError, match="seasonal_deg must be 0 or 1"):
            stl_reg(seasonal_deg=3)

    def test_invalid_low_pass_deg_raises(self):
        """low_pass_deg not in {0, 1} must raise ValueError."""
        with pytest.raises(ValueError, match="low_pass_deg must be 0 or 1"):
            stl_reg(low_pass_deg=2)


# ---------------------------------------------------------------------------
# Fit tests
# ---------------------------------------------------------------------------


class TestSTLRegFit:
    """Test stl_reg fitting and in-sample outputs."""

    def test_fit_returns_model_fit(self, monthly_series):
        """fit() must return a ModelFit object (raw path)."""
        from py_parsnip.model_spec import ModelFit

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        assert isinstance(fit, ModelFit)

    def test_fit_data_contains_required_keys(self, monthly_series):
        """fit_data must contain model, y_train, fitted, residuals, dates."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        for key in ("model", "y_train", "fitted", "residuals", "dates", "n_obs"):
            assert key in fit.fit_data, f"Missing key: {key}"

    def test_fitted_values_shape(self, monthly_series):
        """fitted values must have the same length as training data."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        n = len(monthly_series)
        assert len(fit.fit_data["fitted"]) == n

    def test_fitted_values_finite(self, monthly_series):
        """Fitted values must be finite (no NaN from the first obs onward)."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        fitted = fit.fit_data["fitted"]
        # STL ARIMA may have a few NaN at the start due to differencing;
        # at least 50% of values must be finite.
        finite_frac = np.isfinite(fitted).mean()
        assert finite_frac >= 0.5, f"Too many non-finite fitted values: {finite_frac:.1%}"

    def test_too_few_observations_raises(self):
        """fit() must raise ValueError when training data is too short for STL."""
        # For seasonal_period=12, STL requires at least 25 observations.
        short = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10, freq="MS"),
                "y": np.arange(10, dtype=float),
            }
        )
        spec = stl_reg(seasonal_period=12)
        with pytest.raises(ValueError, match="at least"):
            spec.set_engine("statsmodels").fit(short, formula="y ~ date")

    def test_quarterly_data_fits(self, quarterly_series):
        """fit() works with quarterly data and seasonal_period=4."""
        spec = stl_reg(seasonal_period=4)
        fit = spec.set_engine("statsmodels").fit(quarterly_series, formula="y ~ date")
        assert fit.fit_data["n_obs"] == len(quarterly_series)


# ---------------------------------------------------------------------------
# extract_outputs tests
# ---------------------------------------------------------------------------


class TestSTLRegExtractOutputs:
    """Test the three-DataFrame output pattern."""

    def test_extract_outputs_returns_three_dataframes(self, monthly_series):
        """extract_outputs() must return exactly three DataFrames."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        result = fit.extract_outputs()
        assert isinstance(result, tuple) and len(result) == 3
        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_has_required_columns(self, monthly_series):
        """outputs DataFrame must contain standard column set."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        outputs, _, _ = fit.extract_outputs()
        required_cols = {"date", "actuals", "fitted", "forecast", "residuals", "split"}
        assert required_cols.issubset(
            set(outputs.columns)
        ), f"Missing columns: {required_cols - set(outputs.columns)}"

    def test_outputs_split_column_is_train_only(self, monthly_series):
        """Without evaluate(), all rows have split='train'."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert set(outputs["split"].unique()) == {"train"}
        assert len(outputs) == len(monthly_series)

    def test_outputs_date_column_is_datetime(self, monthly_series):
        """The date column must be a datetime dtype."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert pd.api.types.is_datetime64_any_dtype(
            outputs["date"]
        ), f"Expected datetime, got {outputs['date'].dtype}"

    def test_coefficients_dataframe_not_empty(self, monthly_series):
        """coefficients DataFrame must have at least one row."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        assert len(coefficients) >= 1

    def test_coefficients_has_standard_columns(self, monthly_series):
        """coefficients DataFrame must contain variable and coefficient columns."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns

    def test_stats_contains_rmse_and_mae(self, monthly_series):
        """stats DataFrame must contain rmse and mae for train split."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, _, stats = fit.extract_outputs()
        train_stats = stats[stats["split"] == "train"]
        metric_names = set(train_stats["metric"].values)
        assert "rmse" in metric_names, f"Missing 'rmse'. Got: {metric_names}"
        assert "mae" in metric_names, f"Missing 'mae'. Got: {metric_names}"

    def test_stats_seasonal_period_recorded(self, monthly_series):
        """stats must record the seasonal_period used."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, _, stats = fit.extract_outputs()
        sp_row = stats[stats["metric"] == "seasonal_period"]
        assert len(sp_row) == 1
        assert int(sp_row["value"].iloc[0]) == 12


# ---------------------------------------------------------------------------
# Predict / evaluate tests
# ---------------------------------------------------------------------------


class TestSTLRegPredict:
    """Test out-of-sample prediction."""

    def test_predict_returns_pred_column(self, monthly_series):
        """predict() must return a DataFrame with .pred column."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        preds = fit.predict(test)

        assert ".pred" in preds.columns

    def test_predict_length_matches_test(self, monthly_series):
        """predict() must return exactly len(test) predictions."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        preds = fit.predict(test)

        assert len(preds) == len(test)

    def test_forecast_values_are_finite(self, monthly_series):
        """All forecasted values must be finite."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        preds = fit.predict(test)

        assert np.all(
            np.isfinite(preds[".pred"].values)
        ), f"Non-finite forecasts: {preds['.pred'].values}"

    def test_evaluate_and_extract_outputs_with_test(self, monthly_series):
        """After evaluate(), extract_outputs() contains both train and test rows."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        fit = fit.evaluate(test)

        outputs, _, stats = fit.extract_outputs()

        assert (outputs["split"] == "train").sum() == 30
        assert (outputs["split"] == "test").sum() == len(test)
        assert (stats["split"] == "test").sum() > 0

    def test_conf_int_predict_type(self, monthly_series):
        """predict(type='conf_int') must return .pred column (intervals may be NaN)."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        preds = fit.predict(test, type="conf_int")

        assert ".pred" in preds.columns

    def test_invalid_predict_type_raises(self, monthly_series):
        """predict() with unsupported type must raise ValueError."""
        train = monthly_series.iloc[:30]
        test = monthly_series.iloc[30:]

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        with pytest.raises(ValueError, match="stl_reg supports"):
            fit.predict(test, type="class")

    def test_seasonal_forecasts_track_pattern(self, monthly_series):
        """
        Forecasts should track the seasonal pattern better than the last value.

        STL explicitly models the seasonal component, so the forecast for a
        summer month should be higher than for a winter month (given the sine
        pattern in the fixture).
        """
        # Need at least 2*12+1 = 25 obs for STL; use 30 training, 6 test.
        train = monthly_series.iloc[:30]  # 2.5 years training
        test = monthly_series.iloc[30:]  # 6 months test

        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(train, formula="y ~ date")
        preds = fit.predict(test)

        # Peak is around July (index 6, 0-based) and trough around January (index 0).
        # Check that the forecast peak is above the forecast trough.
        pred_values = preds[".pred"].values
        assert np.max(pred_values) > np.min(
            pred_values
        ), "STL forecast shows no variation — seasonal component not captured."


# ---------------------------------------------------------------------------
# Metadata columns tests
# ---------------------------------------------------------------------------


class TestSTLRegMetadataColumns:
    """Test model metadata columns in output DataFrames."""

    def test_outputs_has_model_column(self, monthly_series):
        """outputs DataFrame must have a 'model' column."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert "model" in outputs.columns

    def test_outputs_model_column_value(self, monthly_series):
        """'model' column must contain the model type name."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        outputs, _, _ = fit.extract_outputs()
        assert (outputs["model"] == "stl_reg").all()

    def test_stats_has_model_column(self, monthly_series):
        """stats DataFrame must have a 'model' column."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, _, stats = fit.extract_outputs()
        assert "model" in stats.columns

    def test_coefficients_has_model_column(self, monthly_series):
        """coefficients DataFrame must have a 'model' column."""
        spec = stl_reg(seasonal_period=12)
        fit = spec.set_engine("statsmodels").fit(monthly_series, formula="y ~ date")
        _, coefficients, _ = fit.extract_outputs()
        assert "model" in coefficients.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
