"""
Tests for quantile forecasting across time series engines.

Tests cover:
- TimeSeriesEngine ABC alpha parameter support
- TBATS quantile predictions (statsforecast)
- Theta quantile predictions (statsforecast)
- ARIMA quantile predictions (statsmodels)
- ETS quantile predictions (statsmodels)
- XGBoost/LightGBM quantile column naming
- quantile_score metric
- Helper functions (_normalize_alpha, _alpha_to_col_name, _alpha_to_level)
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ============================================================================
# Helper function tests
# ============================================================================


class TestHelperFunctions:
    """Test shared quantile helper utilities."""

    def test_normalize_alpha_single_float(self):
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha(0.1)
        assert result == [0.1]

    def test_normalize_alpha_list(self):
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha([0.9, 0.1, 0.5])
        assert result == [0.1, 0.5, 0.9]  # sorted

    def test_normalize_alpha_none(self):
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha(None)
        assert result is None

    def test_normalize_alpha_invalid(self):
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        with pytest.raises(ValueError, match="between 0 and 1"):
            _normalize_alpha(1.5)

    def test_normalize_alpha_boundary_values(self):
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha([0.0, 1.0])
        assert result == [0.0, 1.0]

    def test_alpha_to_col_name_integer_pct(self):
        from py_parsnip.engines.base_ts_engine import _alpha_to_col_name

        assert _alpha_to_col_name(0.1) == ".pred_q10"
        assert _alpha_to_col_name(0.5) == ".pred_q50"
        assert _alpha_to_col_name(0.9) == ".pred_q90"
        assert _alpha_to_col_name(0.05) == ".pred_q05"

    def test_alpha_to_col_name_fractional_pct(self):
        from py_parsnip.engines.base_ts_engine import _alpha_to_col_name

        assert _alpha_to_col_name(0.025) == ".pred_q2.5"
        assert _alpha_to_col_name(0.975) == ".pred_q97.5"

    def test_alpha_to_level(self):
        from py_parsnip.engines.base_ts_engine import _alpha_to_level

        # alpha=0.1 -> 10th percentile, symmetric level = 80% (from 10 to 90)
        assert _alpha_to_level(0.1) == pytest.approx(80.0)
        # alpha=0.05 -> 5th percentile, symmetric level = 90%
        assert _alpha_to_level(0.05) == pytest.approx(90.0)
        # alpha=0.5 -> median, no interval needed
        assert _alpha_to_level(0.5) == 0
        # alpha=0.9 -> 90th percentile
        assert _alpha_to_level(0.9) == pytest.approx(80.0)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def ts_data():
    """Create simple time series data for testing."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    values = 100 + np.cumsum(np.random.randn(n) * 2) + np.sin(np.arange(n) * 2 * np.pi / 7) * 5
    return pd.DataFrame({"date": dates, "value": values})


@pytest.fixture
def ts_train_test(ts_data):
    """Split ts_data into train and test."""
    train = ts_data.iloc[:80].copy()
    test = ts_data.iloc[80:].copy()
    return train, test


@pytest.fixture
def regression_data():
    """Create simple regression data for gradient boosting tests."""
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 3)
    y = 2 * X[:, 0] + 3 * X[:, 1] - X[:, 2] + np.random.randn(n) * 0.5
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    df["y"] = y
    return df


# ============================================================================
# TBATS quantile tests
# ============================================================================


class TestTBATSQuantile:
    """Test quantile predictions for TBATS engine."""

    def test_tbats_quantile_single_alpha(self, ts_train_test):
        """Test TBATS with a single quantile level."""
        train, test = ts_train_test
        from py_parsnip.models.tbats_reg import tbats_reg

        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=0.1)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert len(preds) == len(test)

    def test_tbats_quantile_multi_alpha(self, ts_train_test):
        """Test TBATS with multiple quantile levels."""
        train, test = ts_train_test
        from py_parsnip.models.tbats_reg import tbats_reg

        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.1, 0.5, 0.9])

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q90" in preds.columns
        assert len(preds) == len(test)
        # Lower quantile should be <= upper quantile
        assert (preds[".pred_q10"] <= preds[".pred_q90"]).all()

    def test_tbats_quantile_requires_alpha(self, ts_train_test):
        """Test that type='quantile' requires alpha parameter."""
        train, test = ts_train_test
        from py_parsnip.models.tbats_reg import tbats_reg

        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(train, "value ~ date")
        with pytest.raises(ValueError, match="alpha parameter is required"):
            fit.predict(test, type="quantile")

    def test_tbats_quantile_invalid_type(self, ts_train_test):
        """Test that invalid type raises error."""
        train, test = ts_train_test
        from py_parsnip.models.tbats_reg import tbats_reg

        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(train, "value ~ date")
        with pytest.raises(ValueError, match="supports type"):
            fit.predict(test, type="invalid_type")

    def test_tbats_numeric_still_works(self, ts_train_test):
        """Test that type='numeric' still works after changes."""
        train, test = ts_train_test
        from py_parsnip.models.tbats_reg import tbats_reg

        spec = tbats_reg(seasonal_period=[7])
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(test)


# ============================================================================
# Theta quantile tests
# ============================================================================


class TestThetaQuantile:
    """Test quantile predictions for Theta engine."""

    def test_theta_quantile_single_alpha(self, ts_train_test):
        """Test Theta with a single quantile level."""
        train, test = ts_train_test
        from py_parsnip.models.theta_reg import theta_reg

        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=0.1)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert len(preds) == len(test)

    def test_theta_quantile_multi_alpha(self, ts_train_test):
        """Test Theta with multiple quantile levels."""
        train, test = ts_train_test
        from py_parsnip.models.theta_reg import theta_reg

        spec = theta_reg(seasonal_period=7)
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.1, 0.5, 0.9])

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q90" in preds.columns
        assert len(preds) == len(test)
        assert (preds[".pred_q10"] <= preds[".pred_q90"]).all()


# ============================================================================
# ARIMA quantile tests
# ============================================================================


class TestARIMAQuantile:
    """Test quantile predictions for ARIMA engine."""

    def test_arima_quantile_single_alpha(self, ts_train_test):
        """Test ARIMA with a single quantile level."""
        train, test = ts_train_test
        from py_parsnip.models.arima_reg import arima_reg

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=0.1)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert len(preds) == len(test)
        # Lower quantile should be < point forecast
        assert (preds[".pred_q10"] < preds[".pred"]).all()

    def test_arima_quantile_multi_alpha(self, ts_train_test):
        """Test ARIMA with multiple quantile levels."""
        train, test = ts_train_test
        from py_parsnip.models.arima_reg import arima_reg

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.05, 0.25, 0.5, 0.75, 0.95])

        assert ".pred" in preds.columns
        assert ".pred_q05" in preds.columns
        assert ".pred_q25" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q75" in preds.columns
        assert ".pred_q95" in preds.columns
        assert len(preds) == len(test)
        # Quantile ordering
        assert (preds[".pred_q05"] <= preds[".pred_q25"]).all()
        assert (preds[".pred_q25"] <= preds[".pred_q75"]).all()
        assert (preds[".pred_q75"] <= preds[".pred_q95"]).all()

    def test_arima_quantile_requires_alpha(self, ts_train_test):
        """Test that type='quantile' requires alpha parameter."""
        train, test = ts_train_test
        from py_parsnip.models.arima_reg import arima_reg

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        fit = spec.fit(train, "value ~ date")
        with pytest.raises(ValueError, match="alpha parameter is required"):
            fit.predict(test, type="quantile")

    def test_arima_conf_int_still_works(self, ts_train_test):
        """Test that type='conf_int' still works after changes."""
        train, test = ts_train_test
        from py_parsnip.models.arima_reg import arima_reg

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="conf_int")
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns


# ============================================================================
# ETS (Exponential Smoothing) quantile tests
# ============================================================================


class TestETSQuantile:
    """Test quantile predictions for Exponential Smoothing engine."""

    def test_ets_quantile_single_alpha(self, ts_train_test):
        """Test ETS with a single quantile level."""
        train, test = ts_train_test
        from py_parsnip.models.exp_smoothing import exp_smoothing

        spec = exp_smoothing()
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=0.1)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert len(preds) == len(test)

    def test_ets_quantile_multi_alpha(self, ts_train_test):
        """Test ETS with multiple quantile levels."""
        train, test = ts_train_test
        from py_parsnip.models.exp_smoothing import exp_smoothing

        spec = exp_smoothing()
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.1, 0.5, 0.9])

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q90" in preds.columns
        assert len(preds) == len(test)

    def test_ets_quantile_requires_alpha(self, ts_train_test):
        """Test that type='quantile' requires alpha parameter."""
        train, test = ts_train_test
        from py_parsnip.models.exp_smoothing import exp_smoothing

        spec = exp_smoothing()
        fit = spec.fit(train, "value ~ date")
        with pytest.raises(ValueError, match="alpha parameter is required"):
            fit.predict(test, type="quantile")


# ============================================================================
# XGBoost quantile column naming tests
# ============================================================================


class TestXGBoostQuantileColumns:
    """Test that XGBoost uses standardized quantile column naming."""

    def test_xgboost_quantile_column_names(self, regression_data):
        """Test that XGBoost produces standardized column names."""
        from py_parsnip.models.boost_tree import boost_tree

        spec = boost_tree(trees=10, quantiles=[0.1, 0.5, 0.9], engine="xgboost")
        train = regression_data.iloc[:150]
        test = regression_data.iloc[150:]

        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q90" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns

    def test_xgboost_quantile_type_without_fit(self, regression_data):
        """Test that type='quantile' without fitted quantiles raises clear error."""
        from py_parsnip.models.boost_tree import boost_tree

        spec = boost_tree(trees=10, engine="xgboost")
        train = regression_data.iloc[:150]
        test = regression_data.iloc[150:]

        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        with pytest.raises(ValueError, match="requires the model to be fitted with quantiles"):
            fit.predict(test, type="quantile")


# ============================================================================
# LightGBM quantile column naming tests
# ============================================================================


class TestLightGBMQuantileColumns:
    """Test that LightGBM uses standardized quantile column naming."""

    def test_lightgbm_quantile_column_names(self, regression_data):
        """Test that LightGBM produces standardized column names."""
        from py_parsnip.models.boost_tree import boost_tree

        spec = boost_tree(trees=10, quantiles=[0.1, 0.5, 0.9], engine="lightgbm")
        train = regression_data.iloc[:150]
        test = regression_data.iloc[150:]

        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns
        assert ".pred_q50" in preds.columns
        assert ".pred_q90" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns

    def test_lightgbm_quantile_type_without_fit(self, regression_data):
        """Test that type='quantile' without fitted quantiles raises clear error."""
        from py_parsnip.models.boost_tree import boost_tree

        spec = boost_tree(trees=10, engine="lightgbm")
        train = regression_data.iloc[:150]
        test = regression_data.iloc[150:]

        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        with pytest.raises(ValueError, match="requires the model to be fitted with quantiles"):
            fit.predict(test, type="quantile")


# ============================================================================
# quantile_score metric tests
# ============================================================================


class TestQuantileScore:
    """Test the quantile_score metric in py_yardstick."""

    def test_quantile_score_basic(self):
        """Test basic quantile_score computation."""
        from py_yardstick import quantile_score

        truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        q_preds = pd.DataFrame(
            {
                ".pred_q10": [0.5, 1.5, 2.5, 3.5, 4.5],
                ".pred_q50": [1.0, 2.0, 3.0, 4.0, 5.0],
                ".pred_q90": [1.5, 2.5, 3.5, 4.5, 5.5],
            }
        )

        result = quantile_score(truth, q_preds, alphas=[0.1, 0.5, 0.9])
        assert result["metric"].iloc[0] == "quantile_score"
        assert result["value"].iloc[0] >= 0  # Non-negative loss
        assert not np.isnan(result["value"].iloc[0])

    def test_quantile_score_perfect_predictions(self):
        """Test quantile_score when median predictions are perfect."""
        from py_yardstick import quantile_score

        truth = pd.Series([1.0, 2.0, 3.0])
        q_preds = pd.DataFrame(
            {
                ".pred_q50": [1.0, 2.0, 3.0],
            }
        )

        result = quantile_score(truth, q_preds, alphas=[0.5])
        assert result["value"].iloc[0] == pytest.approx(0.0)

    def test_quantile_score_infer_alphas(self):
        """Test quantile_score with inferred alphas from column names."""
        from py_yardstick import quantile_score

        truth = pd.Series([1.0, 2.0, 3.0, 4.0])
        q_preds = pd.DataFrame(
            {
                ".pred_q10": [0.5, 1.5, 2.5, 3.5],
                ".pred_q50": [1.0, 2.0, 3.0, 4.0],
                ".pred_q90": [1.5, 2.5, 3.5, 4.5],
            }
        )

        # Should infer alphas=[0.1, 0.5, 0.9] from column names
        result = quantile_score(truth, q_preds)
        assert not np.isnan(result["value"].iloc[0])

    def test_quantile_score_nan_handling(self):
        """Test quantile_score handles NaN values."""
        from py_yardstick import quantile_score

        truth = pd.Series([1.0, np.nan, 3.0])
        q_preds = pd.DataFrame(
            {
                ".pred_q50": [1.0, 2.0, 3.0],
            }
        )

        result = quantile_score(truth, q_preds, alphas=[0.5])
        assert not np.isnan(result["value"].iloc[0])

    def test_quantile_score_no_matching_columns(self):
        """Test quantile_score returns NaN when no matching columns found."""
        from py_yardstick import quantile_score

        truth = pd.Series([1.0, 2.0, 3.0])
        q_preds = pd.DataFrame(
            {
                "other_col": [1.0, 2.0, 3.0],
            }
        )

        result = quantile_score(truth, q_preds)
        assert np.isnan(result["value"].iloc[0])


# ============================================================================
# pinball_loss integration tests
# ============================================================================


class TestPinballLossIntegration:
    """Test pinball_loss works correctly with quantile predictions."""

    def test_pinball_loss_with_quantile_preds(self, ts_train_test):
        """Test pinball_loss on quantile forecasts from ARIMA."""
        from py_parsnip.models.arima_reg import arima_reg
        from py_yardstick import pinball_loss

        train, test = ts_train_test
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
        )
        fit = spec.fit(train, "value ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.1, 0.5, 0.9])

        # Compute pinball loss for each quantile
        truth = test["value"]
        result_10 = pinball_loss(truth, preds[".pred_q10"], quantile=0.1)
        result_50 = pinball_loss(truth, preds[".pred_q50"], quantile=0.5)
        result_90 = pinball_loss(truth, preds[".pred_q90"], quantile=0.9)

        assert result_10["value"].iloc[0] >= 0
        assert result_50["value"].iloc[0] >= 0
        assert result_90["value"].iloc[0] >= 0


# ============================================================================
# Alpha as int test
# ============================================================================


class TestAlphaEdgeCases:
    """Test edge cases for alpha parameter handling."""

    def test_alpha_as_int(self):
        """Test that integer alpha is accepted."""
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha(1)
        assert result == [1.0]

    def test_alpha_as_numpy_float(self):
        """Test that numpy float alpha is accepted."""
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha(np.float64(0.1))
        assert result == [pytest.approx(0.1)]

    def test_alpha_empty_list(self):
        """Test that empty list raises appropriate error or returns empty."""
        from py_parsnip.engines.base_ts_engine import _normalize_alpha

        result = _normalize_alpha([])
        assert result == []
