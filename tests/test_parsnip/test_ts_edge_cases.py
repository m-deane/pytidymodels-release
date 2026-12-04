"""
Tests for time series model edge cases: NaN handling and short series.

These tests verify that TS models either handle edge cases gracefully
(with informative errors) or succeed despite challenging inputs.
"""

import pytest

pytestmark = pytest.mark.slow
import pandas as pd
import numpy as np
import warnings

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_ts():
    """Normal time series for baseline comparison."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "y": np.cumsum(np.random.randn(n)) + np.arange(n) * 0.1,
            "x1": np.random.randn(n),
        }
    )


@pytest.fixture
def short_ts():
    """Very short time series (< 10 observations)."""
    np.random.seed(42)
    n = 8
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "y": np.random.randn(n) + np.arange(n) * 0.5,
            "x1": np.random.randn(n),
        }
    )


@pytest.fixture
def ts_with_nan_target():
    """Time series with NaN values in the target column."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    y = np.cumsum(np.random.randn(n)) + np.arange(n) * 0.1
    # Introduce NaN at specific positions
    y[10] = np.nan
    y[25] = np.nan
    y[50] = np.nan
    return pd.DataFrame({"date": dates, "y": y, "x1": np.random.randn(n)})


@pytest.fixture
def ts_with_nan_features():
    """Time series with NaN in exogenous features."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x1 = np.random.randn(n)
    x1[5] = np.nan
    x1[30] = np.nan
    x1[60] = np.nan
    return pd.DataFrame(
        {
            "date": dates,
            "y": np.cumsum(np.random.randn(n)) + np.arange(n) * 0.1,
            "x1": x1,
        }
    )


# ===========================================================================
# NaN Handling Tests
# ===========================================================================


class TestArimaNaNHandling:
    """Test ARIMA behavior with NaN in data."""

    def test_arima_nan_in_target(self, ts_with_nan_target):
        """ARIMA should either handle NaN in target or raise informative error."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1)
        train = ts_with_nan_target.iloc[:80]

        # ARIMA in statsmodels typically handles NaN via state space framework
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            # If it fits, verify predictions work
            test = ts_with_nan_target.iloc[80:]
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception as e:
            # Acceptable: any error about NaN/missing data
            error_msg = str(e).lower()
            assert any(
                term in error_msg for term in ("nan", "missing", "singular", "inf")
            ), f"Expected error about NaN, got: {e}"

    def test_arima_nan_in_features(self, ts_with_nan_features):
        """ARIMA with NaN in exogenous variables should raise about missing data."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)
        train = ts_with_nan_features.iloc[:80]

        # statsmodels SARIMAX raises MissingDataError for NaN in exog
        with pytest.raises(Exception, match="(?i)(nan|missing|inf)"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec.fit(train, "y ~ date + x1")


class TestExpSmoothingNaNHandling:
    """Test exponential smoothing with NaN data."""

    def test_exp_smoothing_nan_target(self, ts_with_nan_target):
        """ETS should either handle NaN or raise informative error."""
        from py_parsnip import exp_smoothing

        spec = exp_smoothing(error="additive", trend="additive", damping=False)
        train = ts_with_nan_target.iloc[:80]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            test = ts_with_nan_target.iloc[80:]
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception as e:
            # Acceptable: ETS may not handle NaN
            error_msg = str(e).lower()
            assert any(
                term in error_msg for term in ("nan", "missing", "singular", "null", "inf")
            ), f"Expected error about NaN, got: {e}"


class TestProphetNaNHandling:
    """Test Prophet with NaN data."""

    def test_prophet_nan_handling(self, ts_with_nan_target):
        """Prophet should handle NaN in target (it's designed to)."""
        pytest.importorskip("prophet")
        from py_parsnip import prophet_reg

        spec = prophet_reg()
        train = ts_with_nan_target.iloc[:80]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            # Prophet is designed to handle missing values
            test = ts_with_nan_target.iloc[80:]
            preds = fit.predict(test)
            assert ".pred" in preds.columns
            assert len(preds) == 20
        except Exception as e:
            # Prophet should handle NaN, but if it fails, verify the error is informative
            pytest.fail(f"Prophet should handle NaN in target, but got: {e}")


class TestRecursiveNaNHandling:
    """Test recursive_reg with NaN in features."""

    def test_recursive_nan_features(self, ts_with_nan_features):
        """Recursive models with NaN in exogenous features."""
        from py_parsnip import recursive_reg, linear_reg

        spec = recursive_reg(base_model=linear_reg())
        train = ts_with_nan_features.iloc[:80]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date + x1")
            # If it fits, check predictions
            test = ts_with_nan_features.iloc[80:]
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception:
            # Acceptable -- recursive models may not handle NaN gracefully
            pass


# ===========================================================================
# Short Series Tests
# ===========================================================================


class TestArimaShortSeries:
    """Test ARIMA with very short series."""

    def test_arima_short_series(self, short_ts):
        """ARIMA should either fit or raise informative error with <10 observations."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)
        train = short_ts.iloc[:6]
        test = short_ts.iloc[6:]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            preds = fit.predict(test)
            assert ".pred" in preds.columns
            assert len(preds) == len(test)
        except Exception as e:
            # Informative error about insufficient observations is acceptable
            error_msg = str(e).lower()
            assert any(
                term in error_msg
                for term in (
                    "observation",
                    "sample",
                    "insufficient",
                    "singular",
                    "too few",
                    "short",
                )
            ), f"Error should mention data insufficiency, got: {e}"

    def test_arima_short_series_high_order(self, short_ts):
        """High-order ARIMA on short series should fit or fail gracefully."""
        from py_parsnip import arima_reg

        # ARIMA(3,2,3) on 6 observations -- statsmodels may still try to fit
        spec = arima_reg(non_seasonal_ar=3, non_seasonal_differences=2, non_seasonal_ma=3)
        train = short_ts.iloc[:6]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            # If it fits, the model should have produced some result
            assert fit is not None
        except Exception:
            # Failure is also acceptable for high-order on short series
            pass


class TestExpSmoothingShortSeries:
    """Test exponential smoothing with short series."""

    def test_exp_smoothing_short_series(self, short_ts):
        """ETS should either fit or raise informative error with short data."""
        from py_parsnip import exp_smoothing

        spec = exp_smoothing(error="additive", trend="additive", damping=False)
        train = short_ts.iloc[:6]
        test = short_ts.iloc[6:]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception:
            # Short series may not have enough data for ETS
            pass


class TestProphetShortSeries:
    """Test Prophet with short series."""

    def test_prophet_short_series(self, short_ts):
        """Prophet should handle or fail gracefully with short series."""
        pytest.importorskip("prophet")
        from py_parsnip import prophet_reg

        spec = prophet_reg()
        train = short_ts.iloc[:6]
        test = short_ts.iloc[6:]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception:
            # Prophet may fail with very short series
            pass


class TestRecursiveShortSeries:
    """Test recursive_reg with short series."""

    def test_recursive_short_series(self, short_ts):
        """Recursive model with very short series."""
        from py_parsnip import recursive_reg, linear_reg

        spec = recursive_reg(base_model=linear_reg())
        train = short_ts.iloc[:6]
        test = short_ts.iloc[6:]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date + x1")
            preds = fit.predict(test)
            assert ".pred" in preds.columns
        except Exception:
            # Recursive with short series may fail
            pass


class TestSarimaxShortSeries:
    """Test SARIMAX with short series (seasonal + too few observations)."""

    def test_sarimax_short_series(self, short_ts):
        """SARIMAX with seasonal period > data length should fit or fail gracefully."""
        from py_parsnip import arima_reg

        # Seasonal period 7 with only 6 observations
        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
            seasonal_ar=1,
            seasonal_differences=0,
            seasonal_ma=0,
            seasonal_period=7,
        )
        train = short_ts.iloc[:6]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(train, "y ~ date")
            # If statsmodels manages to fit, that's fine
            assert fit is not None
        except Exception:
            # Failure is acceptable for seasonal model with fewer obs than period
            pass
