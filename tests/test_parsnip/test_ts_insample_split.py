"""
Regression tests for the TS in-sample prediction bug (FIX-1 / F-002).

Previously, time-series engines returned a LEADING PREFIX of the fitted values
(``fitted[:n_periods]``) for in-sample prediction windows instead of the fitted
values whose DATES match the requested rows. This broke CV/backtest interior
windows (e.g. requesting training rows 10-20 returned fitted rows 0-10).

These tests fit a model on a daily series, then request an INTERIOR in-sample
window and assert the predictions equal the model's own fitted values at those
SAME dates -- not the first N fitted values.

Covers the shared ``TimeSeriesEngine._split_in_out`` helper plus its wiring into
arima_reg, exp_smoothing, and a statsforecast engine (theta_reg).
"""

import pytest
import numpy as np
import pandas as pd

pytestmark = pytest.mark.slow


# ============================================================================
# Shared fixture
# ============================================================================


@pytest.fixture
def daily_series():
    """~80 rows of a smooth daily series (trend + seasonality + light noise)."""
    rng = np.random.default_rng(7)
    n = 80
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    trend = np.linspace(50, 120, n)
    seasonal = 6 * np.sin(2 * np.pi * np.arange(n) / 14)
    noise = rng.normal(0, 1.5, n)
    y = trend + seasonal + noise
    return pd.DataFrame({"date": dates, "y": y})


def _fitted_by_date(fit):
    """Return a pd.Series of fitted values indexed by training date."""
    dates = pd.to_datetime(pd.Index(fit.fit_data["dates"]))
    fitted = np.asarray(fit.fit_data["fitted"], dtype=float).ravel()
    return pd.Series(fitted, index=dates)


# ============================================================================
# Helper-level tests (pure logic, no model fit)
# ============================================================================


class TestSplitInOutHelper:

    def _engine(self):
        # StatsmodelsExpSmoothingEngine is a concrete TimeSeriesEngine; use it
        # purely to access the inherited _split_in_out method.
        from py_parsnip.engines.statsmodels_exp_smoothing import (
            StatsmodelsExpSmoothingEngine,
        )

        return StatsmodelsExpSmoothingEngine()

    def test_interior_window_is_date_matched(self):
        eng = self._engine()
        train_dates = pd.date_range("2020-01-01", periods=30, freq="D")
        fitted = np.arange(30, dtype=float)  # fitted[i] == i
        requested = train_dates[10:21]  # interior window rows 10..20
        in_sample, oos = eng._split_in_out(requested, train_dates, fitted)
        # Must return the date-matched rows (10..20), NOT the prefix (0..10).
        assert np.allclose(in_sample, np.arange(10, 21))
        assert not oos.any()

    def test_pure_out_of_sample(self):
        eng = self._engine()
        train_dates = pd.date_range("2020-01-01", periods=30, freq="D")
        fitted = np.arange(30, dtype=float)
        future = pd.date_range("2020-02-01", periods=5, freq="D")
        in_sample, oos = eng._split_in_out(future, train_dates, fitted)
        assert np.isnan(in_sample).all()
        assert oos.all()

    def test_mixed_window(self):
        eng = self._engine()
        train_dates = pd.date_range("2020-01-01", periods=30, freq="D")
        fitted = np.arange(30, dtype=float)
        future = pd.date_range("2020-01-31", periods=3, freq="D")
        requested = list(train_dates[27:30]) + list(future)
        in_sample, oos = eng._split_in_out(requested, train_dates, fitted)
        assert np.allclose(in_sample[:3], [27, 28, 29])
        assert np.isnan(in_sample[3:]).all()
        assert list(oos) == [False, False, False, True, True, True]

    def test_empty_and_scalar_inputs(self):
        eng = self._engine()
        train_dates = pd.date_range("2020-01-01", periods=10, freq="D")
        fitted = np.arange(10, dtype=float)
        # Empty requested
        ins, oos = eng._split_in_out([], train_dates, fitted)
        assert len(ins) == 0 and len(oos) == 0
        # Scalar requested (single in-sample date)
        ins, oos = eng._split_in_out(train_dates[4], train_dates, fitted)
        assert ins[0] == 4 and not oos[0]
        # Empty train -> all out-of-sample
        ins, oos = eng._split_in_out(train_dates, [], fitted)
        assert np.isnan(ins).all() and oos.all()


# ============================================================================
# arima_reg (statsmodels) — 3 buggy sites
# ============================================================================


class TestArimaInSampleInterior:

    def test_arima_interior_numeric(self, daily_series):
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        fit = spec.fit(daily_series, "y ~ date")

        interior = daily_series.iloc[10:21].copy()  # rows 10..20
        preds = fit.predict(interior, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(interior)

        fitted = _fitted_by_date(fit)
        expected = fitted.reindex(pd.to_datetime(interior["date"].values)).values
        got = preds[".pred"].values

        # Date-matched values, NOT the first 11 fitted values.
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
        prefix = fitted.iloc[:11].values
        assert not np.allclose(
            got, prefix
        ), "ARIMA returned a leading prefix instead of date-matched fitted values"

    def test_arima_interior_conf_int(self, daily_series):
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        fit = spec.fit(daily_series, "y ~ date")

        interior = daily_series.iloc[15:25].copy()
        preds = fit.predict(interior, type="conf_int")
        assert {".pred", ".pred_lower", ".pred_upper"}.issubset(preds.columns)

        fitted = _fitted_by_date(fit)
        expected = fitted.reindex(pd.to_datetime(interior["date"].values)).values
        np.testing.assert_allclose(preds[".pred"].values, expected, rtol=1e-6, atol=1e-6)
        assert (preds[".pred_lower"] <= preds[".pred"] + 1e-6).all()
        assert (preds[".pred"] <= preds[".pred_upper"] + 1e-6).all()

    def test_arima_pure_out_of_sample_unchanged(self, daily_series):
        """Pure out-of-sample forecasting must still work (the dominant case)."""
        from py_parsnip import arima_reg
        from py_workflows.workflow import Workflow

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        wf = Workflow().add_formula("y ~ date").add_model(spec)
        fit = wf.fit(daily_series)
        forecast = fit.forecast(horizon=5)
        assert len(forecast) == 5
        assert ".pred" in forecast.columns
        assert forecast[".pred"].notna().all()


# ============================================================================
# exp_smoothing (statsmodels) — previously had no in-sample detection
# ============================================================================


class TestExpSmoothingInSampleInterior:

    def test_exp_smoothing_interior_numeric(self, daily_series):
        from py_parsnip import exp_smoothing

        spec = exp_smoothing(trend="additive")
        fit = spec.fit(daily_series, "y ~ date")

        interior = daily_series.iloc[10:21].copy()
        preds = fit.predict(interior, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(interior)

        fitted = _fitted_by_date(fit)
        expected = fitted.reindex(pd.to_datetime(interior["date"].values)).values
        got = preds[".pred"].values
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        prefix = fitted.iloc[:11].values
        assert not np.allclose(
            got, prefix
        ), "exp_smoothing returned a leading prefix instead of date-matched fitted values"

    def test_exp_smoothing_pure_out_of_sample_unchanged(self, daily_series):
        from py_parsnip import exp_smoothing

        spec = exp_smoothing(trend="additive")
        fit = spec.fit(daily_series, "y ~ date")
        future = pd.DataFrame(
            {
                "date": pd.date_range("2021-03-23", periods=5, freq="D"),
            }
        )
        preds = fit.predict(future, type="numeric")
        assert len(preds) == 5
        assert preds[".pred"].notna().all()


# ============================================================================
# theta_reg (statsforecast) — forward-only engine, in-sample short-circuit
# ============================================================================


class TestStatsforecastInSampleInterior:

    def test_theta_interior_numeric(self, daily_series):
        pytest.importorskip("statsforecast")
        from py_parsnip import theta_reg

        spec = theta_reg()
        fit = spec.fit(daily_series, "y ~ date")

        interior = daily_series.iloc[10:21].copy()
        preds = fit.predict(interior, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(interior)

        fitted = _fitted_by_date(fit)
        expected = fitted.reindex(pd.to_datetime(interior["date"].values)).values
        got = preds[".pred"].values
        # statsforecast fitted values may carry NaN for warm-up positions; compare
        # only where the engine has a defined fitted value.
        valid = ~np.isnan(expected)
        assert valid.sum() > 0
        np.testing.assert_allclose(got[valid], expected[valid], rtol=1e-6, atol=1e-6)

        prefix = fitted.iloc[:11].values
        # Where both defined, must NOT equal the leading prefix.
        both = valid & ~np.isnan(prefix)
        if both.sum() > 0:
            assert not np.allclose(
                got[both], prefix[both]
            ), "theta_reg returned a leading prefix instead of date-matched fitted values"

    def test_theta_pure_out_of_sample_unchanged(self, daily_series):
        pytest.importorskip("statsforecast")
        from py_parsnip import theta_reg

        spec = theta_reg()
        fit = spec.fit(daily_series, "y ~ date")
        future = pd.DataFrame(
            {
                "date": pd.date_range("2021-03-23", periods=5, freq="D"),
            }
        )
        preds = fit.predict(future, type="numeric")
        assert len(preds) == 5
        assert preds[".pred"].notna().all()


# ============================================================================
# arima_boost (hybrid_auto_arima_xgboost) — pmdarima's auto_arima is
# forward-only (like the statsforecast engines above), but unlike every other
# raw-path TS engine in this codebase predict_raw() here previously had NO
# in-sample vs out-of-sample detection at all: it always called
# ``arima_model.predict(n_periods=...)``, pmdarima's forward continuation from
# the end of training, regardless of what dates new_data actually asked for.
# An interior in-sample window therefore came back as a flat forecast
# mislabeled with the requested (earlier) dates.
# ============================================================================


class TestArimaBoostAutoInSampleInterior:

    def test_arima_boost_auto_interior_numeric(self, daily_series):
        pytest.importorskip("pmdarima")
        from py_parsnip import arima_boost

        spec = arima_boost(non_seasonal_ar=1, trees=20).set_engine("hybrid_auto_arima_xgboost")
        fit = spec.fit(daily_series, "y ~ date")

        interior = daily_series.iloc[20:30].copy()  # rows 20..29
        preds = fit.predict(interior, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(interior)

        fitted = _fitted_by_date(fit)
        expected = fitted.reindex(pd.to_datetime(interior["date"].values)).values
        got = preds[".pred"].values

        # Date-matched combined (ARIMA + XGBoost) fitted values, not a flat
        # forward continuation forecast.
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
        assert not np.allclose(got, got[0]), (
            "arima_boost (hybrid_auto_arima_xgboost) returned a flat "
            "out-of-sample continuation instead of date-matched fitted values"
        )

    def test_arima_boost_auto_pure_out_of_sample_unchanged(self, daily_series):
        """Pure out-of-sample forecasting must still work (the dominant case)."""
        pytest.importorskip("pmdarima")
        from py_parsnip import arima_boost

        spec = arima_boost(non_seasonal_ar=1, trees=20).set_engine("hybrid_auto_arima_xgboost")
        fit = spec.fit(daily_series, "y ~ date")
        future = pd.DataFrame(
            {
                "date": pd.date_range("2021-03-23", periods=5, freq="D"),
            }
        )
        preds = fit.predict(future, type="numeric")
        assert len(preds) == 5
        assert preds[".pred"].notna().all()
