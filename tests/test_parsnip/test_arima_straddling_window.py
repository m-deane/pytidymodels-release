"""
Regression test for BUG R-003: ARIMA straddling-window prediction.

When a requested prediction window STRADDLES the train/test boundary (some
requested dates are in-sample, some are after the last training date), the
out-of-sample tail must be FORECAST forward and stitched into the result,
not emitted as NaN.

Pure in-sample windows (all dates within training) and pure out-of-sample
windows (all dates future) already work; this exercises only the mixed case.

Mirrors the style of tests/test_parsnip/test_ts_insample_split.py.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg


def _make_daily_series(n=120, seed=7):
    """Build a simple daily series with trend + weekly seasonality + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    t = np.arange(n)
    y = 50.0 + 0.20 * t + 5.0 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 1.0, size=n)
    return pd.DataFrame({"date": dates, "y": y})


def _fit_arima(df):
    spec = arima_reg(
        non_seasonal_ar=1,
        non_seasonal_differences=1,
        non_seasonal_ma=1,
    ).set_engine("statsmodels")
    return spec.fit(df, formula="y ~ 1")


def _straddling_new_data(df, n_before=5, n_after=5, freq="D"):
    """Build a window of the last `n_before` train rows + first `n_after` future rows."""
    in_part = df.iloc[-n_before:][["date"]].copy()
    last_date = df["date"].iloc[-1]
    future_dates = pd.date_range(
        start=last_date + pd.tseries.frequencies.to_offset(freq),
        periods=n_after,
        freq=freq,
    )
    out_part = pd.DataFrame({"date": future_dates})
    return pd.concat([in_part, out_part], ignore_index=True), n_before, n_after


class TestArimaStraddlingWindowNumeric:
    """type='numeric' must not leave the OOS tail as NaN."""

    def test_no_nan_in_pred(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="numeric")
        assert ".pred" in preds.columns
        # (a) NO NaN anywhere in .pred — the bug left the OOS tail as NaN.
        assert not preds[".pred"].isna().any(), (
            "Straddling-window .pred contains NaN (R-003 regression): " f"{preds['.pred'].tolist()}"
        )

    def test_in_sample_portion_matches_fitted(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="numeric")
        pred_vals = preds[".pred"].to_numpy()

        # (b) The in-sample portion equals the model's fitted values at those dates.
        model = fit.fit_data["model"]
        full_fitted = model.predict(start=0, end=model.nobs - 1)
        full_fitted = (
            full_fitted.values if hasattr(full_fitted, "values") else np.asarray(full_fitted)
        )
        expected_in_sample = full_fitted[-n_before:]
        np.testing.assert_allclose(pred_vals[:n_before], expected_in_sample, rtol=1e-6, atol=1e-6)

    def test_oos_portion_finite_and_reasonable(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="numeric")
        pred_vals = preds[".pred"].to_numpy()
        oos_vals = pred_vals[n_before:]

        # (c) OOS portion is finite and in a reasonable range relative to the series.
        assert np.all(np.isfinite(oos_vals))
        y_min, y_max = df["y"].min(), df["y"].max()
        span = y_max - y_min
        assert np.all(oos_vals > y_min - span)
        assert np.all(oos_vals < y_max + 2 * span)

    def test_oos_portion_matches_forward_forecast(self):
        """The stitched OOS tail equals a pure forward forecast of the same horizon."""
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="numeric")
        pred_vals = preds[".pred"].to_numpy()

        model = fit.fit_data["model"]
        forward = model.forecast(steps=n_after)
        forward = forward.values if hasattr(forward, "values") else np.asarray(forward)
        np.testing.assert_allclose(pred_vals[n_before:], forward, rtol=1e-6, atol=1e-6)


class TestArimaStraddlingWindowConfInt:
    """type='conf_int' must produce finite intervals across the whole window."""

    def test_no_nan_and_intervals_ordered(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="conf_int")
        for col in (".pred", ".pred_lower", ".pred_upper"):
            assert col in preds.columns
            assert not preds[col].isna().any(), f"{col} contains NaN (R-003 regression)"
        # Lower <= pred <= upper everywhere.
        assert np.all(preds[".pred_lower"].to_numpy() <= preds[".pred"].to_numpy() + 1e-9)
        assert np.all(preds[".pred"].to_numpy() <= preds[".pred_upper"].to_numpy() + 1e-9)


class TestArimaStraddlingWindowQuantile:
    """type='quantile' must produce finite quantiles across the whole window."""

    def test_no_nan_single_alpha(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="quantile", alpha=0.1)
        assert ".pred" in preds.columns
        assert not preds[".pred"].isna().any(), ".pred contains NaN (R-003 regression)"
        assert ".pred_lower" in preds.columns and ".pred_upper" in preds.columns
        assert not preds[".pred_lower"].isna().any()
        assert not preds[".pred_upper"].isna().any()

    def test_no_nan_multi_alpha(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        new_data, n_before, n_after = _straddling_new_data(df)

        preds = fit.predict(new_data, type="quantile", alpha=[0.1, 0.5, 0.9])
        assert ".pred" in preds.columns
        assert not preds[".pred"].isna().any()
        for col in (".pred_q10", ".pred_q50", ".pred_q90"):
            assert col in preds.columns
            assert not preds[col].isna().any(), f"{col} contains NaN (R-003 regression)"


class TestArimaPureWindowsUnchanged:
    """Pure in-sample and pure out-of-sample windows must behave exactly as before."""

    def test_pure_in_sample(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        # Interior in-sample window.
        new_data = df.iloc[20:30][["date"]].copy()
        preds = fit.predict(new_data, type="numeric")
        assert not preds[".pred"].isna().any()

        model = fit.fit_data["model"]
        full_fitted = model.predict(start=0, end=model.nobs - 1)
        full_fitted = (
            full_fitted.values if hasattr(full_fitted, "values") else np.asarray(full_fitted)
        )
        np.testing.assert_allclose(
            preds[".pred"].to_numpy(), full_fitted[20:30], rtol=1e-6, atol=1e-6
        )

    def test_pure_out_of_sample(self):
        df = _make_daily_series()
        fit = _fit_arima(df)
        last_date = df["date"].iloc[-1]
        future = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=10, freq="D")
        new_data = pd.DataFrame({"date": future})
        preds = fit.predict(new_data, type="numeric")
        assert not preds[".pred"].isna().any()

        model = fit.fit_data["model"]
        forward = model.forecast(steps=10)
        forward = forward.values if hasattr(forward, "values") else np.asarray(forward)
        np.testing.assert_allclose(preds[".pred"].to_numpy(), forward, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
