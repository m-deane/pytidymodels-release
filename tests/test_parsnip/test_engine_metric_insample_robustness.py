"""
Regression tests for engine metric / in-sample robustness fixes.

Covers three ultra-review findings (Theme M · Core robustness):

* BUG-001 / BUG-004 — ``calculate_engine_metrics`` returned an all-NaN dict (and
  leaked RuntimeWarnings on ``inf``) when fitted/actual values contained any
  NaN/inf. The fix masks ``np.isfinite(actuals) & np.isfinite(predictions)``
  (also masking ``inf``) before computing metrics, mirroring py_yardstick.

* BUG-003 — ``TimeSeriesEngine._split_in_out`` raised an uncaught
  ``InvalidIndexError`` when the training index contained duplicate dates,
  crashing in-sample TS prediction. The fix deduplicates the training index
  (keeping the first occurrence) and the caller catches ``InvalidIndexError``.

* BUG-005 / F1-interval — ``_maybe_in_sample`` fabricated a flat ``0.1 * std``
  residual band when residuals were unavailable. The fix returns NaN interval
  bounds and warns instead of fabricating uncertainty.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py_parsnip.utils.metrics_utils import calculate_engine_metrics

# ============================================================================
# Helpers
# ============================================================================


def _ts_engine():
    """A concrete TimeSeriesEngine instance for exercising inherited helpers.

    StatsmodelsExpSmoothingEngine is a concrete subclass; we only use it to
    access the inherited ``_split_in_out`` / ``_maybe_in_sample`` methods.
    """
    from py_parsnip.engines.statsmodels_exp_smoothing import (
        StatsmodelsExpSmoothingEngine,
    )

    return StatsmodelsExpSmoothingEngine()


_MISSING = object()


def _fake_fit(dates, fitted, residuals=_MISSING):
    """Build a minimal fit-like object carrying only fit_data for _maybe_in_sample."""
    fit_data = {"dates": dates, "fitted": fitted}
    if residuals is not _MISSING:
        fit_data["residuals"] = residuals
    return SimpleNamespace(fit_data=fit_data)


# ============================================================================
# BUG-001 / BUG-004 — NaN / inf masking in calculate_engine_metrics
# ============================================================================


class TestCalculateEngineMetricsFiniteMasking:

    def test_clean_inputs_unchanged(self):
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
        m = calculate_engine_metrics(actuals, preds)
        # Sanity: all metrics finite, RMSE small but positive.
        assert np.isfinite(m["rmse"]) and m["rmse"] > 0
        assert np.isfinite(m["mae"])
        assert np.isfinite(m["r_squared"])

    def test_nan_in_predictions_no_longer_poisons_metrics(self):
        # BUG-001 repro: a single NaN fitted value previously produced an
        # all-NaN dict. Now the bad pair is dropped and metrics stay finite.
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([np.nan, 2.1, 3.1, 3.9, 5.2])
        m = calculate_engine_metrics(actuals, preds)
        assert np.isfinite(m["rmse"]), "RMSE should be finite after masking NaN"
        assert np.isfinite(m["mae"])
        assert np.isfinite(m["r_squared"])

        # Result must equal metrics computed on the finite subset directly.
        expected = calculate_engine_metrics(actuals[1:], preds[1:])
        assert m["rmse"] == pytest.approx(expected["rmse"])
        assert m["mae"] == pytest.approx(expected["mae"])

    def test_nan_in_actuals_is_masked(self):
        actuals = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
        preds = np.array([1.1, 2.1, 3.1, 3.9, 5.2])
        m = calculate_engine_metrics(actuals, preds)
        assert np.isfinite(m["rmse"])
        keep = np.array([True, False, True, True, True])
        expected = calculate_engine_metrics(actuals[keep], preds[keep])
        assert m["rmse"] == pytest.approx(expected["rmse"])

    def test_inf_does_not_leak_runtime_warnings(self):
        # BUG-004: inf previously propagated through and raised RuntimeWarnings.
        actuals = np.array([1.0, 2.0, np.inf, 4.0, 5.0])
        preds = np.array([1.1, 2.1, 3.1, 3.9, 5.2])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            m = calculate_engine_metrics(actuals, preds)
        assert np.isfinite(m["rmse"])

    def test_inf_in_predictions_masked(self):
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([1.1, 2.1, -np.inf, 3.9, 5.2])
        m = calculate_engine_metrics(actuals, preds)
        assert np.isfinite(m["rmse"])
        keep = np.array([True, True, False, True, True])
        expected = calculate_engine_metrics(actuals[keep], preds[keep])
        assert m["rmse"] == pytest.approx(expected["rmse"])

    def test_explicit_residuals_with_nan_masked(self):
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([1.1, 2.1, 3.1, 3.9, 5.2])
        residuals = np.array([np.nan, -0.1, -0.1, 0.1, -0.2])
        m = calculate_engine_metrics(actuals, preds, residuals=residuals)
        assert np.isfinite(m["rmse"])

    def test_all_nan_returns_nan_dict(self):
        actuals = np.array([np.nan, np.nan, np.nan])
        preds = np.array([np.nan, np.nan, np.nan])
        m = calculate_engine_metrics(actuals, preds)
        for key in ("rmse", "mae", "mape", "smape", "r_squared", "mda"):
            assert np.isnan(m[key]), f"{key} should be NaN when no finite pairs remain"

    def test_durbin_watson_key_present_on_all_nan(self):
        actuals = np.array([np.nan, np.nan])
        preds = np.array([np.nan, np.nan])
        m = calculate_engine_metrics(actuals, preds, include_durbin_watson=True)
        assert "durbin_watson" in m and np.isnan(m["durbin_watson"])

    def test_integer_inputs_accepted(self):
        # np.isfinite on integer arrays is fine; ensure coercion path works.
        actuals = np.array([1, 2, 3, 4, 5])
        preds = np.array([1, 2, 3, 4, 6])
        m = calculate_engine_metrics(actuals, preds)
        assert np.isfinite(m["rmse"]) and m["rmse"] > 0


# ============================================================================
# BUG-003 — duplicate training dates no longer crash in-sample prediction
# ============================================================================


class TestSplitInOutDuplicateDates:

    def test_duplicate_train_dates_dedup_first(self):
        eng = _ts_engine()
        # Two duplicate '2020-01-03' dates; fitted differs to prove first-kept.
        train_dates = pd.to_datetime(
            ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-03", "2020-01-04"]
        )
        fitted = np.array([10.0, 20.0, 30.0, 999.0, 40.0])
        requested = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"])
        # Must NOT raise InvalidIndexError.
        in_sample, oos = eng._split_in_out(requested, train_dates, fitted)
        assert not oos.any()
        # First occurrence of 2020-01-03 (=30.0) kept, not the duplicate (999.0).
        np.testing.assert_allclose(in_sample, [20.0, 30.0, 40.0])

    def test_maybe_in_sample_duplicate_dates_no_crash(self):
        eng = _ts_engine()
        train_dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"])
        fitted = np.array([5.0, 6.0, 600.0, 7.0])
        fit = _fake_fit(train_dates, fitted, residuals=np.array([0.1, -0.1, 0.05, -0.05]))
        new_data = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"])})
        result = eng._maybe_in_sample(fit, new_data, None, "numeric")
        assert result is not None
        # First occurrence of 2020-01-02 (=6.0) used.
        np.testing.assert_allclose(result[".pred"].values, [6.0, 7.0])

    def test_no_duplicates_path_unaffected(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=10, freq="D")
        fitted = np.arange(10, dtype=float)
        requested = train_dates[3:6]
        in_sample, oos = eng._split_in_out(requested, train_dates, fitted)
        np.testing.assert_allclose(in_sample, [3.0, 4.0, 5.0])
        assert not oos.any()


# ============================================================================
# BUG-005 / F1-interval — no fabricated 0.1*std band when residuals missing
# ============================================================================


class TestMaybeInSampleIntervalFabrication:

    def test_missing_residuals_conf_int_returns_nan_and_warns(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=6, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
        # No residuals stored at all -> must NOT fabricate a band.
        fit = _fake_fit(train_dates, fitted)  # residuals missing
        new_data = pd.DataFrame({"date": train_dates[1:4]})
        with pytest.warns(UserWarning, match="unavailable"):
            result = eng._maybe_in_sample(fit, new_data, None, "conf_int")
        assert result is not None
        # Point predictions still returned.
        np.testing.assert_allclose(result[".pred"].values, [11.0, 12.0, 13.0])
        # Bounds are NaN, not a fabricated 0.1*std band.
        assert result[".pred_lower"].isna().all()
        assert result[".pred_upper"].isna().all()

    def test_single_residual_treated_as_unavailable(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=4, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0])
        # Only one residual -> cannot estimate std with ddof=1.
        fit = _fake_fit(train_dates, fitted, residuals=np.array([0.5]))
        new_data = pd.DataFrame({"date": train_dates[1:3]})
        with pytest.warns(UserWarning, match="unavailable"):
            result = eng._maybe_in_sample(fit, new_data, None, "conf_int")
        assert result[".pred_lower"].isna().all()

    def test_all_nan_residuals_treated_as_unavailable(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=4, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0])
        fit = _fake_fit(train_dates, fitted, residuals=np.array([np.nan, np.nan, np.nan, np.nan]))
        new_data = pd.DataFrame({"date": train_dates[1:3]})
        with pytest.warns(UserWarning, match="unavailable"):
            result = eng._maybe_in_sample(fit, new_data, None, "conf_int")
        assert result[".pred_lower"].isna().all()

    def test_missing_residuals_quantile_returns_nan_and_warns(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=6, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
        fit = _fake_fit(train_dates, fitted)  # residuals missing
        new_data = pd.DataFrame({"date": train_dates[1:4]})
        with pytest.warns(UserWarning, match="unavailable"):
            result = eng._maybe_in_sample(fit, new_data, None, "quantile", alpha=[0.1, 0.9])
        assert result is not None
        np.testing.assert_allclose(result[".pred"].values, [11.0, 12.0, 13.0])
        assert result[".pred_q10"].isna().all()
        assert result[".pred_q90"].isna().all()

    def test_valid_residuals_produce_finite_interval(self):
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=6, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
        residuals = np.array([0.3, -0.4, 0.2, -0.1, 0.5, -0.3])
        fit = _fake_fit(train_dates, fitted, residuals=residuals)
        new_data = pd.DataFrame({"date": train_dates[1:4]})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # must NOT warn
            result = eng._maybe_in_sample(fit, new_data, None, "conf_int")
        resid_std = float(np.std(residuals, ddof=1))
        expected_lower = fitted[1:4] - 1.96 * resid_std
        np.testing.assert_allclose(result[".pred_lower"].values, expected_lower)
        assert result[".pred_lower"].notna().all()

    def test_numeric_type_never_warns(self):
        # type="numeric" needs no interval, so no residuals warning should fire.
        eng = _ts_engine()
        train_dates = pd.date_range("2020-01-01", periods=6, freq="D")
        fitted = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
        fit = _fake_fit(train_dates, fitted)  # residuals missing
        new_data = pd.DataFrame({"date": train_dates[1:4]})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = eng._maybe_in_sample(fit, new_data, None, "numeric")
        np.testing.assert_allclose(result[".pred"].values, [11.0, 12.0, 13.0])
