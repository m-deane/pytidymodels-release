"""
Tests for AIC, BIC, and HQIC information criteria metrics in py-yardstick.

All expected values are computed analytically using the OLS log-likelihood:
    RSS = sum((truth - estimate)^2)
    log_likelihood = -(n/2) * ln(2*pi*RSS/n) - n/2
    AIC  = 2*k - 2*log_likelihood
    BIC  = k*ln(n) - 2*log_likelihood
    HQIC = 2*k*ln(ln(n)) - 2*log_likelihood
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_yardstick import aic, bic, hqic, metric_set

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_log_likelihood(truth_arr, estimate_arr):
    n = len(truth_arr)
    rss = float(np.sum((truth_arr - estimate_arr) ** 2))
    return -(n / 2.0) * np.log(2 * np.pi * rss / n) - n / 2.0


def _expected_aic(truth_arr, estimate_arr, k):
    ll = _compute_log_likelihood(truth_arr, estimate_arr)
    return 2.0 * k - 2.0 * ll


def _expected_bic(truth_arr, estimate_arr, k):
    n = len(truth_arr)
    ll = _compute_log_likelihood(truth_arr, estimate_arr)
    return k * np.log(n) - 2.0 * ll


def _expected_hqic(truth_arr, estimate_arr, k):
    n = len(truth_arr)
    ll = _compute_log_likelihood(truth_arr, estimate_arr)
    return 2.0 * k * np.log(np.log(n)) - 2.0 * ll


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Moderate-sized regression data with reproducible random seed."""
    rng = np.random.default_rng(0)
    n = 50
    truth = pd.Series(rng.standard_normal(n) * 5 + 10)
    noise = rng.standard_normal(n) * 0.5
    estimate = truth + noise
    return truth, estimate


@pytest.fixture
def small_data():
    """Tiny dataset (n=5) for testing edge sensitivity."""
    truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
    return truth, estimate


# ---------------------------------------------------------------------------
# AIC tests
# ---------------------------------------------------------------------------


class TestAIC:
    def test_returns_dataframe(self, small_data):
        truth, estimate = small_data
        result = aic(truth, estimate, n_params=1)
        assert isinstance(result, pd.DataFrame)

    def test_columns(self, small_data):
        truth, estimate = small_data
        result = aic(truth, estimate, n_params=1)
        assert list(result.columns) == ["metric", "value"]

    def test_metric_name(self, small_data):
        truth, estimate = small_data
        result = aic(truth, estimate, n_params=1)
        assert result["metric"].iloc[0] == "aic"

    def test_known_value_k1(self, small_data):
        truth, estimate = small_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_aic(t, e, k=1)
        result = aic(truth, estimate, n_params=1)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_known_value_k3(self, regression_data):
        truth, estimate = regression_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_aic(t, e, k=3)
        result = aic(truth, estimate, n_params=3)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_larger_k_increases_aic(self, regression_data):
        truth, estimate = regression_data
        result_k1 = aic(truth, estimate, n_params=1)
        result_k5 = aic(truth, estimate, n_params=5)
        # More parameters → higher AIC (worse by AIC penalty)
        assert result_k5["value"].iloc[0] > result_k1["value"].iloc[0]

    def test_nan_inputs_ignored(self, small_data):
        truth, estimate = small_data
        truth_with_nan = truth.copy()
        truth_with_nan.iloc[0] = np.nan
        result = aic(truth_with_nan, estimate, n_params=1)
        # Should still produce a finite value using the 4 remaining observations
        assert np.isfinite(result["value"].iloc[0])

    def test_all_nan_returns_nan(self):
        truth = pd.Series([np.nan, np.nan, np.nan])
        estimate = pd.Series([1.0, 2.0, 3.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = aic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_empty_series_returns_nan(self):
        truth = pd.Series([], dtype=float)
        estimate = pd.Series([], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = aic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_perfect_predictions_returns_nan(self, small_data):
        truth, _ = small_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = aic(truth, truth, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_scalar_series(self):
        # Single observation with non-zero residual
        truth = pd.Series([5.0])
        estimate = pd.Series([4.0])
        result = aic(truth, estimate, n_params=1)
        # Should not crash; value may be finite or NaN depending on ln(ln(1)) etc.
        assert result["metric"].iloc[0] == "aic"


# ---------------------------------------------------------------------------
# BIC tests
# ---------------------------------------------------------------------------


class TestBIC:
    def test_returns_dataframe(self, small_data):
        truth, estimate = small_data
        result = bic(truth, estimate, n_params=1)
        assert isinstance(result, pd.DataFrame)

    def test_columns(self, small_data):
        truth, estimate = small_data
        result = bic(truth, estimate, n_params=1)
        assert list(result.columns) == ["metric", "value"]

    def test_metric_name(self, small_data):
        truth, estimate = small_data
        result = bic(truth, estimate, n_params=1)
        assert result["metric"].iloc[0] == "bic"

    def test_known_value_k1(self, small_data):
        truth, estimate = small_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_bic(t, e, k=1)
        result = bic(truth, estimate, n_params=1)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_known_value_k3(self, regression_data):
        truth, estimate = regression_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_bic(t, e, k=3)
        result = bic(truth, estimate, n_params=3)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_bic_penalizes_more_than_aic_for_large_n(self, regression_data):
        truth, estimate = regression_data
        k = 5
        aic_val = aic(truth, estimate, n_params=k)["value"].iloc[0]
        bic_val = bic(truth, estimate, n_params=k)["value"].iloc[0]
        # For n=50 and k=5: ln(50) ≈ 3.91 > 2, so BIC penalty > AIC penalty
        assert bic_val > aic_val

    def test_nan_inputs_ignored(self, small_data):
        truth, estimate = small_data
        estimate_with_nan = estimate.copy()
        estimate_with_nan.iloc[2] = np.nan
        result = bic(truth, estimate_with_nan, n_params=1)
        assert np.isfinite(result["value"].iloc[0])

    def test_all_nan_returns_nan(self):
        truth = pd.Series([np.nan] * 5)
        estimate = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_empty_series_returns_nan(self):
        truth = pd.Series([], dtype=float)
        estimate = pd.Series([], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_perfect_predictions_returns_nan(self, small_data):
        truth, _ = small_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bic(truth, truth, n_params=1)
        assert np.isnan(result["value"].iloc[0])


# ---------------------------------------------------------------------------
# HQIC tests
# ---------------------------------------------------------------------------


class TestHQIC:
    def test_returns_dataframe(self, regression_data):
        truth, estimate = regression_data
        result = hqic(truth, estimate, n_params=1)
        assert isinstance(result, pd.DataFrame)

    def test_columns(self, regression_data):
        truth, estimate = regression_data
        result = hqic(truth, estimate, n_params=1)
        assert list(result.columns) == ["metric", "value"]

    def test_metric_name(self, regression_data):
        truth, estimate = regression_data
        result = hqic(truth, estimate, n_params=1)
        assert result["metric"].iloc[0] == "hqic"

    def test_known_value_k1(self, regression_data):
        truth, estimate = regression_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_hqic(t, e, k=1)
        result = hqic(truth, estimate, n_params=1)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_known_value_k3(self, regression_data):
        truth, estimate = regression_data
        t = np.asarray(truth)
        e = np.asarray(estimate)
        expected = _expected_hqic(t, e, k=3)
        result = hqic(truth, estimate, n_params=3)
        assert pytest.approx(result["value"].iloc[0], rel=1e-6) == expected

    def test_hqic_between_aic_and_bic_for_large_n(self, regression_data):
        """For large n and k>0, AIC <= HQIC <= BIC."""
        truth, estimate = regression_data
        k = 3
        aic_val = aic(truth, estimate, n_params=k)["value"].iloc[0]
        bic_val = bic(truth, estimate, n_params=k)["value"].iloc[0]
        hqic_val = hqic(truth, estimate, n_params=k)["value"].iloc[0]
        assert aic_val <= hqic_val <= bic_val

    def test_nan_inputs_ignored(self, regression_data):
        truth, estimate = regression_data
        truth_with_nan = truth.copy()
        truth_with_nan.iloc[:3] = np.nan
        result = hqic(truth_with_nan, estimate, n_params=1)
        assert np.isfinite(result["value"].iloc[0])

    def test_all_nan_returns_nan(self):
        truth = pd.Series([np.nan] * 5)
        estimate = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = hqic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_empty_series_returns_nan(self):
        truth = pd.Series([], dtype=float)
        estimate = pd.Series([], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = hqic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])

    def test_small_n_returns_nan_with_warning(self, small_data):
        """n=5 is below threshold of 3, but n=5 is >= 3 so it's fine.
        Actually, n<3 should warn and return NaN; test with n=2."""
        truth = pd.Series([1.0, 2.0])
        estimate = pd.Series([1.1, 1.9])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = hqic(truth, estimate, n_params=1)
        assert np.isnan(result["value"].iloc[0])
        assert len(caught) >= 1

    def test_perfect_predictions_returns_nan(self, regression_data):
        truth, _ = regression_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = hqic(truth, truth, n_params=1)
        assert np.isnan(result["value"].iloc[0])


# ---------------------------------------------------------------------------
# Cross-metric ordering
# ---------------------------------------------------------------------------


class TestInformationCriteriaOrdering:
    """Verify the expected ordering AIC <= HQIC <= BIC for typical datasets."""

    def test_ordering_n50_k1(self, regression_data):
        truth, estimate = regression_data
        k = 1
        aic_val = aic(truth, estimate, n_params=k)["value"].iloc[0]
        bic_val = bic(truth, estimate, n_params=k)["value"].iloc[0]
        hqic_val = hqic(truth, estimate, n_params=k)["value"].iloc[0]
        assert aic_val <= hqic_val
        assert hqic_val <= bic_val

    def test_ordering_n50_k5(self, regression_data):
        truth, estimate = regression_data
        k = 5
        aic_val = aic(truth, estimate, n_params=k)["value"].iloc[0]
        bic_val = bic(truth, estimate, n_params=k)["value"].iloc[0]
        hqic_val = hqic(truth, estimate, n_params=k)["value"].iloc[0]
        assert aic_val <= hqic_val
        assert hqic_val <= bic_val

    def test_all_three_are_finite(self, regression_data):
        truth, estimate = regression_data
        k = 2
        assert np.isfinite(aic(truth, estimate, n_params=k)["value"].iloc[0])
        assert np.isfinite(bic(truth, estimate, n_params=k)["value"].iloc[0])
        assert np.isfinite(hqic(truth, estimate, n_params=k)["value"].iloc[0])


# ---------------------------------------------------------------------------
# metric_set() compatibility
# ---------------------------------------------------------------------------


class TestMetricSetCompatibility:
    """Verify all three criteria work inside metric_set()."""

    def test_aic_in_metric_set(self, regression_data):
        truth, estimate = regression_data
        ms = metric_set(aic)
        result = ms(truth, estimate, n_params=2)
        assert isinstance(result, pd.DataFrame)
        assert "aic" in result["metric"].values
        assert np.isfinite(result.loc[result["metric"] == "aic", "value"].iloc[0])

    def test_bic_in_metric_set(self, regression_data):
        truth, estimate = regression_data
        ms = metric_set(bic)
        result = ms(truth, estimate, n_params=2)
        assert isinstance(result, pd.DataFrame)
        assert "bic" in result["metric"].values
        assert np.isfinite(result.loc[result["metric"] == "bic", "value"].iloc[0])

    def test_hqic_in_metric_set(self, regression_data):
        truth, estimate = regression_data
        ms = metric_set(hqic)
        result = ms(truth, estimate, n_params=2)
        assert isinstance(result, pd.DataFrame)
        assert "hqic" in result["metric"].values
        assert np.isfinite(result.loc[result["metric"] == "hqic", "value"].iloc[0])

    def test_combined_metric_set(self, regression_data):
        """All three criteria in one metric_set call."""
        truth, estimate = regression_data
        ms = metric_set(aic, bic, hqic)
        result = ms(truth, estimate, n_params=2)
        assert set(result["metric"].values) == {"aic", "bic", "hqic"}
        assert all(np.isfinite(result["value"].values))

    def test_mixed_metric_set_with_rmse(self, regression_data):
        """Mix information criteria with a standard metric."""
        from py_yardstick import rmse

        truth, estimate = regression_data
        ms = metric_set(rmse, aic, bic)
        result = ms(truth, estimate, n_params=2)
        assert "rmse" in result["metric"].values
        assert "aic" in result["metric"].values
        assert "bic" in result["metric"].values
        # rmse should not need n_params, but metric_set passes **kwargs through
        assert np.isfinite(result.loc[result["metric"] == "rmse", "value"].iloc[0])
