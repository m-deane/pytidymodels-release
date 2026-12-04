"""
Tests for rolling/horizon-level validation functions in validation.py.

Covers:
- rolling_predictive_power()
- predictive_power_by_horizon()
- signal_rank_autocorrelation()
- test_predictive_power(adjust_for_horizon=...)
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.validation import (
    predictive_power_by_horizon,
    rolling_predictive_power,
    signal_rank_autocorrelation,
)
from py_signals.analysis.validation import (
    test_predictive_power as run_predictive_power,
)
from py_signals.core.divergence_panel import DivergencePanel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(
    n_dates: int = 300, horizons: list[int] | None = None, seed: int = 42
) -> DivergencePanel:
    """Build a synthetic DivergencePanel for rolling validation tests."""
    if horizons is None:
        horizons = [1, 2, 3, 4, 5, 6]

    np.random.seed(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="B")
    rows = []

    base_fv = 100.0
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = base_fv + np.random.randn() * 3
            fw = fv + np.random.randn() * 1.5
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )

    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def aligned_panel(sample_fundamentals_df, sample_forwards_df, sample_settlements_df):
    from py_signals import ForwardCurve, VintagedForecast, align

    fundamentals = VintagedForecast.from_dataframe(
        sample_fundamentals_df,
        observation_date="forecast_date",
        target_period="delivery_month",
        value_col="fair_value",
        data_vintage="data_as_of",
    )
    forwards = ForwardCurve.from_dataframe(
        sample_forwards_df,
        observation_date="price_date",
        target_period="contract_month",
        value_col="price",
    )
    panel = align(fundamentals, forwards)
    return panel.compute_divergence()


# ---------------------------------------------------------------------------
# TestRollingPredictivePower
# ---------------------------------------------------------------------------


class TestRollingPredictivePower:
    """Tests for rolling_predictive_power()."""

    def test_returns_dataframe(self, aligned_panel):
        result = rolling_predictive_power(aligned_panel, window=12)
        assert isinstance(result, pd.DataFrame)

    def test_output_columns(self, aligned_panel):
        result = rolling_predictive_power(aligned_panel, window=12)
        expected_cols = {"observation_date", "ic", "ic_std", "n_observations"}
        assert expected_cols.issubset(set(result.columns))

    def test_no_pvalue_column(self, aligned_panel):
        """P1-16: p-values removed due to overlapping-window iid violation."""
        result = rolling_predictive_power(aligned_panel, window=12)
        assert "ic_pvalue" not in result.columns
        assert "significant" not in result.columns

    def test_ic_std_column_present(self, aligned_panel):
        result = rolling_predictive_power(aligned_panel, window=12)
        assert "ic_std" in result.columns

    def test_window_parameter(self):
        panel = make_panel(n_dates=300)
        result_6 = rolling_predictive_power(panel, window=6)
        result_12 = rolling_predictive_power(panel, window=12)
        # Both should return DataFrames; they may differ in NaN distribution
        assert isinstance(result_6, pd.DataFrame)
        assert isinstance(result_12, pd.DataFrame)
        # With a wider window, more rows pass min_periods — so result_12 should
        # have at least as many non-NaN rows as result_6 (or equal).
        n_valid_6 = result_6["ic"].notna().sum()
        n_valid_12 = result_12["ic"].notna().sum()
        assert n_valid_12 >= n_valid_6

    def test_min_periods_filters_nan(self):
        panel = make_panel(n_dates=200)
        result_low = rolling_predictive_power(panel, window=12, min_periods=2)
        result_high = rolling_predictive_power(panel, window=12, min_periods=50)
        # Higher min_periods should produce more NaN rows
        n_nan_low = result_low["ic"].isna().sum()
        n_nan_high = result_high["ic"].isna().sum()
        assert n_nan_high >= n_nan_low

    def test_insufficient_data_returns_nan(self):
        """A panel with only 2 rows of data should produce all-NaN IC values."""
        rows = [
            {
                "observation_date": pd.Timestamp("2020-01-01"),
                "target_period": "2020-03",
                "fundamental_value": 100.0,
                "forward_value": 99.0,
                "divergence": 1.0,
                "relative_horizon": 2,
                "data_vintage": pd.Timestamp("2020-01-01"),
                "settlement_value": np.nan,
            },
            {
                "observation_date": pd.Timestamp("2020-01-02"),
                "target_period": "2020-04",
                "fundamental_value": 101.0,
                "forward_value": 100.0,
                "divergence": 1.0,
                "relative_horizon": 2,
                "data_vintage": pd.Timestamp("2020-01-02"),
                "settlement_value": np.nan,
            },
        ]
        panel = DivergencePanel(pd.DataFrame(rows))
        result = rolling_predictive_power(panel, window=12, min_periods=6)
        # Should return a DataFrame (possibly empty or all NaN)
        assert isinstance(result, pd.DataFrame)
        if len(result) > 0:
            assert result["ic"].isna().all()

    def test_n_observations_is_non_negative(self, aligned_panel):
        result = rolling_predictive_power(aligned_panel, window=6)
        if len(result) > 0:
            assert (result["n_observations"] >= 0).all()


# ---------------------------------------------------------------------------
# TestPredictivePowerByHorizon
# ---------------------------------------------------------------------------


class TestPredictivePowerByHorizon:
    """Tests for predictive_power_by_horizon()."""

    def test_returns_dataframe(self, aligned_panel):
        result = predictive_power_by_horizon(aligned_panel)
        assert isinstance(result, pd.DataFrame)

    def test_output_columns(self, aligned_panel):
        result = predictive_power_by_horizon(aligned_panel)
        expected_cols = {
            "horizon",
            "ic",
            "ic_pvalue",
            "significant",
            "n_obs",
            "conclusion",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_horizons_parameter(self, aligned_panel):
        horizons = [2, 3]
        result = predictive_power_by_horizon(aligned_panel, horizons=horizons)
        assert len(result) == len(horizons)
        assert set(result["horizon"].tolist()) == set(horizons)

    def test_conclusion_values(self, aligned_panel):
        result = predictive_power_by_horizon(aligned_panel)
        valid_conclusions = {"PREDICTIVE", "NOT_PREDICTIVE", "INCONCLUSIVE"}
        for conclusion in result["conclusion"]:
            assert conclusion in valid_conclusions

    def test_default_horizons(self, aligned_panel):
        """Default horizons [1,2,3,4,5,6] should produce 6 rows."""
        result = predictive_power_by_horizon(aligned_panel)
        assert len(result) == 6

    def test_ic_range_when_not_nan(self, aligned_panel):
        """IC (Spearman correlation) must be in [-1, 1] when not NaN."""
        result = predictive_power_by_horizon(aligned_panel)
        valid_ic = result["ic"].dropna()
        if len(valid_ic) > 0:
            assert (valid_ic >= -1.0).all()
            assert (valid_ic <= 1.0).all()

    def test_pvalue_range_when_not_nan(self, aligned_panel):
        result = predictive_power_by_horizon(aligned_panel)
        valid_pv = result["ic_pvalue"].dropna()
        if len(valid_pv) > 0:
            assert (valid_pv >= 0.0).all()
            assert (valid_pv <= 1.0).all()

    def test_custom_significance(self, aligned_panel):
        result_strict = predictive_power_by_horizon(aligned_panel, significance=0.001)
        result_lenient = predictive_power_by_horizon(aligned_panel, significance=0.99)
        assert isinstance(result_strict, pd.DataFrame)
        assert isinstance(result_lenient, pd.DataFrame)
        # Lenient threshold -> at least as many significant rows
        n_sig_strict = result_strict["significant"].sum()
        n_sig_lenient = result_lenient["significant"].sum()
        assert n_sig_lenient >= n_sig_strict


# ---------------------------------------------------------------------------
# TestSignalRankAutocorrelation
# ---------------------------------------------------------------------------


class TestSignalRankAutocorrelation:
    """Tests for signal_rank_autocorrelation()."""

    def test_returns_dataframe(self, aligned_panel):
        result = signal_rank_autocorrelation(aligned_panel)
        assert isinstance(result, pd.DataFrame)

    def test_output_columns(self, aligned_panel):
        result = signal_rank_autocorrelation(aligned_panel)
        expected_cols = {"lag", "autocorrelation", "n_pairs", "interpretation"}
        assert expected_cols.issubset(set(result.columns))

    def test_lags_parameter(self, aligned_panel):
        lags = [1, 2]
        result = signal_rank_autocorrelation(aligned_panel, lags=lags)
        assert len(result) == len(lags)
        assert set(result["lag"].tolist()) == set(lags)

    def test_interpretation_values(self, aligned_panel):
        result = signal_rank_autocorrelation(aligned_panel)
        valid_interps = {"HIGH", "MODERATE", "LOW"}
        for interp in result["interpretation"]:
            assert interp in valid_interps

    def test_autocorrelation_range(self, aligned_panel):
        """Autocorrelation must be in [-1, 1] when not NaN."""
        result = signal_rank_autocorrelation(aligned_panel)
        valid_ac = result["autocorrelation"].dropna()
        if len(valid_ac) > 0:
            assert (valid_ac >= -1.0).all()
            assert (valid_ac <= 1.0).all()

    def test_default_lags(self, aligned_panel):
        """Default lags [1,2,3,6] should produce 4 rows."""
        result = signal_rank_autocorrelation(aligned_panel)
        assert len(result) == 4
        assert set(result["lag"].tolist()) == {1, 2, 3, 6}

    def test_n_pairs_non_negative(self, aligned_panel):
        result = signal_rank_autocorrelation(aligned_panel)
        assert (result["n_pairs"] >= 0).all()

    def test_large_panel_returns_results(self):
        panel = make_panel(n_dates=300)
        result = signal_rank_autocorrelation(panel, lags=[1, 3])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# TestAdjustForHorizon
# ---------------------------------------------------------------------------


class TestAdjustForHorizon:
    """Tests for the adjust_for_horizon parameter of test_predictive_power()."""

    def test_adjust_false_default(self):
        """adjust_for_horizon=False (default) should run without error."""
        panel = make_panel(n_dates=300)
        result = run_predictive_power(panel, adjust_for_horizon=False)
        from py_signals.analysis.validation import ValidationTestResult

        assert isinstance(result, ValidationTestResult)

    def test_adjust_true(self):
        """adjust_for_horizon=True should run without error."""
        panel = make_panel(n_dates=300)
        result = run_predictive_power(panel, adjust_for_horizon=True)
        from py_signals.analysis.validation import ValidationTestResult

        assert isinstance(result, ValidationTestResult)

    def test_details_contains_horizon_adjusted_key(self):
        """When not inconclusive, details must contain horizon_adjusted key."""
        panel = make_panel(n_dates=300)
        from py_signals.analysis.validation import TestConclusion

        for flag in (True, False):
            result = run_predictive_power(panel, adjust_for_horizon=flag)
            if result.conclusion != TestConclusion.INCONCLUSIVE:
                assert "horizon_adjusted" in result.details
                assert result.details["horizon_adjusted"] == flag

    def test_adjust_true_records_flag_in_details(self):
        """Explicit check that horizon_adjusted=True appears in details."""
        panel = make_panel(n_dates=300)
        from py_signals.analysis.validation import TestConclusion

        result = run_predictive_power(panel, adjust_for_horizon=True)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert result.details.get("horizon_adjusted") is True

    def test_adjust_false_records_flag_in_details(self):
        """Explicit check that horizon_adjusted=False appears in details."""
        panel = make_panel(n_dates=300)
        from py_signals.analysis.validation import TestConclusion

        result = run_predictive_power(panel, adjust_for_horizon=False)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert result.details.get("horizon_adjusted") is False
