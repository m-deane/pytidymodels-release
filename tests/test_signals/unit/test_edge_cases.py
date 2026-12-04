"""Edge case tests: empty panels, single cohorts, minimal data."""

import numpy as np
import pandas as pd
import pytest

from py_signals import ForwardCurve, VintagedForecast, align
from py_signals.analysis import analyze_convergence, optimal_timing
from py_signals.analysis.convergence import convergence_by_quantile
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Shared small panel fixture (multiple cohorts, used in immutability tests)
# ---------------------------------------------------------------------------


@pytest.fixture
def small_panel():
    """A small but valid multi-cohort panel for general edge-case tests."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    records = []
    for i, obs_date in enumerate(dates):
        for horizon in [1, 2, 3]:
            target_month = (obs_date.month + horizon - 1) % 12 + 1
            target_year = obs_date.year + (obs_date.month + horizon - 1) // 12
            target_period = f"{target_year:04d}-{target_month:02d}"
            records.append(
                {
                    "observation_date": obs_date,
                    "target_period": target_period,
                    "relative_horizon": horizon,
                    "fundamental_value": 50.0 + i * 0.1 + horizon * 0.5,
                    "forward_value": 49.0 + i * 0.1 + horizon * 0.4,
                    "divergence": 1.0 + horizon * 0.1,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": np.nan,
                }
            )
    from py_signals.core.divergence_panel import DivergencePanel

    return DivergencePanel.from_dataframe(pd.DataFrame(records))


# ---------------------------------------------------------------------------
# Single-cohort panel fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def single_cohort_panel():
    """Panel with exactly ONE delivery month (1 cohort)."""
    dates = pd.date_range("2023-01-01", periods=6, freq="MS")
    records = []
    for i, obs_date in enumerate(dates):
        records.append(
            {
                "obs_date": obs_date,
                "delivery": "2023-07",
                "fundamental": 20.0 + i * 0.5,
                "forward": 18.0 + i * 0.3,
                "vintage": obs_date - pd.Timedelta(days=7),
            }
        )
    df = pd.DataFrame(records)
    fcast = VintagedForecast.from_dataframe(
        df,
        observation_date="obs_date",
        target_period="delivery",
        value_col="fundamental",
        data_vintage="vintage",
    )
    fwd = ForwardCurve.from_dataframe(
        df,
        observation_date="obs_date",
        target_period="delivery",
        value_col="forward",
    )
    return align(fcast, fwd).compute_divergence()


# ---------------------------------------------------------------------------
# Zero-divergence panel fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def zero_divergence_panel():
    """Panel where fundamental == forward for all rows."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    records = []
    for obs_date in dates:
        for horizon in [1, 2, 3]:
            target_month = (obs_date.month + horizon - 1) % 12 + 1
            target_year = obs_date.year + (obs_date.month + horizon - 1) // 12
            target_period = f"{target_year:04d}-{target_month:02d}"
            records.append(
                {
                    "observation_date": obs_date,
                    "target_period": target_period,
                    "relative_horizon": horizon,
                    "fundamental_value": 50.0,
                    "forward_value": 50.0,
                    "divergence": 0.0,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": np.nan,
                }
            )
    from py_signals.core.divergence_panel import DivergencePanel

    return DivergencePanel.from_dataframe(pd.DataFrame(records))


# ===========================================================================
# Tests: at_horizon with a missing horizon
# ===========================================================================


class TestAtHorizonMissingHorizon:
    """at_horizon(99) on a panel without horizon 99 should return an empty panel."""

    def test_at_horizon_missing_horizon_returns_empty(self, small_panel):
        """Calling at_horizon with a non-existent horizon produces an empty panel."""
        result = small_panel.at_horizon(99)
        # Source code returns a filtered DataFrame, so result is a valid (empty) panel
        assert result is not None
        assert result.n_rows == 0

    def test_at_horizon_missing_returns_new_object(self, small_panel):
        """at_horizon with missing horizon still returns a new DivergencePanel."""
        result = small_panel.at_horizon(99)
        assert result is not small_panel


# ===========================================================================
# Tests: as_of with a date before all data
# ===========================================================================


class TestAsOfBeforeAllData:
    """as_of('1900-01-01') should return an empty panel, not raise."""

    def test_as_of_before_all_data_returns_empty(self, small_panel):
        """as_of with a date before all observations yields an empty panel."""
        result = small_panel.as_of("1900-01-01")
        assert result is not None
        assert result.n_rows == 0

    def test_as_of_returns_new_object(self, small_panel):
        """as_of always returns a new DivergencePanel instance."""
        mid_date = "2023-01-05"
        result = small_panel.as_of(mid_date)
        assert result is not small_panel

    def test_as_of_new_object_original_unchanged(self, small_panel):
        """The original panel is not mutated by as_of."""
        original_rows = small_panel.n_rows
        _ = small_panel.as_of("2023-01-03")
        assert small_panel.n_rows == original_rows


# ===========================================================================
# Tests: at_horizon immutability
# ===========================================================================


class TestAtHorizonImmutability:
    """at_horizon must return a NEW DivergencePanel and not mutate the original."""

    def test_at_horizon_returns_new_object(self, small_panel):
        """at_horizon returns a different object from the original."""
        result = small_panel.at_horizon(1)
        assert result is not small_panel

    def test_at_horizon_original_unchanged(self, small_panel):
        """Original panel rows are unchanged after at_horizon."""
        original_rows = small_panel.n_rows
        _ = small_panel.at_horizon(2)
        assert small_panel.n_rows == original_rows


# ===========================================================================
# Tests: single-cohort panel with analysis functions
# ===========================================================================


class TestSingleCohortPanel:
    """Analysis functions applied to a single-cohort panel."""

    def test_single_cohort_analyze_convergence_raises(self, single_cohort_panel):
        """analyze_convergence on a single-cohort panel should raise InsufficientDataError."""
        cohorts = single_cohort_panel.as_cohorts()
        with pytest.raises(InsufficientDataError):
            analyze_convergence(cohorts)

    def test_single_cohort_optimal_timing_raises(self, single_cohort_panel):
        """optimal_timing on a single-cohort panel should raise InsufficientDataError."""
        with pytest.raises(InsufficientDataError):
            optimal_timing(single_cohort_panel)

    def test_single_cohort_convergence_by_quantile_raises(self, single_cohort_panel):
        """convergence_by_quantile on a single-cohort panel should raise InsufficientDataError.

        A 6-row, single-target panel has too few observations for 4 quantiles (4 * 2 = 8 needed).
        """
        with pytest.raises(InsufficientDataError):
            convergence_by_quantile(single_cohort_panel, n_quantiles=4)


# ===========================================================================
# Tests: zero-divergence panel z-score
# ===========================================================================


class TestZeroDivergencePanel:
    """z_score on a zero-divergence panel (std == 0) should not crash."""

    def test_zero_divergence_z_score_does_not_crash(self, zero_divergence_panel):
        """z_score on a flat-divergence panel should return a panel without raising."""
        result = zero_divergence_panel.z_score(window=5)
        assert result is not None

    def test_zero_divergence_z_score_is_nan_or_zero(self, zero_divergence_panel):
        """When divergence is constant, z-score is undefined (NaN) or 0."""
        result = zero_divergence_panel.z_score(window=5)
        assert "divergence_zscore" in result._data.columns
        zscore_vals = result._data["divergence_zscore"].dropna()
        # All non-NaN values should be 0 (dividing 0 by std which may be 0 → NaN)
        # Either all-NaN or all-zero is acceptable
        if len(zscore_vals) > 0:
            assert np.allclose(zscore_vals, 0.0, atol=1e-9)

    def test_zero_divergence_z_score_returns_new_object(self, zero_divergence_panel):
        """z_score returns a new object even for zero-divergence data."""
        result = zero_divergence_panel.z_score(window=5)
        assert result is not zero_divergence_panel
