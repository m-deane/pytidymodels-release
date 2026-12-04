"""
Tests for CohortCollection edge cases.

CohortCollection does NOT have a filter_dates() method — the equivalent filtering
is achieved via by_horizon_count() which raises InsufficientDataError when no
cohorts survive the filter. filter_complete() and filter_incomplete() never raise.

The test_filter_all_excluded_raises test below uses by_horizon_count() with an
absurdly high value to trigger InsufficientDataError.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_signals.core.cohort import Cohort, CohortCollection
from py_signals.exceptions import InsufficientDataError
from test_signals._settled import with_m0_row

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_cohort():
    """A complete single cohort: 6 horizon observations plus the M+0 settlement row."""
    rows = []
    for h in [6, 5, 4, 3, 2, 1]:
        rows.append(
            {
                "observation_date": pd.Timestamp(f"2024-0{h}-01" if h <= 9 else "2024-01-01"),
                "relative_horizon": h,
                "divergence": float(h) * 0.1,
                "fundamental_value": 100.0,
                "forward_value": 100.0 - float(h) * 0.1,
                "settlement_value": 100.0,
            }
        )
    return Cohort("2024-07", with_m0_row(pd.DataFrame(rows)))


@pytest.fixture
def sample_cohort_collection(sample_cohort):
    """CohortCollection with a handful of cohorts."""
    cohorts = []
    for month in range(1, 5):
        rows = []
        for i, h in enumerate([6, 5, 4, 3, 2, 1]):
            obs_date = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
            rows.append(
                {
                    "observation_date": obs_date,
                    "relative_horizon": h,
                    "divergence": float(h) * 0.1 * month,
                    "fundamental_value": 100.0,
                    "forward_value": 100.0 - float(h) * 0.1 * month,
                    "settlement_value": 100.0 + month,
                }
            )
        cohorts.append(Cohort(f"2024-{month + 6:02d}", with_m0_row(pd.DataFrame(rows))))
    return CohortCollection(cohorts)


# ---------------------------------------------------------------------------
# Basic Cohort tests
# ---------------------------------------------------------------------------


class TestCohortBasic:
    def test_target_period(self, sample_cohort):
        assert sample_cohort.target_period == "2024-07"

    def test_n_observations(self, sample_cohort):
        assert sample_cohort.n_observations == 7

    def test_is_complete(self, sample_cohort):
        assert bool(sample_cohort.is_complete)  # is_complete returns np.bool_

    def test_horizons(self, sample_cohort):
        assert sample_cohort.horizons == [0, 1, 2, 3, 4, 5, 6]

    def test_divergence_at_horizon(self, sample_cohort):
        val = sample_cohort.divergence_at_horizon(3)
        assert val is not None
        assert abs(val - 0.3) < 1e-9

    def test_divergence_at_missing_horizon(self, sample_cohort):
        assert sample_cohort.divergence_at_horizon(99) is None

    def test_compression_rate_positive(self, sample_cohort):
        """Higher horizons should have higher divergence → positive compression."""
        rate = sample_cohort.compression_rate()
        assert isinstance(rate, float)
        assert rate > 0

    def test_at_horizon_returns_new_cohort(self, sample_cohort):
        result = sample_cohort.at_horizon(2)
        assert result is not sample_cohort
        assert result.n_observations == 1

    def test_repr(self, sample_cohort):
        r = repr(sample_cohort)
        assert "Cohort" in r
        assert "2024-07" in r

    def test_summary(self, sample_cohort):
        s = sample_cohort.summary()
        assert "2024-07" in s
        assert "Complete" in s


class TestCohortInsufficientData:
    def test_compression_rate_single_obs_raises(self):
        df = pd.DataFrame(
            {
                "observation_date": [pd.Timestamp("2024-01-01")],
                "relative_horizon": [3],
                "divergence": [0.5],
                "fundamental_value": [100.0],
                "forward_value": [99.5],
            }
        )
        cohort = Cohort("2024-04", df)
        with pytest.raises(InsufficientDataError):
            cohort.compression_rate()

    def test_compression_rate_same_horizon_raises(self):
        df = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-01-01", periods=3, freq="D"),
                "relative_horizon": [3, 3, 3],
                "divergence": [0.5, 0.6, 0.7],
                "fundamental_value": [100.0, 100.1, 100.2],
                "forward_value": [99.5, 99.5, 99.5],
            }
        )
        cohort = Cohort("2024-04", df)
        with pytest.raises(InsufficientDataError):
            cohort.compression_rate()


# ---------------------------------------------------------------------------
# CohortCollection tests
# ---------------------------------------------------------------------------


class TestCohortCollectionBasic:
    def test_n_cohorts(self, sample_cohort_collection):
        assert sample_cohort_collection.n_cohorts == 4

    def test_n_complete(self, sample_cohort_collection):
        # All our sample cohorts have settlement_value set
        assert sample_cohort_collection.n_complete == 4

    def test_target_periods_length(self, sample_cohort_collection):
        assert len(sample_cohort_collection.target_periods) == 4

    def test_iter(self, sample_cohort_collection):
        cohorts = list(sample_cohort_collection)
        assert len(cohorts) == 4
        assert all(isinstance(c, Cohort) for c in cohorts)

    def test_getitem(self, sample_cohort_collection):
        period = sample_cohort_collection.target_periods[0]
        cohort = sample_cohort_collection[period]
        assert cohort.target_period == period

    def test_getitem_missing_raises(self, sample_cohort_collection):
        with pytest.raises(KeyError):
            _ = sample_cohort_collection["9999-99"]

    def test_len(self, sample_cohort_collection):
        assert len(sample_cohort_collection) == 4

    def test_filter_complete(self, sample_cohort_collection):
        complete = sample_cohort_collection.filter_complete()
        assert isinstance(complete, CohortCollection)
        assert complete.n_cohorts > 0
        assert all(c.is_complete for c in complete)

    def test_filter_incomplete(self, sample_cohort_collection):
        incomplete = sample_cohort_collection.filter_incomplete()
        assert isinstance(incomplete, CohortCollection)
        # All cohorts are complete so result should be empty
        assert incomplete.n_cohorts == 0

    def test_mean_path_returns_dataframe(self, sample_cohort_collection):
        df = sample_cohort_collection.mean_path()
        assert isinstance(df, pd.DataFrame)
        assert "mean_divergence" in df.columns

    def test_summary_str(self, sample_cohort_collection):
        s = sample_cohort_collection.summary()
        assert "Cohort Collection Summary" in s
        assert "Total Cohorts: 4" in s

    def test_repr(self, sample_cohort_collection):
        r = repr(sample_cohort_collection)
        assert "CohortCollection" in r


class TestCohortCollectionEdgeCases:
    def test_filter_all_excluded_raises(self, sample_cohort_collection):
        """Filtering out all cohorts via by_horizon_count should raise InsufficientDataError."""
        with pytest.raises(InsufficientDataError):
            # Require 999 horizons — impossible for any cohort
            sample_cohort_collection.by_horizon_count(999)

    def test_completed_cohorts_empty_is_ok(self, sample_cohort_collection):
        """filter_complete() returning an empty collection should not raise.

        We manufacture a collection with no complete cohorts to verify this.
        """
        incomplete_rows = pd.DataFrame(
            {
                "observation_date": [pd.Timestamp("2024-01-01")],
                "relative_horizon": [3],
                "divergence": [0.5],
                "fundamental_value": [100.0],
                "forward_value": [99.5],
                # No settlement_value column → is_complete = False
            }
        )
        incomplete_cohort = Cohort("2030-01", incomplete_rows)
        collection = CohortCollection([incomplete_cohort])

        result = collection.filter_complete()
        assert result is not None
        assert result.n_cohorts == 0  # Empty but valid

    def test_empty_collection_from_panel_is_ok(self):
        """CohortCollection built from an empty cohort list should not raise."""
        collection = CohortCollection([])
        assert collection.n_cohorts == 0
        assert collection.n_complete == 0
        assert collection.target_periods == []
        assert list(collection) == []

    def test_mean_path_empty_collection_returns_empty_df(self):
        """mean_path() on an empty collection returns an empty DataFrame."""
        collection = CohortCollection([])
        df = collection.mean_path()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_filter_complete_returns_new_collection(self, sample_cohort_collection):
        """filter_complete returns a NEW CohortCollection, not the original."""
        result = sample_cohort_collection.filter_complete()
        assert result is not sample_cohort_collection

    def test_filter_incomplete_returns_new_collection(self, sample_cohort_collection):
        """filter_incomplete returns a NEW CohortCollection, not the original."""
        result = sample_cohort_collection.filter_incomplete()
        assert result is not sample_cohort_collection

    def test_by_horizon_count_keeps_qualifying_cohorts(self, sample_cohort_collection):
        """by_horizon_count keeps only cohorts with at least N distinct horizons."""
        # All our sample cohorts have 6 horizons
        result = sample_cohort_collection.by_horizon_count(4)
        assert result.n_cohorts == 4

    def test_by_horizon_count_filters_correctly(self):
        """Cohorts with fewer than min_horizons are excluded."""
        # 2 horizons only
        small_rows = pd.DataFrame(
            {
                "observation_date": [
                    pd.Timestamp("2024-01-01"),
                    pd.Timestamp("2024-02-01"),
                ],
                "relative_horizon": [2, 1],
                "divergence": [0.4, 0.2],
                "fundamental_value": [100.0, 100.0],
                "forward_value": [99.6, 99.8],
                "settlement_value": [np.nan, np.nan],
            }
        )
        # 6 horizons
        big_rows = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-01-01", periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                "fundamental_value": [100.0] * 6,
                "forward_value": [99.4, 99.5, 99.6, 99.7, 99.8, 99.9],
                "settlement_value": [np.nan] * 6,
            }
        )
        small_cohort = Cohort("2024-06", small_rows)
        big_cohort = Cohort("2024-07", big_rows)
        collection = CohortCollection([small_cohort, big_cohort])

        # Require at least 5 horizons — only big_cohort qualifies
        result = collection.by_horizon_count(5)
        assert result.n_cohorts == 1
        assert result.target_periods == ["2024-07"]
