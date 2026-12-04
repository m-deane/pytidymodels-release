"""
Tests for cohort analysis classes.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.core.cohort import Cohort, CohortCollection
from py_signals.exceptions import ConfigurationError, InsufficientDataError
from test_signals._settled import with_m0_row


@pytest.fixture
def sample_cohort_data():
    """Create sample cohort data for testing."""
    return pd.DataFrame(
        {
            "observation_date": pd.to_datetime(
                [
                    "2024-09-15",
                    "2024-10-15",
                    "2024-11-15",
                    "2024-12-15",
                    "2025-01-15",
                    "2025-02-15",
                ]
            ),
            "relative_horizon": [6, 5, 4, 3, 2, 1],
            "divergence": [0.25, 0.20, 0.15, 0.12, 0.08, 0.04],
            "fundamental_value": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "forward_value": [125.0, 121.0, 117.0, 115.0, 112.0, 109.0],
            "settlement_value": [105.5] * 6,
        }
    )


@pytest.fixture
def settled_cohort_data(sample_cohort_data):
    """sample_cohort_data plus the M+0 row that makes the cohort complete."""
    return with_m0_row(sample_cohort_data)


@pytest.fixture
def incomplete_cohort_data():
    """Create incomplete cohort data (no settlement_value)."""
    return pd.DataFrame(
        {
            "observation_date": pd.to_datetime(
                [
                    "2025-01-15",
                    "2025-02-15",
                    "2025-03-15",
                ]
            ),
            "relative_horizon": [3, 2, 1],
            "divergence": [0.18, 0.12, 0.06],
            "fundamental_value": [100.0, 101.0, 102.0],
            "forward_value": [118.0, 113.0, 108.0],
        }
    )


@pytest.fixture
def single_observation_data():
    """Create cohort data with single observation."""
    return pd.DataFrame(
        {
            "observation_date": pd.to_datetime(["2025-01-15"]),
            "relative_horizon": [1],
            "divergence": [0.05],
            "fundamental_value": [100.0],
            "forward_value": [105.0],
        }
    )


class TestCohort:
    """Test suite for Cohort class."""

    def test_initialization(self, settled_cohort_data):
        """Test basic cohort initialization."""
        cohort = Cohort("2025-03", settled_cohort_data)
        assert cohort.target_period == "2025-03"
        assert cohort.n_observations == 7
        assert cohort.is_complete

    def test_initialization_alternative_period_format(self, sample_cohort_data):
        """Test initialization with different period formats."""
        cohort = Cohort("Mar-25", sample_cohort_data)
        assert cohort.target_period == "Mar-25"
        assert cohort.n_observations == 6

    def test_missing_required_columns(self):
        """Test that missing required columns raise ValueError."""
        incomplete_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "divergence": [0.05],
            }
        )
        with pytest.raises(ValueError, match="Missing required columns"):
            Cohort("2025-03", incomplete_data)

    def test_target_period_property(self, sample_cohort_data):
        """Test target_period property."""
        cohort = Cohort("2025-03", sample_cohort_data)
        assert cohort.target_period == "2025-03"

    def test_convergence_path_property(self, sample_cohort_data):
        """Test convergence_path property."""
        cohort = Cohort("2025-03", sample_cohort_data)
        path = cohort.convergence_path

        assert isinstance(path, pd.DataFrame)
        assert list(path.columns) == [
            "observation_date",
            "relative_horizon",
            "divergence",
        ]
        assert len(path) == 6
        assert path["relative_horizon"].tolist() == [6, 5, 4, 3, 2, 1]

    def test_convergence_path_immutability(self, sample_cohort_data):
        """Test that convergence_path returns a copy."""
        cohort = Cohort("2025-03", sample_cohort_data)
        path1 = cohort.convergence_path
        path1.loc[0, "divergence"] = 999.0

        path2 = cohort.convergence_path
        assert path2.iloc[0]["divergence"] != 999.0

    def test_is_complete_true(self, settled_cohort_data):
        """Test is_complete with settlement_value present."""
        cohort = Cohort("2025-03", settled_cohort_data)
        assert cohort.is_complete

    def test_is_complete_false_no_column(self, incomplete_cohort_data):
        """Test is_complete when settlement_value column missing."""
        cohort = Cohort("2025-06", incomplete_cohort_data)
        assert not cohort.is_complete

    def test_is_complete_false_null_values(self, sample_cohort_data):
        """Test is_complete when settlement_value is all nulls."""
        data = sample_cohort_data.copy()
        data["settlement_value"] = np.nan
        cohort = Cohort("2025-03", data)
        assert not cohort.is_complete

    def test_n_observations(self, sample_cohort_data):
        """Test n_observations property."""
        cohort = Cohort("2025-03", sample_cohort_data)
        assert cohort.n_observations == 6

    def test_compression_rate_positive_convergence(self, sample_cohort_data):
        """Test compression_rate with positive convergence."""
        cohort = Cohort("2025-03", sample_cohort_data)
        rate = cohort.compression_rate()

        # Divergence decreases from 0.25 to 0.04 over horizons 6 to 1
        # Expected slope ≈ (0.04 - 0.25) / (1 - 6) = -0.21 / -5 = 0.042
        assert rate > 0  # Positive means convergence
        assert abs(rate - 0.042) < 0.001

    def test_compression_rate_negative_divergence(self):
        """Test compression_rate with increasing divergence."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-02-15", "2025-03-15"]),
                "relative_horizon": [3, 2, 1],
                "divergence": [0.05, 0.10, 0.15],  # Increasing divergence
                "fundamental_value": [100.0, 101.0, 102.0],
                "forward_value": [105.0, 111.0, 117.0],
            }
        )
        cohort = Cohort("2025-04", data)
        rate = cohort.compression_rate()

        assert rate < 0  # Negative means divergence increasing

    def test_compression_rate_insufficient_observations(self, single_observation_data):
        """Test compression_rate with insufficient data."""
        cohort = Cohort("2025-02", single_observation_data)
        with pytest.raises(InsufficientDataError, match="at least 2 observations"):
            cohort.compression_rate()

    def test_compression_rate_same_horizon(self):
        """Test compression_rate when all observations at same horizon."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16", "2025-01-17"]),
                "relative_horizon": [2, 2, 2],
                "divergence": [0.10, 0.11, 0.12],
                "fundamental_value": [100.0, 101.0, 102.0],
                "forward_value": [110.0, 112.0, 114.0],
            }
        )
        cohort = Cohort("2025-03", data)
        with pytest.raises(InsufficientDataError, match="observations at multiple horizons"):
            cohort.compression_rate()

    def test_divergence_at_horizon_found(self, sample_cohort_data):
        """Test divergence_at_horizon when horizon exists."""
        cohort = Cohort("2025-03", sample_cohort_data)
        div = cohort.divergence_at_horizon(3)
        assert div == 0.12

    def test_divergence_at_horizon_not_found(self, sample_cohort_data):
        """Test divergence_at_horizon when horizon doesn't exist."""
        cohort = Cohort("2025-03", sample_cohort_data)
        div = cohort.divergence_at_horizon(10)
        assert div is None

    def test_divergence_at_horizon_multiple_observations(self):
        """Test divergence_at_horizon with multiple observations at same horizon."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-10", "2025-01-15", "2025-01-20"]),
                "relative_horizon": [2, 2, 2],
                "divergence": [0.10, 0.11, 0.12],
                "fundamental_value": [100.0, 101.0, 102.0],
                "forward_value": [110.0, 112.0, 114.0],
            }
        )
        cohort = Cohort("2025-03", data)
        div = cohort.divergence_at_horizon(2)
        # Should return most recent observation
        assert div == 0.12

    def test_summary_complete_cohort(self, settled_cohort_data):
        """Test summary for complete cohort."""
        cohort = Cohort("2025-03", settled_cohort_data)
        summary = cohort.summary()

        assert "Cohort: 2025-03" in summary
        assert "Status: Complete" in summary
        assert "Observations: 7" in summary
        assert "M+6 to M+0" in summary
        assert "Compression Rate:" in summary
        assert "Final Divergence:" in summary

    def test_summary_incomplete_cohort(self, incomplete_cohort_data):
        """Test summary for incomplete cohort."""
        cohort = Cohort("2025-06", incomplete_cohort_data)
        summary = cohort.summary()

        assert "Cohort: 2025-06" in summary
        assert "Status: Incomplete" in summary
        assert "Observations: 3" in summary

    def test_summary_single_observation(self, single_observation_data):
        """Test summary with single observation."""
        cohort = Cohort("2025-02", single_observation_data)
        summary = cohort.summary()

        assert "Observations: 1" in summary
        assert "N/A (insufficient data)" in summary

    def test_repr(self, sample_cohort_data, incomplete_cohort_data):
        """Test string representation."""
        cohort1 = Cohort("2025-03", sample_cohort_data)
        repr1 = repr(cohort1)
        assert "2025-03" in repr1
        assert "n_observations=6" in repr1
        assert "complete" in repr1

        cohort2 = Cohort("2025-06", incomplete_cohort_data)
        repr2 = repr(cohort2)
        assert "2025-06" in repr2
        assert "incomplete" in repr2

    def test_data_sorting(self):
        """Test that data is sorted by observation_date."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-03-15", "2025-01-15", "2025-02-15"]),
                "relative_horizon": [1, 3, 2],
                "divergence": [0.05, 0.15, 0.10],
                "fundamental_value": [102.0, 100.0, 101.0],
                "forward_value": [107.0, 115.0, 111.0],
            }
        )
        cohort = Cohort("2025-04", data)

        path = cohort.convergence_path
        dates = path["observation_date"].tolist()
        assert dates == sorted(dates)


class TestCohortCollection:
    """Test suite for CohortCollection class."""

    @pytest.fixture
    def sample_cohorts(self, settled_cohort_data, incomplete_cohort_data):
        """Create sample cohort collection."""
        cohort1 = Cohort("2025-03", settled_cohort_data)

        # Create second complete cohort
        data2 = settled_cohort_data.copy()
        data2["observation_date"] = data2["observation_date"] + pd.Timedelta(days=30)
        cohort2 = Cohort("2025-04", data2)

        # Create incomplete cohort
        cohort3 = Cohort("2025-06", incomplete_cohort_data)

        return [cohort1, cohort2, cohort3]

    def test_initialization(self, sample_cohorts):
        """Test collection initialization."""
        collection = CohortCollection(sample_cohorts)
        assert collection.n_cohorts == 3
        assert collection.n_complete == 2

    def test_initialization_empty(self):
        """Test initialization with empty list."""
        collection = CohortCollection([])
        assert collection.n_cohorts == 0
        assert collection.n_complete == 0

    def test_n_cohorts_property(self, sample_cohorts):
        """Test n_cohorts property."""
        collection = CohortCollection(sample_cohorts)
        assert collection.n_cohorts == 3

    def test_n_complete_property(self, sample_cohorts):
        """Test n_complete property."""
        collection = CohortCollection(sample_cohorts)
        assert collection.n_complete == 2

    def test_target_periods_property(self, sample_cohorts):
        """Test target_periods property."""
        collection = CohortCollection(sample_cohorts)
        periods = collection.target_periods
        assert periods == ["2025-03", "2025-04", "2025-06"]

    def test_iteration(self, sample_cohorts):
        """Test iteration over collection."""
        collection = CohortCollection(sample_cohorts)
        cohorts_list = list(collection)

        assert len(cohorts_list) == 3
        assert all(isinstance(c, Cohort) for c in cohorts_list)
        assert cohorts_list[0].target_period == "2025-03"

    def test_getitem_success(self, sample_cohorts):
        """Test accessing cohort by target_period."""
        collection = CohortCollection(sample_cohorts)
        cohort = collection["2025-03"]

        assert isinstance(cohort, Cohort)
        assert cohort.target_period == "2025-03"

    def test_getitem_not_found(self, sample_cohorts):
        """Test accessing non-existent target_period."""
        collection = CohortCollection(sample_cohorts)
        with pytest.raises(KeyError, match="not found in collection"):
            _ = collection["2025-12"]

    def test_len(self, sample_cohorts):
        """Test len() function."""
        collection = CohortCollection(sample_cohorts)
        assert len(collection) == 3

    def test_filter_complete(self, sample_cohorts):
        """Test filtering for complete cohorts only."""
        collection = CohortCollection(sample_cohorts)
        complete = collection.filter_complete()

        assert isinstance(complete, CohortCollection)
        assert complete.n_cohorts == 2
        assert complete.n_complete == 2
        assert all(c.is_complete for c in complete)

    def test_filter_incomplete(self, sample_cohorts):
        """Test filtering for incomplete cohorts only."""
        collection = CohortCollection(sample_cohorts)
        incomplete = collection.filter_incomplete()

        assert isinstance(incomplete, CohortCollection)
        assert incomplete.n_cohorts == 1
        assert incomplete.n_complete == 0
        assert all(not c.is_complete for c in incomplete)

    def test_filter_complete_all_complete(self, sample_cohorts):
        """Test filter_complete when all cohorts are complete."""
        complete_cohorts = [c for c in sample_cohorts if c.is_complete]
        collection = CohortCollection(complete_cohorts)
        filtered = collection.filter_complete()

        assert filtered.n_cohorts == len(complete_cohorts)

    def test_filter_incomplete_all_incomplete(self, sample_cohorts):
        """Test filter_incomplete when all cohorts are incomplete."""
        incomplete_cohorts = [c for c in sample_cohorts if not c.is_complete]
        collection = CohortCollection(incomplete_cohorts)
        filtered = collection.filter_incomplete()

        assert filtered.n_cohorts == len(incomplete_cohorts)

    def test_analyze_convergence_insufficient_cohorts(self, sample_cohorts):
        """Test that analyze_convergence checks for minimum cohorts."""
        collection = CohortCollection(sample_cohorts)
        # Only 2 complete cohorts, less than default min_cohorts=10
        with pytest.raises(InsufficientDataError, match="Insufficient complete cohorts"):
            collection.analyze_convergence()

    def test_analyze_convergence_metrics_kwarg_raises(self, sample_cohorts):
        """metrics= is reserved and must raise ConfigurationError (R-B10)."""
        # Build enough complete cohorts by repeating with unique target periods
        complete = [c for c in sample_cohorts if c.is_complete]
        if len(complete) < 2:
            pytest.skip("need complete cohorts")
        # Lower min_cohorts so we reach the metrics= guard
        collection = CohortCollection(complete)
        with pytest.raises(ConfigurationError, match="metrics= is not implemented"):
            collection.analyze_convergence(metrics=["mean_divergence"], min_cohorts=1)

    def test_summary(self, sample_cohorts):
        """Test summary generation."""
        collection = CohortCollection(sample_cohorts)
        summary = collection.summary()

        assert "Cohort Collection Summary" in summary
        assert "Total Cohorts: 3" in summary
        assert "Complete: 2" in summary
        assert "Incomplete: 1" in summary
        assert "2025-03 to 2025-06" in summary
        assert "Average Compression Rate" in summary

    def test_summary_empty_collection(self):
        """Test summary for empty collection."""
        collection = CohortCollection([])
        summary = collection.summary()

        assert "Total Cohorts: 0" in summary

    def test_summary_no_complete_cohorts(self, sample_cohorts):
        """Test summary with no complete cohorts."""
        incomplete_cohorts = [c for c in sample_cohorts if not c.is_complete]
        collection = CohortCollection(incomplete_cohorts)
        summary = collection.summary()

        assert "Complete: 0" in summary
        assert "Average Compression Rate" not in summary

    def test_repr(self, sample_cohorts):
        """Test string representation."""
        collection = CohortCollection(sample_cohorts)
        repr_str = repr(collection)

        assert "CohortCollection" in repr_str
        assert "n_cohorts=3" in repr_str
        assert "n_complete=2" in repr_str

    def test_immutability_of_input_list(self, sample_cohorts):
        """Test that modifying input list doesn't affect collection."""
        cohorts_copy = sample_cohorts.copy()
        collection = CohortCollection(cohorts_copy)

        cohorts_copy.pop()
        assert collection.n_cohorts == 3  # Should still have 3

    def test_cohort_map_lookup(self, sample_cohorts):
        """Test that cohort lookup is efficient and consistent."""
        collection = CohortCollection(sample_cohorts)

        # Access via __getitem__ and verify it's the same cohort
        cohort1 = collection["2025-03"]
        cohort2 = collection["2025-03"]

        # Should be the same object (not a copy)
        assert cohort1 is cohort2


class TestCohortEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_dataframe(self):
        """Test cohort with empty DataFrame."""
        data = pd.DataFrame(
            {
                "observation_date": pd.Series([], dtype="datetime64[ns]"),
                "relative_horizon": pd.Series([], dtype="int64"),
                "divergence": pd.Series([], dtype="float64"),
                "fundamental_value": pd.Series([], dtype="float64"),
                "forward_value": pd.Series([], dtype="float64"),
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.n_observations == 0
        assert not cohort.is_complete

    def test_horizon_zero(self):
        """Test cohort with horizon=0 (settlement month)."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-03-15"]),
                "relative_horizon": [0],
                "divergence": [0.02],
                "fundamental_value": [100.0],
                "forward_value": [102.0],
                "settlement_value": [100.5],
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.divergence_at_horizon(0) == 0.02

    def test_negative_horizon(self):
        """Test cohort with negative horizon (post-settlement)."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-04-15"]),
                "relative_horizon": [-1],
                "divergence": [0.0],
                "fundamental_value": [100.0],
                "forward_value": [100.0],
                "settlement_value": [100.0],
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.divergence_at_horizon(-1) == 0.0

    def test_very_large_divergence_values(self):
        """Test cohort with extreme divergence values."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-02-15"]),
                "relative_horizon": [2, 1],
                "divergence": [1000.0, 500.0],
                "fundamental_value": [100.0, 100.0],
                "forward_value": [100100.0, 50100.0],
            }
        )
        cohort = Cohort("2025-03", data)
        rate = cohort.compression_rate()
        assert rate > 0  # Should still compute compression

    def test_perfect_linear_convergence(self):
        """Test compression rate with perfect linear convergence."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(
                    [
                        "2025-01-15",
                        "2025-02-15",
                        "2025-03-15",
                        "2025-04-15",
                        "2025-05-15",
                    ]
                ),
                "relative_horizon": [5, 4, 3, 2, 1],
                "divergence": [0.50, 0.40, 0.30, 0.20, 0.10],  # Perfect -0.1 per step
                "fundamental_value": [100.0] * 5,
                "forward_value": [150.0, 140.0, 130.0, 120.0, 110.0],
            }
        )
        cohort = Cohort("2025-06", data)
        rate = cohort.compression_rate()
        assert abs(rate - 0.1) < 0.001  # Should be exactly 0.1

    def test_duplicate_target_periods_in_collection(self, sample_cohort_data):
        """Test collection with duplicate target periods."""
        cohort1 = Cohort("2025-03", sample_cohort_data)
        cohort2 = Cohort("2025-03", sample_cohort_data)

        # Last one wins in lookup map
        collection = CohortCollection([cohort1, cohort2])
        assert collection.n_cohorts == 2
        retrieved = collection["2025-03"]
        assert retrieved is cohort2  # Should be the last one added


# =============================================================================
# Additional tests targeting uncovered lines
# =============================================================================


class TestCohortProperties:
    """Tests targeting cohort property lines not yet covered (158, 170, 182-187)."""

    def test_horizons_property(self, sample_cohort_data):
        """Cover line 158: horizons property returns sorted list of unique horizons."""
        cohort = Cohort("2025-03", sample_cohort_data)
        horizons = cohort.horizons
        assert isinstance(horizons, list)
        assert horizons == [1, 2, 3, 4, 5, 6]
        assert horizons == sorted(horizons)

    def test_horizons_property_with_duplicates(self):
        """Cover line 158: horizons de-duplicates repeated horizon values."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-10", "2025-01-15", "2025-02-10"]),
                "relative_horizon": [2, 2, 1],
                "divergence": [0.10, 0.11, 0.05],
                "fundamental_value": [100.0, 101.0, 102.0],
                "forward_value": [110.0, 112.0, 107.0],
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.horizons == [1, 2]

    def test_observations_property(self, sample_cohort_data):
        """Cover line 170: observations property returns full DataFrame copy."""
        cohort = Cohort("2025-03", sample_cohort_data)
        obs = cohort.observations
        assert isinstance(obs, pd.DataFrame)
        assert len(obs) == 6
        # Verify it is a copy (mutation does not affect internal state)
        obs.loc[0, "divergence"] = 999.0
        assert cohort.observations.loc[0, "divergence"] != 999.0

    def test_realized_settlement_with_value(self, sample_cohort_data):
        """Cover lines 182-187: realized_settlement returns float when column present."""
        cohort = Cohort("2025-03", sample_cohort_data)
        result = cohort.realized_settlement
        assert result is not None
        assert isinstance(result, float)
        assert result == 105.5

    def test_realized_settlement_no_column(self):
        """Cover line 182-183: realized_settlement returns None when column missing."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.realized_settlement is None

    def test_realized_settlement_all_null(self):
        """Cover lines 185-186: realized_settlement returns None when all NaN."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
                "settlement_value": [np.nan],
            }
        )
        cohort = Cohort("2025-03", data)
        assert cohort.realized_settlement is None


class TestCohortAtHorizonAndBeforeSettlement:
    """Cover lines 208-211, 229-240: at_horizon and before_settlement methods."""

    def test_at_horizon_single_int(self, sample_cohort_data):
        """Cover line 208-211: at_horizon with a single int wraps to list."""
        cohort = Cohort("2025-03", sample_cohort_data)
        filtered = cohort.at_horizon(2)
        assert isinstance(filtered, Cohort)
        assert filtered.n_observations == 1
        assert filtered.horizons == [2]

    def test_at_horizon_list(self, sample_cohort_data):
        """Cover line 208-211: at_horizon with list keeps multiple horizons."""
        cohort = Cohort("2025-03", sample_cohort_data)
        filtered = cohort.at_horizon([1, 3, 5])
        assert isinstance(filtered, Cohort)
        assert filtered.n_observations == 3
        assert set(filtered.horizons) == {1, 3, 5}

    def test_at_horizon_nonexistent(self, sample_cohort_data):
        """at_horizon with missing horizon returns empty cohort."""
        cohort = Cohort("2025-03", sample_cohort_data)
        filtered = cohort.at_horizon(99)
        assert filtered.n_observations == 0

    def test_before_settlement_no_days_single_row(self):
        """Cover lines 229-230: before_settlement with single row returns self-copy."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
            }
        )
        cohort = Cohort("2025-03", data)
        result = cohort.before_settlement()
        assert isinstance(result, Cohort)
        assert result.n_observations == 1

    def test_before_settlement_no_days_excludes_last(self, sample_cohort_data):
        """Cover lines 237-238: before_settlement without days excludes final row."""
        cohort = Cohort("2025-03", sample_cohort_data)
        result = cohort.before_settlement()
        assert result.n_observations == 5

    def test_before_settlement_with_days(self, sample_cohort_data):
        """Cover lines 232-235: before_settlement with days applies date cutoff."""
        cohort = Cohort("2025-03", sample_cohort_data)
        result = cohort.before_settlement(days=60)
        assert isinstance(result, Cohort)
        assert result.n_observations < cohort.n_observations

    def test_before_settlement_with_days_single_row(self):
        """Cover line 229-230: before_settlement with days on single-row cohort."""
        data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
            }
        )
        cohort = Cohort("2025-03", data)
        result = cohort.before_settlement(days=30)
        assert isinstance(result, Cohort)


class TestCohortSummaryZeroObs:
    """Cover line 360: summary branch for zero observations."""

    def test_summary_zero_observations(self):
        """Cover line 360: 'Observations: 0' branch in summary."""
        data = pd.DataFrame(
            {
                "observation_date": pd.Series([], dtype="datetime64[ns]"),
                "relative_horizon": pd.Series([], dtype="int64"),
                "divergence": pd.Series([], dtype="float64"),
                "fundamental_value": pd.Series([], dtype="float64"),
                "forward_value": pd.Series([], dtype="float64"),
            }
        )
        cohort = Cohort("2025-03", data)
        summary = cohort.summary()
        assert "Observations: 0" in summary


class TestCohortSummaryFinalDivergence:
    """Cover line 370->374: final divergence branch only executes when n_observations > 0."""

    def test_summary_includes_final_divergence(self, sample_cohort_data):
        """Cover line 370->374: summary shows final divergence when data present."""
        cohort = Cohort("2025-03", sample_cohort_data)
        summary = cohort.summary()
        assert "Final Divergence: 0.0400" in summary


class TestCohortCollectionMissingLines:
    """Cover CohortCollection lines: 457, 462, 621-622, 643-672, 761->765, 772-773, 775->782."""

    @pytest.fixture
    def multi_cohort_collection(self, sample_cohort_data):
        """Build a collection with 3 complete cohorts for coverage."""
        cohorts = []
        base_divs = [0.25, 0.20, 0.15, 0.12, 0.08, 0.04]
        for month_offset in range(3):
            data = pd.DataFrame(
                {
                    "observation_date": pd.to_datetime(
                        [
                            f"2024-{9 + month_offset:02d}-15",
                            (
                                f"2024-{10 + month_offset:02d}-15"
                                if month_offset < 2
                                else "2024-12-15"
                            ),
                            (
                                f"2024-{11 + month_offset:02d}-15"
                                if month_offset < 1
                                else "2025-01-15"
                            ),
                            "2024-12-15",
                            "2025-01-15",
                            "2025-02-15",
                        ]
                    ),
                    "relative_horizon": [6, 5, 4, 3, 2, 1],
                    "divergence": base_divs,
                    "fundamental_value": [100.0] * 6,
                    "forward_value": [125.0, 121.0, 117.0, 115.0, 112.0, 109.0],
                    "settlement_value": [105.5] * 6,
                }
            )
            cohorts.append(Cohort(f"2025-0{month_offset + 3}", with_m0_row(data)))
        return CohortCollection(cohorts)

    def test_filter_complete_returns_cohort_collection(self, multi_cohort_collection):
        """Cover line 457: filter_complete() iterates complete cohorts correctly."""
        complete = multi_cohort_collection.filter_complete()
        assert isinstance(complete, CohortCollection)
        assert complete.n_cohorts == 3

    def test_filter_incomplete_returns_empty_collection(self, multi_cohort_collection):
        """Cover line 462: filter_incomplete() when all cohorts are complete."""
        incomplete = multi_cohort_collection.filter_incomplete()
        assert isinstance(incomplete, CohortCollection)
        assert incomplete.n_cohorts == 0

    def test_by_horizon_count_filter(self, multi_cohort_collection):
        """Cover lines 621-622: by_horizon_count filters by unique horizon count."""
        filtered = multi_cohort_collection.by_horizon_count(3)
        assert isinstance(filtered, CohortCollection)
        assert all(len(c.horizons) >= 3 for c in filtered)

    def test_by_horizon_count_excludes_sparse(self):
        """Cover lines 621-622: by_horizon_count excludes cohorts with few horizons."""
        sparse_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
                "settlement_value": [100.5],
            }
        )
        rich_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(
                    [
                        "2024-09-15",
                        "2024-10-15",
                        "2024-11-15",
                        "2024-12-15",
                        "2025-01-15",
                        "2025-02-15",
                    ]
                ),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [0.25, 0.20, 0.15, 0.12, 0.08, 0.04],
                "fundamental_value": [100.0] * 6,
                "forward_value": [125.0, 121.0, 117.0, 115.0, 112.0, 109.0],
                "settlement_value": [105.5] * 6,
            }
        )
        sparse_cohort = Cohort("2025-01", sparse_data)
        rich_cohort = Cohort("2025-03", with_m0_row(rich_data))
        collection = CohortCollection([sparse_cohort, rich_cohort])
        filtered = collection.by_horizon_count(5)
        assert filtered.n_cohorts == 1
        assert filtered["2025-03"].target_period == "2025-03"

    def test_mean_path_with_complete_cohorts(self, multi_cohort_collection):
        """Cover lines 643-672: mean_path computes per-horizon stats."""
        result = multi_cohort_collection.mean_path()
        assert isinstance(result, pd.DataFrame)
        assert "relative_horizon" in result.columns
        assert "mean_divergence" in result.columns
        assert "std_divergence" in result.columns
        assert "n_cohorts" in result.columns
        assert len(result) > 0

    def test_mean_path_values_correct(self, multi_cohort_collection):
        """Cover lines 643-672: mean_path values make sense."""
        result = multi_cohort_collection.mean_path()
        # All cohorts have identical divergence so std should be approximately 0
        assert (result["std_divergence"].abs() < 1e-10).all()
        # n_cohorts should match total complete count
        assert all(result["n_cohorts"] == 3)

    def test_mean_path_empty_when_no_complete(self):
        """Cover lines 645-648: mean_path returns empty DataFrame with no complete cohorts."""
        incomplete_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "relative_horizon": [1],
                "divergence": [0.05],
                "fundamental_value": [100.0],
                "forward_value": [105.0],
            }
        )
        cohort = Cohort("2025-06", incomplete_data)
        collection = CohortCollection([cohort])
        result = collection.mean_path()
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert list(result.columns) == [
            "relative_horizon",
            "mean_divergence",
            "std_divergence",
            "n_cohorts",
        ]

    def test_summary_compression_rate_computed(self, multi_cohort_collection):
        """Cover lines 761->765, 772-773: summary computes avg compression rates."""
        summary = multi_cohort_collection.summary()
        assert "Average Compression Rate (complete):" in summary

    def test_summary_all_complete_no_compression_rates(self):
        """Cover lines 775->782: summary branch where compression_rates list is populated."""
        # Two observations at same horizon prevents compression_rate computation
        # for one cohort; test that the try/except branch at 772-773 is covered
        bad_data = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-10", "2025-01-15"]),
                "relative_horizon": [0, 0],
                "divergence": [0.05, 0.06],
                "fundamental_value": [100.0, 101.0],
                "forward_value": [105.0, 107.0],
                "settlement_value": [100.5, 100.5],
            }
        )
        cohort = Cohort("2025-03", bad_data)
        collection = CohortCollection([cohort])
        # Should not raise; InsufficientDataError is caught
        summary = collection.summary()
        assert "Complete: 1" in summary


# ---------------------------------------------------------------------------
# plot_path and plot_paths (P1-19/20)
# ---------------------------------------------------------------------------


class TestCohortPlotPath:
    """Tests for Cohort.plot_path() convenience method."""

    def test_plot_path_returns_axes(self, settled_cohort_data):
        import matplotlib

        matplotlib.use("Agg")
        cohort = Cohort("2025-03", settled_cohort_data)
        result = cohort.plot_path(backend="matplotlib")
        import matplotlib.pyplot as plt

        assert result is not None
        plt.close("all")

    def test_plot_path_plotly_returns_figure(self, settled_cohort_data):
        pytest.importorskip("plotly")
        cohort = Cohort("2025-03", settled_cohort_data)
        result = cohort.plot_path(backend="plotly")
        assert result is not None

    def test_plot_path_incomplete_cohort(self, incomplete_cohort_data):
        """Incomplete cohorts have no settlement_value — plot_path should still work."""
        import matplotlib

        matplotlib.use("Agg")
        cohort = Cohort("2025-03", incomplete_cohort_data)
        import matplotlib.pyplot as plt

        # filter_complete() will find 0 complete cohorts — plot_paths raises ValueError
        with pytest.raises(ValueError, match="complete"):
            cohort.plot_path(backend="matplotlib")
        plt.close("all")


class TestCohortCollectionPlotPaths:
    """Tests for CohortCollection.plot_paths() convenience method."""

    @pytest.fixture
    def complete_collection(self, settled_cohort_data):
        cohorts = [Cohort(f"2025-{m:02d}", settled_cohort_data.copy()) for m in range(1, 5)]
        return CohortCollection(cohorts)

    def test_plot_paths_matplotlib(self, complete_collection):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result = complete_collection.plot_paths(n_recent=3, backend="matplotlib")
        assert result is not None
        plt.close("all")

    def test_plot_paths_plotly(self, complete_collection):
        pytest.importorskip("plotly")
        result = complete_collection.plot_paths(n_recent=3, backend="plotly")
        assert result is not None

    def test_plot_paths_with_highlight(self, complete_collection):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result = complete_collection.plot_paths(
            n_recent=3, highlight="2025-01", backend="matplotlib"
        )
        assert result is not None
        plt.close("all")

    def test_plot_paths_returns_figure(self, complete_collection):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.figure
        import matplotlib.pyplot as plt

        result = complete_collection.plot_paths(backend="matplotlib")
        assert isinstance(result, matplotlib.figure.Figure)
        plt.close("all")
