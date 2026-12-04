"""
Tests for CohortCollection.find_similar() method.
"""

import pandas as pd
import pytest

from py_signals.core.cohort import Cohort, CohortCollection
from py_signals.exceptions import InsufficientDataError


def _make_cohort(
    target_period: str,
    divergences: list[float],
    horizons: list[int] | None = None,
    complete: bool = True,
) -> Cohort:
    """Helper to create a cohort with the given divergence values."""
    n = len(divergences)
    if horizons is None:
        horizons = list(range(n, 0, -1))
    base_date = pd.Timestamp("2024-01-01")
    data = pd.DataFrame(
        {
            "observation_date": pd.date_range(base_date, periods=n, freq="MS"),
            "relative_horizon": horizons,
            "divergence": divergences,
            "fundamental_value": [100.0] * n,
            "forward_value": [100.0 - d for d in divergences],
        }
    )
    if complete:
        data["settlement_value"] = [99.95] * n
    return Cohort(target_period, data)


@pytest.fixture
def diverse_collection() -> CohortCollection:
    """Build a collection with varied divergence profiles for similarity tests."""
    cohorts = [
        # Focal cohort: moderate convergence
        _make_cohort("2024-01", [0.80, 0.60, 0.40, 0.20]),
        # Very similar initial divergence to focal
        _make_cohort("2024-02", [0.82, 0.65, 0.42, 0.18]),
        # Very different initial divergence
        _make_cohort("2024-03", [2.00, 1.50, 1.00, 0.50]),
        # Close mean divergence to focal
        _make_cohort("2024-04", [0.78, 0.58, 0.38, 0.22]),
        # Different compression rate (flat)
        _make_cohort("2024-05", [0.50, 0.50, 0.50, 0.50]),
        # Similar compression rate to focal
        _make_cohort("2024-06", [1.00, 0.80, 0.60, 0.40]),
        # Opposite direction (diverging)
        _make_cohort("2024-07", [0.10, 0.30, 0.50, 0.70]),
    ]
    return CohortCollection(cohorts)


class TestFindSimilar:
    """Test suite for CohortCollection.find_similar()."""

    def test_basic_initial_divergence(self, diverse_collection):
        """find_similar returns cohorts ranked by initial divergence distance."""
        result = diverse_collection.find_similar("2024-01", metric="initial_divergence", n=3)
        assert isinstance(result, CohortCollection)
        assert result.n_cohorts == 3
        # The focal cohort should not be in the result
        assert all(c.target_period != "2024-01" for c in result)

    def test_initial_divergence_ordering(self, diverse_collection):
        """The most similar cohort by initial divergence should come first."""
        result = diverse_collection.find_similar("2024-01", metric="initial_divergence", n=6)
        # Focal has initial_div=0.80, so 2024-02 (0.82) and 2024-04 (0.78) are closest
        periods = result.target_periods
        assert periods[0] in ("2024-02", "2024-04")

    def test_compression_rate_metric(self, diverse_collection):
        """find_similar works with compression_rate metric."""
        result = diverse_collection.find_similar("2024-01", metric="compression_rate", n=2)
        assert isinstance(result, CohortCollection)
        assert result.n_cohorts == 2
        assert all(c.target_period != "2024-01" for c in result)

    def test_mean_divergence_metric(self, diverse_collection):
        """find_similar works with mean_divergence metric."""
        result = diverse_collection.find_similar("2024-01", metric="mean_divergence", n=2)
        assert isinstance(result, CohortCollection)
        assert result.n_cohorts == 2

    def test_n_larger_than_candidates(self, diverse_collection):
        """When n exceeds available candidates, return all candidates."""
        result = diverse_collection.find_similar("2024-01", metric="initial_divergence", n=100)
        # 7 cohorts total minus the focal = 6 candidates
        assert result.n_cohorts == 6

    def test_n_equals_one(self, diverse_collection):
        """n=1 returns the single most similar cohort."""
        result = diverse_collection.find_similar("2024-01", metric="initial_divergence", n=1)
        assert result.n_cohorts == 1

    def test_keyerror_missing_target_period(self, diverse_collection):
        """Raises KeyError if target_period is not in the collection."""
        with pytest.raises(KeyError, match="not found in collection"):
            diverse_collection.find_similar("2099-01", metric="initial_divergence")

    def test_insufficient_data_single_cohort(self):
        """Raises InsufficientDataError if only one cohort in collection."""
        cohort = _make_cohort("2024-01", [0.80, 0.60, 0.40])
        collection = CohortCollection([cohort])
        with pytest.raises(InsufficientDataError, match="at least 2 cohorts"):
            collection.find_similar("2024-01", metric="initial_divergence")

    def test_invalid_metric(self, diverse_collection):
        """Raises ValueError for unsupported metric."""
        with pytest.raises(ValueError, match="metric must be one of"):
            diverse_collection.find_similar("2024-01", metric="nonsense")

    def test_focal_cohort_excluded(self, diverse_collection):
        """Focal cohort is never in the result."""
        for metric in ("initial_divergence", "compression_rate", "mean_divergence"):
            result = diverse_collection.find_similar("2024-01", metric=metric, n=100)
            assert all(c.target_period != "2024-01" for c in result)

    def test_result_is_new_collection(self, diverse_collection):
        """The returned CohortCollection is a new object."""
        result = diverse_collection.find_similar("2024-01", metric="initial_divergence", n=3)
        assert result is not diverse_collection

    def test_empty_path_cohort_skipped(self):
        """Cohorts with empty convergence paths are skipped."""
        focal = _make_cohort("2024-01", [0.80, 0.60, 0.40])
        empty_data = pd.DataFrame(
            {
                "observation_date": pd.Series([], dtype="datetime64[ns]"),
                "relative_horizon": pd.Series([], dtype="int64"),
                "divergence": pd.Series([], dtype="float64"),
                "fundamental_value": pd.Series([], dtype="float64"),
                "forward_value": pd.Series([], dtype="float64"),
                "settlement_value": pd.Series([], dtype="float64"),
            }
        )
        empty_cohort = Cohort("2024-02", empty_data)
        valid = _make_cohort("2024-03", [0.82, 0.62, 0.42])

        collection = CohortCollection([focal, empty_cohort, valid])
        result = collection.find_similar("2024-01", metric="initial_divergence", n=5)
        # Empty cohort should be skipped; only valid returned
        assert result.n_cohorts == 1
        assert result.target_periods == ["2024-03"]

    def test_compression_rate_single_horizon_skipped(self):
        """Cohorts with only one unique horizon are skipped for compression_rate."""
        focal = _make_cohort("2024-01", [0.80, 0.60, 0.40])
        single_h = _make_cohort("2024-02", [0.50], horizons=[1])
        valid = _make_cohort("2024-03", [0.82, 0.62, 0.42])

        collection = CohortCollection([focal, single_h, valid])
        result = collection.find_similar("2024-01", metric="compression_rate", n=5)
        assert result.n_cohorts == 1
        assert result.target_periods == ["2024-03"]

    def test_default_parameters(self, diverse_collection):
        """Works with default metric and n values."""
        result = diverse_collection.find_similar("2024-01")
        assert isinstance(result, CohortCollection)
        assert result.n_cohorts == 5  # default n=5

    def test_all_candidates_unusable_raises(self):
        """InsufficientDataError if no candidates can compute the metric."""
        focal = _make_cohort("2024-01", [0.80, 0.60, 0.40])
        # Single-horizon cohorts can't compute compression_rate
        bad1 = _make_cohort("2024-02", [0.50], horizons=[1])
        bad2 = _make_cohort("2024-03", [0.30], horizons=[2])
        collection = CohortCollection([focal, bad1, bad2])
        with pytest.raises(InsufficientDataError, match="No comparable cohorts"):
            collection.find_similar("2024-01", metric="compression_rate")
