"""
Tests for ConvergenceAnalysis.compare_horizons() method.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.convergence import (
    ConvergenceAnalysis,
    HorizonMetrics,
    analyze_convergence,
)
from py_signals.core.cohort import Cohort, CohortCollection
from test_signals._settled import with_m0_row


@pytest.fixture
def sample_complete_cohorts():
    """Create multiple complete cohorts for testing."""
    cohorts = []

    for i in range(15):
        base_date = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
        target_period = f"2024-{(i % 12) + 1:02d}"

        np.random.seed(i)
        noise = np.random.normal(0, 0.02, 6)

        data = pd.DataFrame(
            {
                "observation_date": pd.date_range(base_date, periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [
                    0.80 + noise[0],
                    0.65 + noise[1],
                    0.50 + noise[2],
                    0.35 + noise[3],
                    0.20 + noise[4],
                    0.08 + noise[5],
                ],
                "fundamental_value": [100.0] * 6,
                "forward_value": [
                    100.0 - (0.80 + noise[0]),
                    100.0 - (0.65 + noise[1]),
                    100.0 - (0.50 + noise[2]),
                    100.0 - (0.35 + noise[3]),
                    100.0 - (0.20 + noise[4]),
                    100.0 - (0.08 + noise[5]),
                ],
                "settlement_value": [99.95] * 6,
            }
        )
        cohorts.append(Cohort(target_period, with_m0_row(data)))

    return CohortCollection(cohorts)


class TestCompareHorizons:
    """Test suite for ConvergenceAnalysis.compare_horizons()."""

    def test_returns_dataframe(self, sample_complete_cohorts):
        """compare_horizons() returns a pandas DataFrame."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        assert isinstance(result, pd.DataFrame)

    def test_columns(self, sample_complete_cohorts):
        """DataFrame has the expected columns."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        expected_columns = [
            "horizon",
            "compression_rate",
            "directional_consistency",
            "n_cohorts",
            "mean_divergence",
            "std_divergence",
        ]
        assert list(result.columns) == expected_columns

    def test_row_count_matches_horizons(self, sample_complete_cohorts):
        """One row per horizon analyzed."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        assert len(result) == 6

    def test_sorted_descending(self, sample_complete_cohorts):
        """Rows are sorted by horizon descending (M+6 first)."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        horizons = result["horizon"].tolist()
        assert horizons == [6, 5, 4, 3, 2, 1]

    def test_furthest_horizon_has_nan_compression(self, sample_complete_cohorts):
        """Furthest horizon has NaN for compression_rate and directional_consistency."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        first_row = result.iloc[0]  # horizon 6 (furthest)
        assert pd.isna(first_row["compression_rate"])
        assert pd.isna(first_row["directional_consistency"])

    def test_non_furthest_horizons_have_values(self, sample_complete_cohorts):
        """Non-furthest horizons have non-NaN compression_rate and directional_consistency."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        non_furthest = result.iloc[1:]  # horizons 5 through 1
        assert non_furthest["compression_rate"].notna().all()
        assert non_furthest["directional_consistency"].notna().all()

    def test_n_cohorts_matches_observations(self, sample_complete_cohorts):
        """n_cohorts column matches n_observations from HorizonMetrics."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        for _, row in result.iterrows():
            h = int(row["horizon"])
            metrics = analysis.get_horizon(h)
            assert row["n_cohorts"] == metrics.n_observations

    def test_mean_divergence_values(self, sample_complete_cohorts):
        """mean_divergence values match those from get_horizon()."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        for _, row in result.iterrows():
            h = int(row["horizon"])
            metrics = analysis.get_horizon(h)
            assert abs(row["mean_divergence"] - metrics.mean_divergence) < 1e-10

    def test_std_divergence_values(self, sample_complete_cohorts):
        """std_divergence values match those from get_horizon()."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        for _, row in result.iterrows():
            h = int(row["horizon"])
            metrics = analysis.get_horizon(h)
            assert abs(row["std_divergence"] - metrics.std_divergence) < 1e-10

    def test_subset_horizons(self, sample_complete_cohorts):
        """Works with a subset of horizons."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(2, 5))
        result = analysis.compare_horizons()
        assert len(result) == 3
        assert result["horizon"].tolist() == [4, 3, 2]

    def test_single_horizon(self, sample_complete_cohorts):
        """Works with a single horizon."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(3, 4))
        result = analysis.compare_horizons()
        assert len(result) == 1
        assert result["horizon"].iloc[0] == 3

    def test_convergent_pattern_positive_compression(self, sample_complete_cohorts):
        """Convergent cohorts show positive compression rates."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        non_furthest = result[result["compression_rate"].notna()]
        assert (non_furthest["compression_rate"] > 0).all()

    def test_directional_consistency_range(self, sample_complete_cohorts):
        """Directional consistency is between 0 and 1."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        valid = result["directional_consistency"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_from_direct_init(self):
        """compare_horizons works when ConvergenceAnalysis is created directly."""
        metrics = {
            1: HorizonMetrics(1, 0.12, 0.05, 0.08, 0.75, 90.0, 48),
            2: HorizonMetrics(2, 0.20, 0.08, 0.15, 0.70, 85.0, 48),
            3: HorizonMetrics(3, 0.35, 0.12, None, None, 80.0, 45),
        }
        analysis = ConvergenceAnalysis(horizons=[1, 2, 3], metrics=metrics, n_cohorts=48)
        result = analysis.compare_horizons()

        assert len(result) == 3
        assert result["horizon"].tolist() == [3, 2, 1]
        assert result.iloc[0]["mean_divergence"] == 0.35
        assert result.iloc[2]["mean_divergence"] == 0.12

    def test_reset_index(self, sample_complete_cohorts):
        """Index is reset (0, 1, 2, ...) regardless of horizon values."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))
        result = analysis.compare_horizons()
        assert list(result.index) == list(range(len(result)))
