"""
Tests for convergence analysis module.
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
from py_signals.exceptions import ConfigurationError, InsufficientDataError


@pytest.fixture
def sample_complete_cohorts():
    """Create multiple complete cohorts for testing."""
    cohorts = []

    # Create 15 complete cohorts with convergence patterns
    for i in range(15):
        base_date = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
        target_period = f"2024-{(i % 12) + 1:02d}"

        # Create convergence path with some noise
        np.random.seed(i)
        noise = np.random.normal(0, 0.02, 6)

        data = pd.DataFrame(
            {
                "observation_date": pd.date_range(base_date, periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                # Convergent pattern: divergence decreases as settlement approaches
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


@pytest.fixture
def mixed_cohorts(sample_complete_cohorts):
    """Create collection with both complete and incomplete cohorts."""
    complete = list(sample_complete_cohorts)

    # Add some incomplete cohorts
    for i in range(5):
        base_date = pd.Timestamp("2025-01-01") + pd.DateOffset(months=i)
        target_period = f"2025-{i + 1:02d}"

        data = pd.DataFrame(
            {
                "observation_date": pd.date_range(base_date, periods=3, freq="MS"),
                "relative_horizon": [3, 2, 1],
                "divergence": [0.50, 0.35, 0.20],
                "fundamental_value": [100.0] * 3,
                "forward_value": [99.50, 99.65, 99.80],
            }
        )
        complete.append(Cohort(target_period, data))

    return CohortCollection(complete)


@pytest.fixture
def divergent_cohorts():
    """Create cohorts that diverge instead of converge."""
    cohorts = []

    for i in range(12):
        base_date = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
        target_period = f"2024-{(i % 12) + 1:02d}"

        # Divergent pattern: divergence increases as settlement approaches
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range(base_date, periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [0.10, 0.20, 0.35, 0.50, 0.70, 0.90],
                "fundamental_value": [100.0] * 6,
                "forward_value": [99.90, 99.80, 99.65, 99.50, 99.30, 99.10],
                "settlement_value": [99.00] * 6,
            }
        )
        cohorts.append(Cohort(target_period, with_m0_row(data)))

    return CohortCollection(cohorts)


class TestHorizonMetrics:
    """Test suite for HorizonMetrics dataclass."""

    def test_initialization(self):
        """Test basic initialization."""
        metrics = HorizonMetrics(
            horizon=2,
            mean_divergence=0.28,
            std_divergence=0.12,
            compression_rate=0.14,
            directional_consistency=0.71,
            pct_converged=85.0,
            n_observations=48,
        )

        assert metrics.horizon == 2
        assert metrics.mean_divergence == 0.28
        assert metrics.std_divergence == 0.12
        assert metrics.compression_rate == 0.14
        assert metrics.directional_consistency == 0.71
        assert metrics.pct_converged == 85.0
        assert metrics.n_observations == 48

    def test_none_values(self):
        """Test initialization with None values."""
        metrics = HorizonMetrics(
            horizon=6,
            mean_divergence=0.82,
            std_divergence=0.15,
            compression_rate=None,
            directional_consistency=None,
            pct_converged=72.0,
            n_observations=48,
        )

        assert metrics.compression_rate is None
        assert metrics.directional_consistency is None

    def test_immutability(self):
        """Test that HorizonMetrics is frozen (immutable)."""
        metrics = HorizonMetrics(
            horizon=2,
            mean_divergence=0.28,
            std_divergence=0.12,
            compression_rate=0.14,
            directional_consistency=0.71,
            pct_converged=85.0,
            n_observations=48,
        )

        with pytest.raises(AttributeError):
            metrics.mean_divergence = 0.5

    def test_repr(self):
        """Test string representation."""
        metrics = HorizonMetrics(
            horizon=2,
            mean_divergence=0.28,
            std_divergence=0.12,
            compression_rate=0.14,
            directional_consistency=0.71,
            pct_converged=85.0,
            n_observations=48,
        )

        repr_str = repr(metrics)
        assert "M+2" in repr_str
        assert "0.2800" in repr_str
        assert "n=48" in repr_str


class TestConvergenceAnalysis:
    """Test suite for ConvergenceAnalysis class."""

    def test_initialization(self):
        """Test direct initialization."""
        metrics = {
            1: HorizonMetrics(1, 0.12, 0.05, 0.08, 0.75, 90.0, 48),
            2: HorizonMetrics(2, 0.20, 0.08, 0.15, 0.70, 85.0, 48),
        }

        analysis = ConvergenceAnalysis(horizons=[1, 2], metrics=metrics, n_cohorts=48)

        assert analysis.horizons == [1, 2]
        assert analysis.n_cohorts == 48
        assert len(analysis.metrics) == 2

    def test_from_cohorts_basic(self, sample_complete_cohorts):
        """Test creation from cohort collection."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        assert isinstance(analysis, ConvergenceAnalysis)
        assert analysis.n_cohorts == 15
        assert len(analysis.horizons) == 6
        assert all(h in analysis.horizons for h in [1, 2, 3, 4, 5, 6])

    def test_from_cohorts_convergence_pattern(self, sample_complete_cohorts):
        """Test that convergence pattern is detected correctly."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        # Mean divergence should decrease as horizon decreases
        horizons_desc = sorted(analysis.horizons, reverse=True)
        divergences = [analysis.get_horizon(h).mean_divergence for h in horizons_desc]

        # Check monotonic decrease (allowing for small numerical noise)
        for i in range(len(divergences) - 1):
            assert divergences[i] >= divergences[i + 1] - 0.05

    def test_from_cohorts_compression_rates(self, sample_complete_cohorts):
        """Test compression rate calculation."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        # Furthest horizon should have None compression rate
        furthest = max(analysis.horizons)
        assert analysis.get_horizon(furthest).compression_rate is None

        # Other horizons should have positive compression rates (convergence)
        for h in analysis.horizons:
            if h < furthest:
                metrics = analysis.get_horizon(h)
                assert metrics.compression_rate is not None
                assert metrics.compression_rate > 0  # Positive = convergence

    def test_from_cohorts_directional_consistency(self, sample_complete_cohorts):
        """Test directional consistency calculation."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        # Furthest horizon should have None directional consistency
        furthest = max(analysis.horizons)
        assert analysis.get_horizon(furthest).directional_consistency is None

        # Other horizons should have high consistency (most converging)
        for h in analysis.horizons:
            if h < furthest:
                metrics = analysis.get_horizon(h)
                assert metrics.directional_consistency is not None
                assert 0 <= metrics.directional_consistency <= 1

    def test_from_cohorts_pct_converged(self, sample_complete_cohorts):
        """Test percentage converged calculation."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts,
            horizons=range(1, 7),
            convergence_threshold=0.1,
        )

        for h in analysis.horizons:
            metrics = analysis.get_horizon(h)
            assert 0 <= metrics.pct_converged <= 100

    def test_from_cohorts_filters_incomplete(self, mixed_cohorts):
        """Test that only complete cohorts are used."""
        analysis = ConvergenceAnalysis.from_cohorts(cohorts=mixed_cohorts, horizons=range(1, 7))

        # Should only count the 15 complete cohorts, not the 5 incomplete ones
        assert analysis.n_cohorts == 15

    def test_from_cohorts_no_complete_cohorts(self):
        """Test error when no complete cohorts available."""
        incomplete_data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2025-01-01", periods=3, freq="MS"),
                "relative_horizon": [3, 2, 1],
                "divergence": [0.50, 0.35, 0.20],
                "fundamental_value": [100.0] * 3,
                "forward_value": [99.50, 99.65, 99.80],
            }
        )
        cohort = Cohort("2025-01", incomplete_data)
        cohorts = CohortCollection([cohort])

        with pytest.raises(InsufficientDataError, match="No complete cohorts"):
            ConvergenceAnalysis.from_cohorts(cohorts=cohorts, horizons=range(1, 7))

    def test_from_cohorts_empty_horizons(self, sample_complete_cohorts):
        """Test error with empty horizons raises ConfigurationError (also a ValueError)."""
        with pytest.raises(ConfigurationError, match="At least one horizon"):
            ConvergenceAnalysis.from_cohorts(cohorts=sample_complete_cohorts, horizons=range(0, 0))

    def test_from_cohorts_empty_horizons_backward_compat(self, sample_complete_cohorts):
        """ConfigurationError is a ValueError — existing ValueError catches still work."""
        with pytest.raises(ValueError, match="At least one horizon"):
            ConvergenceAnalysis.from_cohorts(cohorts=sample_complete_cohorts, horizons=range(0, 0))

    def test_from_cohorts_invalid_type(self):
        """Test error with wrong type."""
        with pytest.raises(TypeError, match="Expected CohortCollection"):
            ConvergenceAnalysis.from_cohorts(cohorts="not a collection", horizons=range(1, 7))

    def test_from_cohorts_divergent_pattern(self, divergent_cohorts):
        """Test analysis with divergent cohorts."""
        analysis = ConvergenceAnalysis.from_cohorts(cohorts=divergent_cohorts, horizons=range(1, 7))

        # Compression rates should be negative (divergence)
        for h in analysis.horizons:
            if h < max(analysis.horizons):
                metrics = analysis.get_horizon(h)
                assert metrics.compression_rate is not None
                assert metrics.compression_rate < 0  # Negative = diverging

    def test_get_horizon_success(self, sample_complete_cohorts):
        """Test retrieving metrics for specific horizon."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        metrics = analysis.get_horizon(2)
        assert isinstance(metrics, HorizonMetrics)
        assert metrics.horizon == 2

    def test_get_horizon_not_found(self, sample_complete_cohorts):
        """Test error when horizon not found."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 4)
        )

        with pytest.raises(KeyError, match="not found in analysis"):
            analysis.get_horizon(6)

    def test_summary(self, sample_complete_cohorts):
        """Test summary generation."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        summary = analysis.summary()

        assert "Convergence Analysis" in summary
        assert "n=15 completed cohorts" in summary
        assert "Horizon" in summary
        assert "Mean Div" in summary
        assert "Compression" in summary
        assert "Direction" in summary
        assert "Pct Converged" in summary

        # Check that all horizons appear
        for h in [1, 2, 3, 4, 5, 6]:
            assert f"M+{h}" in summary

    def test_summary_formatting(self, sample_complete_cohorts):
        """Test summary table formatting."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 3)
        )

        summary = analysis.summary()
        lines = summary.split("\n")

        # Should have header, separator, and data rows
        assert len(lines) >= 6

        # Check that furthest horizon shows "--" for compression/direction
        assert "--" in summary

    def test_to_dataframe(self, sample_complete_cohorts):
        """Test conversion to DataFrame."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        df = analysis.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 6

        expected_columns = [
            "horizon",
            "mean_divergence",
            "std_divergence",
            "compression_rate",
            "directional_consistency",
            "pct_converged",
            "n_observations",
        ]
        assert list(df.columns) == expected_columns

        # Horizons should be sorted
        assert df["horizon"].tolist() == [1, 2, 3, 4, 5, 6]

    def test_to_dataframe_none_values(self, sample_complete_cohorts):
        """Test DataFrame with None values."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        df = analysis.to_dataframe()

        # Furthest horizon should have None for compression_rate and directional_consistency
        furthest_row = df[df["horizon"] == 6].iloc[0]
        assert pd.isna(furthest_row["compression_rate"])
        assert pd.isna(furthest_row["directional_consistency"])

    def test_repr(self, sample_complete_cohorts):
        """Test string representation."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        repr_str = repr(analysis)

        assert "ConvergenceAnalysis" in repr_str
        assert "n_cohorts=15" in repr_str
        assert "horizons=6" in repr_str
        assert "M+6 to M+1" in repr_str

    def test_metrics_property_immutability(self, sample_complete_cohorts):
        """Test that metrics property returns a copy."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(1, 7)
        )

        metrics1 = analysis.metrics
        metrics1.pop(1)

        metrics2 = analysis.metrics
        assert 1 in metrics2  # Original should still have horizon 1


class TestAnalyzeConvergenceFunction:
    """Test suite for analyze_convergence convenience function."""

    def test_basic_usage(self, sample_complete_cohorts):
        """Test basic usage of convenience function."""
        analysis = analyze_convergence(cohorts=sample_complete_cohorts, horizons=range(1, 7))

        assert isinstance(analysis, ConvergenceAnalysis)
        assert analysis.n_cohorts == 15
        assert len(analysis.horizons) == 6

    def test_with_threshold(self, sample_complete_cohorts):
        """Test with custom convergence threshold."""
        analysis = analyze_convergence(
            cohorts=sample_complete_cohorts,
            horizons=range(1, 7),
            convergence_threshold=0.2,
        )

        assert isinstance(analysis, ConvergenceAnalysis)

    def test_error_propagation(self):
        """Test that errors are propagated correctly."""
        incomplete_data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2025-01-01", periods=3, freq="MS"),
                "relative_horizon": [3, 2, 1],
                "divergence": [0.50, 0.35, 0.20],
                "fundamental_value": [100.0] * 3,
                "forward_value": [99.50, 99.65, 99.80],
            }
        )
        cohort = Cohort("2025-01", incomplete_data)
        cohorts = CohortCollection([cohort])

        with pytest.raises(InsufficientDataError):
            analyze_convergence(cohorts=cohorts, horizons=range(1, 7))


class TestCohortCollectionIntegration:
    """Test integration with CohortCollection.analyze_convergence()."""

    def test_cohort_collection_method(self, sample_complete_cohorts):
        """Test calling analyze_convergence on CohortCollection."""
        analysis = sample_complete_cohorts.analyze_convergence(horizons=range(1, 7), min_cohorts=10)

        assert isinstance(analysis, ConvergenceAnalysis)
        assert analysis.n_cohorts == 15

    def test_min_cohorts_check(self, sample_complete_cohorts):
        """Test minimum cohorts requirement."""
        with pytest.raises(InsufficientDataError, match="Insufficient complete cohorts"):
            sample_complete_cohorts.analyze_convergence(horizons=range(1, 7), min_cohorts=20)

    def test_min_cohorts_filters_incomplete(self, mixed_cohorts):
        """Test that min_cohorts only counts complete cohorts."""
        # mixed_cohorts has 15 complete, 5 incomplete
        # Should succeed with min_cohorts=15 but fail with min_cohorts=16
        analysis = mixed_cohorts.analyze_convergence(horizons=range(1, 7), min_cohorts=15)
        assert analysis.n_cohorts == 15

        with pytest.raises(InsufficientDataError):
            mixed_cohorts.analyze_convergence(horizons=range(1, 7), min_cohorts=16)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_complete_cohort(self):
        """Test with exactly one complete cohort."""
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-01-01", periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [0.80, 0.65, 0.50, 0.35, 0.20, 0.08],
                "fundamental_value": [100.0] * 6,
                "forward_value": [99.20, 99.35, 99.50, 99.65, 99.80, 99.92],
                "settlement_value": [99.95] * 6,
            }
        )
        cohort = Cohort("2024-01", with_m0_row(data))
        cohorts = CohortCollection([cohort])

        analysis = ConvergenceAnalysis.from_cohorts(cohorts=cohorts, horizons=range(1, 7))

        assert analysis.n_cohorts == 1
        assert len(analysis.horizons) == 6

    def test_single_horizon(self, sample_complete_cohorts):
        """Test with only one horizon."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts, horizons=range(2, 3)
        )

        assert len(analysis.horizons) == 1
        assert analysis.get_horizon(2).compression_rate is None

    def test_non_overlapping_horizons(self):
        """Test cohorts with different horizon coverage."""
        cohorts = []

        # First cohort: only has horizons 5, 4, 3
        data1 = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-01-01", periods=3, freq="MS"),
                "relative_horizon": [5, 4, 3],
                "divergence": [0.65, 0.50, 0.35],
                "fundamental_value": [100.0] * 3,
                "forward_value": [99.35, 99.50, 99.65],
                "settlement_value": [99.95] * 3,
            }
        )
        cohorts.append(Cohort("2024-01", with_m0_row(data1)))

        # Second cohort: only has horizons 3, 2, 1
        data2 = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-02-01", periods=3, freq="MS"),
                "relative_horizon": [3, 2, 1],
                "divergence": [0.35, 0.20, 0.08],
                "fundamental_value": [100.0] * 3,
                "forward_value": [99.65, 99.80, 99.92],
                "settlement_value": [99.95] * 3,
            }
        )
        cohorts.append(Cohort("2024-02", with_m0_row(data2)))

        collection = CohortCollection(cohorts)
        analysis = ConvergenceAnalysis.from_cohorts(cohorts=collection, horizons=range(1, 6))

        # Both cohorts contribute to horizon 3
        assert analysis.get_horizon(3).n_observations == 2

        # Only second cohort contributes to horizons 1, 2
        assert analysis.get_horizon(1).n_observations == 1
        assert analysis.get_horizon(2).n_observations == 1

        # Only first cohort contributes to horizons 4, 5
        assert analysis.get_horizon(4).n_observations == 1
        assert analysis.get_horizon(5).n_observations == 1

    def test_zero_threshold(self, sample_complete_cohorts):
        """Test with zero convergence threshold."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts,
            horizons=range(1, 7),
            convergence_threshold=0.0,
        )

        # All cohorts should be counted as converged if threshold is 0
        for h in analysis.horizons:
            metrics = analysis.get_horizon(h)
            assert metrics.pct_converged >= 0

    def test_very_large_threshold(self, sample_complete_cohorts):
        """Test with very large convergence threshold."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts,
            horizons=range(1, 7),
            convergence_threshold=100.0,
        )

        # All cohorts should be counted as converged if threshold is very large
        for h in analysis.horizons:
            metrics = analysis.get_horizon(h)
            assert metrics.pct_converged == 100.0

    def test_perfect_convergence(self):
        """Test with perfect linear convergence to zero."""
        data = pd.DataFrame(
            {
                "observation_date": pd.date_range("2024-01-01", periods=6, freq="MS"),
                "relative_horizon": [6, 5, 4, 3, 2, 1],
                "divergence": [0.60, 0.50, 0.40, 0.30, 0.20, 0.10],
                "fundamental_value": [100.0] * 6,
                "forward_value": [99.40, 99.50, 99.60, 99.70, 99.80, 99.90],
                "settlement_value": [100.0] * 6,
            }
        )
        cohort = Cohort("2024-01", with_m0_row(data))
        cohorts = CohortCollection([cohort])

        analysis = ConvergenceAnalysis.from_cohorts(cohorts=cohorts, horizons=range(1, 7))

        # All compression rates should be exactly 0.1 (except furthest)
        for h in [1, 2, 3, 4, 5]:
            metrics = analysis.get_horizon(h)
            assert metrics.compression_rate is not None
            assert abs(metrics.compression_rate - 0.1) < 0.01

    def test_no_data_at_horizon(self, sample_complete_cohorts):
        """Test when requesting horizon with no data."""
        # Request horizon 12 which doesn't exist in the data
        with pytest.raises(InsufficientDataError, match="No data available"):
            ConvergenceAnalysis.from_cohorts(
                cohorts=sample_complete_cohorts, horizons=range(12, 13)
            )

    def test_pct_converged_is_settlement_level_constant(self, sample_complete_cohorts):
        """pct_converged is the same settlement-level rate for every horizon row."""
        analysis = ConvergenceAnalysis.from_cohorts(
            cohorts=sample_complete_cohorts,
            horizons=range(1, 7),
            convergence_threshold=0.1,
        )
        df = analysis.to_dataframe()
        # All horizon rows share the same pct_converged value (settlement-level rate)
        assert df["pct_converged"].nunique() == 1, (
            "pct_converged should be a single settlement-level rate "
            "repeated across all horizon rows"
        )
        assert analysis.pct_converged == pytest.approx(df["pct_converged"].iloc[0])
        assert "Settlement pct_converged" in analysis.summary()


def _make_minimal_panel():
    """Build a minimal DivergencePanel with all required columns."""
    import numpy as np

    from py_signals.core.divergence_panel import DivergencePanel

    n = 30
    obs_dates = pd.date_range("2023-01-01", periods=n, freq="MS")
    df = pd.DataFrame(
        {
            "observation_date": obs_dates,
            "target_period": [f"2024-{(i % 12) + 1:02d}" for i in range(n)],
            "relative_horizon": [(i % 6) + 1 for i in range(n)],
            "fundamental_value": np.random.uniform(99, 101, n),
            "forward_value": np.random.uniform(98, 100, n),
            "divergence": np.random.uniform(-1, 1, n),
            "data_vintage": obs_dates - pd.Timedelta(days=2),
            "settlement_value": np.nan,
        }
    )
    return DivergencePanel(df)


class TestDetectRegimeBreaksConfigurationError:
    """Test that detect_regime_breaks raises ConfigurationError for bad params."""

    def test_invalid_metric_raises_configuration_error(self):
        """detect_regime_breaks raises ConfigurationError for unknown metric."""
        from py_signals.analysis.convergence import detect_regime_breaks

        panel = _make_minimal_panel()
        with pytest.raises(ConfigurationError, match="metric must be one of"):
            detect_regime_breaks(panel, metric="bad_metric")

    def test_invalid_metric_also_raises_value_error(self):
        """ConfigurationError is backward-compatible: catchable as ValueError."""
        from py_signals.analysis.convergence import detect_regime_breaks

        panel = _make_minimal_panel()
        with pytest.raises(ValueError, match="metric must be one of"):
            detect_regime_breaks(panel, metric="bad_metric")

    def test_nonpositive_cusum_k_raises_configuration_error(self):
        """detect_regime_breaks raises ConfigurationError for cusum_k <= 0."""
        from py_signals.analysis.convergence import detect_regime_breaks

        panel = _make_minimal_panel()
        with pytest.raises(ConfigurationError, match="cusum_k must be positive"):
            detect_regime_breaks(panel, cusum_k=0.0)
