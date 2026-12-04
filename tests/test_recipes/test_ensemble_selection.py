"""
Tests for ensemble feature selection steps.

Tests cover:
- StepSelectMonotonic
- StepSelectEnsemble
- StepSelectConsensusBoruta
- StepSelectAggregator
- StepSelectScreening
- StepSelectRegimeAware
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.steps.ensemble_selection import (
    StepSelectMonotonic,
    StepSelectEnsemble,
    StepSelectConsensusBoruta,
    StepSelectAggregator,
    StepSelectScreening,
    StepSelectRegimeAware,
)
from py_recipes.steps.practical_selection import StepSelectLasso

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_data():
    """Create sample data with known relationships."""
    np.random.seed(42)
    n = 200

    # Create features with different relationships to outcome
    x1 = np.linspace(0, 10, n)  # Strong positive monotonic
    x2 = -np.linspace(0, 10, n)  # Strong negative monotonic
    x3 = np.sin(x1)  # Non-monotonic
    x4 = np.random.randn(n)  # Random (no relationship)
    x5 = x1 + np.random.randn(n) * 0.5  # Moderate positive monotonic

    # Outcome is combination of features
    y = 2 * x1 + 0.5 * x5 + np.random.randn(n) * 0.5

    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5,
            "date": pd.date_range("2020-01-01", periods=n),
        }
    )


@pytest.fixture
def time_series_data():
    """Create time series data with regimes."""
    np.random.seed(42)
    n = 300

    # Create time index
    dates = pd.date_range("2020-01-01", periods=n, freq="D")

    # Create regime labels (alternating)
    regime = np.zeros(n)
    regime[100:200] = 1  # High volatility regime

    # Create features that behave differently in each regime
    x1 = np.cumsum(np.random.randn(n) * (1 + regime))  # Regime-dependent volatility
    x2 = np.cumsum(np.random.randn(n) * 0.5)  # Consistent
    x3 = np.sin(np.linspace(0, 4 * np.pi, n))  # Seasonal

    # Outcome depends on different features in different regimes
    y = np.where(
        regime == 0,
        0.5 * x1 + 0.3 * x2 + np.random.randn(n) * 0.2,
        0.8 * x1 + 0.1 * x3 + np.random.randn(n) * 0.5,
    )

    return pd.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "x3": x3, "date": dates, "regime": regime.astype(int)}
    )


@pytest.fixture
def large_feature_data():
    """Create data with many features for screening tests."""
    np.random.seed(42)
    n = 150
    p = 50  # Number of features

    # Create features
    X = np.random.randn(n, p)

    # Make some features correlated with outcome
    y = 3 * X[:, 0] + 2 * X[:, 1] + 1.5 * X[:, 2] + np.random.randn(n) * 0.5

    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y

    return df


# ============================================================================
# StepSelectMonotonic Tests
# ============================================================================


class TestStepSelectMonotonic:
    """Tests for StepSelectMonotonic."""

    def test_basic_monotonic_selection(self, sample_data):
        """Test basic monotonic feature selection."""
        step = StepSelectMonotonic(outcome="y", threshold=0.3)
        prepared = step.prep(sample_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0
        assert "x1" in prepared._selected_features  # Strong positive monotonic
        assert "x5" in prepared._selected_features  # Moderate positive monotonic

    def test_direction_positive(self, sample_data):
        """Test selecting only positive monotonic relationships."""
        step = StepSelectMonotonic(outcome="y", threshold=0.3, direction="positive")
        prepared = step.prep(sample_data, training=True)

        assert prepared._is_prepared
        # x2 is negative monotonic, should not be selected
        for feat in prepared._selected_features:
            assert prepared._directions.get(feat) == "positive"

    def test_direction_negative(self, sample_data):
        """Test selecting only negative monotonic relationships."""
        step = StepSelectMonotonic(outcome="y", threshold=0.1, direction="negative")
        prepared = step.prep(sample_data, training=True)

        # All selected should be negative
        for feat in prepared._selected_features:
            if feat in prepared._directions:
                assert prepared._directions[feat] == "negative"

    def test_top_n_selection(self, sample_data):
        """Test top_n parameter."""
        step = StepSelectMonotonic(outcome="y", top_n=2)
        prepared = step.prep(sample_data, training=True)

        assert len(prepared._selected_features) == 2
        assert "x1" in prepared._selected_features  # Should be top

    def test_bake_preserves_outcome(self, sample_data):
        """Test that bake preserves outcome and non-numeric columns."""
        step = StepSelectMonotonic(outcome="y", threshold=0.5)
        prepared = step.prep(sample_data, training=True)
        result = prepared.bake(sample_data)

        assert "y" in result.columns
        assert "date" in result.columns  # Non-numeric preserved

    def test_explain_method(self, sample_data):
        """Test explain() returns useful information."""
        step = StepSelectMonotonic(outcome="y", threshold=0.3)
        prepared = step.prep(sample_data, training=True)

        explanation = prepared.explain()
        assert "selected" in explanation
        assert "rationale" in explanation
        assert "scores" in explanation
        assert len(explanation["rationale"]) > 0

    def test_significance_testing(self, sample_data):
        """Test that significance testing filters weak relationships."""
        step = StepSelectMonotonic(outcome="y", threshold=0.1, test_significance=True, alpha=0.001)
        prepared = step.prep(sample_data, training=True)

        # All selected should have p-value < alpha
        for feat in prepared._selected_features:
            assert prepared._pvalues.get(feat, 1.0) < 0.001 or feat not in prepared._pvalues


# ============================================================================
# StepSelectEnsemble Tests
# ============================================================================


class TestStepSelectEnsemble:
    """Tests for StepSelectEnsemble."""

    def test_basic_ensemble(self, sample_data):
        """Test basic ensemble selection with voting."""
        step = StepSelectEnsemble(
            outcome="y",
            methods=["lasso", "rf_importance", "correlation"],
            aggregation="voting",
            min_votes=2,
        )
        prepared = step.prep(sample_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0
        assert len(prepared._method_selections) == 3

    def test_intersection_aggregation(self, sample_data):
        """Test intersection aggregation."""
        step = StepSelectEnsemble(
            outcome="y", methods=["lasso", "rf_importance"], aggregation="intersection"
        )
        prepared = step.prep(sample_data, training=True)

        # Intersection should be smaller or equal
        assert prepared._is_prepared

    def test_union_aggregation(self, sample_data):
        """Test union aggregation."""
        step = StepSelectEnsemble(
            outcome="y", methods=["lasso", "correlation"], aggregation="union"
        )
        prepared = step.prep(sample_data, training=True)

        # Union should include all features selected by any method
        union_features = set()
        for method_sel in prepared._method_selections.values():
            union_features.update(method_sel)

        assert set(prepared._selected_features) == union_features

    def test_borda_aggregation(self, sample_data):
        """Test Borda count aggregation."""
        step = StepSelectEnsemble(
            outcome="y",
            methods=["lasso", "rf_importance", "mutual_info"],
            aggregation="borda",
            top_n=3,
        )
        prepared = step.prep(sample_data, training=True)

        assert len(prepared._selected_features) == 3

    def test_rank_sum_aggregation(self, sample_data):
        """Test rank sum aggregation."""
        step = StepSelectEnsemble(
            outcome="y", methods=["correlation", "anova"], aggregation="rank_sum", top_n=2
        )
        prepared = step.prep(sample_data, training=True)

        assert len(prepared._selected_features) == 2

    def test_explain_method(self, sample_data):
        """Test explain() method."""
        step = StepSelectEnsemble(
            outcome="y", methods=["lasso", "rf_importance"], aggregation="voting"
        )
        prepared = step.prep(sample_data, training=True)

        explanation = prepared.explain()
        assert "methods_used" in explanation
        assert "method_selections" in explanation
        assert "vote_counts" in explanation

    def test_rank_sum_and_borda_filter_without_top_n(self):
        """Regression test: rank_sum/borda must apply a real cutoff without top_n.

        Previously these aggregation modes finished with
        `selected_features = [f for f, _ in sorted_features]` -- every
        candidate feature sorted by score, with no cutoff -- so calling
        aggregation='rank_sum'/'borda' without an explicit top_n silently
        selected 100% of input features regardless of relevance.
        """
        rng = np.random.default_rng(0)
        n = 200
        n_features = 20
        X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(n_features)})
        data = X.copy()
        data["y"] = rng.normal(size=n)

        for agg in ["rank_sum", "borda"]:
            step = StepSelectEnsemble(
                outcome="y",
                methods=["lasso", "rf_importance"],
                aggregation=agg,
            )
            prepared = step.prep(data, training=True)

            assert prepared._is_prepared
            assert len(prepared._selected_features) < n_features, (
                f"aggregation='{agg}' selected all {n_features} features "
                f"with no top_n set -- filtering is a no-op"
            )
            # Default cutoff matches the per-method selection size
            # (features_per_method default: len(test_cols) // 2).
            assert len(prepared._selected_features) == n_features // 2

    def test_invalid_method_raises(self, sample_data):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            StepSelectEnsemble(outcome="y", methods=["invalid_method"])

    def test_single_method_raises(self, sample_data):
        """Test that single method raises error."""
        with pytest.raises(ValueError, match="at least 2 methods"):
            StepSelectEnsemble(outcome="y", methods=["lasso"])


# ============================================================================
# StepSelectConsensusBoruta Tests
# ============================================================================


class TestStepSelectConsensusBoruta:
    """Tests for StepSelectConsensusBoruta."""

    def test_basic_consensus_boruta(self, sample_data):
        """Test basic consensus Boruta selection."""
        step = StepSelectConsensusBoruta(
            outcome="y",
            n_runs=5,
            consensus_threshold=0.6,
            max_iter=20,  # Reduced for speed
            random_state=42,
        )
        prepared = step.prep(sample_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0
        assert len(prepared._selection_frequencies) > 0

    def test_selection_frequencies(self, sample_data):
        """Test that selection frequencies are in valid range."""
        step = StepSelectConsensusBoruta(
            outcome="y", n_runs=5, consensus_threshold=0.5, max_iter=10, random_state=42
        )
        prepared = step.prep(sample_data, training=True)

        for freq in prepared._selection_frequencies.values():
            assert 0 <= freq <= 1

    def test_tentative_and_rejected(self, sample_data):
        """Test tentative and rejected feature classification."""
        step = StepSelectConsensusBoruta(
            outcome="y", n_runs=5, consensus_threshold=0.8, max_iter=10, random_state=42
        )
        prepared = step.prep(sample_data, training=True)

        # Tentative should have freq between 0.5 and threshold
        for feat in prepared._tentative_features:
            freq = prepared._selection_frequencies.get(feat, 0)
            assert 0.5 <= freq < 0.8

    def test_explain_method(self, sample_data):
        """Test explain() method."""
        step = StepSelectConsensusBoruta(
            outcome="y", n_runs=3, consensus_threshold=0.5, max_iter=10, random_state=42
        )
        prepared = step.prep(sample_data, training=True)

        explanation = prepared.explain()
        assert "selected" in explanation
        assert "selection_frequencies" in explanation
        assert "tentative" in explanation
        assert "summary" in explanation


# ============================================================================
# StepSelectAggregator Tests
# ============================================================================


class TestStepSelectAggregator:
    """Tests for StepSelectAggregator."""

    def test_basic_aggregator(self, sample_data):
        """Test basic aggregator with prepared steps."""
        # Prepare individual steps
        step1 = StepSelectLasso(outcome="y", alpha=0.1, top_n=3).prep(sample_data)
        step2 = StepSelectMonotonic(outcome="y", top_n=3).prep(sample_data)

        # Aggregate
        aggregator = StepSelectAggregator(
            outcome="y", steps=[step1, step2], aggregation="voting", min_votes=1
        )
        prepared = aggregator.prep(sample_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0

    def test_weighted_aggregation(self, sample_data):
        """Test weighted aggregation."""
        step1 = StepSelectLasso(outcome="y", alpha=0.1, top_n=3).prep(sample_data)
        step2 = StepSelectMonotonic(outcome="y", top_n=3).prep(sample_data)

        aggregator = StepSelectAggregator(
            outcome="y",
            steps=[step1, step2],
            aggregation="weighted",
            weights=[2.0, 1.0],  # Weight Lasso higher
            weighted_threshold=0.5,
        )
        prepared = aggregator.prep(sample_data, training=True)

        assert prepared._is_prepared

    def test_intersection_aggregation(self, sample_data):
        """Test intersection aggregation."""
        step1 = StepSelectLasso(outcome="y", alpha=0.1, top_n=4).prep(sample_data)
        step2 = StepSelectMonotonic(outcome="y", top_n=4).prep(sample_data)

        aggregator = StepSelectAggregator(
            outcome="y", steps=[step1, step2], aggregation="intersection"
        )
        prepared = aggregator.prep(sample_data, training=True)

        # Intersection should be subset of both
        set1 = set(step1._selected_features)
        set2 = set(step2._selected_features)
        assert set(prepared._selected_features).issubset(set1.intersection(set2))

    def test_top_n_limit(self, sample_data):
        """Test top_n parameter limits selection."""
        step1 = StepSelectLasso(outcome="y", alpha=0.1, top_n=5).prep(sample_data)
        step2 = StepSelectMonotonic(outcome="y", top_n=5).prep(sample_data)

        aggregator = StepSelectAggregator(
            outcome="y", steps=[step1, step2], aggregation="union", top_n=2
        )
        prepared = aggregator.prep(sample_data, training=True)

        assert len(prepared._selected_features) == 2


# ============================================================================
# StepSelectScreening Tests
# ============================================================================


class TestStepSelectScreening:
    """Tests for StepSelectScreening."""

    def test_basic_screening(self, large_feature_data):
        """Test basic two-stage screening."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="correlation",
            screening_top_n=20,
            refined_method="lasso",
            refined_top_n=5,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._screened_features) == 20
        assert len(prepared._selected_features) == 5

    def test_screening_proportion(self, large_feature_data):
        """Test screening with proportion."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="mutual_info",
            screening_top_p=0.3,
            refined_method="rf_importance",
            refined_top_n=3,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        # 30% of 50 = 15 features after screening
        assert len(prepared._screened_features) == 15
        assert len(prepared._selected_features) == 3

    def test_variance_screening(self, large_feature_data):
        """Test variance-based screening."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="variance",
            screening_top_n=25,
            refined_method="lasso",
            refined_top_n=5,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        assert len(prepared._screened_features) == 25

    def test_anova_screening(self, large_feature_data):
        """Test ANOVA-based screening."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="anova",
            screening_top_n=15,
            refined_method="rf_importance",
            refined_top_n=5,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        assert len(prepared._screened_features) == 15

    def test_rfe_refinement(self, large_feature_data):
        """Test RFE as refined method."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="correlation",
            screening_top_n=20,
            refined_method="rfe",
            refined_top_n=5,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        assert len(prepared._selected_features) == 5

    def test_explain_method(self, large_feature_data):
        """Test explain() method."""
        step = StepSelectScreening(
            outcome="y",
            screening_method="correlation",
            screening_top_n=20,
            refined_method="lasso",
            refined_top_n=5,
            random_state=42,
        )
        prepared = step.prep(large_feature_data, training=True)

        explanation = prepared.explain()
        assert "screening_method" in explanation
        assert "refined_method" in explanation
        assert "screened_count" in explanation
        assert "final_count" in explanation


# ============================================================================
# StepSelectRegimeAware Tests
# ============================================================================


class TestStepSelectRegimeAware:
    """Tests for StepSelectRegimeAware."""

    def test_basic_regime_aware(self, time_series_data):
        """Test basic regime-aware selection."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="volatility",
            selection_method="rf_importance",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0
        assert len(prepared._regime_selections) == 2

    def test_kmeans_regime_detection(self, time_series_data):
        """Test K-means regime detection."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="kmeans",
            selection_method="correlation",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert prepared._is_prepared
        assert prepared._regime_labels is not None

    def test_trend_regime_detection(self, time_series_data):
        """Test trend-based regime detection."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="trend",
            selection_method="lasso",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert prepared._is_prepared

    def test_pre_existing_regime_column(self, time_series_data):
        """Test using pre-existing regime column."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_column="regime",  # Use existing column
            selection_method="rf_importance",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert prepared._is_prepared
        # Should use the provided regime column
        assert len(prepared._regime_selections) >= 1

    def test_aggregate_false(self, time_series_data):
        """Test aggregate=False returns common features."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="volatility",
            selection_method="correlation",
            top_n_per_regime=3,
            aggregate=False,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert prepared._is_prepared

    def test_regime_stats(self, time_series_data):
        """Test regime statistics are captured."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="volatility",
            selection_method="rf_importance",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        assert len(prepared._regime_stats) > 0
        for regime, stats in prepared._regime_stats.items():
            assert "n_samples" in stats
            assert "y_mean" in stats
            assert "proportion" in stats

    def test_explain_method(self, time_series_data):
        """Test explain() method."""
        step = StepSelectRegimeAware(
            outcome="y",
            n_regimes=2,
            regime_method="volatility",
            selection_method="rf_importance",
            top_n_per_regime=2,
            random_state=42,
        )
        prepared = step.prep(time_series_data, training=True)

        explanation = prepared.explain()
        assert "selected" in explanation
        assert "n_regimes" in explanation
        assert "regime_details" in explanation
        assert "summary" in explanation


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    """Integration tests for ensemble selection steps."""

    def test_chained_selection(self, sample_data):
        """Test chaining multiple selection steps."""
        # First screening
        step1 = StepSelectScreening(
            outcome="y",
            screening_method="correlation",
            screening_top_n=4,
            refined_method="lasso",
            refined_top_n=3,
            random_state=42,
        )
        prepared1 = step1.prep(sample_data, training=True)
        intermediate = prepared1.bake(sample_data)

        # Then ensemble
        step2 = StepSelectEnsemble(
            outcome="y", methods=["correlation", "rf_importance"], aggregation="voting", min_votes=1
        )
        prepared2 = step2.prep(intermediate, training=True)
        final = prepared2.bake(intermediate)

        assert "y" in final.columns
        assert len(final.columns) >= 2

    def test_aggregator_with_mixed_steps(self, sample_data):
        """Test aggregator with different types of selection steps."""
        step1 = StepSelectMonotonic(outcome="y", top_n=3).prep(sample_data)
        step2 = StepSelectLasso(outcome="y", alpha=0.1, top_n=3).prep(sample_data)

        step3 = StepSelectScreening(
            outcome="y",
            screening_method="correlation",
            screening_top_n=5,
            refined_method="rf_importance",
            refined_top_n=3,
            random_state=42,
        ).prep(sample_data)

        aggregator = StepSelectAggregator(
            outcome="y", steps=[step1, step2, step3], aggregation="voting", min_votes=2
        )
        prepared = aggregator.prep(sample_data, training=True)

        assert len(prepared._selected_features) > 0

    def test_ensemble_handles_missing_values(self):
        """Test that ensemble handles missing values gracefully."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "y": np.random.randn(100),
                "x1": np.random.randn(100),
                "x2": np.random.randn(100),
                "x3": np.random.randn(100),
            }
        )
        # Add some missing values
        data.loc[10:15, "x1"] = np.nan
        data.loc[20:25, "x2"] = np.nan

        step = StepSelectEnsemble(
            outcome="y", methods=["correlation", "rf_importance"], aggregation="voting", min_votes=1
        )
        prepared = step.prep(data, training=True)

        assert prepared._is_prepared
        result = prepared.bake(data)
        assert "y" in result.columns
