"""
Tests for information-theoretic constraints in genetic algorithm feature selection.

Tests cover:
- min_mutual_information: Minimum MI with outcome
- max_feature_entropy: Limit high-entropy features
- conditional_independence: Penalize redundant feature pairs
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from py_recipes.utils.constraints import ConstraintEvaluator

pytestmark = pytest.mark.slow


@pytest.fixture
def sample_data():
    """Create sample data with known information-theoretic properties."""
    np.random.seed(42)
    n_samples = 200

    data = pd.DataFrame(
        {
            "y": np.random.randn(n_samples),
            # Informative feature (high MI with y)
            "informative": None,
            # Noise feature (low MI with y)
            "noise": np.random.randn(n_samples),
            # Uniform distribution (high entropy)
            "uniform": np.random.uniform(0, 1, n_samples),
            # Concentrated distribution (low entropy)
            "concentrated": np.random.normal(0, 0.1, n_samples),
            # Redundant features (high conditional dependence)
            "feature_a": np.random.randn(n_samples),
            "feature_b": None,  # Will be correlated with feature_a
            # Independent feature
            "independent": np.random.randn(n_samples),
        }
    )

    # Make informative feature highly correlated with y
    data["informative"] = data["y"] + 0.2 * np.random.randn(n_samples)

    # Make feature_b correlated with feature_a (conditional dependence)
    data["feature_b"] = data["feature_a"] + 0.1 * np.random.randn(n_samples)

    return data


@pytest.fixture
def mock_model():
    """Create a mock model spec."""
    model = MagicMock()
    return model


@pytest.fixture
def evaluator(sample_data, mock_model):
    """Create a ConstraintEvaluator instance."""
    return ConstraintEvaluator(
        data=sample_data, outcome_col="y", model_spec=mock_model, cv_type="kfold", penalty_scale=1.0
    )


# =============================================================================
# Tests for min_mutual_information constraint
# =============================================================================


class TestMinMutualInformationConstraint:
    """Tests for min_mutual_information_penalty."""

    def test_informative_feature_no_penalty(self, evaluator):
        """Informative features should have no penalty."""
        constraint = {"min": 0.01}
        features = ["informative"]

        penalty = evaluator.min_mutual_information_penalty(features, constraint)

        # Informative feature has high MI, should pass
        assert penalty == 0.0

    def test_noise_feature_penalized(self, evaluator):
        """Noise features should be penalized."""
        constraint = {"min": 0.1}  # High threshold
        features = ["noise"]

        penalty = evaluator.min_mutual_information_penalty(features, constraint)

        # Noise has low MI with y
        assert penalty > 0.0

    def test_mixed_features_partial_penalty(self, evaluator):
        """Mixed features should have partial penalty."""
        constraint = {"min": 0.05}

        # Get penalties for comparison
        penalty_informative = evaluator.min_mutual_information_penalty(["informative"], constraint)
        penalty_noise = evaluator.min_mutual_information_penalty(["noise"], constraint)
        penalty_mixed = evaluator.min_mutual_information_penalty(
            ["informative", "noise"], constraint
        )

        # Mixed should have penalty between single informative and noise
        # (depending on whether noise passes or fails)
        assert isinstance(penalty_mixed, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"min": 0.1}

        penalty = evaluator.min_mutual_information_penalty([], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped gracefully."""
        constraint = {"min": 0.1}

        penalty = evaluator.min_mutual_information_penalty(["nonexistent_feature"], constraint)

        assert penalty == 0.0

    def test_custom_n_neighbors(self, evaluator):
        """Custom n_neighbors should be respected."""
        constraint = {"min": 0.01, "n_neighbors": 5}

        # Should not raise
        penalty = evaluator.min_mutual_information_penalty(["informative"], constraint)

        assert isinstance(penalty, float)

    def test_discrete_outcome(self, mock_model):
        """Discrete outcome should use classification MI."""
        np.random.seed(42)
        data = pd.DataFrame(
            {"y": np.random.randint(0, 3, 200), "feature": np.random.randn(200)}  # Discrete outcome
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"min": 0.01, "discrete_outcome": True}

        # Should not raise
        penalty = evaluator.min_mutual_information_penalty(["feature"], constraint)

        assert isinstance(penalty, float)

    def test_insufficient_data_handled(self, mock_model):
        """Insufficient data should be handled gracefully."""
        data = pd.DataFrame({"y": [1, 2, 3], "feature": [1, 2, 3]})  # Only 3 samples

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"min": 0.1, "n_neighbors": 5}

        # Should handle insufficient data gracefully
        penalty = evaluator.min_mutual_information_penalty(["feature"], constraint)

        assert penalty == 0.0


# =============================================================================
# Tests for max_feature_entropy constraint
# =============================================================================


class TestMaxFeatureEntropyConstraint:
    """Tests for max_feature_entropy_penalty."""

    def test_low_entropy_no_penalty(self, evaluator):
        """Low entropy features should have no penalty."""
        constraint = {"max": 0.95}
        features = ["concentrated"]  # Low entropy (concentrated around mean)

        penalty = evaluator.max_feature_entropy_penalty(features, constraint)

        # Concentrated distribution has low entropy
        assert penalty == 0.0

    def test_high_entropy_penalized(self, evaluator):
        """High entropy features should be penalized."""
        constraint = {"max": 0.5}  # Low threshold
        features = ["uniform"]  # High entropy (uniform distribution)

        penalty = evaluator.max_feature_entropy_penalty(features, constraint)

        # Uniform distribution has high entropy
        assert penalty > 0.0

    def test_custom_bins(self, evaluator):
        """Custom bin count should be respected."""
        constraint = {"max": 0.9, "bins": 10}

        penalty = evaluator.max_feature_entropy_penalty(["uniform"], constraint)

        # Different bins may give different entropy values
        assert isinstance(penalty, float)

    def test_raw_entropy_method(self, evaluator):
        """Raw entropy method should work."""
        constraint = {"max": 4.0, "method": "raw"}  # Raw bits (log2(20) ≈ 4.32 for 20 bins)

        penalty = evaluator.max_feature_entropy_penalty(["uniform"], constraint)

        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"max": 0.9}

        penalty = evaluator.max_feature_entropy_penalty([], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped."""
        constraint = {"max": 0.9}

        penalty = evaluator.max_feature_entropy_penalty(["nonexistent"], constraint)

        assert penalty == 0.0

    def test_constant_feature_low_entropy(self, mock_model):
        """Constant feature should have very low entropy."""
        data = pd.DataFrame({"y": np.random.randn(100), "constant": np.ones(100)})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"max": 0.5}

        # Constant feature has zero entropy
        penalty = evaluator.max_feature_entropy_penalty(["constant"], constraint)

        assert penalty == 0.0

    def test_short_series_skipped(self, mock_model):
        """Short series should be skipped."""
        data = pd.DataFrame({"y": [1, 2, 3, 4, 5], "feature": [1, 2, 3, 4, 5]})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"max": 0.9, "bins": 20}  # More bins than data points

        penalty = evaluator.max_feature_entropy_penalty(["feature"], constraint)

        # Should skip due to insufficient data
        assert penalty == 0.0


# =============================================================================
# Tests for conditional_independence constraint
# =============================================================================


class TestConditionalIndependenceConstraint:
    """Tests for conditional_independence_penalty."""

    def test_independent_features_no_penalty(self, evaluator):
        """Independent features should have no penalty."""
        constraint = {"threshold": 0.7}
        features = ["informative", "independent"]

        penalty = evaluator.conditional_independence_penalty(features, constraint)

        # These features are independently generated
        assert penalty == 0.0

    def test_dependent_features_penalized(self, evaluator):
        """Conditionally dependent features should be penalized."""
        constraint = {"threshold": 0.5}
        features = ["feature_a", "feature_b"]

        penalty = evaluator.conditional_independence_penalty(features, constraint)

        # feature_a and feature_b are highly correlated
        assert penalty > 0.0

    def test_single_feature_no_penalty(self, evaluator):
        """Single feature should have no penalty (no pairs)."""
        constraint = {"threshold": 0.5}

        penalty = evaluator.conditional_independence_penalty(["feature_a"], constraint)

        assert penalty == 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"threshold": 0.5}

        penalty = evaluator.conditional_independence_penalty([], constraint)

        assert penalty == 0.0

    def test_custom_threshold(self, evaluator):
        """Custom threshold should be respected."""
        features = ["feature_a", "feature_b"]

        # Very high threshold - should allow most correlations
        constraint_high = {"threshold": 0.99}
        penalty_high = evaluator.conditional_independence_penalty(features, constraint_high)

        # Low threshold - should penalize more
        constraint_low = {"threshold": 0.1}
        penalty_low = evaluator.conditional_independence_penalty(features, constraint_low)

        # Lower threshold should give higher penalty
        assert penalty_low >= penalty_high

    def test_max_pairs_limit(self, evaluator):
        """Max pairs should limit computation."""
        # Add many features
        for i in range(10):
            evaluator.data[f"extra_{i}"] = np.random.randn(len(evaluator.data))

        features = [f"extra_{i}" for i in range(10)]

        constraint = {"threshold": 0.5, "max_pairs": 5}

        # Should not check all 45 pairs
        penalty = evaluator.conditional_independence_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_missing_features_skipped(self, evaluator):
        """Missing features should be skipped."""
        constraint = {"threshold": 0.5}

        penalty = evaluator.conditional_independence_penalty(
            ["feature_a", "nonexistent"], constraint
        )

        # Only one valid feature, no pairs to check
        assert penalty == 0.0


# =============================================================================
# Integration tests
# =============================================================================


class TestInformationConstraintsIntegration:
    """Integration tests for information-theoretic constraints."""

    def test_all_info_constraints_combined(self, evaluator):
        """All information constraints should work together."""
        constraints = {
            "min_mutual_information": {"min": 0.01},
            "max_feature_entropy": {"max": 0.95},
            "conditional_independence": {"threshold": 0.7},
        }

        features = ["informative", "uniform", "feature_a", "feature_b"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)
        assert penalty >= 0.0

    def test_info_with_timeseries_constraints(self, evaluator):
        """Information constraints should work with time series constraints."""
        # Add lag features
        evaluator.data["price_lag_5"] = np.random.randn(len(evaluator.data))
        evaluator.data["price_lag_20"] = np.random.randn(len(evaluator.data))

        constraints = {"min_mutual_information": {"min": 0.01}, "max_lag_depth": {"max_lag": 10}}

        features = ["informative", "price_lag_5", "price_lag_20"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        # Should have penalty from max_lag_depth (price_lag_20 > 10)
        assert penalty > 0.0

    def test_info_with_statistical_constraints(self, evaluator):
        """Information constraints should work with statistical constraints."""
        constraints = {"min_mutual_information": {"min": 0.01}, "vif": {"max": 10.0}}

        features = ["informative", "feature_a", "feature_b"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)

    def test_relaxation_factor_applies(self, evaluator):
        """Relaxation factor should scale information penalties."""
        constraint = {"min": 0.5}  # High threshold to ensure violations
        features = ["noise"]

        penalty_full = evaluator.min_mutual_information_penalty(features, constraint)

        constraints = {"min_mutual_information": constraint}
        penalty_relaxed = evaluator.evaluate_constraints(
            features, constraints, relaxation_factor=0.5
        )

        # Relaxed should be less than full
        if penalty_full > 0:
            assert penalty_relaxed < penalty_full

    def test_scale_awareness(self, sample_data, mock_model):
        """Penalties should scale with penalty_scale."""
        evaluator_small = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=0.1
        )

        evaluator_large = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=10.0
        )

        constraint = {"max": 0.5}  # Ensure violations
        features = ["uniform"]

        penalty_small = evaluator_small.max_feature_entropy_penalty(features, constraint)
        penalty_large = evaluator_large.max_feature_entropy_penalty(features, constraint)

        if penalty_small > 0:
            assert penalty_large > penalty_small


# =============================================================================
# Edge cases
# =============================================================================


class TestInformationConstraintsEdgeCases:
    """Edge cases for information-theoretic constraints."""

    def test_mi_with_nan_values(self, mock_model):
        """NaN values should be handled in MI calculation."""
        data = pd.DataFrame({"y": [1, 2, np.nan, 4, 5] * 40, "feature": [np.nan, 2, 3, 4, 5] * 40})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"min": 0.01}

        # Should handle NaN gracefully
        penalty = evaluator.min_mutual_information_penalty(["feature"], constraint)

        assert isinstance(penalty, float)

    def test_entropy_with_nan_values(self, mock_model):
        """NaN values should be handled in entropy calculation."""
        data = pd.DataFrame(
            {
                "y": np.random.randn(100),
                "feature": [np.nan if i % 10 == 0 else np.random.randn() for i in range(100)],
            }
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"max": 0.95}

        # Should handle NaN via dropna
        penalty = evaluator.max_feature_entropy_penalty(["feature"], constraint)

        assert isinstance(penalty, float)

    def test_conditional_independence_with_nan(self, mock_model):
        """NaN values should be handled in conditional independence."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "y": np.random.randn(100),
                "feature_a": [np.nan if i % 10 == 0 else np.random.randn() for i in range(100)],
                "feature_b": np.random.randn(100),
            }
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"threshold": 0.7}

        penalty = evaluator.conditional_independence_penalty(["feature_a", "feature_b"], constraint)

        assert isinstance(penalty, float)

    def test_default_parameters(self, evaluator):
        """Default parameters should work for all constraints."""
        # Empty constraints should use defaults
        penalty_mi = evaluator.min_mutual_information_penalty(["informative"], {})
        penalty_entropy = evaluator.max_feature_entropy_penalty(["uniform"], {})
        penalty_ci = evaluator.conditional_independence_penalty(["feature_a", "feature_b"], {})

        assert all(isinstance(p, float) for p in [penalty_mi, penalty_entropy, penalty_ci])
