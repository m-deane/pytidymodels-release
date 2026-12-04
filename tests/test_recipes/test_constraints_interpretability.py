"""
Tests for interpretability constraints in genetic algorithm feature selection.

Tests cover:
- feature_name_patterns: Include/exclude features by regex patterns
- coefficient_magnitude_bounds: Enforce coefficient constraints
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from py_recipes.utils.constraints import ConstraintEvaluator

pytestmark = pytest.mark.slow


@pytest.fixture
def sample_data():
    """Create sample data with varied feature names."""
    np.random.seed(42)
    n_samples = 200

    data = pd.DataFrame(
        {
            "y": np.random.randn(n_samples),
            # Standard features
            "price": np.random.randn(n_samples) * 10 + 50,
            "quantity": np.random.randn(n_samples) * 5 + 100,
            "discount": np.random.randn(n_samples) * 2,
            # Features with special naming conventions
            "temp_debug": np.random.randn(n_samples),
            "debug_log": np.random.randn(n_samples),
            "feature_raw": np.random.randn(n_samples),
            "feature_test": np.random.randn(n_samples),
            # Valid features
            "sales_volume": np.random.randn(n_samples),
            "customer_count": np.random.randn(n_samples),
        }
    )

    # Make y correlated with some features
    data["y"] = (
        0.5 * data["price"]
        + 0.3 * data["quantity"]
        - 0.2 * data["discount"]
        + np.random.randn(n_samples) * 2
    )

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
# Tests for feature_name_patterns constraint
# =============================================================================


class TestFeatureNamePatternsConstraint:
    """Tests for feature_name_patterns_penalty."""

    def test_no_patterns_no_penalty(self, evaluator):
        """No patterns should result in no penalty."""
        constraint = {}
        features = ["price", "quantity"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        assert penalty == 0.0

    def test_exclude_pattern_penalizes_match(self, evaluator):
        """Features matching exclude patterns should be penalized."""
        constraint = {"exclude": [r"^temp_", r"^debug_"]}
        features = ["temp_debug", "debug_log", "price"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # temp_debug and debug_log match exclude patterns
        assert penalty > 0.0

    def test_exclude_pattern_no_penalty_without_match(self, evaluator):
        """Features not matching exclude patterns should have no penalty."""
        constraint = {"exclude": [r"^temp_", r"^debug_"]}
        features = ["price", "quantity", "discount"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        assert penalty == 0.0

    def test_include_pattern_penalizes_non_match(self, evaluator):
        """Features not matching include patterns should be penalized."""
        constraint = {"include": [r"_volume$", r"_count$"]}
        features = ["sales_volume", "customer_count", "price"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # price doesn't match any include pattern
        assert penalty > 0.0

    def test_include_pattern_no_penalty_all_match(self, evaluator):
        """Features all matching include patterns should have no penalty."""
        constraint = {"include": [r"_volume$", r"_count$"]}
        features = ["sales_volume", "customer_count"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        assert penalty == 0.0

    def test_require_all_include_patterns(self, evaluator):
        """With require_all=True, features must match ALL include patterns."""
        # Feature must contain 'sales' AND end with '_volume'
        constraint = {"include": [r"sales", r"_volume$"], "require_all": True}

        # sales_volume matches both
        features_match = ["sales_volume"]
        penalty_match = evaluator.feature_name_patterns_penalty(features_match, constraint)

        # customer_count doesn't match either
        features_no_match = ["customer_count"]
        penalty_no_match = evaluator.feature_name_patterns_penalty(features_no_match, constraint)

        assert penalty_match == 0.0
        assert penalty_no_match > 0.0

    def test_combined_include_exclude(self, evaluator):
        """Both include and exclude patterns should be evaluated."""
        constraint = {"include": [r"price", r"quantity"], "exclude": [r"_raw$", r"_test$"]}
        features = ["price", "feature_raw", "feature_test"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # feature_raw and feature_test match exclude
        # feature_raw and feature_test don't match include
        assert penalty > 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"exclude": [r".*"]}

        penalty = evaluator.feature_name_patterns_penalty([], constraint)

        assert penalty == 0.0

    def test_case_insensitive_matching(self, evaluator):
        """Patterns should match case-insensitively."""
        constraint = {"exclude": [r"TEMP_", r"DEBUG_"]}
        features = ["temp_debug", "debug_log"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # Should match despite case difference
        assert penalty > 0.0

    def test_invalid_regex_skipped(self, evaluator):
        """Invalid regex patterns should be skipped gracefully."""
        constraint = {"exclude": [r"[invalid("]}  # Invalid regex
        features = ["price", "quantity"]

        # Should not raise
        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_suffix_pattern(self, evaluator):
        """Suffix patterns should work correctly."""
        constraint = {"exclude": [r"_raw$"]}
        features = ["feature_raw", "feature_raw_processed"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # Only feature_raw ends with _raw
        assert penalty > 0.0


# =============================================================================
# Tests for coefficient_magnitude_bounds constraint
# =============================================================================


class TestCoefficientMagnitudeBoundsConstraint:
    """Tests for coefficient_magnitude_bounds_penalty."""

    def test_within_bounds_no_penalty(self, sample_data):
        """Coefficients within bounds should have no penalty."""
        # Create a mock model that returns controllable coefficients
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame({"term": ["Intercept", "price", "quantity"], "estimate": [1.0, 0.5, 0.3]}),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"bounds": {"price": (0, 1), "quantity": (0, 1)}}
        features = ["price", "quantity"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty == 0.0

    def test_outside_bounds_penalized(self, sample_data):
        """Coefficients outside bounds should be penalized."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {
                    "term": ["Intercept", "price", "quantity"],
                    "estimate": [1.0, 5.0, -2.0],  # price > bound, quantity < bound
                }
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"bounds": {"price": (0, 1), "quantity": (0, 1)}}
        features = ["price", "quantity"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty > 0.0

    def test_global_bounds(self, sample_data):
        """Global bounds should be applied to all coefficients."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {
                    "term": ["Intercept", "price", "quantity"],
                    "estimate": [1.0, 150.0, 0.3],  # price exceeds global_max
                }
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_max": 100.0}
        features = ["price", "quantity"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty > 0.0

    def test_global_min_bounds(self, sample_data):
        """Global minimum bounds should be enforced."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {"term": ["Intercept", "price"], "estimate": [1.0, -10.0]}  # price below global_min
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_min": -5.0}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty > 0.0

    def test_check_sign_positive(self, sample_data):
        """Positive sign constraint should penalize negative coefficients."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {"term": ["Intercept", "price"], "estimate": [1.0, -0.5]}  # price is negative
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"check_sign": {"price": "positive"}}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty > 0.0

    def test_check_sign_negative(self, sample_data):
        """Negative sign constraint should penalize positive coefficients."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {
                    "term": ["Intercept", "discount"],
                    "estimate": [1.0, 0.5],  # discount is positive but should be negative
                }
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"check_sign": {"discount": "negative"}}
        features = ["discount"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty > 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"global_max": 100}

        penalty = evaluator.coefficient_magnitude_bounds_penalty([], constraint)

        assert penalty == 0.0

    def test_no_coefficients_no_penalty(self, sample_data):
        """Model without coefficients should have no penalty."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (None, None, None)

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_max": 100}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty == 0.0

    def test_model_fit_failure_handled(self, sample_data):
        """Model fit failure should be handled gracefully."""
        mock_model = MagicMock()
        mock_model.fit.side_effect = Exception("Fit failed")

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_max": 100}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty == 0.0

    def test_intercept_ignored(self, sample_data):
        """Intercept should be ignored in coefficient checks."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {
                    "term": ["Intercept", "price"],
                    "estimate": [1000.0, 0.5],  # Large intercept, normal price
                }
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_max": 10.0}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        # Intercept is ignored, price is within bounds
        assert penalty == 0.0


# =============================================================================
# Integration tests
# =============================================================================


class TestInterpretabilityConstraintsIntegration:
    """Integration tests for interpretability constraints."""

    def test_both_constraints_combined(self, sample_data):
        """Both interpretability constraints should work together."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {"term": ["Intercept", "price", "temp_debug"], "estimate": [1.0, 0.5, 0.3]}
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {
            "feature_name_patterns": {"exclude": [r"^temp_"]},
            "coefficient_magnitude_bounds": {"global_max": 100},
        }

        features = ["price", "temp_debug"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        # temp_debug violates name pattern
        assert penalty > 0.0

    def test_with_statistical_constraints(self, sample_data):
        """Interpretability constraints should work with statistical constraints."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame({"term": ["Intercept", "price", "quantity"], "estimate": [1.0, 0.5, 0.3]}),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {
            "feature_name_patterns": {"exclude": [r"^debug_"]},
            "redundancy": {"max_correlation": 0.9},
        }

        features = ["price", "quantity"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)

    def test_relaxation_factor(self, sample_data):
        """Relaxation factor should scale interpretability penalties."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {"term": ["Intercept", "price"], "estimate": [1.0, 150.0]}  # Exceeds global_max
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {"coefficient_magnitude_bounds": {"global_max": 100}}
        features = ["price"]

        penalty_full = evaluator.evaluate_constraints(features, constraints)
        penalty_relaxed = evaluator.evaluate_constraints(
            features, constraints, relaxation_factor=0.5
        )

        if penalty_full > 0:
            assert penalty_relaxed < penalty_full


# =============================================================================
# Edge cases
# =============================================================================


class TestInterpretabilityEdgeCases:
    """Edge cases for interpretability constraints."""

    def test_nan_coefficient_skipped(self, sample_data):
        """NaN coefficients should be skipped."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame({"term": ["Intercept", "price"], "estimate": [1.0, np.nan]}),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"global_max": 100}
        features = ["price"]

        penalty = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_special_characters_in_feature_names(self, sample_data):
        """Features with special characters should be handled."""
        # Add features with special characters
        sample_data["price_$"] = sample_data["price"]
        sample_data["qty [units]"] = sample_data["quantity"]

        mock_model = MagicMock()

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"exclude": [r"\$", r"\[", r"\]"]}
        features = ["price_$", "qty [units]", "discount"]

        penalty = evaluator.feature_name_patterns_penalty(features, constraint)

        # Both special character features should be penalized
        assert penalty > 0.0

    def test_empty_constraint_dict(self, evaluator):
        """Empty constraint dict should result in no penalty."""
        constraint = {}
        features = ["price", "quantity"]

        penalty_name = evaluator.feature_name_patterns_penalty(features, constraint)
        penalty_coef = evaluator.coefficient_magnitude_bounds_penalty(features, constraint)

        assert penalty_name == 0.0
        assert penalty_coef == 0.0
