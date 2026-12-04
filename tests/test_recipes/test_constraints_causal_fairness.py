"""
Tests for causal and fairness constraints in genetic algorithm feature selection.

Tests cover:
- causal_ordering: Enforce DAG-based causal relationships
- protected_attributes: Prevent use of sensitive/protected attributes
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from py_recipes.utils.constraints import ConstraintEvaluator

pytestmark = pytest.mark.slow


@pytest.fixture
def sample_data():
    """Create sample data with causal and fairness-relevant features."""
    np.random.seed(42)
    n_samples = 200

    data = pd.DataFrame(
        {
            "y": np.random.randn(n_samples),
            # Causal chain: income -> spending -> debt
            "income": np.random.randn(n_samples) * 10000 + 50000,
            "spending": None,  # Will be derived from income
            "debt": None,  # Will be derived from spending
            # Protected attributes
            "race": np.random.randint(0, 3, n_samples),
            "gender": np.random.randint(0, 2, n_samples),
            "age": np.random.randint(18, 70, n_samples),
            # Potential proxies for protected attributes
            "zip_code": np.random.randint(10000, 99999, n_samples),
            "neighborhood_score": None,  # Correlated with race
            "postal_region": np.random.randint(1, 10, n_samples),
            # Regular features
            "credit_score": np.random.randn(n_samples) * 50 + 700,
            "loan_amount": np.random.randn(n_samples) * 10000 + 50000,
        }
    )

    # Create causal relationships
    data["spending"] = 0.6 * data["income"] + np.random.randn(n_samples) * 5000
    data["debt"] = 0.4 * data["spending"] + np.random.randn(n_samples) * 2000

    # Create neighborhood_score as proxy for race
    data["neighborhood_score"] = data["race"] * 20 + np.random.randn(n_samples) * 10 + 50

    # Make y correlated with some features
    data["y"] = (
        0.3 * (data["income"] / 10000)
        + 0.2 * (data["credit_score"] / 100)
        + np.random.randn(n_samples)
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
# Tests for causal_ordering constraint
# =============================================================================


class TestCausalOrderingConstraint:
    """Tests for causal_ordering_penalty."""

    def test_no_violations_no_penalty(self, evaluator):
        """Valid causal ordering should have no penalty."""
        constraint = {"dag": {"income": ["spending", "debt"]}, "forbidden_pairs": []}
        features = ["income", "credit_score"]  # No causal conflicts

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0

    def test_forbidden_pair_penalized(self, evaluator):
        """Selecting forbidden pairs should be penalized."""
        constraint = {"dag": {}, "forbidden_pairs": [("income", "spending")]}
        features = ["income", "spending"]  # Forbidden pair

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty > 0.0

    def test_multiple_forbidden_pairs(self, evaluator):
        """Multiple forbidden pair violations should accumulate."""
        constraint = {"dag": {}, "forbidden_pairs": [("income", "spending"), ("spending", "debt")]}
        features = ["income", "spending", "debt"]  # Both pairs violated

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        # Should have penalty for both pairs
        assert penalty > 0.0

    def test_require_ancestors_no_violation(self, evaluator):
        """Selecting feature with required ancestors present should have no penalty."""
        constraint = {"dag": {"income": ["spending"]}, "require_ancestors": True}
        features = ["income", "spending"]  # income is ancestor of spending

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0

    def test_require_ancestors_violation(self, evaluator):
        """Selecting descendant without ancestors should be penalized."""
        constraint = {"dag": {"income": ["spending"]}, "require_ancestors": True}
        features = ["spending"]  # Missing ancestor 'income'

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty > 0.0

    def test_deep_dag_ancestors(self, evaluator):
        """Deep DAG with multiple levels should work."""
        constraint = {
            "dag": {"income": ["spending"], "spending": ["debt"]},
            "require_ancestors": True,
        }
        features = ["debt"]  # Missing 'spending' ancestor

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty > 0.0

    def test_empty_dag_no_penalty(self, evaluator):
        """Empty DAG should have no penalty."""
        constraint = {"dag": {}, "forbidden_pairs": []}
        features = ["income", "spending", "debt"]

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"dag": {"income": ["spending"]}, "forbidden_pairs": [("income", "spending")]}

        penalty = evaluator.causal_ordering_penalty([], constraint)

        assert penalty == 0.0

    def test_single_feature_no_penalty(self, evaluator):
        """Single feature should have no pair violations."""
        constraint = {"dag": {}, "forbidden_pairs": [("income", "spending")]}
        features = ["income"]

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0

    def test_partial_forbidden_pair(self, evaluator):
        """Only one feature from forbidden pair should have no penalty."""
        constraint = {"dag": {}, "forbidden_pairs": [("income", "spending")]}
        features = ["income", "credit_score"]  # No spending

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0


# =============================================================================
# Tests for protected_attributes constraint
# =============================================================================


class TestProtectedAttributesConstraint:
    """Tests for protected_attributes_penalty."""

    def test_no_forbidden_no_penalty(self, evaluator):
        """Features not in forbidden list should have no penalty."""
        constraint = {"forbidden": ["race", "gender", "age"], "proxy_patterns": []}
        features = ["income", "credit_score"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty == 0.0

    def test_forbidden_feature_penalized(self, evaluator):
        """Forbidden protected attributes should be heavily penalized."""
        constraint = {"forbidden": ["race", "gender", "age"], "proxy_patterns": []}
        features = ["income", "race"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty > 0.0

    def test_multiple_forbidden_features(self, evaluator):
        """Multiple forbidden features should accumulate penalties."""
        constraint = {"forbidden": ["race", "gender", "age"], "proxy_patterns": []}
        features = ["race", "gender", "age"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        # Should have penalty for all three
        assert penalty > 0.0

    def test_proxy_pattern_penalized(self, evaluator):
        """Features matching proxy patterns should be penalized."""
        constraint = {"forbidden": [], "proxy_patterns": [r"zip_?code", r"postal"]}
        features = ["zip_code", "postal_region"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty > 0.0

    def test_proxy_pattern_case_insensitive(self, evaluator):
        """Proxy patterns should match case-insensitively."""
        # Add uppercase feature
        evaluator.data["ZIP_CODE"] = evaluator.data["zip_code"]

        constraint = {"forbidden": [], "proxy_patterns": [r"zip_?code"]}
        features = ["ZIP_CODE"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty > 0.0

    def test_restricted_correlation(self, evaluator):
        """Features highly correlated with protected attributes should be penalized."""
        constraint = {
            "forbidden": [],
            "proxy_patterns": [],
            "restricted": {"race": 0.3},  # Max 0.3 correlation with race
        }
        features = ["neighborhood_score"]  # Highly correlated with race

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        # neighborhood_score is correlated with race
        assert penalty > 0.0

    def test_restricted_low_correlation_no_penalty(self, evaluator):
        """Features with low correlation should have no penalty."""
        constraint = {"forbidden": [], "proxy_patterns": [], "restricted": {"race": 0.3}}
        features = ["credit_score"]  # Low correlation with race

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        # credit_score should have low correlation with race
        assert penalty == 0.0

    def test_restricted_missing_protected_skipped(self, evaluator):
        """Missing protected attributes in data should be skipped."""
        constraint = {
            "forbidden": [],
            "proxy_patterns": [],
            "restricted": {"nonexistent_protected": 0.3},
        }
        features = ["income"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty == 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"forbidden": ["race", "gender"], "proxy_patterns": [r"zip_?code"]}

        penalty = evaluator.protected_attributes_penalty([], constraint)

        assert penalty == 0.0

    def test_forbidden_case_insensitive(self, evaluator):
        """Forbidden list should match case-insensitively."""
        constraint = {"forbidden": ["RACE", "GENDER"], "proxy_patterns": []}
        features = ["race", "gender"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty > 0.0

    def test_combined_forbidden_and_proxy(self, evaluator):
        """Both forbidden and proxy violations should accumulate."""
        constraint = {"forbidden": ["race"], "proxy_patterns": [r"zip_?code"]}
        features = ["race", "zip_code"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        # Should have penalty for both
        assert penalty > 0.0

    def test_invalid_regex_skipped(self, evaluator):
        """Invalid regex patterns should be skipped gracefully."""
        constraint = {"forbidden": [], "proxy_patterns": [r"[invalid("]}  # Invalid regex
        features = ["income"]

        # Should not raise
        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert isinstance(penalty, float)


# =============================================================================
# Integration tests
# =============================================================================


class TestCausalFairnessIntegration:
    """Integration tests for causal and fairness constraints."""

    def test_both_constraints_combined(self, evaluator):
        """Both causal and fairness constraints should work together."""
        constraints = {
            "causal_ordering": {
                "dag": {"income": ["spending"]},
                "forbidden_pairs": [("income", "spending")],
            },
            "protected_attributes": {"forbidden": ["race"], "proxy_patterns": [r"zip_?code"]},
        }

        features = ["income", "spending", "race", "zip_code"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        # Should have penalties from both constraints
        assert penalty > 0.0

    def test_with_statistical_constraints(self, evaluator):
        """Causal/fairness constraints should work with statistical constraints."""
        constraints = {
            "causal_ordering": {"dag": {}, "forbidden_pairs": []},
            "redundancy": {"max_correlation": 0.9},
        }

        features = ["income", "credit_score"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)

    def test_with_interpretability_constraints(self, evaluator):
        """Causal/fairness constraints should work with interpretability constraints."""
        constraints = {
            "protected_attributes": {"forbidden": ["race", "gender"]},
            "feature_name_patterns": {"exclude": [r"^temp_"]},
        }

        features = ["income", "credit_score"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)

    def test_relaxation_factor(self, evaluator):
        """Relaxation factor should scale causal/fairness penalties."""
        constraint = {"forbidden": ["race"], "proxy_patterns": []}
        features = ["race"]

        # Get full penalty
        constraints = {"protected_attributes": constraint}
        penalty_full = evaluator.evaluate_constraints(features, constraints)

        # Get relaxed penalty
        penalty_relaxed = evaluator.evaluate_constraints(
            features, constraints, relaxation_factor=0.5
        )

        if penalty_full > 0:
            assert penalty_relaxed < penalty_full

    def test_all_constraint_types_combined(self, evaluator):
        """All constraint types should work together."""
        constraints = {
            # Statistical
            "redundancy": {"max_correlation": 0.9},
            # Interpretability
            "feature_name_patterns": {"exclude": [r"^temp_"]},
            # Robustness
            "variance_stability": {"max_cv": 0.5},
            # Causal
            "causal_ordering": {"dag": {}, "forbidden_pairs": []},
            # Fairness
            "protected_attributes": {"forbidden": ["race"], "proxy_patterns": []},
        }

        features = ["income", "credit_score", "loan_amount"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)
        assert penalty >= 0.0


# =============================================================================
# Edge cases
# =============================================================================


class TestCausalFairnessEdgeCases:
    """Edge cases for causal and fairness constraints."""

    def test_nan_values_in_correlation(self, mock_model):
        """NaN values should be handled in correlation checks."""
        data = pd.DataFrame(
            {
                "y": np.random.randn(100),
                "protected": [
                    np.nan if i % 10 == 0 else np.random.randint(0, 2) for i in range(100)
                ],
                "feature": [np.nan if i % 15 == 0 else np.random.randn() for i in range(100)],
            }
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"forbidden": [], "proxy_patterns": [], "restricted": {"protected": 0.3}}
        features = ["feature"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_dag_with_multiple_parents(self, evaluator):
        """DAG with multiple parents should work correctly."""
        constraint = {
            "dag": {"income": ["spending"], "savings": ["spending"]},  # spending has two parents
            "require_ancestors": True,
        }

        # Only income present, but spending not selected
        features = ["income", "savings"]

        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert penalty == 0.0  # No descendant selected, so no violation

    def test_dag_with_self_loop_handled(self, evaluator):
        """Self-loops in DAG should not cause issues."""
        constraint = {"dag": {"income": ["income"]}, "require_ancestors": True}  # Self-loop
        features = ["income"]

        # Should not crash or infinite loop
        penalty = evaluator.causal_ordering_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_penalty_scale_awareness(self, sample_data, mock_model):
        """Penalties should scale with penalty_scale."""
        evaluator_small = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=0.1
        )

        evaluator_large = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=10.0
        )

        constraint = {"forbidden": ["race"], "proxy_patterns": []}
        features = ["race"]

        penalty_small = evaluator_small.protected_attributes_penalty(features, constraint)
        penalty_large = evaluator_large.protected_attributes_penalty(features, constraint)

        if penalty_small > 0:
            assert penalty_large > penalty_small

    def test_empty_constraint_dict(self, evaluator):
        """Empty constraint dict should result in no penalty."""
        constraint_causal = {}
        constraint_protected = {}
        features = ["income", "race"]

        penalty_causal = evaluator.causal_ordering_penalty(features, constraint_causal)
        penalty_protected = evaluator.protected_attributes_penalty(features, constraint_protected)

        assert penalty_causal == 0.0
        assert penalty_protected == 0.0

    def test_feature_not_in_data_for_correlation(self, evaluator):
        """Features not in data should be skipped for correlation checks."""
        constraint = {"forbidden": [], "proxy_patterns": [], "restricted": {"race": 0.3}}
        features = ["nonexistent_feature"]

        penalty = evaluator.protected_attributes_penalty(features, constraint)

        assert penalty == 0.0
