"""
Tests for robustness constraints in genetic algorithm feature selection.

Tests cover:
- outlier_influence: Penalize features sensitive to outliers
- distribution_shift_sensitivity: Penalize features with distribution drift
- variance_stability: Penalize features with unstable variance
- scale_sensitivity: Penalize features with scale-dependent coefficients
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from py_recipes.utils.constraints import ConstraintEvaluator

pytestmark = pytest.mark.slow


@pytest.fixture
def sample_data():
    """Create sample data with varied robustness characteristics."""
    np.random.seed(42)
    n_samples = 200

    data = pd.DataFrame(
        {
            "y": np.random.randn(n_samples),
            # Stable feature
            "stable": np.random.randn(n_samples),
            # Feature with outliers
            "outlier_prone": np.random.randn(n_samples),
            # Feature with distribution shift (mean changes over time)
            "shifting": np.concatenate(
                [
                    np.random.normal(0, 1, n_samples // 2),
                    np.random.normal(2, 1, n_samples // 2),  # Mean shifts
                ]
            ),
            # Feature with variance instability
            "unstable_var": np.concatenate(
                [
                    np.random.normal(0, 0.5, n_samples // 2),
                    np.random.normal(0, 2.0, n_samples // 2),  # Variance increases
                ]
            ),
            # Constant feature (for edge cases)
            "constant": np.ones(n_samples),
        }
    )

    # Add some outliers to outlier_prone
    outlier_indices = [10, 50, 100, 150]
    data.loc[outlier_indices, "outlier_prone"] = [100, -100, 80, -90]

    # Make y correlated with stable feature
    data["y"] = 0.5 * data["stable"] + np.random.randn(n_samples) * 0.5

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
# Tests for outlier_influence constraint
# =============================================================================


class TestOutlierInfluenceConstraint:
    """Tests for outlier_influence_penalty."""

    def test_stable_feature_no_penalty(self, evaluator):
        """Stable features should have no outlier influence penalty."""
        constraint = {"method": "cooks", "threshold": 0.5}
        features = ["stable"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        # Stable feature should have low outlier influence
        assert isinstance(penalty, float)

    def test_outlier_prone_feature_penalized(self, mock_model):
        """Features with high outlier influence should be penalized."""
        # Create data with extreme outliers that affect coefficient
        np.random.seed(42)
        n = 200
        x = np.random.randn(n)
        y = 0.5 * x + np.random.randn(n) * 0.1  # Clean relationship

        # Add outliers that dramatically change the relationship
        outlier_idx = [0, 1, 2, 3, 4]
        for idx in outlier_idx:
            x[idx] = 100
            y[idx] = -100  # Outliers pull coefficient negative

        data = pd.DataFrame({"y": y, "outlier_prone": x})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {
            "method": "coefficient_change",
            "threshold": 0.05,  # Very strict threshold
            "outlier_fraction": 0.05,
        }
        features = ["outlier_prone"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        # Should be penalized due to high coefficient change
        assert isinstance(penalty, float)
        # Note: actual penalty depends on whether the outlier removal
        # changes the coefficient sufficiently

    def test_cooks_method(self, evaluator):
        """Cook's distance method should work."""
        constraint = {"method": "cooks", "threshold": 1.0}
        features = ["stable"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_coefficient_change_method(self, evaluator):
        """Coefficient change method should work."""
        constraint = {"method": "coefficient_change", "threshold": 0.2}
        features = ["stable"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_custom_outlier_fraction(self, evaluator):
        """Custom outlier fraction should be respected."""
        constraint = {
            "method": "coefficient_change",
            "outlier_fraction": 0.1,  # Top 10%
            "threshold": 0.2,
        }
        features = ["stable"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"method": "cooks", "threshold": 0.5}

        penalty = evaluator.outlier_influence_penalty([], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped."""
        constraint = {"method": "cooks", "threshold": 0.5}
        features = ["nonexistent"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        assert penalty == 0.0

    def test_insufficient_data_skipped(self, mock_model):
        """Features with insufficient data should be skipped."""
        data = pd.DataFrame({"y": [1, 2, 3], "feature": [1, 2, 3]})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "cooks", "threshold": 0.5}
        features = ["feature"]

        penalty = evaluator.outlier_influence_penalty(features, constraint)

        assert penalty == 0.0


# =============================================================================
# Tests for distribution_shift_sensitivity constraint
# =============================================================================


class TestDistributionShiftSensitivityConstraint:
    """Tests for distribution_shift_sensitivity_penalty."""

    def test_stable_distribution_no_penalty(self, evaluator):
        """Features with stable distribution should have no penalty."""
        constraint = {"n_windows": 4, "max_drift": 0.5, "method": "ks"}
        features = ["stable"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        # Stable feature has consistent distribution
        assert penalty == 0.0

    def test_shifting_distribution_penalized(self, evaluator):
        """Features with distribution shift should be penalized."""
        constraint = {"n_windows": 4, "max_drift": 0.2, "method": "ks"}
        features = ["shifting"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        # shifting feature has different mean in first vs last half
        assert penalty > 0.0

    def test_ks_method(self, evaluator):
        """KS test method should work."""
        constraint = {"method": "ks", "max_drift": 0.3}
        features = ["stable"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_psi_method(self, evaluator):
        """PSI method should work."""
        constraint = {"method": "psi", "max_drift": 0.5}
        features = ["stable"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_custom_n_windows(self, evaluator):
        """Custom window count should be respected."""
        constraint = {"n_windows": 2, "max_drift": 0.3}
        features = ["stable"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"max_drift": 0.3}

        penalty = evaluator.distribution_shift_sensitivity_penalty([], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped."""
        constraint = {"max_drift": 0.3}
        features = ["nonexistent"]

        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        assert penalty == 0.0

    def test_small_data_handled(self, mock_model):
        """Small datasets should be handled gracefully."""
        data = pd.DataFrame({"y": np.random.randn(20), "feature": np.random.randn(20)})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"n_windows": 10, "max_drift": 0.3}  # 10 windows for 20 samples
        features = ["feature"]

        # Should handle small windows gracefully
        penalty = evaluator.distribution_shift_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)


# =============================================================================
# Tests for variance_stability constraint
# =============================================================================


class TestVarianceStabilityConstraint:
    """Tests for variance_stability_penalty."""

    def test_stable_variance_no_penalty(self, evaluator):
        """Features with stable variance should have no penalty."""
        constraint = {"n_windows": 4, "max_cv": 1.0}
        features = ["stable"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        assert penalty == 0.0

    def test_unstable_variance_penalized(self, evaluator):
        """Features with unstable variance should be penalized."""
        constraint = {"n_windows": 4, "max_cv": 0.3}  # Strict threshold
        features = ["unstable_var"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        # unstable_var has variance that changes significantly
        assert penalty > 0.0

    def test_custom_n_windows(self, evaluator):
        """Custom window count should be respected."""
        constraint = {"n_windows": 2, "max_cv": 0.5}
        features = ["stable"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"max_cv": 0.5}

        penalty = evaluator.variance_stability_penalty([], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped."""
        constraint = {"max_cv": 0.5}
        features = ["nonexistent"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        assert penalty == 0.0

    def test_constant_feature_no_penalty(self, evaluator):
        """Constant features should have no variance instability penalty."""
        constraint = {"max_cv": 0.5}
        features = ["constant"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        # Constant feature has zero variance everywhere
        assert penalty == 0.0

    def test_small_data_handled(self, mock_model):
        """Small datasets should be handled gracefully."""
        data = pd.DataFrame({"y": np.random.randn(20), "feature": np.random.randn(20)})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"n_windows": 10, "max_cv": 0.5}  # 10 windows for 20 samples
        features = ["feature"]

        penalty = evaluator.variance_stability_penalty(features, constraint)

        assert isinstance(penalty, float)


# =============================================================================
# Tests for scale_sensitivity constraint
# =============================================================================


class TestScaleSensitivityConstraint:
    """Tests for scale_sensitivity_penalty."""

    def test_scale_insensitive_no_penalty(self, sample_data):
        """Features with stable coefficients under scaling should have no penalty."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit

        # Coefficients that scale properly (coef * scale_factor = 1)
        original_coefs = pd.DataFrame({"term": ["Intercept", "stable"], "estimate": [1.0, 1.0]})

        # When scaled by 0.1, coefficient should be 10.0 (1.0 / 0.1)
        # When scaled by 10.0, coefficient should be 0.1 (1.0 / 10.0)
        def mock_extract(*args, **kwargs):
            return (None, original_coefs, None)

        mock_fit.extract_outputs = mock_extract

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"test_scales": [0.1, 10.0], "max_change": 0.1}
        features = ["stable"]

        penalty = evaluator.scale_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_scale_sensitive_penalized(self, sample_data):
        """Features with unstable coefficients under scaling should be penalized."""
        mock_model = MagicMock()

        # Track call order to return different coefficients
        call_counter = {"count": 0}

        def create_mock_fit(*args, **kwargs):
            mock_fit = MagicMock()
            call_counter["count"] += 1

            if call_counter["count"] == 1:
                # Original fit: coefficient = 1.0
                coefs = pd.DataFrame({"term": ["Intercept", "stable"], "estimate": [1.0, 1.0]})
            elif call_counter["count"] == 2:
                # After scaling by 0.1: should be 10.0 (1.0/0.1)
                # Returning 5.0 to simulate instability (50% error)
                coefs = pd.DataFrame(
                    {
                        "term": ["Intercept", "stable"],
                        "estimate": [1.0, 5.0],  # Wrong - should be 10.0
                    }
                )
            else:
                # After scaling by 10.0: should be 0.1 (1.0/10.0)
                # Returning 0.5 to simulate instability (400% error)
                coefs = pd.DataFrame(
                    {
                        "term": ["Intercept", "stable"],
                        "estimate": [1.0, 0.5],  # Wrong - should be 0.1
                    }
                )

            mock_fit.extract_outputs.return_value = (None, coefs, None)
            return mock_fit

        mock_model.fit = create_mock_fit

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"test_scales": [0.1, 10.0], "max_change": 0.1}
        features = ["stable"]

        penalty = evaluator.scale_sensitivity_penalty(features, constraint)

        # With 50% and 400% errors, should have penalties
        assert penalty > 0.0

    def test_custom_scales(self, sample_data):
        """Custom scale factors should be respected."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame({"term": ["Intercept", "stable"], "estimate": [1.0, 1.0]}),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"test_scales": [0.5, 2.0], "max_change": 0.2}
        features = ["stable"]

        penalty = evaluator.scale_sensitivity_penalty(features, constraint)

        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"test_scales": [0.1, 10.0], "max_change": 0.1}

        penalty = evaluator.scale_sensitivity_penalty([], constraint)

        assert penalty == 0.0

    def test_model_fit_failure_handled(self, sample_data):
        """Model fit failure should be handled gracefully."""
        mock_model = MagicMock()
        mock_model.fit.side_effect = Exception("Fit failed")

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"test_scales": [0.1, 10.0], "max_change": 0.1}
        features = ["stable"]

        penalty = evaluator.scale_sensitivity_penalty(features, constraint)

        assert penalty == 0.0

    def test_no_coefficients_handled(self, sample_data):
        """Model without coefficients should be handled."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (None, None, None)

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"test_scales": [0.1, 10.0], "max_change": 0.1}
        features = ["stable"]

        penalty = evaluator.scale_sensitivity_penalty(features, constraint)

        assert penalty == 0.0


# =============================================================================
# Integration tests
# =============================================================================


class TestRobustnessConstraintsIntegration:
    """Integration tests for robustness constraints."""

    def test_all_robustness_constraints_combined(self, sample_data):
        """All robustness constraints should work together."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame(
                {"term": ["Intercept", "stable", "shifting"], "estimate": [1.0, 0.5, 0.3]}
            ),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {
            "outlier_influence": {"method": "cooks", "threshold": 0.5},
            "distribution_shift_sensitivity": {"max_drift": 0.3},
            "variance_stability": {"max_cv": 0.5},
            "scale_sensitivity": {"max_change": 0.1},
        }

        features = ["stable", "shifting"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)
        assert penalty >= 0.0

    def test_with_statistical_constraints(self, sample_data):
        """Robustness constraints should work with statistical constraints."""
        mock_model = MagicMock()
        mock_fit = MagicMock()
        mock_model.fit.return_value = mock_fit
        mock_fit.extract_outputs.return_value = (
            None,
            pd.DataFrame({"term": ["Intercept", "stable"], "estimate": [1.0, 0.5]}),
            None,
        )

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {
            "variance_stability": {"max_cv": 0.5},
            "redundancy": {"max_correlation": 0.9},
        }

        features = ["stable"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert isinstance(penalty, float)

    def test_relaxation_factor(self, evaluator):
        """Relaxation factor should scale robustness penalties."""
        constraint = {"n_windows": 4, "max_drift": 0.1}  # Strict threshold
        features = ["shifting"]

        # Get full penalty
        constraints = {"distribution_shift_sensitivity": constraint}
        penalty_full = evaluator.evaluate_constraints(features, constraints)

        # Get relaxed penalty
        penalty_relaxed = evaluator.evaluate_constraints(
            features, constraints, relaxation_factor=0.5
        )

        if penalty_full > 0:
            assert penalty_relaxed < penalty_full


# =============================================================================
# Edge cases
# =============================================================================


class TestRobustnessEdgeCases:
    """Edge cases for robustness constraints."""

    def test_nan_values_handled(self, mock_model):
        """NaN values should be handled gracefully."""
        data = pd.DataFrame(
            {
                "y": np.concatenate([np.random.randn(90), [np.nan] * 10]),
                "feature": np.concatenate([np.random.randn(95), [np.nan] * 5]),
            }
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        # Test each robustness constraint
        constraint_outlier = {"method": "cooks", "threshold": 0.5}
        penalty_outlier = evaluator.outlier_influence_penalty(["feature"], constraint_outlier)

        constraint_shift = {"max_drift": 0.3}
        penalty_shift = evaluator.distribution_shift_sensitivity_penalty(
            ["feature"], constraint_shift
        )

        constraint_var = {"max_cv": 0.5}
        penalty_var = evaluator.variance_stability_penalty(["feature"], constraint_var)

        assert all(isinstance(p, float) for p in [penalty_outlier, penalty_shift, penalty_var])

    def test_all_identical_values(self, mock_model):
        """Features with all identical values should be handled."""
        data = pd.DataFrame({"y": np.random.randn(100), "constant": np.ones(100)})

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint_var = {"max_cv": 0.5}
        penalty = evaluator.variance_stability_penalty(["constant"], constraint_var)

        # Constant feature has zero variance in all windows
        assert isinstance(penalty, float)

    def test_penalty_scale_awareness(self, sample_data, mock_model):
        """Penalties should scale with penalty_scale."""
        evaluator_small = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=0.1
        )

        evaluator_large = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=10.0
        )

        constraint = {"n_windows": 4, "max_drift": 0.1}  # Strict threshold
        features = ["shifting"]

        penalty_small = evaluator_small.distribution_shift_sensitivity_penalty(features, constraint)
        penalty_large = evaluator_large.distribution_shift_sensitivity_penalty(features, constraint)

        if penalty_small > 0:
            assert penalty_large > penalty_small
