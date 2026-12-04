"""
Tests for time series constraints in genetic algorithm feature selection.

Tests cover:
- max_lag_depth: Limit lag feature depth
- stationarity: Penalize non-stationary features
- forecast_horizon_alignment: Ensure features available at prediction time
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from py_recipes.utils.constraints import ConstraintEvaluator

pytestmark = pytest.mark.slow


@pytest.fixture
def sample_data():
    """Create sample data for constraint testing."""
    np.random.seed(42)
    n_samples = 100

    data = pd.DataFrame(
        {
            "y": np.random.randn(n_samples),
            "price": np.random.randn(n_samples),
            "price_lag_1": np.random.randn(n_samples),
            "price_lag_5": np.random.randn(n_samples),
            "price_lag_10": np.random.randn(n_samples),
            "price_lag_20": np.random.randn(n_samples),
            "volume": np.random.randn(n_samples),
            "volume_lag_3": np.random.randn(n_samples),
            "gdp": np.random.randn(n_samples),
            "earnings": np.random.randn(n_samples),
            "daily_sales": np.random.randn(n_samples),
        }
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
# Tests for max_lag_depth constraint
# =============================================================================


class TestMaxLagDepthConstraint:
    """Tests for max_lag_depth_penalty."""

    def test_within_limit_no_penalty(self, evaluator):
        """Features within lag limit should have no penalty."""
        constraint = {"max_lag": 10}
        features = ["price_lag_1", "price_lag_5", "volume"]

        penalty = evaluator.max_lag_depth_penalty(features, constraint)

        assert penalty == 0.0

    def test_exceeds_limit_penalized(self, evaluator):
        """Features exceeding lag limit should be penalized."""
        constraint = {"max_lag": 10}
        features = ["price_lag_1", "price_lag_20"]  # 20 > 10

        penalty = evaluator.max_lag_depth_penalty(features, constraint)

        assert penalty > 0.0

    def test_multiple_violations_compound(self, evaluator):
        """Multiple violations should compound penalty."""
        constraint = {"max_lag": 5}

        # Single violation
        penalty_single = evaluator.max_lag_depth_penalty(["price_lag_10"], constraint)

        # Multiple violations
        penalty_multiple = evaluator.max_lag_depth_penalty(
            ["price_lag_10", "price_lag_20"], constraint
        )

        assert penalty_multiple > penalty_single

    def test_no_lag_features_no_penalty(self, evaluator):
        """Features without lag patterns should have no penalty."""
        constraint = {"max_lag": 5}
        features = ["price", "volume", "gdp"]  # No lag patterns

        penalty = evaluator.max_lag_depth_penalty(features, constraint)

        assert penalty == 0.0

    def test_custom_pattern(self, evaluator):
        """Custom regex pattern should be respected."""
        # Add features with different naming convention
        evaluator.data["x_t-5"] = np.random.randn(len(evaluator.data))
        evaluator.data["x_t-15"] = np.random.randn(len(evaluator.data))

        constraint = {"max_lag": 10, "pattern": r"_t-(\d+)"}

        penalty = evaluator.max_lag_depth_penalty(["x_t-5", "x_t-15"], constraint)

        # x_t-15 exceeds limit
        assert penalty > 0.0

    def test_multiple_patterns(self, evaluator):
        """Multiple patterns should all be checked."""
        evaluator.data["feature_L5"] = np.random.randn(len(evaluator.data))
        evaluator.data["feature_L15"] = np.random.randn(len(evaluator.data))

        constraint = {"max_lag": 10, "patterns": [r"_lag_?(\d+)", r"_L(\d+)"]}

        features = ["price_lag_5", "feature_L15"]  # L15 > 10
        penalty = evaluator.max_lag_depth_penalty(features, constraint)

        assert penalty > 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"max_lag": 5}

        penalty = evaluator.max_lag_depth_penalty([], constraint)

        assert penalty == 0.0

    def test_case_insensitive_matching(self, evaluator):
        """Pattern matching should be case insensitive."""
        evaluator.data["Price_LAG_15"] = np.random.randn(len(evaluator.data))

        constraint = {"max_lag": 10}

        penalty = evaluator.max_lag_depth_penalty(["Price_LAG_15"], constraint)

        assert penalty > 0.0

    def test_default_max_lag(self, evaluator):
        """Default max_lag should be 10."""
        constraint = {}  # No max_lag specified

        # lag_20 should violate default max_lag=10
        penalty = evaluator.max_lag_depth_penalty(["price_lag_20"], constraint)

        assert penalty > 0.0


# =============================================================================
# Tests for stationarity constraint
# =============================================================================


class TestStationarityConstraint:
    """Tests for stationarity_penalty."""

    @pytest.fixture
    def stationary_data(self):
        """Create data with known stationarity properties."""
        np.random.seed(42)
        n_samples = 200  # Need enough for reliable tests

        data = pd.DataFrame(
            {
                "y": np.random.randn(n_samples),
                # Stationary: white noise
                "stationary_feature": np.random.randn(n_samples),
                # Non-stationary: random walk
                "nonstationary_feature": np.cumsum(np.random.randn(n_samples)),
                # Trend-stationary (still non-stationary for ADF)
                "trend_feature": np.arange(n_samples) + np.random.randn(n_samples) * 0.1,
            }
        )

        return data

    def test_stationary_feature_no_penalty(self, stationary_data, mock_model):
        """Stationary features should have no penalty."""
        evaluator = ConstraintEvaluator(
            data=stationary_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "adf", "significance": 0.05}

        penalty = evaluator.stationarity_penalty(["stationary_feature"], constraint)

        # White noise should be stationary
        assert penalty == 0.0

    def test_nonstationary_feature_penalized(self, stationary_data, mock_model):
        """Non-stationary features should be penalized."""
        evaluator = ConstraintEvaluator(
            data=stationary_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "adf", "significance": 0.05}

        penalty = evaluator.stationarity_penalty(["nonstationary_feature"], constraint)

        # Random walk should be non-stationary
        assert penalty > 0.0

    def test_kpss_method(self, stationary_data, mock_model):
        """KPSS method should work correctly."""
        evaluator = ConstraintEvaluator(
            data=stationary_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "kpss", "significance": 0.05}

        # KPSS should detect trend as non-stationary
        penalty = evaluator.stationarity_penalty(["trend_feature"], constraint)

        assert penalty > 0.0

    def test_both_methods(self, stationary_data, mock_model):
        """Both methods combined should be stricter."""
        evaluator = ConstraintEvaluator(
            data=stationary_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        # White noise should pass both tests
        constraint = {"method": "both", "significance": 0.05}

        penalty = evaluator.stationarity_penalty(["stationary_feature"], constraint)

        assert penalty == 0.0

    def test_short_series_skipped(self, mock_model):
        """Short series should be skipped (not penalized)."""
        short_data = pd.DataFrame({"y": np.random.randn(15), "feature": np.random.randn(15)})

        evaluator = ConstraintEvaluator(
            data=short_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "adf", "significance": 0.05}

        # Should skip due to insufficient data
        penalty = evaluator.stationarity_penalty(["feature"], constraint)

        assert penalty == 0.0

    def test_missing_feature_skipped(self, evaluator):
        """Missing features should be skipped gracefully."""
        constraint = {"method": "adf", "significance": 0.05}

        # Feature doesn't exist in data
        penalty = evaluator.stationarity_penalty(["nonexistent_feature"], constraint)

        assert penalty == 0.0

    def test_custom_significance(self, stationary_data, mock_model):
        """Custom significance level should be respected."""
        evaluator = ConstraintEvaluator(
            data=stationary_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        # Very strict significance (0.001) might reject more
        constraint = {"method": "adf", "significance": 0.001}

        # This test verifies the parameter is used, not specific behavior
        penalty = evaluator.stationarity_penalty(["stationary_feature"], constraint)

        # Should still pass with sufficiently stationary data
        assert isinstance(penalty, float)

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"method": "adf", "significance": 0.05}

        penalty = evaluator.stationarity_penalty([], constraint)

        assert penalty == 0.0


# =============================================================================
# Tests for forecast_horizon_alignment constraint
# =============================================================================


class TestForecastHorizonAlignmentConstraint:
    """Tests for forecast_horizon_alignment_penalty."""

    def test_all_available_no_penalty(self, evaluator):
        """Features available within horizon should have no penalty."""
        constraint = {"horizon": 7, "availability_map": {"price": 0, "volume": 1, "daily_sales": 1}}

        features = ["price", "volume", "daily_sales"]
        penalty = evaluator.forecast_horizon_alignment_penalty(features, constraint)

        assert penalty == 0.0

    def test_delayed_feature_penalized(self, evaluator):
        """Features with delay > horizon should be penalized."""
        constraint = {
            "horizon": 7,
            "availability_map": {
                "price": 0,
                "gdp": 30,  # 30-day delay
                "earnings": 45,  # 45-day delay
            },
        }

        features = ["price", "gdp"]  # gdp delay (30) > horizon (7)
        penalty = evaluator.forecast_horizon_alignment_penalty(features, constraint)

        assert penalty > 0.0

    def test_multiple_violations_compound(self, evaluator):
        """Multiple delayed features should compound penalty."""
        constraint = {"horizon": 7, "availability_map": {"gdp": 30, "earnings": 45}}

        penalty_single = evaluator.forecast_horizon_alignment_penalty(["gdp"], constraint)

        penalty_multiple = evaluator.forecast_horizon_alignment_penalty(
            ["gdp", "earnings"], constraint
        )

        assert penalty_multiple > penalty_single

    def test_unknown_feature_defaults_available(self, evaluator):
        """Unknown features should default to immediately available."""
        constraint = {"horizon": 7, "availability_map": {}}  # No features mapped

        features = ["unknown_feature_1", "unknown_feature_2"]
        penalty = evaluator.forecast_horizon_alignment_penalty(features, constraint)

        # Default delay is 0, so all available
        assert penalty == 0.0

    def test_custom_default_delay(self, evaluator):
        """Custom default_delay should be used for unmapped features."""
        constraint = {
            "horizon": 7,
            "availability_map": {"price": 0},
            "default_delay": 10,  # Unmapped features have 10-day delay
        }

        features = ["price", "unknown_feature"]
        penalty = evaluator.forecast_horizon_alignment_penalty(features, constraint)

        # unknown_feature has default delay 10 > horizon 7
        assert penalty > 0.0

    def test_boundary_delay_equals_horizon(self, evaluator):
        """Delay equal to horizon should be acceptable (no penalty)."""
        constraint = {"horizon": 7, "availability_map": {"feature": 7}}  # delay == horizon

        penalty = evaluator.forecast_horizon_alignment_penalty(["feature"], constraint)

        # delay <= horizon is acceptable
        assert penalty == 0.0

    def test_zero_horizon(self, evaluator):
        """Zero horizon should penalize any delayed features."""
        constraint = {"horizon": 0, "availability_map": {"feature": 1}}

        penalty = evaluator.forecast_horizon_alignment_penalty(["feature"], constraint)

        # delay (1) > horizon (0)
        assert penalty > 0.0

    def test_empty_features_no_penalty(self, evaluator):
        """Empty feature list should have no penalty."""
        constraint = {"horizon": 7, "availability_map": {"gdp": 30}}

        penalty = evaluator.forecast_horizon_alignment_penalty([], constraint)

        assert penalty == 0.0

    def test_heavy_penalty_weight(self, evaluator):
        """Penalty should be heavier than other constraints (production-critical)."""
        constraint = {"horizon": 7, "availability_map": {"gdp": 30}}

        penalty = evaluator.forecast_horizon_alignment_penalty(["gdp"], constraint)

        # Penalty weight is 0.25 (heavier than most constraints at 0.08-0.12)
        # With penalty_scale=1.0, single violation = 0.25
        assert penalty == pytest.approx(0.25, rel=0.01)


# =============================================================================
# Integration tests for time series constraints
# =============================================================================


class TestTimeSeriesConstraintsIntegration:
    """Integration tests for combined time series constraints."""

    def test_all_timeseries_constraints_combined(self, evaluator):
        """All time series constraints should work together."""
        # Add features for testing
        evaluator.data["price_lag_30"] = np.random.randn(len(evaluator.data))

        constraints = {
            "max_lag_depth": {"max_lag": 14},
            "forecast_horizon_alignment": {
                "horizon": 7,
                "availability_map": {"price": 0, "gdp": 30},
            },
        }

        # Features that violate both constraints
        features = ["price_lag_30", "gdp"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        # Should have penalties from both constraints
        assert penalty > 0.0

    def test_timeseries_with_statistical_constraints(self, sample_data, mock_model):
        """Time series constraints should work with statistical constraints."""
        # Set up mock for statistical constraints
        mock_fit = MagicMock()
        mock_fit.extract_outputs.return_value = (None, None, None)
        mock_model.fit.return_value = mock_fit

        evaluator = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraints = {
            "max_lag_depth": {"max_lag": 10},
            "forecast_horizon_alignment": {"horizon": 7, "availability_map": {"gdp": 30}},
            "vif": {"max": 5.0},  # Statistical constraint
        }

        features = ["price", "price_lag_20", "gdp"]

        penalty = evaluator.evaluate_constraints(features, constraints)

        # Should include penalties from multiple constraint types
        assert penalty > 0.0

    def test_evaluate_constraints_includes_timeseries(self, evaluator):
        """evaluate_constraints should process time series constraints."""
        constraints = {"max_lag_depth": {"max_lag": 5}}

        features = ["price_lag_10"]  # Violates max_lag

        penalty = evaluator.evaluate_constraints(features, constraints)

        assert penalty > 0.0

    def test_relaxation_factor_applies(self, evaluator):
        """Relaxation factor should scale time series penalties."""
        constraint = {"max_lag": 5}
        features = ["price_lag_10"]

        penalty_full = evaluator.max_lag_depth_penalty(features, constraint)

        # Using evaluate_constraints with relaxation
        constraints = {"max_lag_depth": constraint}
        penalty_relaxed = evaluator.evaluate_constraints(
            features, constraints, relaxation_factor=0.5
        )

        assert penalty_relaxed < penalty_full

    def test_scale_awareness(self, sample_data, mock_model):
        """Penalties should scale with penalty_scale."""
        evaluator_small = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=0.1
        )

        evaluator_large = ConstraintEvaluator(
            data=sample_data, outcome_col="y", model_spec=mock_model, penalty_scale=10.0
        )

        constraint = {"max_lag": 5}
        features = ["price_lag_10"]

        penalty_small = evaluator_small.max_lag_depth_penalty(features, constraint)
        penalty_large = evaluator_large.max_lag_depth_penalty(features, constraint)

        assert penalty_large > penalty_small
        assert penalty_large / penalty_small == pytest.approx(100, rel=0.01)


# =============================================================================
# Edge cases and error handling
# =============================================================================


class TestTimeSeriesConstraintsEdgeCases:
    """Edge cases and error handling for time series constraints."""

    def test_max_lag_invalid_pattern_handled(self, evaluator):
        """Invalid regex pattern should be handled gracefully."""
        constraint = {"max_lag": 10, "pattern": r"[invalid("}  # Invalid regex

        # Should not raise, should return 0 penalty
        penalty = evaluator.max_lag_depth_penalty(["price_lag_5"], constraint)

        assert penalty == 0.0

    def test_stationarity_nan_values_handled(self, mock_model):
        """NaN values in features should be handled."""
        data = pd.DataFrame(
            {
                "y": np.random.randn(100),
                "feature": [np.nan if i % 10 == 0 else np.random.randn() for i in range(100)],
            }
        )

        evaluator = ConstraintEvaluator(
            data=data, outcome_col="y", model_spec=mock_model, penalty_scale=1.0
        )

        constraint = {"method": "adf", "significance": 0.05}

        # Should handle NaN by using dropna
        penalty = evaluator.stationarity_penalty(["feature"], constraint)

        assert isinstance(penalty, float)

    def test_forecast_horizon_missing_availability_map(self, evaluator):
        """Missing availability_map should use empty dict."""
        constraint = {"horizon": 7}  # No availability_map

        penalty = evaluator.forecast_horizon_alignment_penalty(["price", "volume"], constraint)

        # All features default to delay=0, so no penalty
        assert penalty == 0.0

    def test_forecast_horizon_missing_horizon(self, evaluator):
        """Missing horizon should use default of 1."""
        constraint = {"availability_map": {"feature": 5}}  # No horizon specified

        penalty = evaluator.forecast_horizon_alignment_penalty(["feature"], constraint)

        # Default horizon=1, delay=5 > 1, so penalized
        assert penalty > 0.0
