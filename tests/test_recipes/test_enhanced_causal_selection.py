"""
Tests for enhanced causal feature selection steps.

Tests cover:
- Enhanced StepSelectGranger (bidirectional, instantaneous)
- Enhanced StepSelectPCMCI (return_all_significant, min_effect_size)
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.steps.advanced_selection import StepSelectGranger

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def granger_data():
    """Create time series data with known Granger causal relationships."""
    np.random.seed(42)
    n = 200

    # Create time series with causal relationships
    # x1 Granger-causes y (unidirectional)
    x1 = np.cumsum(np.random.randn(n))

    # x2 has bidirectional relationship with y
    x2 = np.zeros(n)
    y = np.zeros(n)

    for t in range(2, n):
        x2[t] = 0.3 * x2[t - 1] + 0.4 * y[t - 2] + np.random.randn() * 0.3
        y[t] = 0.5 * x1[t - 1] + 0.3 * x2[t - 1] + 0.2 * y[t - 1] + np.random.randn() * 0.3

    # x3 is independent (no Granger causality)
    x3 = np.cumsum(np.random.randn(n) * 0.5)

    # x4 has instantaneous correlation with y but no lagged
    x4 = y + np.random.randn(n) * 0.1

    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,  # Unidirectional cause
            "x2": x2,  # Bidirectional
            "x3": x3,  # Independent
            "x4": x4,  # Instantaneous only
        }
    )


@pytest.fixture
def pcmci_data():
    """Create time series data for PCMCI tests."""
    np.random.seed(42)
    n = 150

    # Simple causal structure: x1 -> y, x2 -> y with different lags
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)  # Independent

    y = np.zeros(n)
    for t in range(3, n):
        y[t] = 0.6 * x1[t - 1] + 0.4 * x2[t - 2] + 0.2 * y[t - 1] + np.random.randn() * 0.2

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


# ============================================================================
# Enhanced StepSelectGranger Tests
# ============================================================================


class TestEnhancedStepSelectGranger:
    """Tests for enhanced StepSelectGranger features."""

    def test_basic_granger(self, granger_data):
        """Test basic Granger causality selection."""
        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.05)
        prepared = step.prep(granger_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._selected_features) > 0
        assert "x1" in prepared._selected_features  # Should detect x1 -> y

    def test_bidirectional_detection(self, granger_data):
        """Test bidirectional causality detection."""
        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.1, bidirectional=True)
        prepared = step.prep(granger_data, training=True)

        assert prepared._is_prepared
        assert len(prepared._reverse_pvalues) > 0
        assert len(prepared._causality_type) > 0

        # Check that causality types are assigned
        for feat, ctype in prepared._causality_type.items():
            assert ctype in [
                "unidirectional",
                "bidirectional",
                "reverse_only",
                "instantaneous_only",
                "none",
                "insufficient_data",
                "weak_effect",
                "error",
            ]

    def test_require_unidirectional(self, granger_data):
        """Test require_unidirectional filters bidirectional features."""
        step = StepSelectGranger(
            outcome="y", max_lag=3, alpha=0.1, bidirectional=True, require_unidirectional=True
        )
        prepared = step.prep(granger_data, training=True)

        # Should not include bidirectional features
        for feat in prepared._selected_features:
            ctype = prepared._causality_type.get(feat, "none")
            assert ctype != "bidirectional"

    def test_instantaneous_causality(self, granger_data):
        """Test instantaneous causality detection."""
        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.1, test_instantaneous=True)
        prepared = step.prep(granger_data, training=True)

        assert prepared._is_prepared
        # x4 should have high instantaneous correlation
        if "x4" in prepared._instantaneous_pvalues:
            assert prepared._instantaneous_pvalues["x4"] < 0.1

    def test_min_effect_size_filter(self, granger_data):
        """Test min_effect_size filters weak effects."""
        step = StepSelectGranger(
            outcome="y", max_lag=3, alpha=0.1, min_effect_size=50.0  # Very high threshold
        )
        prepared = step.prep(granger_data, training=True)

        # With high effect size threshold, some features might be filtered
        for feat in prepared._causality_type:
            if prepared._causality_type[feat] == "weak_effect":
                assert feat not in prepared._selected_features

    def test_f_statistics_captured(self, granger_data):
        """Test that F-statistics are captured."""
        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.1)
        prepared = step.prep(granger_data, training=True)

        assert len(prepared._f_statistics) > 0
        for feat, fstat in prepared._f_statistics.items():
            assert fstat >= 0

    def test_optimal_lags_captured(self, granger_data):
        """Test that optimal lags are captured."""
        step = StepSelectGranger(outcome="y", max_lag=5, alpha=0.1)
        prepared = step.prep(granger_data, training=True)

        assert len(prepared._optimal_lags) > 0
        for feat, lag in prepared._optimal_lags.items():
            assert 1 <= lag <= 5

    def test_explain_method(self, granger_data):
        """Test explain() method with enhanced features."""
        step = StepSelectGranger(
            outcome="y", max_lag=3, alpha=0.1, bidirectional=True, test_instantaneous=True
        )
        prepared = step.prep(granger_data, training=True)

        explanation = prepared.explain()
        assert "selected" in explanation
        assert "causality_types" in explanation
        assert "rationale" in explanation
        assert "summary" in explanation
        assert "causality_breakdown" in explanation["summary"]

    def test_bake_preserves_columns(self, granger_data):
        """Test that bake correctly filters columns."""
        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.05)
        prepared = step.prep(granger_data, training=True)
        result = prepared.bake(granger_data)

        assert "y" in result.columns
        for feat in prepared._selected_features:
            assert feat in result.columns


# ============================================================================
# Enhanced StepSelectPCMCI Tests (requires tigramite)
# ============================================================================


class TestEnhancedStepSelectPCMCI:
    """Tests for enhanced StepSelectPCMCI features."""

    @pytest.fixture
    def check_tigramite(self):
        """Check if tigramite is available."""
        try:
            import tigramite

            return True
        except ImportError:
            return False

    def test_pcmci_import(self):
        """Test that PCMCI can be imported."""
        from py_recipes.steps.causal_selection import StepSelectPCMCI, PreparedStepSelectPCMCI

        assert StepSelectPCMCI is not None
        assert PreparedStepSelectPCMCI is not None

    def test_pcmci_attributes(self):
        """Test that new PCMCI attributes are present."""
        from py_recipes.steps.causal_selection import StepSelectPCMCI

        step = StepSelectPCMCI(
            outcome="y",
            tau_max=3,
            return_all_significant=True,
            min_effect_size=0.1,
            include_contemporaneous=True,
        )

        assert step.return_all_significant == True
        assert step.min_effect_size == 0.1
        assert step.include_contemporaneous == True

    def test_prepared_pcmci_explain(self):
        """Test that PreparedStepSelectPCMCI has explain method."""
        from py_recipes.steps.causal_selection import PreparedStepSelectPCMCI

        prepared = PreparedStepSelectPCMCI(
            selected_features=["x1", "x2"],
            causal_graph=None,
            p_values={"x1": 0.01, "x2": 0.02},
            val_matrix=None,
            outcome="y",
            causal_links={
                "x1": {
                    "max_effect_size": 0.6,
                    "min_p_value": 0.01,
                    "links": [{"lag": 1, "effect_size": 0.6, "p_value": 0.01, "link_type": "-->"}],
                },
                "x2": {
                    "max_effect_size": 0.4,
                    "min_p_value": 0.02,
                    "links": [{"lag": 2, "effect_size": 0.4, "p_value": 0.02, "link_type": "-->"}],
                },
            },
            effect_sizes={"x1": 0.6, "x2": 0.4},
        )

        explanation = prepared.explain()
        assert "selected" in explanation
        assert "rationale" in explanation
        assert "effect_sizes" in explanation
        assert "causal_links" in explanation

        # Check rationale is generated
        assert len(explanation["rationale"]) > 0

    def test_prepared_pcmci_bake(self):
        """Test PreparedStepSelectPCMCI bake method."""
        from py_recipes.steps.causal_selection import PreparedStepSelectPCMCI

        data = pd.DataFrame(
            {
                "y": np.random.randn(50),
                "x1": np.random.randn(50),
                "x2": np.random.randn(50),
                "x3": np.random.randn(50),
                "date": pd.date_range("2020-01-01", periods=50),
            }
        )

        prepared = PreparedStepSelectPCMCI(
            selected_features=["x1", "x2"],
            causal_graph=None,
            p_values={"x1": 0.01, "x2": 0.02},
            val_matrix=None,
            outcome="y",
        )

        result = prepared.bake(data)
        assert "y" in result.columns
        assert "x1" in result.columns
        assert "x2" in result.columns
        assert "date" in result.columns  # Non-numeric preserved
        assert "x3" not in result.columns  # Filtered out


# ============================================================================
# Integration Tests
# ============================================================================


class TestCausalSelectionIntegration:
    """Integration tests for causal selection steps."""

    def test_granger_with_ensemble(self, granger_data):
        """Test combining Granger with ensemble selection."""
        from py_recipes.steps.ensemble_selection import StepSelectEnsemble

        # First run Granger
        granger_step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.1, bidirectional=True)
        granger_prepared = granger_step.prep(granger_data, training=True)
        granger_result = granger_prepared.bake(granger_data)

        # Then run ensemble on remaining features
        ensemble_step = StepSelectEnsemble(
            outcome="y", methods=["correlation", "rf_importance"], aggregation="voting", min_votes=1
        )
        ensemble_prepared = ensemble_step.prep(granger_result, training=True)
        final_result = ensemble_prepared.bake(granger_result)

        assert "y" in final_result.columns
        assert len(final_result.columns) >= 2

    def test_granger_handles_short_series(self):
        """Test Granger handles short time series gracefully."""
        short_data = pd.DataFrame(
            {"y": np.random.randn(15), "x1": np.random.randn(15), "x2": np.random.randn(15)}
        )

        step = StepSelectGranger(outcome="y", max_lag=5, alpha=0.1)

        # Should handle gracefully (with warnings)
        prepared = step.prep(short_data, training=True)
        assert prepared._is_prepared

    def test_granger_handles_constant_series(self):
        """Test Granger handles constant series gracefully."""
        data = pd.DataFrame(
            {
                "y": np.ones(100),  # Constant
                "x1": np.random.randn(100),
                "x2": np.ones(100),  # Also constant
            }
        )

        step = StepSelectGranger(outcome="y", max_lag=3, alpha=0.1)

        # Should handle gracefully
        prepared = step.prep(data, training=True)
        assert prepared._is_prepared
