"""
Tests for new py-story visualization modules.

Tests cover:
- Coefficient plots (forest plot, VIF chart, coefficient comparison)
- Residual plots (Q-Q, histogram, vs fitted, scale-location, diagnostics panel)
- Variable deep-dive dashboard
- Enhanced dashboard
- Model comparison dashboard
- Diagnostic analyzer
"""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_coefficients():
    """Sample coefficients DataFrame."""
    return pd.DataFrame(
        {
            "term": ["Intercept", "x1", "x2", "x3", "x4"],
            "estimate": [10.0, 2.5, -1.3, 0.8, 0.2],
            "std_error": [0.5, 0.3, 0.2, 0.15, 0.4],
            "p_value": [0.001, 0.001, 0.005, 0.01, 0.52],
            "vif": [1.0, 1.5, 2.3, 3.8, 1.2],
        }
    )


@pytest.fixture
def sample_outputs():
    """Sample outputs DataFrame with residuals and fitted values."""
    np.random.seed(42)
    n = 200
    fitted = np.random.normal(100, 15, n)
    residuals = np.random.normal(0, 5, n)
    actuals = fitted + residuals

    return pd.DataFrame(
        {
            "actuals": actuals,
            "fitted": fitted,
            "residuals": residuals,
            "split": ["train"] * 150 + ["test"] * 50,
        }
    )


@pytest.fixture
def sample_stats():
    """Sample stats DataFrame."""
    return pd.DataFrame({"rmse": [5.2], "mae": [4.1], "rsq": [0.85], "mape": [4.5], "n_obs": [200]})


@pytest.fixture
def sample_importance():
    """Sample importance DataFrame."""
    return pd.DataFrame(
        {
            "feature": ["x1", "x2", "x3", "x4", "x5"],
            "importance": [0.35, 0.25, 0.20, 0.12, 0.08],
            "importance_category": ["critical", "critical", "moderate", "moderate", "minor"],
            "rank": [1, 2, 3, 4, 5],
        }
    )


@pytest.fixture
def sample_pdp_dfs():
    """Sample PDP DataFrames."""
    x_range = np.linspace(0, 10, 50)

    return {
        "x1": pd.DataFrame(
            {
                "feature_value": x_range,
                "effect": 2.5 * x_range + np.random.normal(0, 0.5, 50),
                "effect_lower": 2.5 * x_range - 1,
                "effect_upper": 2.5 * x_range + 1,
                "relationship_type": ["linear"] * 50,
            }
        ),
        "x2": pd.DataFrame(
            {
                "feature_value": x_range,
                "effect": -1.3 * x_range + 0.1 * x_range**2,
                "relationship_type": ["nonlinear"] * 50,
            }
        ),
        "x3": pd.DataFrame(
            {
                "feature_value": x_range,
                "effect": 0.8 * x_range,
                "relationship_type": ["linear"] * 50,
            }
        ),
    }


@pytest.fixture
def sample_raw_data():
    """Sample raw data for distribution plots."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "x1": np.random.normal(5, 2, n),
            "x2": np.random.exponential(3, n),
            "x3": np.random.uniform(0, 10, n),
            "y": np.random.normal(100, 15, n),
        }
    )


class TestCoefficientPlots:
    """Tests for coefficient_plots.py."""

    def test_plot_coefficient_forest(self, sample_coefficients):
        """Test forest plot creation."""
        from py_story.visualizations.coefficient_plots import plot_coefficient_forest

        fig = plot_coefficient_forest(sample_coefficients)

        assert fig is not None
        assert len(fig.data) >= 1

    def test_plot_coefficient_forest_with_significance(self, sample_coefficients):
        """Test forest plot with significance stars."""
        from py_story.visualizations.coefficient_plots import plot_coefficient_forest

        fig = plot_coefficient_forest(sample_coefficients, show_significance=True)

        assert fig is not None

    def test_plot_coefficient_comparison_multiple_models(self, sample_coefficients):
        """Test coefficient comparison across models."""
        from py_story.visualizations.coefficient_plots import plot_coefficient_comparison

        coefs_dict = {
            "Model A": sample_coefficients,
            "Model B": sample_coefficients.assign(estimate=lambda x: x["estimate"] * 0.8),
        }

        fig = plot_coefficient_comparison(coefs_dict)

        assert fig is not None
        assert len(fig.data) >= 2

    def test_plot_vif_chart(self, sample_coefficients):
        """Test VIF bar chart creation."""
        from py_story.visualizations.coefficient_plots import plot_vif_chart

        fig = plot_vif_chart(sample_coefficients)

        assert fig is not None


class TestResidualPlots:
    """Tests for residual_plots.py."""

    def test_plot_residuals_vs_fitted(self, sample_outputs):
        """Test residuals vs fitted plot."""
        from py_story.visualizations.residual_plots import plot_residuals_vs_fitted

        fig = plot_residuals_vs_fitted(sample_outputs)

        assert fig is not None
        # Should have scatter + reference line + loess
        assert len(fig.data) >= 2

    def test_plot_qq(self, sample_outputs):
        """Test Q-Q plot creation."""
        from py_story.visualizations.residual_plots import plot_qq

        fig = plot_qq(sample_outputs)

        assert fig is not None
        # Should have scatter plot (reference line is added as a shape, not a trace)
        assert len(fig.data) >= 1
        # Check that reference line shape exists
        assert len(fig.layout.shapes) >= 1

    def test_plot_residual_histogram(self, sample_outputs):
        """Test residual histogram creation."""
        from py_story.visualizations.residual_plots import plot_residual_histogram

        fig = plot_residual_histogram(sample_outputs)

        assert fig is not None

    def test_plot_scale_location(self, sample_outputs):
        """Test scale-location plot."""
        from py_story.visualizations.residual_plots import plot_scale_location

        fig = plot_scale_location(sample_outputs)

        assert fig is not None

    def test_plot_residual_diagnostics_panel(self, sample_outputs):
        """Test 2x2 diagnostics panel."""
        from py_story.visualizations.residual_plots import plot_residual_diagnostics_panel

        fig = plot_residual_diagnostics_panel(sample_outputs)

        assert fig is not None
        # Should have multiple subplots with multiple traces
        assert len(fig.data) >= 4


class TestVariableDeepDive:
    """Tests for variable_deepdive.py."""

    def test_plot_variable_deepdive(
        self, sample_coefficients, sample_pdp_dfs, sample_raw_data, sample_importance
    ):
        """Test variable deep-dive dashboard."""
        from py_story.visualizations.variable_deepdive import plot_variable_deepdive

        fig = plot_variable_deepdive(
            feature_name="x1",
            data=sample_raw_data,
            pdp_df=sample_pdp_dfs["x1"],
            importance_df=sample_importance,
            coefficients_df=sample_coefficients,
        )

        assert fig is not None

    def test_plot_variable_comparison(
        self, sample_coefficients, sample_pdp_dfs, sample_raw_data, sample_importance
    ):
        """Test multi-variable comparison."""
        from py_story.visualizations.variable_deepdive import plot_variable_comparison

        fig = plot_variable_comparison(
            feature_names=["x1", "x2"],
            data=sample_raw_data,
            importance_df=sample_importance,
            pdp_dfs=sample_pdp_dfs,
            coefficients_df=sample_coefficients,
        )

        assert fig is not None


class TestEnhancedDashboard:
    """Tests for enhanced_dashboard.py."""

    def test_create_enhanced_dashboard(
        self, sample_importance, sample_pdp_dfs, sample_stats, sample_coefficients, sample_outputs
    ):
        """Test enhanced executive dashboard."""
        from py_story.visualizations.enhanced_dashboard import create_enhanced_dashboard

        fig = create_enhanced_dashboard(
            importance_df=sample_importance,
            pdp_dfs=sample_pdp_dfs,
            stats_df=sample_stats,
            coefficients_df=sample_coefficients,
            outputs_df=sample_outputs,
            formula="y ~ x1 + x2 + x3",
            model_name="Test Model",
        )

        assert fig is not None

    def test_create_stakeholder_summary(self, sample_importance, sample_stats):
        """Test stakeholder summary dashboard."""
        from py_story.visualizations.enhanced_dashboard import create_stakeholder_summary

        fig = create_stakeholder_summary(
            importance_df=sample_importance,
            stats_df=sample_stats,
            model_name="Test Model",
            target_name="Sales",
        )

        assert fig is not None

    def test_create_diagnostic_report(self, sample_outputs, sample_coefficients, sample_stats):
        """Test diagnostic report dashboard."""
        from py_story.visualizations.enhanced_dashboard import create_diagnostic_report

        fig = create_diagnostic_report(
            outputs_df=sample_outputs, coefficients_df=sample_coefficients, stats_df=sample_stats
        )

        assert fig is not None


class TestModelComparison:
    """Tests for model_comparison.py."""

    def test_plot_model_metrics_comparison(self, sample_stats):
        """Test metrics comparison across models."""
        from py_story.visualizations.model_comparison import plot_model_metrics_comparison

        models_stats = {"Model A": sample_stats, "Model B": sample_stats.assign(rmse=5.5, rsq=0.82)}

        fig = plot_model_metrics_comparison(models_stats)

        assert fig is not None

    def test_plot_model_ranking_table(self, sample_stats):
        """Test model ranking table."""
        from py_story.visualizations.model_comparison import plot_model_ranking_table

        models_stats = {
            "Model A": sample_stats,
            "Model B": sample_stats.assign(rmse=5.5, rsq=0.82),
            "Model C": sample_stats.assign(rmse=4.8, rsq=0.88),
        }

        fig = plot_model_ranking_table(models_stats)

        assert fig is not None

    def test_plot_feature_importance_heatmap(self, sample_importance):
        """Test feature importance heatmap."""
        from py_story.visualizations.model_comparison import plot_feature_importance_heatmap

        models_importance = {
            "Model A": sample_importance,
            "Model B": sample_importance.assign(importance=lambda x: x["importance"] * 1.2),
        }

        fig = plot_feature_importance_heatmap(models_importance)

        assert fig is not None

    def test_create_model_comparison_dashboard(
        self, sample_outputs, sample_coefficients, sample_stats, sample_importance
    ):
        """Test comprehensive comparison dashboard."""
        from py_story.visualizations.model_comparison import create_model_comparison_dashboard

        models_data = {
            "Model A": {
                "outputs": sample_outputs,
                "coefficients": sample_coefficients,
                "stats": sample_stats,
                "importance": sample_importance,
            },
            "Model B": {
                "outputs": sample_outputs.assign(residuals=lambda x: x["residuals"] * 1.1),
                "coefficients": sample_coefficients.assign(estimate=lambda x: x["estimate"] * 0.9),
                "stats": sample_stats.assign(rmse=5.8, rsq=0.80),
                "importance": sample_importance,
            },
        }

        fig = create_model_comparison_dashboard(models_data)

        assert fig is not None


class TestRelationshipPlotsEnhancements:
    """Tests for enhanced relationship_plots.py."""

    def test_plot_relationships_with_rug(self, sample_pdp_dfs, sample_raw_data):
        """Test relationship plots with data rug."""
        from py_story.visualizations.relationship_plots import plot_relationships

        fig = plot_relationships(sample_pdp_dfs, show_rug=True, raw_data=sample_raw_data)

        assert fig is not None

    def test_plot_relationships_with_confidence(self, sample_pdp_dfs):
        """Test relationship plots with confidence bands."""
        from py_story.visualizations.relationship_plots import plot_relationships

        fig = plot_relationships(sample_pdp_dfs, show_confidence=True)

        assert fig is not None

    def test_plot_single_relationship_with_histogram(self, sample_pdp_dfs, sample_raw_data):
        """Test single relationship plot with histogram."""
        from py_story.visualizations.relationship_plots import plot_single_relationship

        fig = plot_single_relationship(
            sample_pdp_dfs["x1"], "x1", show_histogram=True, raw_data=sample_raw_data
        )

        assert fig is not None

    @pytest.mark.skip(reason="plot_ale not yet implemented in relationship_plots")
    def test_plot_ale(self):
        """Test ALE plot function."""
        pass

    @pytest.mark.skip(reason="plot_pdp_comparison not yet implemented in relationship_plots")
    def test_plot_pdp_comparison(self, sample_pdp_dfs):
        """Test PDP comparison across models."""
        pass


class TestDiagnosticAnalyzer:
    """Tests for DiagnosticAnalyzer."""

    def test_diagnostic_analyzer_creation(self, sample_outputs, sample_coefficients):
        """Test analyzer creation."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs, sample_coefficients)

        assert analyzer is not None
        assert len(analyzer.residuals) > 0

    def test_run_all_tests(self, sample_outputs, sample_coefficients):
        """Test running all diagnostic tests."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs, sample_coefficients)
        results = analyzer.run_all_tests()

        assert "normality" in results
        assert "homoscedasticity" in results
        assert "autocorrelation" in results
        assert "outliers" in results

    def test_normality_tests(self, sample_outputs):
        """Test normality tests."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs)
        results = analyzer.test_normality()

        assert "tests" in results
        # Normal data should pass normality tests
        # (our fixture uses normal distribution)

    def test_homoscedasticity_tests(self, sample_outputs):
        """Test homoscedasticity tests."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs)
        results = analyzer.test_homoscedasticity()

        assert "tests" in results

    def test_autocorrelation_tests(self, sample_outputs):
        """Test autocorrelation tests."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs)
        results = analyzer.test_autocorrelation()

        assert "tests" in results

    def test_outlier_detection(self, sample_outputs):
        """Test outlier detection."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs)
        results = analyzer.detect_outliers()

        assert "tests" in results
        assert "z_score" in results["tests"]
        assert "iqr" in results["tests"]

    def test_get_recommendations(self, sample_outputs, sample_coefficients):
        """Test recommendations generation."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs, sample_coefficients)
        analyzer.run_all_tests()
        recommendations = analyzer.get_recommendations()

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0

    def test_to_dataframe(self, sample_outputs):
        """Test exporting results to DataFrame."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        analyzer = DiagnosticAnalyzer(sample_outputs)
        df = analyzer.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert "category" in df.columns
        assert "test" in df.columns

    def test_run_quick_diagnostics(self, sample_outputs, sample_coefficients):
        """Test quick diagnostics helper function."""
        from py_story.analysis.diagnostics import run_quick_diagnostics

        summary, recommendations = run_quick_diagnostics(sample_outputs, sample_coefficients)

        assert isinstance(summary, pd.DataFrame)
        assert isinstance(recommendations, list)


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_coefficients(self):
        """Test handling of empty coefficients."""
        from py_story.visualizations.coefficient_plots import plot_coefficient_forest

        empty_df = pd.DataFrame(columns=["term", "estimate", "std_error", "p_value"])

        # Should handle gracefully (may return empty figure or raise)
        try:
            fig = plot_coefficient_forest(empty_df)
            # If it returns, should be a valid figure
            assert fig is not None
        except (ValueError, IndexError):
            # Expected for empty data
            pass

    def test_missing_columns(self, sample_outputs):
        """Test handling of missing columns."""
        from py_story.visualizations.residual_plots import plot_residuals_vs_fitted

        # Remove required column
        incomplete_df = sample_outputs.drop(columns=["residuals"])

        # Should handle missing column gracefully
        try:
            fig = plot_residuals_vs_fitted(incomplete_df)
        except (KeyError, ValueError):
            # Expected behavior
            pass

    def test_single_observation(self):
        """Test handling of single observation."""
        from py_story.analysis.diagnostics import DiagnosticAnalyzer

        single_row = pd.DataFrame({"actuals": [100], "fitted": [98], "residuals": [2]})

        analyzer = DiagnosticAnalyzer(single_row)
        results = analyzer.run_all_tests()

        # Should not crash, but may have limited results
        assert results is not None
