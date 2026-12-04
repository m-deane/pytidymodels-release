"""
Tests for py_story visualization functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, MagicMock


class TestImportancePlots:
    """Test importance visualization functions."""

    @pytest.fixture
    def importance_df(self):
        """Sample importance DataFrame."""
        return pd.DataFrame(
            {
                "feature": ["temp", "promo", "lag_1", "day_of_week", "holiday"],
                "importance": [0.45, 0.30, 0.15, 0.07, 0.03],
                "rank": [1, 2, 3, 4, 5],
                "importance_category": ["critical", "moderate", "moderate", "minor", "minor"],
            }
        )

    @pytest.fixture
    def causal_classification(self):
        """Sample causal classification DataFrame."""
        return pd.DataFrame(
            {
                "feature": ["temp", "promo", "lag_1"],
                "causal_evidence": ["strong", "moderate", "none"],
                "causal_source": ["pcmci", "domain", "none"],
            }
        )

    def test_plot_importance_basic(self, importance_df):
        """Test basic importance plot."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_importance

        fig = plot_importance(importance_df)

        assert fig is not None
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0  # Has traces

    def test_plot_importance_with_causal(self, importance_df, causal_classification):
        """Test importance plot with causal indicators."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_importance

        fig = plot_importance(
            importance_df, show_causal=True, causal_classification=causal_classification
        )

        assert fig is not None
        # Should have causal markers in labels

    def test_plot_importance_top_n(self, importance_df):
        """Test limiting to top N features."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_importance

        fig = plot_importance(importance_df, top_n=3)

        assert fig is not None
        # Should only show top 3 features

    def test_plot_importance_comparison(self):
        """Test multi-model importance comparison."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_importance_comparison

        importance_dfs = {
            "model1": pd.DataFrame({"feature": ["a", "b", "c"], "importance": [0.5, 0.3, 0.2]}),
            "model2": pd.DataFrame({"feature": ["a", "b", "c"], "importance": [0.4, 0.4, 0.2]}),
        }

        fig = plot_importance_comparison(importance_dfs, top_n=3)

        assert fig is not None
        assert len(fig.data) == 2  # Two models


class TestRelationshipPlots:
    """Test relationship visualization functions."""

    @pytest.fixture
    def pdp_dfs(self):
        """Sample PDP DataFrames."""
        return {
            "temp": pd.DataFrame(
                {
                    "feature_value": np.linspace(0, 100, 50),
                    "effect": np.linspace(0, 100, 50) * 0.5,  # Linear
                    "relationship_type": ["linear"] * 50,
                }
            ),
            "promo": pd.DataFrame(
                {
                    "feature_value": [0, 1],
                    "effect": [0, 20],  # Threshold
                    "relationship_type": ["threshold"] * 2,
                }
            ),
        }

    def test_plot_relationships_basic(self, pdp_dfs):
        """Test basic relationship plot."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_relationships

        fig = plot_relationships(pdp_dfs)

        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_plot_single_relationship(self, pdp_dfs):
        """Test single feature relationship plot."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_single_relationship

        fig = plot_single_relationship(pdp_dfs["temp"], feature_name="temp")

        assert fig is not None

    def test_plot_ice(self):
        """Test ICE plot."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import plot_ice

        # Sample ICE data
        ice_df = pd.DataFrame(
            {
                "feature_value": np.tile(np.linspace(0, 10, 20), 5),
                "effect": np.random.randn(100),
                "sample_id": np.repeat(range(5), 20),
            }
        )

        fig = plot_ice(ice_df, feature_name="test_feat")

        assert fig is not None


class TestDashboard:
    """Test unified dashboard creation."""

    @pytest.fixture
    def dashboard_inputs(self):
        """Sample inputs for dashboard."""
        importance_df = pd.DataFrame(
            {
                "feature": ["a", "b", "c"],
                "importance": [0.5, 0.3, 0.2],
                "importance_category": ["critical", "moderate", "minor"],
            }
        )

        pdp_dfs = {
            "a": pd.DataFrame(
                {
                    "feature_value": np.linspace(0, 10, 20),
                    "effect": np.linspace(0, 10, 20),
                    "relationship_type": ["linear"] * 20,
                }
            ),
            "b": pd.DataFrame(
                {
                    "feature_value": np.linspace(0, 10, 20),
                    "effect": np.sin(np.linspace(0, 10, 20)),
                    "relationship_type": ["nonlinear"] * 20,
                }
            ),
        }

        stats_df = pd.DataFrame({"rmse": [2.5], "mae": [1.8], "rsq": [0.85], "n_obs": [1000]})

        causal_classification = pd.DataFrame(
            {"feature": ["a", "b"], "causal_evidence": ["strong", "moderate"]}
        )

        return importance_df, pdp_dfs, stats_df, causal_classification

    def test_create_dashboard_basic(self, dashboard_inputs):
        """Test basic dashboard creation."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import create_dashboard

        importance_df, pdp_dfs, stats_df, causal = dashboard_inputs

        fig = create_dashboard(
            importance_df=importance_df,
            pdp_dfs=pdp_dfs,
            stats_df=stats_df,
            causal_classification=causal,
        )

        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_create_dashboard_custom_size(self, dashboard_inputs):
        """Test dashboard with custom dimensions."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.visualizations import create_dashboard

        importance_df, pdp_dfs, stats_df, causal = dashboard_inputs

        fig = create_dashboard(
            importance_df=importance_df, pdp_dfs=pdp_dfs, stats_df=stats_df, height=1000, width=1600
        )

        assert fig.layout.height == 1000
        assert fig.layout.width == 1600


class TestModelStoryVisualizations:
    """Test visualization methods on ModelStory."""

    @pytest.fixture
    def mock_story(self):
        """Mock ModelStory with analysis results."""
        story = Mock()
        story._importance = pd.DataFrame(
            {
                "feature": ["a", "b", "c"],
                "importance": [0.5, 0.3, 0.2],
                "importance_category": ["critical", "moderate", "minor"],
            }
        )
        story._relationships = {
            "a": pd.DataFrame(
                {"feature_value": np.linspace(0, 10, 20), "effect": np.linspace(0, 10, 20)}
            )
        }
        story._causal_classification = pd.DataFrame(
            {"feature": ["a"], "causal_evidence": ["strong"]}
        )
        return story

    def test_plot_importance_wrapper(self, mock_story):
        """Test ModelStory.plot_importance() wrapper."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story import ModelStory

        # Would need actual ModelStory instance with fit
        # This is a placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")

    def test_plot_relationships_wrapper(self, mock_story):
        """Test ModelStory.plot_relationships() wrapper."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story import ModelStory

        # Would need actual ModelStory instance with fit
        # This is a placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")

    def test_create_dashboard_wrapper(self, mock_story):
        """Test ModelStory.create_dashboard() wrapper."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story import ModelStory

        # Would need actual ModelStory instance with fit
        # This is a placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")
