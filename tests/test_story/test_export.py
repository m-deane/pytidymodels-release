"""
Tests for py_story export functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, MagicMock, patch
import tempfile
import os


class TestHTMLReportGeneration:
    """Test HTML report generation."""

    @pytest.fixture
    def mock_story(self):
        """Mock ModelStory with complete analysis."""
        story = Mock()
        story.target_col = "sales"

        # Mock importance
        story._importance = pd.DataFrame(
            {
                "feature": ["temp", "promo", "lag_1"],
                "importance": [0.5, 0.3, 0.2],
                "rank": [1, 2, 3],
                "importance_category": ["critical", "moderate", "moderate"],
            }
        )
        story.analyze_importance.return_value = story._importance

        # Mock relationships
        story._relationships = {
            "temp": pd.DataFrame(
                {"feature_value": np.linspace(0, 100, 50), "effect": np.linspace(0, 50, 50)}
            ),
            "promo": pd.DataFrame({"feature_value": [0, 1], "effect": [0, 20]}),
        }
        story.analyze_relationships.return_value = story._relationships

        # Mock causal classification
        story._causal_classification = pd.DataFrame(
            {
                "feature": ["temp", "promo", "lag_1"],
                "causal_evidence": ["strong", "moderate", "none"],
                "causal_source": ["pcmci", "domain", "none"],
                "recommendation": ["Causal lever", "Likely causal", "Predictive only"],
            }
        )
        story.distinguish_causal_predictive.return_value = story._causal_classification

        # Mock narratives
        story.generate_executive_summary.return_value = "This is a test summary."
        story.generate_feature_stories.return_value = {
            "temp": "Temperature is the most important feature.",
            "promo": "Promotion has a strong effect.",
        }

        # Mock visualizations
        try:
            import plotly.graph_objects as go

            mock_fig = go.Figure()
            story.plot_importance.return_value = mock_fig
            story.plot_relationships.return_value = mock_fig
            story.create_dashboard.return_value = mock_fig
        except ImportError:
            pass

        return story

    def test_generate_html_report_basic(self, mock_story):
        """Test basic HTML report generation."""
        from py_story.export import generate_html_report

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_report.html")

            result = generate_html_report(story=mock_story, output_path=output_path)

            # Check file was created
            assert os.path.exists(output_path)
            assert result == output_path

            # Check HTML content
            with open(output_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            assert "<!DOCTYPE html>" in html_content
            assert "Model Story Report" in html_content
            assert mock_story.target_col in html_content

    def test_generate_html_report_custom_title(self, mock_story):
        """Test HTML report with custom title."""
        from py_story.export import generate_html_report

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_report.html")

            result = generate_html_report(
                story=mock_story, output_path=output_path, title="Custom Report Title"
            )

            with open(output_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            assert "Custom Report Title" in html_content

    def test_generate_html_report_with_code(self, mock_story):
        """Test HTML report with code examples."""
        from py_story.export import generate_html_report

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_report.html")

            result = generate_html_report(
                story=mock_story, output_path=output_path, include_code=True
            )

            with open(output_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            # Should include code examples
            assert "from py_story import ModelStory" in html_content or "Code" in html_content

    def test_html_report_sections(self, mock_story):
        """Test that all required sections are in HTML report."""
        from py_story.export import generate_html_report

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_report.html")

            generate_html_report(story=mock_story, output_path=output_path)

            with open(output_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            # Check for key sections
            assert "Executive Summary" in html_content
            assert "Feature Importance" in html_content
            assert "Causal Analysis" in html_content
            assert "Feature Stories" in html_content
            assert "Recommendations" in html_content

    def test_html_report_plotly_integration(self, mock_story):
        """Test that Plotly charts are embedded in HTML."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("Plotly not installed")

        from py_story.export import generate_html_report

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test_report.html")

            generate_html_report(story=mock_story, output_path=output_path)

            with open(output_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            # Check for Plotly divs
            assert "plotly" in html_content.lower() or "chart" in html_content.lower()


class TestModelStoryExportMethod:
    """Test ModelStory.export_report() wrapper method."""

    @pytest.fixture
    def mock_story(self):
        """Mock ModelStory."""
        story = Mock()
        story.target_col = "sales"
        story._importance = pd.DataFrame({"feature": ["a"], "importance": [0.5]})
        return story

    def test_export_report_wrapper(self, mock_story):
        """Test ModelStory.export_report() wrapper."""
        from py_story import ModelStory

        # Would need actual ModelStory instance with fit
        # This is a placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")

    def test_export_report_default_path(self, mock_story):
        """Test export with default output path."""
        # Placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")

    def test_export_report_custom_params(self, mock_story):
        """Test export with custom parameters."""
        # Placeholder for integration testing
        pytest.skip("placeholder - not yet implemented")


class TestHTMLHelperFunctions:
    """Test HTML generation helper functions."""

    def test_create_importance_table(self):
        """Test importance table HTML generation."""
        from py_story.export.html_report import _create_importance_table

        importance_df = pd.DataFrame(
            {
                "feature": ["a", "b"],
                "importance": [0.5, 0.3],
                "importance_category": ["critical", "moderate"],
            }
        )

        html = _create_importance_table(importance_df)

        assert "<table" in html
        assert "a" in html
        assert "b" in html

    def test_create_causal_table(self):
        """Test causal classification table HTML generation."""
        from py_story.export.html_report import _create_causal_table

        causal_df = pd.DataFrame(
            {
                "feature": ["a", "b"],
                "causal_evidence": ["strong", "moderate"],
                "causal_source": ["pcmci", "domain"],
            }
        )

        html = _create_causal_table(causal_df)

        assert "<table" in html
        assert "strong" in html.lower()
        assert "moderate" in html.lower()

    def test_create_feature_stories_html(self):
        """Test feature stories HTML generation."""
        from py_story.export.html_report import _create_feature_stories_html

        stories = {"feature_a": "Story about feature A", "feature_b": "Story about feature B"}

        html = _create_feature_stories_html(stories)

        assert "feature_a" in html
        assert "Story about feature A" in html

    def test_create_recommendations_html(self):
        """Test recommendations HTML generation."""
        from py_story.export.html_report import _create_recommendations_html

        causal_df = pd.DataFrame(
            {"feature": ["a"], "causal_evidence": ["strong"], "recommendation": ["This is causal"]}
        )

        html = _create_recommendations_html(causal_df)

        assert "Recommendation" in html or "recommendation" in html
        assert "This is causal" in html


class TestHTMLTemplate:
    """Test HTML template structure."""

    def test_html_template_exists(self):
        """Test that HTML template constant exists."""
        from py_story.export.html_report import HTML_TEMPLATE

        assert HTML_TEMPLATE is not None
        assert isinstance(HTML_TEMPLATE, str)
        assert "<!DOCTYPE html>" in HTML_TEMPLATE

    def test_html_template_placeholders(self):
        """Test that template has all required placeholders."""
        from py_story.export.html_report import HTML_TEMPLATE

        # Check for key placeholders
        assert "{title}" in HTML_TEMPLATE or "Model Story" in HTML_TEMPLATE
        assert "executive_summary" in HTML_TEMPLATE or "{executive_summary}" in HTML_TEMPLATE

    def test_html_template_css(self):
        """Test that template includes CSS styling."""
        from py_story.export.html_report import HTML_TEMPLATE

        assert "<style>" in HTML_TEMPLATE or "css" in HTML_TEMPLATE.lower()
