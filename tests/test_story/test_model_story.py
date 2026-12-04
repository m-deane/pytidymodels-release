"""
Tests for ModelStory class.
"""

import pytest
import pandas as pd
import numpy as np
from py_parsnip import linear_reg
from py_workflows import workflow
from py_recipes import recipe
from py_story import ModelStory


@pytest.fixture
def sample_data():
    """Create sample regression data."""
    np.random.seed(42)
    n = 200

    df = pd.DataFrame(
        {
            "temperature": 60 + 20 * np.random.randn(n),
            "promotion": np.random.choice([0, 1], n),
            "day_of_week": np.random.choice(["Mon", "Tue", "Wed", "Thu", "Fri"], n),
            "competitor_price": 10 + 2 * np.random.randn(n),
        }
    )

    # Sales depend on temperature and promotion
    df["sales"] = 50 + 1.5 * df["temperature"] + 10 * df["promotion"] + np.random.randn(n) * 5

    return df


@pytest.fixture
def linear_fit(sample_data):
    """Fit linear regression model."""
    spec = linear_reg()
    fit = spec.fit(sample_data, "sales ~ temperature + promotion + competitor_price")
    return fit


class TestModelStoryInit:
    """Tests for ModelStory initialization."""

    def test_init(self, linear_fit, sample_data):
        """Test initialization."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")

        assert story.fit is linear_fit
        assert story.data is sample_data
        assert story.target_col == "sales"
        assert story._importance is None
        assert story._relationships is None
        assert story._causal_classification is None

    def test_init_with_domain_knowledge(self, linear_fit, sample_data):
        """Test initialization with domain knowledge."""
        domain_knowledge = {"temperature": "Physical relationship with customer behavior"}

        story = ModelStory(
            linear_fit, sample_data, target_col="sales", domain_knowledge=domain_knowledge
        )

        assert story.domain_knowledge == domain_knowledge


class TestAnalysisMethods:
    """Tests for analysis methods."""

    def test_analyze_importance(self, linear_fit, sample_data):
        """Test importance analysis."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")
        importance = story.analyze_importance(method="coefficients", top_n=3)

        # Check structure
        assert isinstance(importance, pd.DataFrame)
        assert len(importance) == 3
        assert "feature" in importance.columns
        assert "importance" in importance.columns
        assert "rank" in importance.columns

        # Temperature should be most important
        assert "temperature" in importance["feature"].values

        # Results should be cached
        assert story._importance is not None

    def test_analyze_relationships(self, linear_fit, sample_data):
        """Test relationship analysis."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")
        pdps = story.analyze_relationships(features=["temperature", "promotion"], method="pdp")

        # Check structure
        assert isinstance(pdps, dict)
        assert "temperature" in pdps
        assert "promotion" in pdps

        # Check PDP DataFrame
        temp_pdp = pdps["temperature"]
        assert isinstance(temp_pdp, pd.DataFrame)
        assert "feature_value" in temp_pdp.columns
        assert "effect" in temp_pdp.columns

        # Results should be cached
        assert story._relationships is not None

    def test_distinguish_causal_predictive(self, linear_fit, sample_data):
        """Test causal vs predictive distinction."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")

        # First analyze importance
        story.analyze_importance(top_n=3)

        # Then classify
        classification = story.distinguish_causal_predictive()

        # Check structure
        assert isinstance(classification, pd.DataFrame)
        assert "feature" in classification.columns
        assert "causal_evidence" in classification.columns
        assert "causal_source" in classification.columns
        assert "recommendation" in classification.columns

        # Without causal graph, all should be 'none' evidence
        assert (classification["causal_evidence"] == "none").all()

        # Results should be cached
        assert story._causal_classification is not None


class TestNarrativeGeneration:
    """Tests for narrative generation."""

    def test_generate_executive_summary(self, linear_fit, sample_data):
        """Test executive summary generation."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")
        summary = story.generate_executive_summary(max_features=3)

        # Check output
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "EXECUTIVE SUMMARY" in summary
        assert "sales" in summary.lower()

        # Should mention key features
        assert "temperature" in summary.lower() or "promotion" in summary.lower()

    def test_generate_feature_stories(self, linear_fit, sample_data):
        """Test feature story generation."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")
        stories = story.generate_feature_stories(max_features=2)

        # Check structure
        assert isinstance(stories, dict)
        assert len(stories) <= 2

        # Each story should be a string
        for feature, feature_story in stories.items():
            assert isinstance(feature_story, str)
            assert len(feature_story) > 0
            assert feature in feature_story

    def test_get_analysis_summary(self, linear_fit, sample_data):
        """Test getting analysis summary."""
        story = ModelStory(linear_fit, sample_data, target_col="sales")
        summary = story.get_analysis_summary()

        # Check structure
        assert isinstance(summary, dict)
        assert "importance_df" in summary
        assert "causal_classification" in summary
        assert "relationships" in summary
        assert "top_features" in summary
        assert "causal_features" in summary

        # Check top features
        assert isinstance(summary["top_features"], list)
        assert len(summary["top_features"]) <= 5


class TestWorkflowIntegration:
    """Tests for workflow integration."""

    def test_with_workflow_fit(self, sample_data):
        """Test ModelStory with WorkflowFit."""
        rec = recipe().step_normalize()
        spec = linear_reg()
        wf = workflow().add_recipe(rec).add_model(spec)
        fit = wf.fit(sample_data)

        story = ModelStory(fit, sample_data, target_col="sales")

        # Should work with workflows
        importance = story.analyze_importance(method="coefficients", top_n=3)
        assert isinstance(importance, pd.DataFrame)
        assert len(importance) == 3

    def test_with_formula_workflow(self, sample_data):
        """Test with formula-based workflow."""
        spec = linear_reg()
        wf = workflow().add_formula("sales ~ temperature + promotion").add_model(spec)
        fit = wf.fit(sample_data)

        story = ModelStory(fit, sample_data, target_col="sales")

        importance = story.analyze_importance(method="coefficients")
        assert isinstance(importance, pd.DataFrame)
        assert "temperature" in importance["feature"].values


class TestDomainKnowledge:
    """Tests for domain knowledge integration."""

    def test_domain_knowledge_in_classification(self, linear_fit, sample_data):
        """Test domain knowledge affects causal classification."""
        domain_knowledge = {"temperature": "Known physical relationship with behavior"}

        story = ModelStory(
            linear_fit, sample_data, target_col="sales", domain_knowledge=domain_knowledge
        )

        story.analyze_importance(top_n=3)
        classification = story.distinguish_causal_predictive()

        # Temperature should have moderate evidence due to domain knowledge
        temp_class = classification[classification["feature"] == "temperature"]
        if len(temp_class) > 0:
            assert temp_class.iloc[0]["causal_evidence"] == "moderate"
            assert temp_class.iloc[0]["causal_source"] == "domain"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
