"""
Regression tests for py_story.analysis.causal_attribution.CausalAnalyzer.

Covers the zero-feature schema bug: classify_relationships([]) used to return
pd.DataFrame([]) -- 0 rows AND 0 columns -- instead of the documented
feature/causal_evidence/causal_source/causal_strength/description/recommendation
schema, which crashed any caller indexing by column name (e.g.
ModelStory.get_analysis_summary()).
"""

import pytest
import pandas as pd
import numpy as np
from py_parsnip import linear_reg
from py_story import ModelStory
from py_story.analysis.causal_attribution import CausalAnalyzer

EXPECTED_COLUMNS = [
    "feature",
    "causal_evidence",
    "causal_source",
    "causal_strength",
    "description",
    "recommendation",
]


@pytest.fixture
def sample_data():
    np.random.seed(0)
    n = 100
    df = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
        }
    )
    df["y"] = df["x1"] * 2 + np.random.randn(n) * 0.1
    return df


@pytest.fixture
def linear_fit(sample_data):
    return linear_reg().fit(sample_data, "y ~ x1 + x2")


class TestClassifyRelationshipsEmptyFeatures:
    """CausalAnalyzer.classify_relationships([]) must keep the documented schema."""

    def test_empty_features_returns_documented_columns(self, linear_fit):
        analyzer = CausalAnalyzer(linear_fit, "y")
        result = analyzer.classify_relationships([])

        assert isinstance(result, pd.DataFrame)
        assert result.shape == (0, len(EXPECTED_COLUMNS))
        assert result.columns.tolist() == EXPECTED_COLUMNS

        # Must not raise KeyError -- this is what crashed before the fix.
        assert result["causal_evidence"].tolist() == []

    def test_nonempty_features_still_works(self, linear_fit):
        analyzer = CausalAnalyzer(linear_fit, "y")
        result = analyzer.classify_relationships(["x1", "x2"])

        assert result.columns.tolist() == EXPECTED_COLUMNS
        assert result["feature"].tolist() == ["x1", "x2"]


class TestModelStoryZeroFeatureImportance:
    """End-to-end repro: analyze_importance(top_n=0) must not crash get_analysis_summary()."""

    def test_get_analysis_summary_with_zero_importance_features(self, linear_fit, sample_data):
        story = ModelStory(linear_fit, sample_data, target_col="y")
        story.analyze_importance(top_n=0)

        # Previously raised KeyError('causal_evidence') from
        # ModelStory.get_analysis_summary() -> classify_relationships([]).
        summary = story.get_analysis_summary()

        assert summary["causal_classification"].columns.tolist() == EXPECTED_COLUMNS
        assert summary["causal_features"] == []
        assert summary["top_features"] == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
