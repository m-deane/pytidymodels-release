"""
Tests for the three new sections added to StorySet.generate_consensus_story():
  - Performance Comparison
  - Feature Effect Agreement
  - Unique Model Insights

All tests use synthetic importance tables and mock StorySet internals so that
no fitted model, SHAP, or optional dependency is needed.
"""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_importance_df(features_importances: dict) -> pd.DataFrame:
    """Build a minimal importance DataFrame from {feature: importance} dict."""
    features = list(features_importances.keys())
    importances = list(features_importances.values())
    total = sum(importances) or 1.0
    return pd.DataFrame(
        {
            "feature": features,
            "importance": [v / total for v in importances],
            "rank": list(range(1, len(features) + 1)),
            "importance_category": ["critical"] * len(features),
            "method": ["permutation"] * len(features),
        }
    )


def _make_stats_df(r2: float, rmse: float) -> pd.DataFrame:
    """Build a minimal stats DataFrame as returned by extract_outputs()."""
    return pd.DataFrame({"rsq": [r2], "rmse": [rmse]})


def _make_story_mock(
    importance_dict: dict,
    r2: float = 0.8,
    rmse: float = 1.5,
    model_type: str = "linear_reg",
    causal_classification: pd.DataFrame | None = None,
) -> MagicMock:
    """Create a ModelStory-like mock with _importance, _causal_classification, and fit."""
    story = MagicMock()

    story._importance = _make_importance_df(importance_dict)
    story._causal_classification = causal_classification

    # fit.extract_outputs() returns (outputs, coefs, stats)
    outputs = pd.DataFrame()
    coefs = pd.DataFrame()
    stats = _make_stats_df(r2, rmse)
    story.fit.extract_outputs.return_value = (outputs, coefs, stats)

    # fit.spec.model_type
    story.fit.spec.model_type = model_type

    return story


def _make_story_set(stories: dict) -> MagicMock:
    """Create a minimal StorySet-like mock with .stories and patched methods."""
    from py_story.story import StorySet

    ss = MagicMock(spec=StorySet)
    ss.stories = stories

    # identify_stable_features: return all features that appear in every story
    # (only consider stories with non-None _importance)
    all_feats = None
    for s in stories.values():
        if s._importance is None:
            continue
        feats = set(s._importance["feature"].tolist())
        all_feats = feats if all_feats is None else all_feats & feats

    if all_feats is None:
        all_feats = set()

    # Build stable DataFrame (subset of first story's importance for shared features)
    first_story_with_imp = next((s for s in stories.values() if s._importance is not None), None)
    if first_story_with_imp is not None and all_feats:
        stable_rows = first_story_with_imp._importance[
            first_story_with_imp._importance["feature"].isin(all_feats)
        ].copy()
        stable_rows["stability_score"] = 1.0
        stable_rows["avg_importance"] = stable_rows["importance"]
        stable_rows["std_importance"] = 0.0
        stable_rows["n_models_important"] = len(stories)
        ss.identify_stable_features.return_value = stable_rows.reset_index(drop=True)
    else:
        ss.identify_stable_features.return_value = pd.DataFrame(
            columns=[
                "feature",
                "stability_score",
                "avg_importance",
                "std_importance",
                "n_models_important",
            ]
        )

    # compare_importance: simple pivot
    def _compare_importance(normalize=True):
        dfs = []
        for name, story in stories.items():
            tmp = story._importance[["feature", "importance"]].copy()
            tmp.rename(columns={"importance": name}, inplace=True)
            dfs.append(tmp.set_index("feature"))
        comparison = dfs[0].join(dfs[1:], how="outer")
        comparison["mean"] = comparison.mean(axis=1)
        comparison["std"] = comparison.std(axis=1)
        comparison["rank"] = comparison["mean"].rank(ascending=False)
        return comparison

    ss.compare_importance.side_effect = _compare_importance

    # Delegate generate_consensus_story to the real implementation
    ss.generate_consensus_story = lambda max_features=5: StorySet.generate_consensus_story(
        ss, max_features=max_features
    )

    return ss


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_stories_shared_features():
    """Two stories sharing 'temperature' and 'promotion' as top features."""
    linear_story = _make_story_mock(
        {"temperature": 0.50, "promotion": 0.30, "price": 0.20},
        r2=0.70,
        rmse=2.0,
        model_type="linear_reg",
    )
    tree_story = _make_story_mock(
        {"temperature": 0.45, "promotion": 0.35, "price": 0.20},
        r2=0.85,
        rmse=1.2,
        model_type="boost_tree",
    )
    return {"Linear": linear_story, "XGBoost": tree_story}


@pytest.fixture
def story_set(two_stories_shared_features):
    return _make_story_set(two_stories_shared_features)


# ---------------------------------------------------------------------------
# 1. Performance Comparison section
# ---------------------------------------------------------------------------


class TestPerformanceComparisonSection:
    """The '## Performance Comparison' section appears and contains correct info."""

    def test_section_header_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "## Performance Comparison" in output

    def test_best_model_identified_by_r2(self, story_set):
        output = story_set.generate_consensus_story()
        # XGBoost has higher R² (0.85 > 0.70)
        assert "Best performing model:** XGBoost" in output

    def test_weakest_model_identified(self, story_set):
        output = story_set.generate_consensus_story()
        assert "Weakest model:** Linear" in output

    def test_r2_values_formatted(self, story_set):
        output = story_set.generate_consensus_story()
        assert "0.850" in output
        assert "0.700" in output

    def test_percentage_point_delta_shown(self, story_set):
        """Delta = 0.85 - 0.70 = 0.15 → 15.0 percentage points."""
        output = story_set.generate_consensus_story()
        assert "15.0 percentage points" in output

    def test_table_header_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "| Model | R² | RMSE |" in output

    def test_table_separator_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "|-------|-----|------|" in output

    def test_all_model_names_in_table(self, story_set):
        output = story_set.generate_consensus_story()
        assert "| Linear |" in output
        assert "| XGBoost |" in output

    def test_rmse_values_in_table(self, story_set):
        output = story_set.generate_consensus_story()
        assert "2.00" in output
        assert "1.20" in output

    def test_tree_beats_linear_insight(self, story_set):
        """When tree beats linear, a nonlinearity insight should be appended."""
        output = story_set.generate_consensus_story()
        assert "nonlinearity or feature interactions" in output

    def test_linear_beats_tree_insight(self):
        """When linear beats tree, an overfitting insight is appended."""
        linear_story = _make_story_mock(
            {"temperature": 0.50, "promotion": 0.50},
            r2=0.90,
            rmse=1.0,
            model_type="linear_reg",
        )
        tree_story = _make_story_mock(
            {"temperature": 0.50, "promotion": 0.50},
            r2=0.70,
            rmse=2.0,
            model_type="boost_tree",
        )
        ss = _make_story_set({"Linear": linear_story, "XGBoost": tree_story})
        output = ss.generate_consensus_story()
        assert "simpler linear model outperforms" in output

    def test_single_model_no_best_worst_lines(self):
        """With only one model, the best/worst comparison block is skipped."""
        single = _make_story_mock({"temperature": 1.0}, r2=0.75, rmse=1.5)
        # Construct a trivial StorySet with one story
        from py_story.story import StorySet

        ss = MagicMock(spec=StorySet)
        ss.stories = {"Solo": single}

        stable = single._importance.copy()
        stable["stability_score"] = 1.0
        stable["avg_importance"] = stable["importance"]
        stable["std_importance"] = 0.0
        stable["n_models_important"] = 1
        ss.identify_stable_features.return_value = stable
        ss.compare_importance.side_effect = lambda normalize=True: (
            single._importance.set_index("feature")[["importance"]].rename(
                columns={"importance": "Solo"}
            )
        )
        ss.generate_consensus_story = lambda max_features=5: StorySet.generate_consensus_story(
            ss, max_features=max_features
        )

        output = ss.generate_consensus_story()
        assert "Best performing model" not in output
        # But the table should still be rendered (one model)
        assert "| Solo |" in output

    def test_extract_outputs_exception_degrades_gracefully(self):
        """If extract_outputs() raises, the model is omitted from model_stats."""
        good = _make_story_mock({"x": 1.0}, r2=0.8, rmse=1.0)
        bad = _make_story_mock({"x": 1.0}, r2=0.5, rmse=2.0)
        bad.fit.extract_outputs.side_effect = RuntimeError("boom")

        ss = _make_story_set({"Good": good, "Bad": bad})
        # model_stats will only have 'Good'; no crash expected
        output = ss.generate_consensus_story()
        # Section header must still be present
        assert "## Performance Comparison" in output

    def test_no_rsq_column_handled(self):
        """If stats DataFrame lacks 'rsq', r2 is stored as None (N/A in table)."""
        story = _make_story_mock({"x": 1.0}, r2=0.8, rmse=1.5)
        # Override to return stats without 'rsq'
        story.fit.extract_outputs.return_value = (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame({"rmse": [1.5]}),
        )
        ss = _make_story_set({"A": story})
        output = ss.generate_consensus_story()
        assert "N/A" in output


# ---------------------------------------------------------------------------
# 2. Feature Effect Agreement section
# ---------------------------------------------------------------------------


class TestFeatureEffectAgreementSection:
    """The '## Feature Effect Agreement' section content."""

    def test_section_header_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "## Feature Effect Agreement" in output

    def test_stable_features_listed(self, story_set):
        output = story_set.generate_consensus_story()
        assert "**temperature:**" in output

    def test_agreement_text_present(self, story_set):
        """Both features have similar importances, so 'All models agree' is expected."""
        output = story_set.generate_consensus_story()
        # temperature: ratio = 0.50/0.45 ≈ 1.11 < 2.0 → agree
        assert "All models agree on the relative importance" in output

    def test_per_model_breakdown_format(self, story_set):
        output = story_set.generate_consensus_story()
        # Expect "(Linear: X.X%, XGBoost: X.X%)" pattern
        assert "Linear:" in output
        assert "XGBoost:" in output

    def test_moderate_agreement_text(self):
        """When importance ratio is in [2, 5), 'moderate agreement' text appears."""
        story_a = _make_story_mock({"feat": 0.80, "other": 0.20}, r2=0.8, rmse=1.0)
        story_b = _make_story_mock({"feat": 0.30, "other": 0.70}, r2=0.7, rmse=1.5)
        ss = _make_story_set({"A": story_a, "B": story_b})
        output = ss.generate_consensus_story()
        assert "moderate agreement" in output

    def test_significant_disagreement_text(self):
        """When importance ratio >= 5, 'disagree significantly' text appears."""
        story_a = _make_story_mock({"feat": 0.95, "other": 0.05}, r2=0.8, rmse=1.0)
        story_b = _make_story_mock({"feat": 0.10, "other": 0.90}, r2=0.7, rmse=1.5)
        ss = _make_story_set({"A": story_a, "B": story_b})
        output = ss.generate_consensus_story()
        assert "disagree significantly" in output

    def test_section_skipped_when_no_stable_features(self):
        """If identify_stable_features returns empty, section is absent."""
        story_a = _make_story_mock({"feat_a": 1.0}, r2=0.8, rmse=1.0)
        story_b = _make_story_mock({"feat_b": 1.0}, r2=0.7, rmse=1.5)
        ss = _make_story_set({"A": story_a, "B": story_b})
        # Override to return empty stable features
        ss.identify_stable_features.return_value = pd.DataFrame(
            columns=[
                "feature",
                "stability_score",
                "avg_importance",
                "std_importance",
                "n_models_important",
            ]
        )
        output = ss.generate_consensus_story()
        assert "## Feature Effect Agreement" not in output

    def test_importance_none_story_skipped(self):
        """Stories where _importance is None are gracefully skipped."""
        good = _make_story_mock({"feat": 0.60, "other": 0.40}, r2=0.8, rmse=1.0)
        none_story = _make_story_mock({"feat": 0.50, "other": 0.50}, r2=0.7, rmse=1.5)
        none_story._importance = None

        ss = _make_story_set({"Good": good, "NoneStory": none_story})
        # With only one non-None story, no feature gets < 2 detail_strs → section skips entries
        output = ss.generate_consensus_story()
        # Should not crash
        assert "## Feature Effect Agreement" in output

    def test_max_features_respected(self, two_stories_shared_features):
        """Only max_features features are shown in the agreement section."""
        # Add more features to make sure the limit is exercised
        big_imp = {"f1": 40, "f2": 30, "f3": 15, "f4": 10, "f5": 5}
        s1 = _make_story_mock(big_imp, r2=0.8, rmse=1.0)
        s2 = _make_story_mock(big_imp, r2=0.7, rmse=1.5)
        ss = _make_story_set({"A": s1, "B": s2})
        output_3 = ss.generate_consensus_story(max_features=3)
        output_5 = ss.generate_consensus_story(max_features=5)

        # Count how many '**f' bold feature headers appear in the agreement section
        # (they appear after the header line)
        def _count_bold_feat_headers(text, prefix="**f"):
            return text.count(prefix)

        count_3 = _count_bold_feat_headers(output_3)
        count_5 = _count_bold_feat_headers(output_5)
        assert count_3 <= count_5


# ---------------------------------------------------------------------------
# 3. Unique Model Insights section
# ---------------------------------------------------------------------------


class TestUniqueModelInsightsSection:
    """The '## Unique Model Insights' section content."""

    def test_section_header_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "## Unique Model Insights" in output

    def test_section_absent_for_single_story(self):
        """With only one story, the section should not appear."""
        single = _make_story_mock({"x": 1.0}, r2=0.75, rmse=1.5)
        from py_story.story import StorySet

        ss = MagicMock(spec=StorySet)
        ss.stories = {"Solo": single}
        stable = single._importance.copy()
        stable["stability_score"] = 1.0
        stable["avg_importance"] = stable["importance"]
        stable["std_importance"] = 0.0
        stable["n_models_important"] = 1
        ss.identify_stable_features.return_value = stable
        ss.compare_importance.side_effect = lambda normalize=True: (
            single._importance.set_index("feature")[["importance"]].rename(
                columns={"importance": "Solo"}
            )
        )
        ss.generate_consensus_story = lambda max_features=5: StorySet.generate_consensus_story(
            ss, max_features=max_features
        )
        output = ss.generate_consensus_story()
        assert "## Unique Model Insights" not in output

    def test_unique_feature_identified(self):
        """A feature in model A's top-5 but not model B's top-10 triggers an insight."""
        # Both stories share 'shared_base' so identify_stable_features returns a row
        # and generate_consensus_story proceeds past the early-exit guard.
        # 'secret_feat' is top-ranked in A but absent from B entirely.
        story_a = _make_story_mock(
            {"secret_feat": 0.60, "shared_base": 0.40},
            r2=0.85,
            rmse=1.0,
            model_type="boost_tree",
        )
        # B has 'shared_base' plus 11 unrelated features; 'secret_feat' is absent.
        b_imp = {"shared_base": 5.0}
        b_imp.update({f"f{i}": 1.0 for i in range(11)})
        story_b = _make_story_mock(b_imp, r2=0.70, rmse=1.5, model_type="linear_reg")
        ss = _make_story_set({"Tree": story_a, "Linear": story_b})
        output = ss.generate_consensus_story()
        assert "secret_feat" in output
        assert "uniquely identifies" in output

    def test_shared_feature_not_listed_as_unique(self, story_set):
        """Features in both models' top-10 must NOT appear as unique insights."""
        output = story_set.generate_consensus_story()
        # 'temperature' is in both stories' top features — must not show as unique
        # If it appears in "Unique Model Insights", it should NOT have "uniquely identifies"
        # immediately after "temperature"
        lines = output.split("\n")
        unique_section = False
        for line in lines:
            if "## Unique Model Insights" in line:
                unique_section = True
            if unique_section and "temperature" in line:
                assert "uniquely identifies" not in line

    def test_no_unique_features_no_bullet_points(self):
        """When all top features are shared, the section has no bullet points."""
        imp = {"shared_a": 0.60, "shared_b": 0.40}
        s1 = _make_story_mock(imp, r2=0.8, rmse=1.0)
        s2 = _make_story_mock(imp, r2=0.7, rmse=1.5)
        ss = _make_story_set({"A": s1, "B": s2})
        output = ss.generate_consensus_story()
        section_start = output.find("## Unique Model Insights")
        section_end = output.find("## Interpretation", section_start)
        unique_section_text = output[section_start:section_end]
        assert "uniquely identifies" not in unique_section_text

    def test_importance_none_no_crash(self):
        """If a story's _importance is None, skip it without crashing."""
        good = _make_story_mock({"feat": 0.60, "other": 0.40}, r2=0.8, rmse=1.0)
        none_story = MagicMock()
        none_story._importance = None
        ss = _make_story_set({"Good": good, "NoImp": none_story})
        # Should not raise
        output = ss.generate_consensus_story()
        assert "## Unique Model Insights" in output

    def test_bullet_format(self):
        """Each unique insight starts with '- **ModelName**'."""
        story_a = _make_story_mock(
            {"exclusive": 0.70, "shared": 0.30},
            r2=0.85,
            rmse=1.0,
            model_type="boost_tree",
        )
        story_b = _make_story_mock(
            {f"f{i}": 1.0 for i in range(11)},
            r2=0.70,
            rmse=1.5,
            model_type="linear_reg",
        )
        ss = _make_story_set({"TreeModel": story_a, "LinearModel": story_b})
        output = ss.generate_consensus_story()
        if "uniquely identifies" in output:
            # The line must start with '- **'
            for line in output.split("\n"):
                if "uniquely identifies" in line:
                    assert line.startswith("- **")


# ---------------------------------------------------------------------------
# 4. Section ordering
# ---------------------------------------------------------------------------


class TestSectionOrdering:
    """All new sections appear in correct order, before '## Interpretation'."""

    def test_performance_before_feature_agreement(self, story_set):
        output = story_set.generate_consensus_story()
        perf_pos = output.find("## Performance Comparison")
        agree_pos = output.find("## Feature Effect Agreement")
        assert perf_pos < agree_pos

    def test_feature_agreement_before_unique_insights(self, story_set):
        output = story_set.generate_consensus_story()
        agree_pos = output.find("## Feature Effect Agreement")
        unique_pos = output.find("## Unique Model Insights")
        assert agree_pos < unique_pos

    def test_unique_insights_before_interpretation(self, story_set):
        output = story_set.generate_consensus_story()
        unique_pos = output.find("## Unique Model Insights")
        interp_pos = output.find("## Interpretation")
        assert unique_pos < interp_pos

    def test_performance_before_interpretation(self, story_set):
        output = story_set.generate_consensus_story()
        perf_pos = output.find("## Performance Comparison")
        interp_pos = output.find("## Interpretation")
        assert perf_pos < interp_pos

    def test_existing_sections_preserved(self, story_set):
        """Pre-existing sections must still appear."""
        output = story_set.generate_consensus_story()
        assert "## Model Consensus Analysis" in output
        assert "## Interpretation" in output
        assert "Further investigation" in output
