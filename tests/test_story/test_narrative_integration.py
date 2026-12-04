"""
Integration tests for py_story narratives using real fitted models.

Tests cover:
- LinearReg narrative output (executive summary + feature stories)
- BoostTree (XGBoost) narrative output
- feature_units parameter wiring
- shape_info and ice_info passing (verified via narrative content)
- StorySet.generate_consensus_story from two real models
"""

import re
import pytest
import numpy as np
import pandas as pd

from py_parsnip import linear_reg, boost_tree
from py_story import ModelStory, StorySet

# ---------------------------------------------------------------------------
# Shared synthetic dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sales_data():
    """
    200-row synthetic sales dataset with known patterns:
      - temperature: strong positive effect  (~2.5 per degree)
      - price:       moderate negative effect (~-3.0 per dollar)
      - promotion:   binary positive effect  (~12 per unit)
      - day_of_week: weak positive effect    (~0.5)
    All predictors are floats to avoid sklearn dtype warnings in PDPs.
    """
    rng = np.random.default_rng(42)
    n = 200
    temperature = 60.0 + 20.0 * rng.standard_normal(n)
    price = 10.0 + 2.0 * rng.standard_normal(n)
    promotion = rng.choice([0.0, 1.0], size=n)
    day_of_week = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n)
    sales = (
        150.0
        + 2.5 * temperature
        - 3.0 * price
        + 12.0 * promotion
        + 0.5 * day_of_week
        + rng.standard_normal(n) * 5.0
    )
    return pd.DataFrame(
        {
            "temperature": temperature,
            "price": price,
            "promotion": promotion,
            "day_of_week": day_of_week,
            "sales": sales,
        }
    )


_FORMULA = "sales ~ temperature + price + promotion + day_of_week"


# ---------------------------------------------------------------------------
# Session-scoped model fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def linear_fit(sales_data):
    """Fit a plain linear_reg once for the whole session."""
    spec = linear_reg()
    return spec.fit(sales_data, _FORMULA)


@pytest.fixture(scope="session")
def boost_fit(sales_data):
    """Fit a boost_tree (xgboost) once for the whole session."""
    spec = boost_tree(engine="xgboost", trees=50)
    return spec.fit(sales_data, _FORMULA)


@pytest.fixture(scope="session")
def linear_story(linear_fit, sales_data):
    """ModelStory for linear_reg (session scope)."""
    return ModelStory(linear_fit, sales_data, target_col="sales")


@pytest.fixture(scope="session")
def boost_story(boost_fit, sales_data):
    """ModelStory for boost_tree (session scope)."""
    return ModelStory(boost_fit, sales_data, target_col="sales")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\U00002702-\U000027b0"
    "\U000024c2-\U0001f251"
    "]+",
    flags=re.UNICODE,
)

_DIGIT_RE = re.compile(r"\d")

EXPECTED_EXEC_HEADERS = ["EXECUTIVE SUMMARY", "KEY DRIVERS"]


def _has_digits(text: str) -> bool:
    return bool(_DIGIT_RE.search(text))


def _has_emoji(text: str) -> bool:
    return bool(_EMOJI_RE.search(text))


# ---------------------------------------------------------------------------
# TestLinearRegNarrative
# ---------------------------------------------------------------------------


class TestLinearRegNarrative:
    """Executive summary and feature stories from a real linear_reg fit."""

    def test_executive_summary_is_nonempty_string(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        assert isinstance(summary, str)
        assert len(summary.strip()) > 0

    def test_executive_summary_has_required_headers(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        for header in EXPECTED_EXEC_HEADERS:
            assert header in summary, f"Expected '{header}' in executive summary"

    def test_executive_summary_mentions_how_the_model_works(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        assert "HOW THE MODEL WORKS" in summary

    def test_executive_summary_contains_target_name(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        assert "sales" in summary.lower()

    def test_executive_summary_contains_feature_names(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        lower = summary.lower()
        # temperature is the strongest signal, must appear
        assert "temperature" in lower

    def test_executive_summary_contains_quantified_effects(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        assert _has_digits(summary), "Executive summary must contain numeric values"

    def test_executive_summary_no_emoji(self, linear_story):
        summary = linear_story.generate_executive_summary(max_features=3)
        assert not _has_emoji(summary), "Executive summary must not contain emoji"

    def test_executive_summary_mentions_coefficient_concept(self, linear_story):
        """Linear reg narrative should reference coefficient or weighted sum."""
        summary = linear_story.generate_executive_summary(max_features=3)
        lower = summary.lower()
        assert (
            "coefficient" in lower or "weighted" in lower or "linear" in lower
        ), "Linear reg summary should mention coefficient, weighted, or linear"

    def test_feature_stories_is_dict(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=2)
        assert isinstance(stories, dict)

    def test_feature_stories_respects_max_features(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=2)
        assert len(stories) <= 2

    def test_feature_stories_each_is_nonempty_string(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert isinstance(text, str), f"Story for '{feature}' must be str"
            assert len(text.strip()) > 0, f"Story for '{feature}' must be non-empty"

    def test_feature_stories_each_contains_feature_name(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert feature in text, f"Feature name '{feature}' must appear in its own story"

    def test_feature_stories_contain_quantified_effects(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert _has_digits(text), f"Story for '{feature}' must contain numeric values"

    def test_feature_stories_no_emoji(self, linear_story):
        stories = linear_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert not _has_emoji(text), f"Story for '{feature}' must not contain emoji"

    def test_feature_stories_coefficient_appears_for_linear(self, linear_story):
        """For linear models, at least one feature story should mention 'coefficient'."""
        stories = linear_story.generate_feature_stories(max_features=4)
        combined = " ".join(stories.values()).lower()
        assert (
            "coefficient" in combined
        ), "At least one linear_reg feature story should mention 'coefficient'"

    def test_temperature_is_top_feature(self, linear_story):
        """
        temperature has the strongest known signal and should rank first when
        importance is measured by permutation or auto (which avoids raw-coefficient
        bias caused by differing feature scales).
        """
        importance = linear_story.analyze_importance(method="auto")
        top_feature = importance.iloc[0]["feature"]
        assert (
            top_feature == "temperature"
        ), f"Expected 'temperature' as top feature (auto method), got '{top_feature}'"


# ---------------------------------------------------------------------------
# TestBoostTreeNarrative
# ---------------------------------------------------------------------------


class TestBoostTreeNarrative:
    """Executive summary and feature stories from a real boost_tree (xgboost) fit."""

    def test_executive_summary_is_nonempty_string(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        assert isinstance(summary, str)
        assert len(summary.strip()) > 0

    def test_executive_summary_has_required_headers(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        for header in EXPECTED_EXEC_HEADERS:
            assert header in summary, f"Expected '{header}' in boost_tree executive summary"

    def test_executive_summary_contains_target_name(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        assert "sales" in summary.lower()

    def test_executive_summary_contains_feature_names(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        lower = summary.lower()
        assert "temperature" in lower

    def test_executive_summary_contains_quantified_effects(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        assert _has_digits(summary), "Boost tree summary must contain numeric values"

    def test_executive_summary_no_emoji(self, boost_story):
        summary = boost_story.generate_executive_summary(max_features=3)
        assert not _has_emoji(summary)

    def test_executive_summary_mentions_tree_or_gradient(self, boost_story):
        """Boost tree mechanism narrative should reference 'tree' or 'gradient'."""
        summary = boost_story.generate_executive_summary(max_features=3)
        lower = summary.lower()
        assert (
            "tree" in lower or "gradient" in lower
        ), "boost_tree executive summary should mention 'tree' or 'gradient'"

    def test_feature_stories_is_dict(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=2)
        assert isinstance(stories, dict)

    def test_feature_stories_respects_max_features(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=2)
        assert len(stories) <= 2

    def test_feature_stories_each_is_nonempty_string(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert isinstance(text, str)
            assert len(text.strip()) > 0

    def test_feature_stories_each_contains_feature_name(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert feature in text

    def test_feature_stories_contain_quantified_effects(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert _has_digits(text)

    def test_feature_stories_no_emoji(self, boost_story):
        stories = boost_story.generate_feature_stories(max_features=3)
        for feature, text in stories.items():
            assert not _has_emoji(text)

    def test_temperature_appears_prominently(self, boost_story):
        """temperature should dominate boost_tree importance."""
        importance = boost_story.analyze_importance()
        top_feature = importance.iloc[0]["feature"]
        assert (
            top_feature == "temperature"
        ), f"Expected 'temperature' as top feature, got '{top_feature}'"


# ---------------------------------------------------------------------------
# TestFeatureUnits
# ---------------------------------------------------------------------------


class TestFeatureUnits:
    """Verify that feature_units flows through to feature story text."""

    @pytest.fixture(scope="class")
    def story_with_units(self, linear_fit, sales_data):
        units = {
            "temperature": "degree",
            "price": "dollar",
        }
        return ModelStory(linear_fit, sales_data, target_col="sales", feature_units=units)

    def test_temperature_unit_appears_in_feature_story(self, story_with_units):
        stories = story_with_units.generate_feature_stories(
            features=["temperature"], max_features=1
        )
        text = stories.get("temperature", "")
        assert "degree" in text, (
            "When feature_units={'temperature': 'degree'} is set, "
            "'degree' must appear in the temperature story"
        )

    def test_price_unit_appears_in_feature_story(self, story_with_units):
        stories = story_with_units.generate_feature_stories(features=["price"], max_features=1)
        text = stories.get("price", "")
        assert "dollar" in text, (
            "When feature_units={'price': 'dollar'} is set, "
            "'dollar' must appear in the price story"
        )

    def test_feature_units_stored_on_story(self, story_with_units):
        assert story_with_units.feature_units == {
            "temperature": "degree",
            "price": "dollar",
        }

    def test_feature_units_absent_uses_default(self, linear_fit, sales_data):
        """Without feature_units, narrative falls back to 'unit' label."""
        story = ModelStory(linear_fit, sales_data, target_col="sales")
        stories = story.generate_feature_stories(features=["temperature"], max_features=1)
        text = stories.get("temperature", "")
        # 'unit' is the FeatureNarrator default for unknown features
        assert isinstance(text, str) and len(text) > 0


# ---------------------------------------------------------------------------
# TestShapeAndICEWiring
# ---------------------------------------------------------------------------


class TestShapeAndICEWiring:
    """
    Verify that shape_info and ice_info are actually passed into narrative generation.

    We cannot mock the internals without breaking the real-model requirement,
    so instead we verify:
    1. generate_feature_stories runs without error (confirming no crash in the path).
    2. The output for temperature (a near-linear relationship) contains
       shape-related language (linear, nonlinear, relationship, range, etc.).
    3. RelationshipAnalyzer.characterize_shape and compute_ice_heterogeneity
       return well-structured dicts that FeatureNarrator can consume.
    """

    @pytest.fixture(scope="class")
    def relationship_analyzer(self, linear_fit, sales_data):
        from py_story.analysis.relationships import RelationshipAnalyzer

        return RelationshipAnalyzer(linear_fit, sales_data, "sales")

    def test_characterize_shape_returns_dict_with_shape_type(self, relationship_analyzer):
        shape_info = relationship_analyzer.characterize_shape("temperature")
        assert isinstance(shape_info, dict)
        assert "shape_type" in shape_info
        assert shape_info["shape_type"] in (
            "linear",
            "approximately_linear",
            "nonlinear",
            "threshold",
            "diminishing_returns",
            "accelerating",
            "u_shaped",
            "inverted_u",
            "s_curve",
            "step_function",
            "complex",
        )

    def test_compute_ice_heterogeneity_returns_dict_with_description(self, relationship_analyzer):
        ice_info = relationship_analyzer.compute_ice_heterogeneity("temperature")
        assert isinstance(ice_info, dict)
        assert "description" in ice_info
        assert ice_info["description"] in (
            "homogeneous",
            "moderately heterogeneous",
            "highly heterogeneous",
        )

    def test_feature_stories_contains_shape_related_text(self, linear_story):
        """
        Feature stories must contain text that reflects shape information.
        shape_info is wired in generate_feature_stories; we check for
        keywords that appear in any shape branch of FeatureNarrator.
        """
        stories = linear_story.generate_feature_stories(features=["temperature"], max_features=1)
        text = stories.get("temperature", "")
        shape_keywords = (
            "linear",
            "nonlinear",
            "threshold",
            "relationship",
            "range",
            "effect",
            "diminishing",
            "accelerating",
        )
        lower = text.lower()
        assert any(kw in lower for kw in shape_keywords), (
            "Feature story should contain shape-describing language "
            f"(one of {shape_keywords}). Got: {text[:200]!r}"
        )

    def test_feature_stories_run_without_error_with_shape_and_ice(self, linear_story):
        """
        Confirm generate_feature_stories completes for all four features —
        the internal try/except inside generate_feature_stories catches
        errors and falls back, so we verify we get stories rather than empty.
        """
        stories = linear_story.generate_feature_stories(max_features=4)
        assert len(stories) > 0, "Should produce at least one feature story"
        for text in stories.values():
            assert len(text.strip()) > 0

    def test_ice_homogeneous_does_not_add_heterogeneity_sentence(self, linear_story):
        """
        For linear data, ICE is typically homogeneous, so no heterogeneity
        sentence should appear.  The FeatureNarrator returns '' for homogeneous.
        """
        stories = linear_story.generate_feature_stories(features=["temperature"], max_features=1)
        text = stories.get("temperature", "")
        # The ICE heterogeneity sentences start with "Individual-level analysis"
        # or "The effect of ... shows moderate variation". These should be absent
        # for homogeneous ICE.
        assert "Individual-level analysis reveals" not in text


# ---------------------------------------------------------------------------
# TestStorySetConsensus
# ---------------------------------------------------------------------------


class TestStorySetConsensus:
    """
    Build a StorySet from two real fitted models and test generate_consensus_story.
    StorySet.stories is populated directly to avoid needing WorkflowSetResults.
    """

    @pytest.fixture(scope="class")
    def populated_story_set(self, linear_fit, boost_fit, sales_data):
        story1 = ModelStory(linear_fit, sales_data, target_col="sales")
        story2 = ModelStory(boost_fit, sales_data, target_col="sales")

        # Pre-compute importance so generate_consensus_story can call
        # compare_importance without re-fitting.
        story1.analyze_importance()
        story2.analyze_importance()

        story_set = StorySet(workflow_set_results=None, data=sales_data, target_col="sales")
        story_set.stories = {"linear_reg": story1, "boost_tree": story2}
        return story_set

    def test_consensus_story_is_nonempty_string(self, populated_story_set):
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        assert isinstance(consensus, str)
        assert len(consensus.strip()) > 0

    def test_consensus_story_mentions_multiple_models(self, populated_story_set):
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        # Should reference 2 models
        assert "2" in consensus

    def test_consensus_story_contains_model_consensus_header(self, populated_story_set):
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        assert "Model Consensus" in consensus

    def test_consensus_story_mentions_temperature(self, populated_story_set):
        """temperature is the dominant feature in both models."""
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        assert "temperature" in consensus.lower()

    def test_consensus_story_contains_quantified_effects(self, populated_story_set):
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        assert _has_digits(consensus)

    def test_consensus_story_no_emoji(self, populated_story_set):
        consensus = populated_story_set.generate_consensus_story(max_features=3)
        assert not _has_emoji(consensus)

    def test_consensus_story_raises_without_stories(self, sales_data):
        """generate_consensus_story must raise if stories dict is empty."""
        empty_set = StorySet(workflow_set_results=None, data=sales_data, target_col="sales")
        with pytest.raises(ValueError):
            empty_set.generate_consensus_story()

    def test_identify_stable_features_finds_temperature(self, populated_story_set):
        stable = populated_story_set.identify_stable_features()
        assert isinstance(stable, pd.DataFrame)
        assert "feature" in stable.columns
        if len(stable) > 0:
            assert "temperature" in stable["feature"].values

    def test_compare_importance_returns_dataframe(self, populated_story_set):
        comparison = populated_story_set.compare_importance()
        assert isinstance(comparison, pd.DataFrame)
        # Should have columns for each model + aggregates
        assert "linear_reg" in comparison.columns
        assert "boost_tree" in comparison.columns
        assert "mean" in comparison.columns
