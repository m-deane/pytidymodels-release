"""
Tests for py_story.narrative — FeatureNarrator, ModelNarrator, and templates.

All tests operate on synthetic DataFrames and plain dicts so they run without
a fitted model, SHAP, or any optional dependency.
"""

import math
import pytest
import pandas as pd
import numpy as np

from py_story.narrative.templates import (
    format_number,
    format_percentage,
    format_pvalue,
    describe_r_squared,
    describe_accuracy,
    describe_direction,
    describe_magnitude,
    ordinal,
    importance_comparison,
)
from py_story.narrative.feature_narrator import FeatureNarrator
from py_story.narrative.model_narrator import ModelNarrator

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def importance_df():
    """Synthetic importance table with 5 features."""
    return pd.DataFrame(
        {
            "feature": ["temperature", "promotion", "price", "day_of_week", "holiday"],
            "importance": [0.42, 0.14, 0.10, 0.08, 0.05],
            "rank": [1, 2, 3, 4, 5],
            "importance_category": ["critical", "critical", "moderate", "moderate", "minor"],
            "method": ["shap"] * 5,
        }
    )


@pytest.fixture
def importance_row(importance_df):
    return importance_df.iloc[0]  # temperature


@pytest.fixture
def importance_row_second(importance_df):
    return importance_df.iloc[1]  # promotion


@pytest.fixture
def causal_row_strong():
    return pd.Series(
        {
            "feature": "temperature",
            "causal_evidence": "strong",
            "causal_source": "pcmci",
            "causal_strength": 0.85,
            "description": "Causal relationship detected via pcmci (p=0.0023)",
        }
    )


@pytest.fixture
def causal_row_moderate():
    return pd.Series(
        {
            "feature": "promotion",
            "causal_evidence": "moderate",
            "causal_source": "temporal",
            "causal_strength": 0.6,
            "description": "Temporal precedence suggests potential causality",
        }
    )


@pytest.fixture
def causal_row_none():
    return pd.Series(
        {
            "feature": "price",
            "causal_evidence": "none",
            "causal_source": "none",
            "causal_strength": 0.0,
            "description": "Correlation only, causality not established",
        }
    )


@pytest.fixture
def relationship_row_linear():
    """Full relationship row with enhanced columns."""
    return pd.Series(
        {
            "feature": "temperature",
            "relationship_type": "linear",
            "effect_range": 2400.0,
            "effect_direction": "positive",
            "linear_r_squared": 0.97,
            "slope": 240.0,
            "threshold_value": float("nan"),
            "effect_per_unit": 240.0,
            "effect_per_std": 1200.0,
            "feature_mean": 55.0,
            "feature_std": 20.0,
            "feature_min": 20.0,
            "feature_max": 95.0,
        }
    )


@pytest.fixture
def relationship_row_nonlinear():
    return pd.Series(
        {
            "feature": "price",
            "relationship_type": "nonlinear",
            "effect_range": 800.0,
            "effect_direction": "negative",
            "linear_r_squared": 0.45,
            "slope": float("nan"),
            "threshold_value": float("nan"),
            "effect_per_unit": float("nan"),
            "effect_per_std": float("nan"),
            "feature_mean": 25.0,
            "feature_std": 8.0,
            "feature_min": 10.0,
            "feature_max": 50.0,
        }
    )


@pytest.fixture
def relationship_row_threshold():
    return pd.Series(
        {
            "feature": "holiday",
            "relationship_type": "threshold",
            "effect_range": 500.0,
            "effect_direction": "positive",
            "linear_r_squared": 0.32,
            "slope": float("nan"),
            "threshold_value": 0.5,
            "effect_per_unit": float("nan"),
            "effect_per_std": float("nan"),
            "feature_mean": float("nan"),
            "feature_std": float("nan"),
            "feature_min": 0.0,
            "feature_max": 1.0,
        }
    )


@pytest.fixture
def relationship_row_minimal():
    """Minimal relationship row (only the columns get_relationship_summary guarantees)."""
    return pd.Series(
        {
            "feature": "promotion",
            "relationship_type": "approximately_linear",
            "effect_range": 600.0,
            "effect_direction": "positive",
            "linear_r_squared": 0.80,
        }
    )


@pytest.fixture
def coefficient_row():
    return pd.Series(
        {
            "variable": "temperature",
            "coefficient": 240.5,
            "std_error": 12.3,
            "p_value": 0.0001,
            "lower_ci": 216.4,
            "upper_ci": 264.6,
        }
    )


@pytest.fixture
def coefficient_row_nonsig():
    return pd.Series(
        {
            "variable": "holiday",
            "coefficient": 45.0,
            "std_error": 38.2,
            "p_value": 0.24,
            "lower_ci": -30.0,
            "upper_ci": 120.0,
        }
    )


@pytest.fixture
def stats_df_good():
    return pd.DataFrame(
        {
            "rmse": [320.5],
            "rsq": [0.91],
            "mae": [210.0],
            "mape": [0.063],
        }
    )


@pytest.fixture
def stats_df_moderate():
    return pd.DataFrame(
        {
            "rmse": [580.0],
            "rsq": [0.62],
            "mae": [430.0],
        }
    )


@pytest.fixture
def stats_df_poor():
    return pd.DataFrame(
        {
            "rmse": [1200.0],
            "rsq": [0.28],
        }
    )


@pytest.fixture
def stats_df_classification_good():
    """Wide-format classification stats — no r_squared/rmse/mae/mape at all."""
    return pd.DataFrame(
        {
            "accuracy": [0.99],
            "precision": [0.99],
            "recall": [0.99],
            "f1_score": [0.99],
        }
    )


@pytest.fixture
def stats_df_classification_long():
    """Long-format classification stats, matching extract_outputs()'s
    metric/value/split shape for a classifier such as rule_fit."""
    return pd.DataFrame(
        {
            "split": ["train", "train", "train", "train"],
            "metric": ["accuracy", "precision", "recall", "f1_score"],
            "value": [0.99, 0.99019, 0.99, 0.989996],
        }
    )


@pytest.fixture
def target_stats():
    return {"mean": 5000.0, "std": 800.0, "min": 800.0, "max": 12000.0}


# ===========================================================================
# Tests: templates
# ===========================================================================


class TestFormatNumber:
    def test_basic(self):
        assert format_number(1234.5) == "1,234.50"

    def test_negative(self):
        assert format_number(-42.7, precision=1) == "-42.7"

    def test_zero(self):
        assert format_number(0.0) == "0.00"

    def test_very_small_positive(self):
        result = format_number(0.0001)
        assert result.startswith("<")

    def test_very_small_negative(self):
        # Magnitude is very small, but the sign must survive -- regression
        # test for the bug where format_number(-0.0003) and
        # format_number(0.0003) both rendered as the identical '<0.01'.
        result = format_number(-0.0001)
        assert result == ">-0.01"
        assert "-" in result

    def test_very_small_negative_differs_from_positive(self):
        assert format_number(-0.0003) != format_number(0.0003)
        assert format_number(-0.0003) == ">-0.01"
        assert format_number(0.0003) == "<0.01"

    def test_nan_returns_na(self):
        assert format_number(float("nan")) == "N/A"

    def test_precision_zero(self):
        assert format_number(1234.0, precision=0) == "1,234"

    def test_large_number(self):
        result = format_number(1_000_000.0)
        assert "1,000,000" in result


class TestFormatPercentage:
    def test_fraction(self):
        assert format_percentage(0.87) == "87%"

    def test_raw_percentage(self):
        # Values > 1 treated as already percentages
        result = format_percentage(42.3, precision=1)
        assert "42.3%" in result

    def test_zero(self):
        assert format_percentage(0.0) == "0%"

    def test_nan_returns_na(self):
        assert format_percentage(float("nan")) == "N/A"

    def test_precision_nonzero(self):
        result = format_percentage(0.1234, precision=1)
        assert "%" in result


class TestFormatPvalue:
    def test_very_small(self):
        assert format_pvalue(0.00001) == "p < 0.001"

    def test_small(self):
        assert "0.030" in format_pvalue(0.03)

    def test_moderate(self):
        result = format_pvalue(0.12)
        assert result.startswith("p =")

    def test_nan(self):
        assert "N/A" in format_pvalue(float("nan"))


class TestDescribeRSquared:
    def test_excellent(self):
        result = describe_r_squared(0.92)
        assert "excellent" in result
        assert "0.92" in result

    def test_good(self):
        assert "good" in describe_r_squared(0.80)

    def test_moderate(self):
        assert "moderate" in describe_r_squared(0.65)

    def test_limited(self):
        assert "limited" in describe_r_squared(0.30)

    def test_nan(self):
        result = describe_r_squared(float("nan"))
        assert "unknown" in result.lower()

    def test_boundary_0_9(self):
        # Exactly 0.9 should be "excellent"
        assert "excellent" in describe_r_squared(0.9)


class TestDescribeAccuracy:
    def test_excellent(self):
        result = describe_accuracy(0.99)
        assert "excellent" in result
        assert "99%" in result

    def test_good(self):
        assert "good" in describe_accuracy(0.80)

    def test_moderate(self):
        assert "moderate" in describe_accuracy(0.60)

    def test_limited(self):
        assert "limited" in describe_accuracy(0.30)

    def test_nan(self):
        result = describe_accuracy(float("nan"))
        assert "unknown" in result.lower()


class TestDescribeDirection:
    def test_positive(self):
        result = describe_direction("positive", "temperature", "sales")
        assert "increases" in result
        assert "temperature" in result
        assert "sales" in result

    def test_negative(self):
        result = describe_direction("negative", "price", "demand")
        assert "decreases" in result or "decrease" in result

    def test_flat(self):
        result = describe_direction("flat", "noise", "sales")
        assert "little" in result.lower() or "flat" in result.lower() or "effect" in result.lower()

    def test_nonmonotonic(self):
        result = describe_direction("nonmonotonic", "x", "y")
        assert "nonmonotonic" in result.lower() or "reverses" in result.lower()

    def test_unknown(self):
        result = describe_direction("unknown", "x", "y")
        assert isinstance(result, str) and len(result) > 0


class TestDescribeMagnitude:
    def test_basic(self):
        result = describe_magnitude(240.0, "temperature", "sales")
        assert "240" in result
        assert "temperature" in result
        assert "sales" in result

    def test_negative_slope(self):
        result = describe_magnitude(-50.0, "price", "demand")
        assert "50" in result
        assert "decrease" in result.lower()

    def test_nan_returns_empty(self):
        assert describe_magnitude(float("nan"), "x", "y") == ""

    def test_custom_unit(self):
        result = describe_magnitude(10.0, "temperature", "sales", feature_unit="°F")
        assert "°F" in result


class TestOrdinal:
    def test_first(self):
        assert ordinal(1) == "1st"

    def test_second(self):
        assert ordinal(2) == "2nd"

    def test_third(self):
        assert ordinal(3) == "3rd"

    def test_fourth(self):
        assert ordinal(4) == "4th"

    def test_eleventh(self):
        # 11-13 always use "th"
        assert ordinal(11) == "11th"
        assert ordinal(12) == "12th"
        assert ordinal(13) == "13th"

    def test_twenty_first(self):
        assert ordinal(21) == "21st"

    def test_twenty_second(self):
        assert ordinal(22) == "22nd"

    def test_large(self):
        assert ordinal(100) == "100th"


class TestImportanceComparison:
    def test_dominant(self):
        scores = pd.Series([0.42, 0.14, 0.10, 0.08, 0.05])
        result = importance_comparison(0.42, scores)
        assert "x more" in result

    def test_median_feature(self):
        scores = pd.Series([0.10, 0.10, 0.10])
        result = importance_comparison(0.10, scores)
        assert isinstance(result, str) and len(result) > 0

    def test_empty_series(self):
        result = importance_comparison(0.5, pd.Series([], dtype=float))
        assert result == ""

    def test_zero_median(self):
        result = importance_comparison(0.5, pd.Series([0.0, 0.0, 0.0]))
        assert result == ""

    def test_below_median(self):
        scores = pd.Series([0.5, 0.4, 0.3, 0.02])
        result = importance_comparison(0.02, scores)
        # Should mention it's less influential
        assert "less influential" in result or "x more" not in result


# ===========================================================================
# Tests: FeatureNarrator
# ===========================================================================


class TestFeatureNarratorImportanceSentence:
    def test_rank_1_contains_feature_name(self, importance_row, importance_df):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, importance_df=importance_df
        )
        assert "temperature" in result

    def test_rank_1_mentions_rank(self, importance_row, importance_df):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, importance_df=importance_df
        )
        assert "1st" in result or "most important" in result.lower()

    def test_relative_comparison_present(self, importance_row, importance_df):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, importance_df=importance_df
        )
        # Should mention the next feature for rank-1 features
        assert "promotion" in result or "x more" in result

    def test_no_importance_df_still_produces_narrative(self, importance_row):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature("temperature", importance_row, importance_df=None)
        assert isinstance(result, str) and len(result) > 10


class TestFeatureNarratorWithRelationship:
    def test_linear_relationship_mentioned(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales", target_stats={"mean": 5000.0})
        result = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=relationship_row_linear
        )
        assert "linear" in result.lower()

    def test_nonlinear_relationship_mentioned(
        self, importance_row_second, relationship_row_nonlinear
    ):
        imp = importance_row_second.copy()
        imp["feature"] = "price"
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature("price", imp, relationship_row=relationship_row_nonlinear)
        assert "nonlinear" in result.lower()

    def test_threshold_relationship_mentioned(self, importance_row, relationship_row_threshold):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "holiday", importance_row, relationship_row=relationship_row_threshold
        )
        assert "threshold" in result.lower() or "tipping" in result.lower()

    def test_effect_direction_in_narrative(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=relationship_row_linear
        )
        assert "increase" in result.lower()

    def test_slope_in_narrative(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=relationship_row_linear
        )
        # slope is 240 → should appear in narrative
        assert "240" in result

    def test_feature_range_in_narrative(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=relationship_row_linear
        )
        # feature_min=20, feature_max=95
        assert "20" in result or "95" in result

    def test_minimal_relationship_row(self, importance_row, relationship_row_minimal):
        """Minimal relationship row (no enhanced columns) should not crash."""
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "promotion", importance_row, relationship_row=relationship_row_minimal
        )
        assert isinstance(result, str) and len(result) > 10

    def test_percentage_of_target_mean_present(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales", target_stats={"mean": 5000.0})
        result = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=relationship_row_linear
        )
        # 240 / 5000 * 100 = 4.8%, effect_range 2400 / 5000 * 100 = 48%
        assert "%" in result


class TestFeatureNarratorWithCausal:
    def test_strong_causal_evidence_mentioned(self, importance_row, causal_row_strong):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, causal_row=causal_row_strong
        )
        assert "causal" in result.lower() or "pcmci" in result.lower()

    def test_moderate_causal_evidence_mentioned(self, importance_row, causal_row_moderate):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "promotion", importance_row, causal_row=causal_row_moderate
        )
        assert "temporal" in result.lower() or "likely" in result.lower()

    def test_no_causal_evidence_mentions_correlation(self, importance_row, causal_row_none):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature("price", importance_row, causal_row=causal_row_none)
        assert "correlation" in result.lower() or "causal" in result.lower()

    def test_strong_causal_recommendation(self, importance_row, causal_row_strong):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, causal_row=causal_row_strong
        )
        assert "actionable" in result.lower() or "lever" in result.lower()

    def test_no_causal_recommendation_for_predictive(self, importance_row, causal_row_none):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature("price", importance_row, causal_row=causal_row_none)
        assert "prediction" in result.lower() or "predictive" in result.lower()


class TestFeatureNarratorWithCoefficients:
    def test_coefficient_value_in_narrative(self, importance_row, coefficient_row):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, coefficient_row=coefficient_row
        )
        assert "240" in result

    def test_significant_pvalue_mentioned(self, importance_row, coefficient_row):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, coefficient_row=coefficient_row
        )
        assert "significant" in result.lower() or "p <" in result.lower()

    def test_non_significant_pvalue_mentioned(self, importance_row, coefficient_row_nonsig):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "holiday", importance_row, coefficient_row=coefficient_row_nonsig
        )
        assert "not statistically significant" in result.lower()

    def test_confidence_interval_in_narrative(self, importance_row, coefficient_row):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature", importance_row, coefficient_row=coefficient_row
        )
        assert "confidence interval" in result.lower() or "216" in result

    def test_small_negative_coefficient_keeps_negative_sign(self):
        # Regression test: a small but statistically significant negative
        # coefficient whose CI lies entirely below zero must not be narrated
        # as if it were positive (format_number used to drop the sign for
        # any |value| below the precision threshold).
        narrator = FeatureNarrator("sales")
        row = pd.Series(
            {
                "coefficient": -0.004,
                "std_error": 0.002,
                "p_value": 0.03,
                "lower_ci": -0.008,
                "upper_ci": -0.0005,
            }
        )
        sentence = narrator._sentence_coefficient("x1", row)
        assert "significant" in sentence.lower()
        # The coefficient itself and both CI bounds are negative and must not
        # render as the unsigned '<0.0x' token (which reads as a small
        # positive value) -- std_error is a magnitude with no sign to lose,
        # so it legitimately keeps the unsigned '<0.01' form.
        assert "is >-0.01" in sentence, sentence
        assert "is <0.01" not in sentence, sentence
        assert "confidence interval of [>-0.01, >-0.01]" in sentence, sentence


class TestFeatureNarratorGracefulDegradation:
    def test_all_optional_none_produces_narrative(self, importance_row):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature("temperature", importance_row)
        assert isinstance(result, str) and len(result) > 10

    def test_none_importance_df(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=relationship_row_linear,
            importance_df=None,
        )
        assert isinstance(result, str)

    def test_no_target_stats(self, importance_row, relationship_row_linear):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=relationship_row_linear,
        )
        assert isinstance(result, str)


class TestFeatureNarratorBrief:
    def test_brief_is_shorter_than_full(
        self, importance_row, causal_row_strong, relationship_row_linear, importance_df
    ):
        narrator = FeatureNarrator("sales", target_stats={"mean": 5000.0})
        full = narrator.narrate_feature(
            "temperature",
            importance_row,
            causal_row=causal_row_strong,
            relationship_row=relationship_row_linear,
            importance_df=importance_df,
        )
        brief = narrator.narrate_feature_brief(
            "temperature", importance_row, causal_row=causal_row_strong
        )
        assert len(brief) < len(full)

    def test_brief_contains_feature_name(self, importance_row):
        narrator = FeatureNarrator("sales")
        brief = narrator.narrate_feature_brief("temperature", importance_row)
        assert "temperature" in brief

    def test_brief_no_causal(self, importance_row):
        narrator = FeatureNarrator("sales")
        brief = narrator.narrate_feature_brief("temperature", importance_row, causal_row=None)
        assert isinstance(brief, str) and len(brief) > 0


# ===========================================================================
# Tests: FeatureNarrator shape_info (new)
# ===========================================================================


class TestFeatureNarratorShapeInfo:
    """Tests for the enhanced shape_info parameter in narrate_feature."""

    @pytest.fixture
    def nonlinear_row(self):
        return pd.Series(
            {
                "feature": "temperature",
                "relationship_type": "nonlinear",
                "effect_range": 800.0,
                "effect_direction": "positive",
                "linear_r_squared": 0.40,
            }
        )

    def test_diminishing_returns_with_dim_point(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "diminishing_returns", "diminishing_point": 55.3}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "diminishing" in result.lower()
        assert "55" in result

    def test_diminishing_returns_without_dim_point(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "diminishing_returns", "diminishing_point": None}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "diminishing" in result.lower()

    def test_accelerating_shape(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "accelerating"}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "accelerat" in result.lower()

    def test_u_shaped_with_optimal(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "u_shaped", "optimal_value": 30.0}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "u-shaped" in result.lower() or "u shaped" in result.lower()
        assert "30" in result

    def test_inverted_u_with_optimal(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "inverted_u", "optimal_value": 42.0}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "inverted" in result.lower()
        assert "42" in result

    def test_s_curve_shape(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "s_curve"}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "s-curve" in result.lower() or "s curve" in result.lower()

    def test_step_function_shape(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "step_function"}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert (
            "abrupt" in result.lower()
            or "switch" in result.lower()
            or "transition" in result.lower()
        )

    def test_complex_shape(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "complex"}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
        )
        assert "complex" in result.lower() or "nonlinear" in result.lower()

    def test_none_shape_info_uses_generic_nonlinear(self, importance_row, nonlinear_row):
        """Without shape_info, nonlinear relationships produce the generic sentence."""
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=None,
        )
        assert "nonlinear" in result.lower()

    def test_shape_info_ignored_for_linear_relationship(
        self, importance_row, relationship_row_linear
    ):
        """shape_info is only used for nonlinear relationships."""
        narrator = FeatureNarrator("sales")
        shape = {"shape_type": "diminishing_returns", "diminishing_point": 50.0}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=relationship_row_linear,
            shape_info=shape,
        )
        # Linear relationship should produce linear sentence, not diminishing_returns
        assert "linear" in result.lower()


# ===========================================================================
# Tests: FeatureNarrator ice_info (new)
# ===========================================================================


class TestFeatureNarratorIceInfo:
    """Tests for the new ice_info parameter in narrate_feature."""

    @pytest.fixture
    def nonlinear_row(self):
        return pd.Series(
            {
                "feature": "temperature",
                "relationship_type": "nonlinear",
                "effect_range": 800.0,
                "effect_direction": "positive",
                "linear_r_squared": 0.40,
            }
        )

    def test_highly_heterogeneous_sentence_present(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        ice = {
            "description": "highly heterogeneous",
            "heterogeneity_score": 1.5,
            "n_observations": 80,
        }
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            ice_info=ice,
        )
        assert (
            "substantially" in result.lower()
            or "varies" in result.lower()
            or "individual" in result.lower()
        )

    def test_moderately_heterogeneous_sentence_present(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        ice = {
            "description": "moderately heterogeneous",
            "heterogeneity_score": 0.6,
            "n_observations": 80,
        }
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            ice_info=ice,
        )
        assert (
            "moderate" in result.lower()
            or "variation" in result.lower()
            or "varies" in result.lower()
        )

    def test_homogeneous_adds_no_ice_sentence(self, importance_row, nonlinear_row):
        narrator = FeatureNarrator("sales")
        ice = {"description": "homogeneous", "heterogeneity_score": 0.1, "n_observations": 80}
        without_ice = narrator.narrate_feature(
            "temperature", importance_row, relationship_row=nonlinear_row
        )
        with_ice = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            ice_info=ice,
        )
        # Homogeneous should not add an extra sentence
        assert len(with_ice) <= len(without_ice) + 5  # essentially the same

    def test_none_ice_info_no_extra_sentence(self, importance_row, nonlinear_row):
        """None ice_info must not add any sentence."""
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            ice_info=None,
        )
        assert isinstance(result, str)  # just checks no crash

    def test_ice_sentence_position_after_shape(self, importance_row, nonlinear_row):
        """ICE sentence should appear after the shape sentence (before distribution)."""
        narrator = FeatureNarrator("sales")
        ice = {
            "description": "highly heterogeneous",
            "heterogeneity_score": 2.0,
            "n_observations": 100,
        }
        shape = {"shape_type": "diminishing_returns", "diminishing_point": 60.0}
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            relationship_row=nonlinear_row,
            shape_info=shape,
            ice_info=ice,
        )
        # Both diminishing and heterogeneous content should appear
        assert "diminishing" in result.lower()
        assert (
            "individual" in result.lower()
            or "varies" in result.lower()
            or "substantially" in result.lower()
        )


# ===========================================================================
# Tests: ModelNarrator
# ===========================================================================


class TestModelNarratorPerformance:
    def test_good_model_excellent_in_result(self, stats_df_good, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_good, target_stats)
        assert "excellent" in result.lower()

    def test_moderate_model_moderate_in_result(self, stats_df_moderate, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_moderate, target_stats)
        assert "moderate" in result.lower()

    def test_poor_model_limited_in_result(self, stats_df_poor, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_poor, target_stats)
        assert "limited" in result.lower()

    def test_rmse_relative_to_scale(self, stats_df_good, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_good, target_stats)
        # RMSE 320.5 / mean 5000 = 6.41%
        assert "%" in result
        assert "320" in result

    def test_mae_mentioned_when_available(self, stats_df_good):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_good)
        assert "210" in result  # mae

    def test_mape_mentioned_when_available(self, stats_df_good):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_performance(stats_df_good)
        assert "6.3%" in result or "6%" in result or "mape" in result.lower()

    def test_no_stats_graceful(self):
        narrator = ModelNarrator("sales")
        stats = pd.DataFrame({"rmse": [float("nan")]})
        result = narrator.narrate_performance(stats)
        assert isinstance(result, str)

    def test_no_r2_column(self):
        narrator = ModelNarrator("sales")
        stats = pd.DataFrame({"rmse": [300.0], "mae": [200.0]})
        result = narrator.narrate_performance(stats)
        assert "R²" in result or "not available" in result.lower()

    def test_classification_stats_wide_format_not_r2_unavailable(
        self, stats_df_classification_good
    ):
        """Regression test: classification-only stats (no r_squared/rmse/mae/mape)
        must not collapse to 'R² is not available for this model configuration.'"""
        narrator = ModelNarrator("y")
        result = narrator.narrate_performance(stats_df_classification_good)
        assert "not available" not in result.lower()
        assert "accuracy" in result.lower()
        assert "99%" in result

    def test_classification_stats_long_format_mentions_metrics(self, stats_df_classification_long):
        """Regression test: long-format (metric/value) classification stats — the
        exact shape extract_outputs() produces for e.g. rule_fit — must surface
        accuracy/precision/recall/F1 instead of the R²-unavailable fallback."""
        narrator = ModelNarrator("y")
        result = narrator.narrate_performance(stats_df_classification_long)
        assert "not available" not in result.lower()
        assert "accuracy" in result.lower()
        assert "precision" in result.lower()
        assert "recall" in result.lower()
        assert "f1" in result.lower()

    def test_classification_metrics_take_priority_over_r2_fallback_only(self):
        """When both r_squared and classification metrics are absent, the
        R²-unavailable fallback still applies (no classification metrics leaked
        in from nowhere)."""
        narrator = ModelNarrator("y")
        stats = pd.DataFrame({"metric": ["some_other_metric"], "value": [1.0]})
        result = narrator.narrate_performance(stats)
        assert "not available" in result.lower()


class TestModelNarratorFeatureCoverage:
    def test_total_feature_count_in_result(self, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(importance_df)
        assert "5" in result

    def test_top_features_named(self, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(importance_df, max_features=3)
        assert "temperature" in result
        assert "promotion" in result

    def test_concentration_percentage(self, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(importance_df, max_features=3)
        # top 3: 0.42+0.14+0.10 = 0.66 / 0.79 ≈ 83%
        assert "%" in result

    def test_dominant_feature_noted(self):
        """When top feature has ≥50% importance the narrative should call it out."""
        df = pd.DataFrame(
            {
                "feature": ["x1", "x2", "x3"],
                "importance": [0.70, 0.20, 0.10],
                "rank": [1, 2, 3],
                "importance_category": ["critical", "moderate", "minor"],
            }
        )
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(df)
        assert "x1" in result and ("70%" in result or "70" in result)

    def test_balanced_features_noted(self):
        df = pd.DataFrame(
            {
                "feature": ["a", "b", "c"],
                "importance": [0.34, 0.33, 0.33],
                "rank": [1, 2, 3],
                "importance_category": ["critical", "moderate", "moderate"],
            }
        )
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(df)
        assert (
            "balanced" in result.lower()
            or "similar" in result.lower()
            or "no single" in result.lower()
        )

    def test_empty_df_graceful(self):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(pd.DataFrame())
        assert "not available" in result.lower()

    def test_meaningful_feature_count_mentioned(self, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_feature_coverage(importance_df)
        # Features with >5% of 0.79 total ≈ >0.04: all 5 qualify
        assert isinstance(result, str) and len(result) > 0


class TestModelNarratorStrengthsLimitations:
    def test_good_model_strengths_mentioned(self, stats_df_good, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_strengths_limitations(stats_df_good, importance_df)
        assert "strength" in result.lower() or "strong" in result.lower()

    def test_poor_model_limitations_mentioned(self, stats_df_poor, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_strengths_limitations(stats_df_poor, importance_df)
        assert "limitation" in result.lower() or "limited" in result.lower()

    def test_nonlinear_relationship_captured(self, stats_df_good):
        rel = pd.DataFrame(
            {
                "feature": ["x", "y"],
                "relationship_type": ["nonlinear", "threshold"],
            }
        )
        importance = pd.DataFrame(
            {
                "feature": ["x", "y"],
                "importance": [0.6, 0.4],
            }
        )
        narrator = ModelNarrator("sales")
        result = narrator.narrate_strengths_limitations(stats_df_good, importance, rel)
        assert "nonlinear" in result.lower() or "threshold" in result.lower()

    def test_dominant_feature_flagged_as_limitation(self, stats_df_good):
        importance = pd.DataFrame(
            {
                "feature": ["dominant", "other"],
                "importance": [0.85, 0.15],
            }
        )
        narrator = ModelNarrator("sales")
        result = narrator.narrate_strengths_limitations(stats_df_good, importance)
        assert (
            "dominant" in result or "reliance" in result.lower() or "limitation" in result.lower()
        )

    def test_no_relationship_summary_handled(self, stats_df_good, importance_df):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_strengths_limitations(
            stats_df_good, importance_df, relationship_summary=None
        )
        assert isinstance(result, str) and len(result) > 0

    def test_classification_accuracy_flagged_as_strength(
        self, stats_df_classification_good, importance_df
    ):
        """Regression test: a classifier with 0.99 accuracy must get an explicit
        classification-performance strength, not be silently dropped because
        r_squared is absent."""
        narrator = ModelNarrator("y")
        result = narrator.narrate_strengths_limitations(stats_df_classification_good, importance_df)
        assert "strength" in result.lower()
        assert "accuracy" in result.lower()
        assert "classification" in result.lower()

    def test_classification_long_format_flagged_as_strength(
        self, stats_df_classification_long, importance_df
    ):
        narrator = ModelNarrator("y")
        result = narrator.narrate_strengths_limitations(stats_df_classification_long, importance_df)
        assert "strength" in result.lower()
        assert "accuracy" in result.lower()


class TestModelNarratorDataScope:
    def test_observation_count_in_result(self, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(1200, 8, target_stats)
        assert "1,200" in result

    def test_feature_count_in_result(self):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(500, 12)
        assert "12" in result

    def test_date_range_in_result(self, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(
            600, 5, target_stats, date_range=("2020-01", "2023-12")
        )
        assert "2020-01" in result and "2023-12" in result

    def test_target_stats_in_result(self, target_stats):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(500, 5, target_stats)
        # mean=5000 should appear
        assert "5,000" in result

    def test_no_date_range_still_works(self):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(200, 4)
        assert "200" in result

    def test_singular_forms(self):
        narrator = ModelNarrator("sales")
        result = narrator.narrate_data_scope(1, 1)
        assert "observation" in result and "variable" in result
        assert isinstance(result, str)


# ===========================================================================
# Tests: __init__ exports
# ===========================================================================


class TestNarrativeInit:
    def test_all_names_importable(self):
        from py_story.narrative import (
            FeatureNarrator,
            ModelNarrator,
            format_number,
            format_percentage,
            format_pvalue,
            describe_r_squared,
            describe_direction,
            describe_magnitude,
            ordinal,
            importance_comparison,
        )

        # If we get here without ImportError all exports work
        assert FeatureNarrator is not None
        assert ModelNarrator is not None

    def test_all_in___all__(self):
        import py_story.narrative as mod

        for name in mod.__all__:
            assert hasattr(mod, name), f"{name} missing from module"


# ===========================================================================
# Integration: full feature narrative with all inputs
# ===========================================================================


class TestFullFeatureNarrative:
    """Integration test that exercises the complete narrative pipeline."""

    def test_rich_narrative_length_and_content(
        self,
        importance_row,
        causal_row_strong,
        relationship_row_linear,
        coefficient_row,
        importance_df,
        target_stats,
    ):
        narrator = FeatureNarrator("sales", target_stats=target_stats)
        result = narrator.narrate_feature(
            feature="temperature",
            importance_row=importance_row,
            causal_row=causal_row_strong,
            relationship_row=relationship_row_linear,
            coefficient_row=coefficient_row,
            importance_df=importance_df,
        )

        # Should have multiple sentences
        sentence_count = result.count(".")
        assert sentence_count >= 3, f"Expected ≥3 sentences, got {sentence_count}: {result}"

        # Key content checks
        assert "temperature" in result
        assert "sales" in result
        assert "1st" in result or "most important" in result.lower()
        assert "linear" in result.lower()
        assert "pcmci" in result.lower() or "causal" in result.lower()
        assert "actionable" in result.lower() or "lever" in result.lower()
        assert "240" in result  # slope
        assert "%" in result

    def test_rich_narrative_with_shape_and_ice(
        self,
        importance_row,
        causal_row_strong,
        importance_df,
        target_stats,
    ):
        nonlinear_row = pd.Series(
            {
                "feature": "temperature",
                "relationship_type": "nonlinear",
                "effect_range": 800.0,
                "effect_direction": "positive",
                "linear_r_squared": 0.40,
                "feature_mean": 55.0,
                "feature_std": 20.0,
                "feature_min": 20.0,
                "feature_max": 95.0,
            }
        )
        shape = {"shape_type": "diminishing_returns", "diminishing_point": 60.0}
        ice = {
            "description": "highly heterogeneous",
            "heterogeneity_score": 1.8,
            "n_observations": 100,
        }

        narrator = FeatureNarrator("sales", target_stats=target_stats)
        result = narrator.narrate_feature(
            feature="temperature",
            importance_row=importance_row,
            causal_row=causal_row_strong,
            relationship_row=nonlinear_row,
            importance_df=importance_df,
            shape_info=shape,
            ice_info=ice,
        )

        assert "diminishing" in result.lower()
        assert (
            "individual" in result.lower()
            or "varies" in result.lower()
            or "substantially" in result.lower()
        )
        sentence_count = result.count(".")
        assert sentence_count >= 4

    def test_narrative_does_not_contain_emojis(
        self,
        importance_row,
        causal_row_strong,
        relationship_row_linear,
        importance_df,
    ):
        narrator = FeatureNarrator("sales")
        result = narrator.narrate_feature(
            "temperature",
            importance_row,
            causal_row=causal_row_strong,
            relationship_row=relationship_row_linear,
            importance_df=importance_df,
        )
        # No emoji characters (ordinals > 127 are fine for R² symbol)
        emoji_chars = [c for c in result if ord(c) > 0x2800 and ord(c) not in (0x00B2,)]
        assert len(emoji_chars) == 0, f"Unexpected non-ASCII characters: {emoji_chars}"

    def test_all_model_narrator_methods_return_strings(
        self, stats_df_good, importance_df, target_stats
    ):
        narrator = ModelNarrator("sales")
        rel = pd.DataFrame(
            {
                "feature": ["temperature", "promotion"],
                "relationship_type": ["linear", "nonlinear"],
            }
        )
        assert isinstance(narrator.narrate_performance(stats_df_good, target_stats), str)
        assert isinstance(narrator.narrate_feature_coverage(importance_df), str)
        assert isinstance(
            narrator.narrate_strengths_limitations(stats_df_good, importance_df, rel), str
        )
        assert isinstance(narrator.narrate_data_scope(1000, 5, target_stats, ("2020", "2023")), str)
