"""Narrative generation modules for py-story."""

from py_story.narrative.feature_narrator import FeatureNarrator
from py_story.narrative.model_narrator import ModelNarrator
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

__all__ = [
    "FeatureNarrator",
    "ModelNarrator",
    "format_number",
    "format_percentage",
    "format_pvalue",
    "describe_r_squared",
    "describe_accuracy",
    "describe_direction",
    "describe_magnitude",
    "ordinal",
    "importance_comparison",
]
