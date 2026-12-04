"""F-23: deterministic guard on LLM-enhanced narratives.

The enhancer's rewrite must not introduce numbers that are absent from the
source text and must keep the section headers the dashboard parser relies on.
On violation it falls back to the original text with a logged warning.

No API calls are made: the real ``NarrativeEnhancer`` code paths run end to
end, and only the LLM client object (the client-call boundary) is replaced by
a stub that returns a fixed string, shaped like the Anthropic SDK response.
"""

import logging
from types import SimpleNamespace

import pytest

from py_story.llm import (
    DEFAULT_ANTHROPIC_MODEL,
    NarrativeEnhancer,
    check_enhanced_narrative,
)

SOURCE_SUMMARY = (
    "EXECUTIVE SUMMARY\n\n"
    "This linear_reg model predicts sales with R-squared 0.82 and RMSE 1,250.5.\n\n"
    "KEY DRIVERS:\n"
    "1. price (45.3% of importance)\n"
    "2. promo (21% of importance)\n\n"
    "MODEL STRENGTHS & LIMITATIONS:\n"
    "Trained on 365 observations.\n"
)


class _FixedTextClient:
    """Anthropic-shaped client stub returning a fixed rewrite; records prompts."""

    def __init__(self, text):
        self.prompts = []
        self._text = text
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        block = SimpleNamespace(type="text", text=self._text)
        return SimpleNamespace(content=[block], stop_reason="end_turn")


def _enhancer_returning(text):
    enh = NarrativeEnhancer(backend=None)
    enh.backend = "anthropic"
    enh.model = DEFAULT_ANTHROPIC_MODEL
    enh.client = _FixedTextClient(text)
    return enh


# --------------------------------------------------------------------------- #
# The guard itself
# --------------------------------------------------------------------------- #
class TestCheckEnhancedNarrative:
    def test_faithful_rewrite_passes(self):
        rewrite = (
            "EXECUTIVE SUMMARY\n\n"
            "Our sales model explains much of the variation (R-squared 0.82, RMSE 1250.5).\n\n"
            "KEY DRIVERS:\n"
            "- Price matters most at 45.3% of importance, promotions next at 21%.\n\n"
            "MODEL STRENGTHS & LIMITATIONS:\n"
            "It was trained on 365 observations.\n"
        )
        result = check_enhanced_narrative(SOURCE_SUMMARY, rewrite)
        assert result.ok, result.reasons
        assert result.new_numbers == []
        assert result.missing_headers == []

    def test_new_number_is_rejected(self):
        rewrite = SOURCE_SUMMARY.replace(
            "Trained on 365 observations.", "Trained on 365 observations; expect a 12% uplift."
        )
        result = check_enhanced_narrative(SOURCE_SUMMARY, rewrite)
        assert not result.ok
        assert "12" in result.new_numbers
        assert any("number" in r for r in result.reasons)

    def test_missing_required_header_is_rejected(self):
        rewrite = SOURCE_SUMMARY.replace("KEY DRIVERS:\n", "")
        result = check_enhanced_narrative(SOURCE_SUMMARY, rewrite)
        assert not result.ok
        assert result.missing_headers == ["KEY DRIVERS:"]

    def test_headers_absent_from_source_are_not_required(self):
        src = "price drives sales; R-squared 0.82."
        result = check_enhanced_narrative(
            src, "Price is the main driver of sales (R-squared 0.82)."
        )
        assert result.ok, result.reasons

    def test_list_markers_and_identifier_digits_are_not_numbers(self):
        src = "Drivers: x1 and x2. R-squared 0.82."
        rewrite = "Drivers:\n1. x1\n2. x2\nR-squared 0.82."
        result = check_enhanced_narrative(src, rewrite)
        assert result.ok, result.reasons

    def test_number_formatting_variants_are_equal(self):
        src = "RMSE 1,250.50 and a change of -0.5."
        rewrite = "RMSE 1250.5, a decrease of 0.5."
        assert check_enhanced_narrative(src, rewrite).ok

    def test_empty_rewrite_is_rejected(self):
        assert not check_enhanced_narrative(SOURCE_SUMMARY, "   ").ok

    def test_leading_dot_with_a_different_value_is_rejected(self):
        result = check_enhanced_narrative("R-squared 0.82.", "R-squared .99.")
        assert not result.ok
        assert ".99" in result.new_numbers

    def test_leading_dot_with_the_same_value_passes(self):
        assert check_enhanced_narrative("R-squared 0.82.", "R-squared .82.").ok

    def test_scientific_notation_that_changes_the_value_is_rejected(self):
        result = check_enhanced_narrative("RMSE 1.25.", "RMSE 1.25e3.")
        assert not result.ok
        assert "1.25e3" in result.new_numbers

    def test_scientific_notation_of_the_same_value_passes(self):
        assert check_enhanced_narrative("RMSE 1250.", "RMSE 1.25e3.").ok
        assert check_enhanced_narrative("value 0.00125.", "value 1.25e-3.").ok
        assert check_enhanced_narrative("R-squared 0.82.", "R-squared 8.2e-1.").ok

    def test_signed_leading_dot_is_rejected_when_the_value_changes(self):
        result = check_enhanced_narrative("change of -0.5.", "change of -.9.")
        assert not result.ok
        # The magnitude is new, so the reported token is the unsigned spelling.
        assert ".9" in result.new_numbers

    def test_signed_leading_dot_flips_a_magnitude_the_source_already_has(self):
        result = check_enhanced_narrative("R-squared 0.82.", "R-squared -.82.")
        assert not result.ok
        assert "-.82" in result.new_numbers

    def test_underscore_groups_are_one_number(self):
        assert check_enhanced_narrative("RMSE 1250.", "RMSE 1_250.").ok
        disguised = check_enhanced_narrative("count 1.", "RMSE 1_250.")
        assert not disguised.ok
        assert "1_250" in disguised.new_numbers

    def test_a_percent_is_not_rescaled_into_the_source_decimal(self):
        result = check_enhanced_narrative("R-squared 0.82.", "R-squared 82%.")
        assert not result.ok
        assert "82" in result.new_numbers

    def test_a_hyphenated_range_is_not_a_negative_number(self):
        assert check_enhanced_narrative("range 5-10 and 0.82.", "range 5-10 and 0.82.").ok


# --------------------------------------------------------------------------- #
# Wired into the real enhancer code paths
# --------------------------------------------------------------------------- #
class TestEnhancerAppliesGuard:
    def test_summary_with_new_number_falls_back_and_logs(self, caplog):
        drifted = SOURCE_SUMMARY.replace("365 observations", "365 observations across 4 regions")
        enh = _enhancer_returning(drifted)
        with caplog.at_level(logging.WARNING, logger="py_story.llm.narrative_enhancer"):
            out = enh.enhance_summary(SOURCE_SUMMARY, audience="technical")
        assert out == SOURCE_SUMMARY
        assert enh.client.prompts, "the client boundary must actually be called"
        assert any(
            "4" in rec.getMessage() and "number" in rec.getMessage() for rec in caplog.records
        )
        assert enh.last_guard_result is not None and not enh.last_guard_result.ok

    def test_summary_missing_header_falls_back(self):
        enh = _enhancer_returning(SOURCE_SUMMARY.replace("MODEL STRENGTHS & LIMITATIONS:\n", ""))
        assert enh.enhance_summary(SOURCE_SUMMARY) == SOURCE_SUMMARY

    def test_faithful_summary_is_returned(self):
        rewrite = SOURCE_SUMMARY.replace("predicts sales", "forecasts sales")
        enh = _enhancer_returning(rewrite)
        assert enh.enhance_summary(SOURCE_SUMMARY) == rewrite.strip()
        assert enh.last_guard_result.ok

    def test_feature_story_with_new_number_falls_back(self):
        original = "When price rises by 1 unit, sales fall by 3.2 units."
        enh = _enhancer_returning(
            "Raise price by 1 unit and sales drop 3.2 units, about 15% of volume."
        )
        assert enh.enhance_feature_story("price", original) == original

    def test_feature_story_faithful_rewrite_kept(self):
        original = "When price rises by 1 unit, sales fall by 3.2 units."
        rewrite = "Each 1-unit price rise costs roughly 3.2 units of sales."
        enh = _enhancer_returning(rewrite)
        assert enh.enhance_feature_story("price", original) == rewrite


# --------------------------------------------------------------------------- #
# Prompt no longer contradicts itself
# --------------------------------------------------------------------------- #
class TestPromptContract:
    def test_summary_prompt_drops_concrete_examples_and_keeps_headers(self):
        enh = NarrativeEnhancer(backend=None)
        prompt = enh._build_summary_prompt(SOURCE_SUMMARY, "executive", "professional")
        assert "concrete example" not in prompt.lower()
        for header in ("EXECUTIVE SUMMARY", "KEY DRIVERS:", "MODEL STRENGTHS & LIMITATIONS:"):
            assert header in prompt.split("<original_summary>")[0], header
        assert "number" in prompt.lower()
        assert "<original_summary>" in prompt and "</original_summary>" in prompt

    def test_feature_prompt_drops_concrete_examples(self):
        enh = NarrativeEnhancer(backend=None)
        prompt = enh._build_feature_story_prompt("price", "price raises sales", "executive")
        assert "concrete" not in prompt.lower()
        assert "<original_explanation>" in prompt
