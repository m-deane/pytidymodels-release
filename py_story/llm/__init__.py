"""
LLM-enhanced narrative generation (Phase 3).

Optional integration with Large Language Models to enhance
model story narratives with more natural language and better phrasing.
"""

from py_story.llm.models import DEFAULT_ANTHROPIC_MODEL
from py_story.llm.narrative_enhancer import NarrativeEnhancer
from py_story.llm.narrative_guard import (
    SUMMARY_SECTION_HEADERS,
    NarrativeGuardResult,
    check_enhanced_narrative,
)

__all__ = [
    "NarrativeEnhancer",
    "DEFAULT_ANTHROPIC_MODEL",
    "check_enhanced_narrative",
    "NarrativeGuardResult",
    "SUMMARY_SECTION_HEADERS",
]
