"""
Deterministic post-check for LLM-enhanced narratives (F-23).

An LLM rewrite of a model narrative is only accepted when it

1. introduces no number that is absent from the source text, and
2. keeps every required section header that the source contains (the
   dashboard's summary parser splits the executive summary on these).

The check is purely lexical, so it is cheap, reproducible and never calls an
LLM. By default it does not read meaning: a rewrite that keeps every figure but
turns "is associated with" into "drives", or deletes a caveat, passes. Pass
``strict=True`` for two more lexical checks: no causal verb the source lacks
("drives", "causes", "leads to", ...), and every causal caveat of the source
("causality not established", "has not been tested", ...) must survive. A verb
list has false positives (a rewrite that legitimately says "drives" when the source
does not is rejected), which is why it is opt-in. A leading dot (``.99``), an
exponent (``1.25e3``, ``1.25e-3``) and underscore groups (``1_250``) count as
the value they spell. A word such as "ninety" does not. Turning ``0.82`` into
``82%`` is rejected, because the guard cannot tell a faithful re-expression
from an invented figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

# Section headers emitted by ModelStory.generate_executive_summary() and the
# dashboard's results-based fallback, and parsed by
# react-dashboard/backend/api/routes/story.py::_parse_summary_sections.
SUMMARY_SECTION_HEADERS: tuple = (
    "EXECUTIVE SUMMARY",
    "HOW THE MODEL WORKS:",
    "KEY DRIVERS:",
    "RESIDUAL PATTERNS:",
    "ACTIONABLE LEVERS:",
    "MODEL STRENGTHS & LIMITATIONS:",
)

# A numeric literal not glued to a word or a preceding digit/dot, so feature
# names such as ``x1`` or ``Q3`` are not counted as numbers. The body covers
# grouped thousands (``1,250`` or ``1_250``), a leading dot (``.82``) and an
# exponent (``1.25e3``, ``1.25e-3``). ``82%`` is the number 82.
_NUMBER_BODY = (
    r"(?:"
    r"\d+(?:_\d{3})+(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?"
    r"|\.\d+"
    r")"
    r"(?:[eE][+\-\u2212]?\d+)?"
)
_NUMBER_RE = re.compile(rf"(?<![\w.]){_NUMBER_BODY}")
# The same literal with a leading minus (ASCII or U+2212) that is not glued to a
# word, digit, dot, or another minus, so "R² = -0.9" carries a sign but "5-10"
# and "x-1" do not.
_SIGNED_NUMBER_RE = re.compile(rf"(?<![\w.\-\u2212])[-\u2212]{_NUMBER_BODY}")
# Causal verbs, as (canonical stem, pattern). "drivers" (a noun) is not matched.
_CAUSAL_VERBS: tuple = (
    ("drive", re.compile(r"\b(?:drives?|driven|driving|drove)\b", re.I)),
    ("cause", re.compile(r"\bcaus(?:e|es|ed|ing)\b", re.I)),
    ("lead to", re.compile(r"\b(?:leads?|led|leading)\s+to\b", re.I)),
    ("result in", re.compile(r"\b(?:results?|resulted|resulting)\s+in\b", re.I)),
    ("determine", re.compile(r"\bdetermin(?:e|es|ed|ing)\b", re.I)),
    ("control", re.compile(r"\bcontrol(?:s|led|ling)?\b", re.I)),
    ("trigger", re.compile(r"\btrigger(?:s|ed|ing)?\b", re.I)),
    ("force", re.compile(r"\bforc(?:e|es|ed|ing)\b", re.I)),
    ("responsible for", re.compile(r"\bresponsible\s+for\b", re.I)),
)
# Caveat phrases that must survive a strict rewrite when the source states them.
_CAUSAL_CAVEATS: tuple = (
    "causality not established",
    "causality is not established",
    "has not been tested",
    "have not been tested",
    "not from this model",
)
# Ordered-list markers at the start of a line ("1." / "2)"), which a rewrite may
# add or renumber without stating a figure.
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d{1,2}[.)](?=\s)")


@dataclass(frozen=True)
class NarrativeGuardResult:
    """Outcome of :func:`check_enhanced_narrative`."""

    ok: bool
    new_numbers: List[str] = field(default_factory=list)
    missing_headers: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    new_causal_verbs: List[str] = field(default_factory=list)
    dropped_caveats: List[str] = field(default_factory=list)


def _normalise_number(token: str) -> Optional[str]:
    cleaned = token.replace(",", "").replace("_", "").replace("\u2212", "-")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return repr(abs(value))


def _negative_keys(text: str) -> dict:
    """Map each normalised magnitude written with a leading minus to its first literal."""
    stripped = _LIST_MARKER_RE.sub(" ", text or "")
    found: dict = {}
    for match in _SIGNED_NUMBER_RE.finditer(stripped):
        token = match.group(0).rstrip(",")
        key = _normalise_number(token[1:])
        if key is not None and key not in found:
            found[key] = token
    return found


def extract_numbers(text: str) -> dict:
    """Map each normalised number in ``text`` to its first literal spelling."""
    stripped = _LIST_MARKER_RE.sub(" ", text or "")
    found: dict = {}
    for match in _NUMBER_RE.finditer(stripped):
        token = match.group(0).rstrip(",")
        key = _normalise_number(token)
        if key is not None and key not in found:
            found[key] = token
    return found


def _causal_stems(text: str) -> set:
    return {stem for stem, pattern in _CAUSAL_VERBS if pattern.search(text or "")}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def check_enhanced_narrative(
    original: str,
    enhanced: str,
    required_headers: Optional[Iterable[str]] = None,
    strict: bool = False,
) -> NarrativeGuardResult:
    """
    Check an LLM rewrite against its source text.

    Parameters
    ----------
    original : str
        The deterministic narrative that was sent to the LLM.
    enhanced : str
        The LLM's rewrite.
    required_headers : iterable of str, optional
        Headers that must survive the rewrite *when present in the original*.
        Defaults to :data:`SUMMARY_SECTION_HEADERS`. Pass ``()`` to skip the
        header check.
    strict : bool, default False
        Also reject a rewrite that uses a causal verb the source never uses
        ("drives", "causes", "leads to", "results in", "determines", "controls",
        "triggers", "forces", "responsible for"), or that drops a causal caveat the
        source states ("causality not established", "has not been tested"). Both
        checks are lexical; a verb list will flag prose that says "drives"
        legitimately, so this is opt-in.

    Returns
    -------
    NarrativeGuardResult
        ``ok`` is False when the rewrite is empty, adds a number not in the
        original, or drops a required header that the original contains (and, with
        ``strict=True``, adds a causal verb or drops a causal caveat).
    """
    if not enhanced or not enhanced.strip():
        return NarrativeGuardResult(ok=False, reasons=["rewrite is empty"])

    source_numbers = extract_numbers(original)
    new_numbers = [
        literal for key, literal in extract_numbers(enhanced).items() if key not in source_numbers
    ]
    # A number may keep its magnitude and lose its meaning: 0.90 rewritten as -0.90.
    # Flag a negative literal whose magnitude the source only ever states without a minus.
    source_negative = _negative_keys(original)
    for key, literal in _negative_keys(enhanced).items():
        if key in source_numbers and key not in source_negative:
            new_numbers.append(literal)

    headers: Sequence[str] = (
        SUMMARY_SECTION_HEADERS if required_headers is None else tuple(required_headers)
    )
    missing_headers = [h for h in headers if h in original and h not in enhanced]

    new_causal_verbs: List[str] = []
    dropped_caveats: List[str] = []
    if strict:
        source_stems = _causal_stems(original)
        new_causal_verbs = sorted(_causal_stems(enhanced) - source_stems)
        original_flat, enhanced_flat = _squash(original), _squash(enhanced)
        for phrase in _CAUSAL_CAVEATS:
            if original_flat.count(phrase) > enhanced_flat.count(phrase):
                dropped_caveats.append(phrase)

    reasons = []
    if new_causal_verbs:
        reasons.append(
            f"introduces causal wording not in the source: {', '.join(new_causal_verbs)}"
        )
    if dropped_caveats:
        reasons.append(f"drops causal caveat(s) from the source: {', '.join(dropped_caveats)}")
    if new_numbers:
        reasons.append(f"introduces number(s) not in the source: {', '.join(new_numbers)}")
    if missing_headers:
        reasons.append(f"drops required header(s): {', '.join(missing_headers)}")

    return NarrativeGuardResult(
        ok=not reasons,
        new_numbers=new_numbers,
        missing_headers=missing_headers,
        reasons=reasons,
        new_causal_verbs=new_causal_verbs,
        dropped_caveats=dropped_caveats,
    )
