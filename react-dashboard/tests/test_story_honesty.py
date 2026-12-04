"""Regression tests for FB-4 and FB-6/DD-1: the Dashboard Story routes must
not present substituted / fabricated values as real, unlabelled results.

FB-4 (story.py interactions endpoint)
-------------------------------------
Fail-before: when no fitted ModelStory exists (or SHAP fails), pairwise
correlation proxies were returned through the *same* ``InteractionEffect``
model + ``interaction_strength`` field as real SHAP interaction values, with no
way for the frontend to tell them apart.
Pass-after: every item carries ``source`` ("shap" | "correlation_proxy") and
``approximate`` flags. ``allow_approximate=false`` returns 404 instead of a
proxy when no real SHAP interaction values exist.

FB-6/DD-1 (story.py ``_compute_reliability_score`` + summary endpoint)
----------------------------------------------------------------------
Fail-before: the reliability score returned a hardcoded ``0.5`` when no metrics
were available, and an unlabelled MAE/RMSE-ratio proxy when R-squared was
absent — both presented as a real reliability estimate.
Pass-after: ``_compute_reliability_score`` returns a ``(score, source,
approximate)`` tuple. Real R-squared -> ("r_squared", approximate=False); error
proxy -> ("error_ratio_proxy", approximate=True); nothing usable -> (None,
"unavailable", True) — never a hardcoded constant.
"""

import asyncio
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.story as story_mod
from api.routes.story import (
    InteractionEffect,
    StorySummary,
    _compute_reliability_score,
    get_interaction_effects,
    get_story_summary,
)


# --------------------------------------------------------------------------- #
# FB-6 / DD-1: reliability score provenance
# --------------------------------------------------------------------------- #
class TestComputeReliabilityScore:
    def test_real_r_squared_is_not_approximate(self):
        score, source, approximate = _compute_reliability_score({"stats": {"rsq": 0.91}})
        assert score == pytest.approx(0.91)
        assert source == "r_squared"
        assert approximate is False

    def test_r_squared_is_clamped_to_unit_interval(self):
        # Defensive clamp: an out-of-range R-squared must not leak through.
        score, source, _ = _compute_reliability_score({"stats": {"r2": 1.4}})
        assert score == 1.0
        assert source == "r_squared"
        score, source, _ = _compute_reliability_score({"stats": {"r_squared": -0.3}})
        assert score == 0.0
        assert source == "r_squared"

    def test_error_ratio_proxy_is_flagged_approximate(self):
        score, source, approximate = _compute_reliability_score(
            {"stats": {"rmse": 2.0, "mae": 1.5}}
        )
        assert score == pytest.approx(0.75)
        assert source == "error_ratio_proxy"
        assert approximate is True

    def test_no_metrics_returns_none_not_hardcoded_constant(self):
        # The whole point of the fix: NEVER return a fabricated 0.5.
        score, source, approximate = _compute_reliability_score({"stats": {}})
        assert score is None
        assert source == "unavailable"
        assert approximate is True

        score, source, approximate = _compute_reliability_score({})
        assert score is None
        assert source == "unavailable"
        assert approximate is True

    def test_no_metrics_score_is_never_the_old_default(self):
        # Belt-and-braces: prove the old hardcoded 0.5 is gone.
        score, _, _ = _compute_reliability_score({"stats": {"foo": "bar"}})
        assert score != 0.5

    def test_zero_rmse_is_guarded(self):
        score, source, _ = _compute_reliability_score({"stats": {"rmse": 0, "mae": 1}})
        assert score is None
        assert source == "unavailable"

    def test_list_stats_unwrapped(self):
        score, source, _ = _compute_reliability_score({"stats": [{"r_squared": 0.8}]})
        assert score == pytest.approx(0.8)
        assert source == "r_squared"

    def test_non_numeric_r_squared_falls_through_to_proxy(self):
        score, source, approximate = _compute_reliability_score(
            {"stats": {"rsq": "n/a", "rmse": 4.0, "mae": 2.0}}
        )
        assert score == pytest.approx(0.5)
        assert source == "error_ratio_proxy"
        assert approximate is True

    def test_summary_model_default_is_null_not_constant(self):
        # The pydantic schema must allow a null reliability_score.
        assert StorySummary.model_fields["reliability_score"].default is None


# --------------------------------------------------------------------------- #
# FB-4: interaction provenance flags
# --------------------------------------------------------------------------- #
def _seed_fallback_story(monkeypatch, *, with_data=True):
    """Register a story that has NO fitted ModelStory object (fallback path)."""
    df = None
    if with_data:
        df = pd.DataFrame(
            {
                "x1": [float(i) for i in range(40)],
                "x2": [float((i * 7) % 13) for i in range(40)],
                "x3": [float((i * 3) % 5) for i in range(40)],
                "y": [float(i) + float((i * 7) % 13) * 0.5 for i in range(40)],
            }
        )
    results = {
        "coefficients": [
            {"variable": "x1", "coefficient": 2.0},
            {"variable": "x2", "coefficient": 1.0},
            {"variable": "x3", "coefficient": 0.5},
        ],
        "stats": {"rmse": 2.0, "mae": 1.5},
    }
    stories = {
        "story-fallback": {
            "config": {"target_col": "y"},
            "data": df,
            "results": results,
            "story_object": None,
            "name": "fallback story",
        }
    }
    monkeypatch.setattr(story_mod, "_stories", stories)
    return "story-fallback"


def test_interactions_fallback_flagged_as_correlation_proxy(monkeypatch):
    """No fitted model -> correlation proxy, but EVERY item must be flagged."""
    sid = _seed_fallback_story(monkeypatch)
    results = asyncio.run(get_interaction_effects(sid, allow_approximate=True))
    assert isinstance(results, list)
    assert len(results) > 0, "expected at least one correlation-proxy interaction"
    for item in results:
        assert isinstance(item, InteractionEffect)
        assert item.source == "correlation_proxy"
        assert item.approximate is True
        # The narrative must disclose the approximation.
        assert "proxy" in (item.narrative or "").lower()


def test_interactions_disallow_approximate_returns_404(monkeypatch):
    """allow_approximate=false with no fitted model -> 404, not a proxy."""
    sid = _seed_fallback_story(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_interaction_effects(sid, allow_approximate=False))
    assert exc.value.status_code == 404
    assert "approximate" in exc.value.detail.lower()


def test_interactions_no_data_returns_empty(monkeypatch):
    """No data at all -> empty list (nothing to approximate)."""
    sid = _seed_fallback_story(monkeypatch, with_data=False)
    results = asyncio.run(get_interaction_effects(sid, allow_approximate=True))
    assert results == []


def test_interaction_effect_defaults_to_real_shap(monkeypatch):
    """A bare InteractionEffect (the real-SHAP path) is non-approximate."""
    eff = InteractionEffect(feature1="a", feature2="b", interaction_strength=0.4)
    assert eff.source == "shap"
    assert eff.approximate is False


# --------------------------------------------------------------------------- #
# FB-6/DD-1: summary endpoint surfaces provenance + null
# --------------------------------------------------------------------------- #
def test_summary_fallback_reliability_is_flagged(monkeypatch):
    """Fallback summary with only error metrics -> flagged error-ratio proxy."""
    sid = _seed_fallback_story(monkeypatch)
    summary = asyncio.run(get_story_summary(sid))
    assert isinstance(summary, StorySummary)
    assert summary.reliability_source == "error_ratio_proxy"
    assert summary.reliability_approximate is True
    assert summary.reliability_score == pytest.approx(0.75)


def test_summary_no_metrics_reliability_is_null(monkeypatch):
    """No metrics -> reliability_score is null + flagged unavailable."""
    stories = {
        "story-nometrics": {
            "config": {"target_col": "y"},
            "data": pd.DataFrame({"x1": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}),
            "results": {"coefficients": [{"variable": "x1", "coefficient": 1.0}]},
            "story_object": None,
            "name": "no metrics",
        }
    }
    monkeypatch.setattr(story_mod, "_stories", stories)
    summary = asyncio.run(get_story_summary("story-nometrics"))
    assert summary.reliability_score is None
    assert summary.reliability_source == "unavailable"
    assert summary.reliability_approximate is True
