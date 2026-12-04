"""Chapters 98-104 teach library names that no earlier chapter taught."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "textbook" / "textbook" / "chapters"
DOCS_EXAMPLES = ROOT / "docs" / "examples"

# chapter file -> (docs example page, {source file that defines the name: [names]})
CHAPTERS = {
    "98-likelihood-encodings-and-embeddings.md": (
        "likelihood_encodings_and_embeddings",
        {
            "py_recipes/front_door/encoding.py": [
                "step_lencode_bayes",
                "step_lencode_glm",
                "step_lencode_mixed",
            ],
            "py_recipes/front_door/feature_engineering.py": ["step_pca_sparse", "step_umap"],
        },
    ),
    "99-the-opt-spec-verb-api.md": (
        "opt_spec_verb_api",
        {"py_optimize/__init__.py": ["opt_spec", "OptSpec"]},
    ),
    "100-simulating-trades-from-signals.md": (
        "simulating_trades_from_signals",
        {
            "py_signals/__init__.py": [
                "simulate_trades",
                "random_entry_baseline",
                "default_trade_params",
                "split_as_of_dates",
                "TradeResult",
            ]
        },
    ),
    "101-calibrators-forecast-comparison-and-unrankable-metrics.md": (
        "calibrators_and_forecast_comparison",
        {
            "py_workflows/__init__.py": ["Calibrator", "cal_apply"],
            "py_backtest/backtest_results.py": ["diebold_mariano_test"],
            "py_yardstick/__init__.py": [
                "roc_curve",
                "residual_lag1",
                "TARGET_VALUED_METRICS",
                "DIAGNOSTIC_METRICS",
            ],
        },
    ),
    "102-nested-tuning-with-every-tuner.md": (
        "nested_tuning_with_every_tuner",
        {
            "py_tune/__init__.py": [
                "nested_tune_genetic",
                "nested_tune_race_win_loss",
                "nested_tune_sim_anneal",
                "NestedFinalFit",
                "TUNERS",
                "calculate_resample_weights",
            ]
        },
    ),
    "103-multi-series-recursion-and-causal-volatility.md": (
        "multi_series_recursion_and_causal_volatility",
        {
            "py_parsnip/engines/__init__.py": ["skforecast_multiseries"],
        },
    ),
    "104-model-cards-monitoring-data-and-overlap.md": (
        "model_cards_monitoring_and_overlap",
        {
            "py_mlflow/__init__.py": [
                "create_model_card",
                "create_monitoring_dashboard_data",
                "validate_model_exists",
            ],
            "py_causal/__init__.py": ["overlap_plot"],
        },
    ),
}


def _has(name, text):
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text) is not None


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
def test_chapter_teaches_names_the_library_defines(chapter):
    text = (CANON / chapter).read_text(encoding="utf-8")
    _example, sources = CHAPTERS[chapter]
    for source, names in sources.items():
        library = (ROOT / source).read_text(encoding="utf-8")
        for name in names:
            assert _has(name, library), f"{name} is no longer in {source}"
            assert _has(name, text), f"{chapter} does not mention {name}"


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
def test_chapter_has_the_standard_sections_and_a_docs_example(chapter):
    text = (CANON / chapter).read_text(encoding="utf-8")
    number = chapter.split("-", 1)[0]
    assert text.startswith(f"# Chapter {number}: ")
    for heading in ("## Learning Objectives", "## Common mistakes", "## Summary", "## Exercises"):
        assert heading in text, f"{chapter} has no {heading}"
    assert "!!! " not in text
    example, _sources = CHAPTERS[chapter]
    page = DOCS_EXAMPLES / f"{example}.rst"
    assert page.is_file(), f"docs/examples/{example}.rst is missing"
    assert f"Chapter {number}" in page.read_text(encoding="utf-8")
    index = (ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    assert f"examples/{example}\n" in index


def test_stale_gap_notes_are_gone():
    for name, phrase in (
        ("16-dimensionality-reduction.md", "does not currently include UMAP"),
        ("17-encoding-categorical-data.md", "does not currently include target encoding"),
    ):
        assert phrase not in (CANON / name).read_text(encoding="utf-8")
    catalog = (CANON / "36-the-model-catalog-in-depth.md").read_text(encoding="utf-8")
    assert "`skforecast` only" not in catalog
