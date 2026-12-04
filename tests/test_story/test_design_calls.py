"""Tests for the accepted design decisions on py_story (G11, G16, G17, G28, G29, G30, G34,
G39, G47, G48) and the partial fixes that follow from them (G12, G36, G52).

Every fixture is a real, seeded fit on the chapters' synthetic gasoline scenario (no mocks).
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_recipes import recipe
from py_story import ModelStory
from py_story.narrative.feature_narrator import FeatureNarrator
from py_workflows import workflow

FORMULA = "retail ~ brent + crack + stocks + util + demand"


def _gasoline():
    rng = np.random.default_rng(1307)
    n = 260
    week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
    season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)
    brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)
    crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)
    stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)
    util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)
    demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)
    retail = (
        95.0
        + 2.38 * brent
        + 1.9 * crack
        - 0.35 * (stocks - 232.0)
        + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5
        - 1.2 * (util - 90.0)
        + rng.normal(0, 4.0, n)
    )
    return pd.DataFrame(
        {
            "week": week,
            "retail": retail,
            "brent": brent,
            "crack": crack,
            "stocks": stocks,
            "util": util,
            "demand": demand,
        }
    )


@pytest.fixture(scope="module")
def gasoline():
    return _gasoline()


@pytest.fixture(scope="module")
def train(gasoline):
    return gasoline.iloc[:208].copy()


@pytest.fixture(scope="module")
def test(gasoline):
    return gasoline.iloc[208:].copy()


@pytest.fixture(scope="module")
def linear_fit(train):
    return workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train)


@pytest.fixture(scope="module")
def evaluated(train, test):
    fit = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # the default of inplace is G6's subject
        return fit.evaluate(test)


# --- G11: temporal precedence comes from a recipe lag step, not a name -----------------------


def test_g11_lag_named_formula_term_is_not_causal_evidence(linear_fit):
    from py_story.analysis.causal_attribution import classify_relationship

    assert classify_relationship("brent_lag_1", linear_fit, "retail") == "none"


def test_g11_recipe_lag_column_keeps_temporal_evidence(train):
    from py_story.analysis.causal_attribution import CausalAnalyzer

    rec = recipe(train, "retail ~ brent + crack").step_lag(["brent"], lags=[1]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    table = CausalAnalyzer(fit, "retail").classify_relationships(["brent_lag_1", "crack", "flag_x"])
    by = table.set_index("feature")
    assert by.loc["brent_lag_1", "causal_evidence"] == "moderate"
    assert by.loc["brent_lag_1", "causal_source"] == "temporal"
    assert by.loc["crack", "causal_evidence"] == "none"
    assert by.loc["flag_x", "causal_evidence"] == "none"


# --- G16: strict narrative guard -------------------------------------------------------------

SOURCE = (
    "KEY DRIVERS:\nBrent is associated with higher retail. Causality not established.\n"
    "Changing these variables has not been tested."
)


def test_g16_default_guard_still_passes_a_causal_upgrade():
    from py_story.llm import check_enhanced_narrative

    rewrite = "KEY DRIVERS:\nBrent drives retail."
    assert check_enhanced_narrative(SOURCE, rewrite).ok


def test_g16_strict_guard_rejects_a_causal_verb_the_source_lacks():
    from py_story.llm import check_enhanced_narrative

    rewrite = (
        "KEY DRIVERS:\nBrent drives higher retail. Causality not established.\n"
        "Changing these variables has not been tested."
    )
    result = check_enhanced_narrative(SOURCE, rewrite, strict=True)
    assert not result.ok
    assert result.new_causal_verbs == ["drive"]


def test_g16_strict_guard_rejects_a_dropped_caveat():
    from py_story.llm import check_enhanced_narrative

    rewrite = (
        "KEY DRIVERS:\nBrent is associated with higher retail.\n"
        "Changing these variables has not been tested."
    )
    result = check_enhanced_narrative(SOURCE, rewrite, strict=True)
    assert not result.ok
    assert result.dropped_caveats == ["causality not established"]


def test_g16_strict_guard_accepts_a_faithful_rewrite_and_a_verb_the_source_uses():
    from py_story.llm import check_enhanced_narrative

    faithful = (
        "KEY DRIVERS:\nHigher Brent goes with higher retail. Causality not established.\n"
        "Nobody has tested changing these variables - it has not been tested."
    )
    assert check_enhanced_narrative(SOURCE, faithful, strict=True).ok
    # "DRIVERS" (a noun) is not a causal verb
    assert check_enhanced_narrative("KEY DRIVERS: Brent.", "KEY DRIVERS: Brent.", strict=True).ok
    # a verb already in the source is allowed back
    src = "Brent drives retail in this scenario."
    assert check_enhanced_narrative(src, "In this scenario Brent drives retail.", strict=True).ok


def test_g16_enhancer_passes_strict_through(monkeypatch):
    from py_story.llm import NarrativeEnhancer

    enhancer = NarrativeEnhancer(backend=None, strict_guard=True)
    out = enhancer._guarded(SOURCE, "KEY DRIVERS:\nBrent drives retail.", None, "summary")
    assert out == SOURCE
    assert enhancer.last_guard_result is not None and not enhancer.last_guard_result.ok


# --- G17: PDF export falls back with a warning in both places --------------------------------


def _block_weasyprint(monkeypatch):
    real_import = __import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "weasyprint":
            raise ImportError("no weasyprint")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", guarded)


def test_g17_variable_report_pdf_falls_back_to_html(monkeypatch, train):
    from py_story import variable_report

    _block_weasyprint(monkeypatch)
    with pytest.warns(UserWarning, match="HTML"):
        out = variable_report(train, "brent", target="retail", output="pdf")
    assert isinstance(out, str) and "<html" in out.lower()


def test_g17_generate_pdf_report_warns_and_returns_the_written_path(
    monkeypatch, tmp_path, evaluated, train
):
    from py_story.export import generate_pdf_report

    _block_weasyprint(monkeypatch)
    story = ModelStory(evaluated, train, "retail")
    with pytest.warns(UserWarning, match="instead of"):
        path = generate_pdf_report(story, str(tmp_path / "r.pdf"))
    assert path.endswith("r.html")
    assert (tmp_path / "r.html").exists()


# --- G28: the size is printed next to the direction ------------------------------------------


def test_g28_direction_clause_prints_the_effect_size():
    narrator = FeatureNarrator("retail")
    row = pd.Series(
        {
            "effect_direction": "negative",
            "effect_range": 1.0,
            "slope": -0.05,
            "feature_min": 8.0,
            "feature_max": 10.0,
        }
    )
    clause = narrator._brief_direction_clause("demand", row)
    assert clause == (
        "Higher demand is associated with lower retail, by about 1.00 over its effect curve."
    )


def test_g28_summary_clauses_carry_a_size(evaluated, train):
    story = ModelStory(evaluated, train, "retail")
    text = story.generate_executive_summary()
    assert re.search(
        r"associated with (higher|lower) retail, by about [\d.,]+ over its effect curve", text
    )


# --- G29: coefficient importance does not depend on units ------------------------------------


def test_g29_coefficient_importance_ranks_independently_of_units(train):
    from py_story.analysis.importance import ImportanceAnalyzer

    rescaled = train.copy()
    rescaled["brent"] = rescaled["brent"] * 1000.0  # same series, stored in 1/1000 units
    fit_a = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train)
    fit_b = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(rescaled)
    a = ImportanceAnalyzer(fit_a, train, "retail").analyze(method="coefficients")
    b = ImportanceAnalyzer(fit_b, rescaled, "retail").analyze(method="coefficients")
    assert list(a["feature"]) == list(b["feature"])
    np.testing.assert_allclose(a["importance"].to_numpy(), b["importance"].to_numpy(), rtol=1e-6)
    assert set(a["importance_basis"]) == {"standardized_coefficient"}
    # the raw |coefficient| is still reported
    assert (a["coefficient_abs"] > 0).all()


def test_g29_standardised_importance_is_coefficient_times_std(linear_fit, train):
    from py_story.analysis.importance import ImportanceAnalyzer

    table = ImportanceAnalyzer(linear_fit, train, "retail").analyze(method="coefficients")
    row = table.set_index("feature").loc["crack"]
    assert row["importance"] == pytest.approx(abs(row["coefficient"]) * train["crack"].std())


# --- G30: share-of-total category next to the rank band --------------------------------------


def test_g30_importance_table_has_a_share_based_category():
    from py_story.analysis.importance import ImportanceAnalyzer

    analyzer = ImportanceAnalyzer(None, pd.DataFrame(), "y")
    frame = pd.DataFrame({"feature": list("abcde"), "importance": [0.2, 0.2, 0.2, 0.2, 0.2]})
    out = analyzer._rank_and_categorize(frame, None)
    assert out["importance_share"].sum() == pytest.approx(1.0)
    # the rank band still forces a "critical" tier on equal features
    assert (out["importance_category"] == "critical").sum() == 1
    # the share column does not
    assert set(out["importance_category_share"]) == {"moderate"}

    skewed = pd.DataFrame({"feature": list("abc"), "importance": [0.7, 0.2, 0.1]})
    out = analyzer._rank_and_categorize(skewed, None)
    assert list(out["importance_category_share"]) == ["critical", "moderate", "moderate"]


def test_g30_narrator_uses_the_share_category():
    narrator = FeatureNarrator("retail")
    table = pd.DataFrame(
        {
            "feature": list("abcde"),
            "importance": [0.2] * 5,
            "rank": [1, 2, 3, 4, 5],
            "importance_category": ["critical", "moderate", "moderate", "minor", "minor"],
            "importance_category_share": ["moderate"] * 5,
        }
    )
    sentence = narrator._sentence_importance("a", table.iloc[0], table)
    assert "a critical feature" not in sentence
    assert "moderately important" in sentence


# --- G34: relationship_type does not flip with grid_resolution -------------------------------


def test_g34_relationship_type_is_independent_of_grid_resolution(train):
    from py_story.analysis.relationships import RelationshipAnalyzer

    boost_fit = (
        workflow()
        .add_formula(FORMULA)
        .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression"))
        .fit(train)
    )
    seen = set()
    for resolution in (8, 12, 50):
        analyzer = RelationshipAnalyzer(boost_fit, train, "retail")
        df = analyzer.analyze(["stocks"], method="pdp", grid_resolution=resolution)["stocks"]
        seen.add(
            (
                df["relationship_type"].iloc[0],
                round(float(df["linear_r_squared"].iloc[0]), 6),
                round(float(df["slope"].iloc[0]), 6),
            )
        )
    assert len(seen) == 1, seen


# --- G39: windows reach the last weeks; 'weeks' parses ---------------------------------------


def test_g39_last_window_ends_on_the_final_date(train):
    from py_story.analysis.time_varying import _create_rolling_windows

    windows = _create_rolling_windows(train, "week", "26 weeks")
    assert windows[-1][0] == train["week"].max()
    ends = [end for end, _ in windows]
    assert ends == sorted(ends)
    # the final weeks are covered by the last window
    assert windows[-1][1]["week"].max() == train["week"].max()


def test_g39_weeks_unit_runs_end_to_end(linear_fit, train):
    from py_story.analysis import analyze_time_varying_importance

    out = analyze_time_varying_importance(
        linear_fit,
        train,
        date_col="week",
        target_col="retail",
        window_size="52 weeks",
        method="coefficients",
    )
    assert not out.empty
    assert out["date"].max() == train["week"].max()


# --- G47: offline report inlines plotly.js ---------------------------------------------------


def test_g47_offline_report_inlines_plotly(tmp_path, evaluated, train):
    story = ModelStory(evaluated, train, "retail")
    online = story.export_report(str(tmp_path / "on.html"))
    offline = story.export_report(str(tmp_path / "off.html"), offline=True)
    online_text = (tmp_path / "on.html").read_text(encoding="utf-8")
    offline_text = (tmp_path / "off.html").read_text(encoding="utf-8")
    assert "cdn.plot.ly" in online_text
    assert "cdn.plot.ly/plotly" not in offline_text
    assert len(offline_text) > len(online_text) + 1_000_000
    assert online.endswith("on.html") and offline.endswith("off.html")


# --- G48: PPTX summary is split across slides and uses the body placeholder ------------------


def test_g48_summary_is_split_and_placeholders_are_filled(tmp_path, evaluated, train):
    pptx = pytest.importorskip("pptx")
    from py_story.export import generate_pptx_report
    from py_story.export.pptx_report import MAX_SLIDE_CHARS

    story = ModelStory(evaluated, train, "retail")
    path = generate_pptx_report(story, str(tmp_path / "s.pptx"))
    prs = pptx.Presentation(path)
    titles = [s.shapes.title.text for s in prs.slides if s.shapes.title is not None]
    summary_slides = [t for t in titles if t.startswith("Executive Summary")]
    assert len(summary_slides) > 1
    assert all("of" in t for t in summary_slides)
    for slide in prs.slides:
        for shape in slide.placeholders:
            if shape.has_text_frame and shape.placeholder_format.idx == 1:
                text = shape.text_frame.text
                if slide.shapes.title is not None and slide.shapes.title.text.startswith(
                    ("Executive Summary", "Feature Deep Dive")
                ):
                    assert text.strip(), "empty body placeholder"
                    assert len(text) <= MAX_SLIDE_CHARS + 600
        # no overlay textbox next to an empty placeholder on the text slides
        if slide.shapes.title is not None and slide.shapes.title.text.startswith(
            "Executive Summary"
        ):
            assert not [s for s in slide.shapes if s.shape_type == 17]  # MSO_SHAPE_TYPE.TEXT_BOX


# --- G52: enhance_recommendations output goes through the guard ------------------------------


def test_g52_llm_recommendation_with_a_new_number_falls_back_to_the_basic_text(monkeypatch):
    from py_story.llm import NarrativeEnhancer

    enhancer = NarrativeEnhancer(backend=None)
    enhancer.backend, enhancer.client = "anthropic", object()
    basic = enhancer._generate_basic_recommendations(["brent"], "a retail model")
    monkeypatch.setattr(
        enhancer, "_call_llm", lambda prompt: "Raise brent by 37 percent to lift retail."
    )
    assert enhancer.enhance_recommendations(["brent"], "a retail model") == basic
    assert enhancer.last_guard_result is not None and not enhancer.last_guard_result.ok


def test_g52_strict_guard_rejects_a_causal_upgrade_in_recommendations(monkeypatch):
    from py_story.llm import NarrativeEnhancer

    enhancer = NarrativeEnhancer(backend=None, strict_guard=True)
    enhancer.backend, enhancer.client = "anthropic", object()
    basic = enhancer._generate_basic_recommendations(["brent"], "a retail model")
    monkeypatch.setattr(enhancer, "_call_llm", lambda prompt: "Brent drives retail. Act on it.")
    assert enhancer.enhance_recommendations(["brent"], "a retail model") == basic


# --- G12: generate_all_stories takes feature_units and test_data -----------------------------


def test_g12_generate_all_stories_passes_units_and_evaluates(train, test):
    from py_rsample import vfold_cv
    from py_story import StorySet
    from py_workflowsets import WorkflowSet

    wfs = WorkflowSet.from_cross(preproc=[FORMULA], models=[linear_reg()])
    results = wfs.fit_resamples(vfold_cv(train, v=3, seed=1307))
    story_set = StorySet(results, train, "retail")
    stories = story_set.generate_all_stories(
        top_n=1, feature_units={"brent": "$/bbl"}, test_data=test
    )
    story = next(iter(stories.values()))
    assert story.feature_units == {"brent": "$/bbl"}
    outputs, _, _ = story.fit.extract_outputs()
    assert "test" in set(outputs["split"])
