"""Regression tests for the py_story gaps logged while writing textbook chapters 27 and 72-75.

Every fixture is a real, seeded fit on the chapters' synthetic gasoline scenario (no mocks).
Each test names the gap it pins down in its docstring.
"""

import ast
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_story import ModelStory, StorySet
from py_workflows import workflow

FORMULA = "retail ~ brent + crack + stocks + util + demand"
UNITS = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%"}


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


def _specs():
    return {
        "linear": linear_reg(),
        "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression"),
    }


@pytest.fixture(scope="module")
def fits(train):
    return {k: workflow().add_formula(FORMULA).add_model(s).fit(train) for k, s in _specs().items()}


@pytest.fixture(scope="module")
def evaluated(train, test):
    """Fresh fits evaluated once on the held-out year (evaluate() mutates, so no sharing)."""
    out = {}
    for k, s in _specs().items():
        out[k] = (
            workflow().add_formula(FORMULA).add_model(s).fit(train).evaluate(test, inplace=True)
        )
    return out


@pytest.fixture(scope="module")
def lin_story(evaluated, train):
    return ModelStory(evaluated["linear"], train, "retail", feature_units=UNITS)


def _section(text, header, until):
    start = text.index(header)
    end = text.index(until, start) if until in text[start:] else len(text)
    return text[start:end]


# --- ModelStory.generate_executive_summary ----------------------------------------------------


def test_feature_count_is_the_whole_model_not_max_features(evaluated, train):
    """Gap 7: max_features=3 on a 5-predictor model said '3 predictor variables'."""
    story = ModelStory(evaluated["linear"], train, "retail", feature_units=UNITS)
    text = story.generate_executive_summary(max_features=3)
    assert "5 predictor variables" in text
    assert "uses 5 features in total" in text


def test_second_call_with_larger_max_features_is_not_cached_at_the_first(evaluated, train):
    """Gap 25: the importance table cached by the first call fixed max_features for good."""
    story = ModelStory(evaluated["linear"], train, "retail", feature_units=UNITS)
    three = story.generate_executive_summary(max_features=3)
    five = story.generate_executive_summary(max_features=5)
    drivers = lambda t: [  # noqa: E731
        ln for ln in _section(t, "KEY DRIVERS:", "\n\n").splitlines() if ln.startswith("[")
    ]
    assert len(drivers(three)) == 3
    assert len(drivers(five)) == 5


def test_workflow_fit_story_knows_its_model_type(evaluated, train):
    """Gap 8: WorkflowFit has no .spec/.model_fit, so the model type and mechanism were dropped."""
    story = ModelStory(evaluated["linear"], train, "retail", feature_units=UNITS)
    assert story._get_model_type() == "linear_reg"
    assert "HOW THE MODEL WORKS:" in story.generate_executive_summary()


def test_residual_paragraph_follows_the_requested_split(evaluated, train):
    """Gap 9: split='test' still described the pooled train+test residuals."""
    from py_story.narrative.model_narrator import ModelNarrator

    fit = evaluated["boost"]
    story = ModelStory(fit, train, "retail", feature_units=UNITS)
    outputs, _, _ = fit.extract_outputs()
    narrator = ModelNarrator(target_col="retail")
    for split in ("test", "train"):
        expected = narrator.narrate_residual_patterns(outputs[outputs["split"] == split])
        assert expected in story.generate_executive_summary(split=split)


def test_actionable_levers_does_not_overstate_domain_knowledge(evaluated, train):
    """Gap 10: one domain_knowledge string became 'levers that could be manipulated'."""
    story = ModelStory(
        evaluated["linear"],
        train,
        "retail",
        feature_units=UNITS,
        domain_knowledge={"stocks": "Stocks are a supply buffer"},
    )
    text = story.generate_executive_summary()
    block = _section(text, "ACTIONABLE LEVERS:", "\n\n\nMODEL").split("MODEL STRENGTHS")[0]
    assert "stocks" in block
    assert "could be manipulated" not in block
    assert "not been tested" in block or "test" in block.lower()


def test_causal_graph_argument_that_nothing_reads_warns(evaluated, train):
    """Gap 54: ModelStory(causal_graph=...) is stored and never read."""
    graph = pd.DataFrame({"source": ["brent"], "target": ["retail"], "strength": [0.5]})
    with pytest.warns(UserWarning, match="causal_graph"):
        ModelStory(evaluated["linear"], train, "retail", causal_graph=graph)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ModelStory(evaluated["linear"], train, "retail")


def test_split_all_is_documented_as_first_row():
    """Gap 26: split='all' does not pool; the first stats row (train) is quoted."""
    doc = ModelStory.generate_executive_summary.__doc__
    assert "first" in doc and "does not pool" in doc


# --- narrative pieces --------------------------------------------------------------------------


def test_mape_from_extract_outputs_is_a_percentage():
    """Gap 24: a long-format MAPE of 0.433 (percent) was printed as 43.3%."""
    from py_story.narrative.model_narrator import ModelNarrator

    stats = pd.DataFrame(
        {
            "metric": ["rmse", "mae", "mape", "rsq"],
            "value": [1.79, 1.2, 0.433, 0.995],
            "split": ["train"] * 4,
        }
    )
    text = ModelNarrator(target_col="retail").narrate_performance(
        stats=stats, target_stats={"mean": 300.0}
    )
    assert "0.4%" in text and "43.3%" not in text


def test_wide_fraction_mape_is_still_scaled():
    from py_story.narrative.model_narrator import ModelNarrator

    stats = pd.DataFrame({"r_squared": [0.9], "rmse": [2.0], "mape": [0.063]})
    text = ModelNarrator(target_col="retail").narrate_performance(
        stats=stats, target_stats={"mean": 100.0}
    )
    assert "6.3%" in text


def test_format_percentage_accepts_numpy_scalars():
    """Gap 27: float32 importances were rendered 'N/A' (np.float32 is not a float)."""
    from py_story.narrative.templates import format_percentage

    assert format_percentage(np.float32(0.5)) == "50%"
    assert format_percentage(np.int64(1)) == "100%"
    assert format_percentage(float("nan")) == "N/A"
    assert format_percentage("x") == "N/A"


def test_complex_shape_wording_does_not_assert_a_mechanism():
    """Gap 35: step noise in a tree PDP was narrated as 'multiple interacting mechanisms'."""
    import inspect as _inspect

    from py_story.narrative import feature_narrator

    src = _inspect.getsource(feature_narrator)
    assert "suggesting multiple interacting mechanisms" not in src


# --- importance / relationships ----------------------------------------------------------------


def test_importance_analyze_docstring_names_the_real_fallback_chain():
    """Gap 31: 'auto' goes SHAP -> permutation -> coefficients, not SHAP -> coefficients."""
    from py_story.analysis.importance import ImportanceAnalyzer

    doc = ImportanceAnalyzer.analyze.__doc__
    assert "permutation" in doc.split('"auto"')[1].split('"shap"')[0]


def test_ice_call_does_not_replace_the_cached_pdp_curves(evaluated, train):
    """Gap 32: analyze_relationships(method='ice') overwrote the curves other readers use."""
    story = ModelStory(evaluated["linear"], train, "retail", feature_units=UNITS)
    story.analyze_relationships(features=["stocks"], grid_resolution=8)
    before = story.relationships_to_dataframe()
    ice = story.analyze_relationships(features=["stocks"], method="ice", grid_resolution=8)
    assert any(c.startswith("obs_") for c in ice["stocks"].columns)
    after = story.relationships_to_dataframe()
    assert "effect" in after.columns
    pd.testing.assert_frame_equal(before, after)


def test_effect_range_sentence_quotes_the_grid_it_was_measured_on(evaluated, train):
    """Gap 33: 'across its full observed range' used the data min/max, not the PDP grid."""
    from py_story.analysis.relationships import RelationshipAnalyzer
    from py_story.narrative.feature_narrator import FeatureNarrator

    ra = RelationshipAnalyzer(evaluated["boost"], train, "retail")
    summary = ra.get_relationship_summary(["stocks"])
    row = summary.iloc[0]
    assert row["grid_min"] >= row["feature_min"] and row["grid_max"] <= row["feature_max"]
    pdp = ra.analyze(["stocks"], method="pdp")["stocks"]
    assert row["grid_min"] == pytest.approx(pdp["feature_value"].min())
    assert row["grid_max"] == pytest.approx(pdp["feature_value"].max())
    sentence = FeatureNarrator(
        target_col="retail", target_stats={"mean": 310.0}
    )._sentence_effect_range("stocks", row)
    assert f"{row['grid_min']:.2f}" in sentence
    assert "full observed range" not in sentence


# --- causal attribution -----------------------------------------------------------------------


def test_lag_heuristic_matches_lag_tokens_not_substrings(fits):
    """Gaps 50 and 11: 'flag_opec' contains 'lag_' and was classed as a temporal lag."""
    from py_story.analysis.causal_attribution import classify_relationship

    assert classify_relationship("flag_opec", fits["linear"], "retail") == "none"
    assert classify_relationship("opec_flag_1", fits["linear"], "retail") == "none"
    # G11: a name alone is not temporal precedence; only a recipe lag step builds one
    # (see tests/test_story/test_design_calls.py).
    assert classify_relationship("brent_lag_1", fits["linear"], "retail") == "none"
    assert classify_relationship("brent_t-1", fits["linear"], "retail") == "none"


def test_classify_relationship_docstring_does_not_promise_weak():
    """Gap 50: 'weak' is documented as a level but no branch returns it."""
    from py_story.analysis.causal_attribution import classify_relationship

    assert "weak" not in classify_relationship.__doc__.split("Returns")[1].split("Examples")[0]


# --- diagnostics -------------------------------------------------------------------------------


def test_pooled_split_residuals_warn(evaluated):
    """Gap 15: DiagnosticAnalyzer silently tested train and test residuals as one sample."""
    from py_story.analysis import DiagnosticAnalyzer

    outputs, coefs, _ = evaluated["linear"].extract_outputs()
    with pytest.warns(UserWarning, match="split"):
        DiagnosticAnalyzer(outputs, coefs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DiagnosticAnalyzer(outputs[outputs["split"] == "test"], coefs)


def test_influential_points_are_labelled_as_a_residual_screen(evaluated):
    """Gap 36: z**2/n > 4/n is |z| > 2, not Cook's distance (no leverage)."""
    from py_story.analysis import DiagnosticAnalyzer

    outputs, coefs, _ = evaluated["linear"].extract_outputs()
    d = DiagnosticAnalyzer(outputs[outputs["split"] == "train"], coefs)
    res = d.detect_influential_points()
    assert "standardized residual" in res["interpretation"]
    assert "Cook" not in res["interpretation"]
    assert "not Cook" in DiagnosticAnalyzer.detect_influential_points.__doc__


def test_vif_that_never_ran_is_not_a_pass(evaluated):
    """Gap 37: an all-NaN VIF column reported 'No significant multicollinearity'."""
    from py_story.analysis import DiagnosticAnalyzer

    outputs, coefs, _ = evaluated["boost"].extract_outputs()
    assert coefs["vif"].isna().all()
    res = DiagnosticAnalyzer(outputs[outputs["split"] == "train"], coefs).test_multicollinearity()
    assert res["passed"] is None
    assert "not" in res["message"].lower()


def test_recommendations_cover_influential_points(evaluated):
    """Gap 38: the summary said 'Fail' for influential points and the advice list was silent."""
    from py_story.analysis import DiagnosticAnalyzer

    outputs, coefs, _ = evaluated["boost"].extract_outputs()
    d = DiagnosticAnalyzer(outputs[outputs["split"] == "train"], coefs)
    d.run_all_tests()
    assert d.results["influential"]["passed"] is False
    assert any("influential" in r.lower() for r in d.get_recommendations())


# --- counterfactuals ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def obs(test):
    return test.iloc[10].drop(labels=["retail", "week"]), test.iloc[[10]]


def test_counterfactual_moves_toward_the_target_for_a_negative_slope(fits, obs):
    """Gap 13: the step used |gradient|, so a negative-slope input moved the wrong way."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["linear"].predict(frame)[".pred"].iloc[0])
    target = start + 10.0
    cf = generate_counterfactuals(
        fits["linear"],
        row,
        target,
        features_to_vary=["stocks"],
        n_counterfactuals=1,
        max_iterations=60,
    )
    final = float(cf["prediction"].iloc[0])
    assert abs(final - target) < abs(start - target)
    assert cf["stocks"].iloc[0] < row["stocks"]  # stocks has a negative coefficient


def test_counterfactual_gradients_are_measured_at_one_point(fits, obs):
    """Gap 55: each input's slope was measured after the previous input had already moved."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["linear"].predict(frame)[".pred"].iloc[0])
    cf = generate_counterfactuals(
        fits["linear"],
        row,
        start + 10.0,
        features_to_vary=["stocks", "util"],
        n_counterfactuals=1,
        max_iterations=1,
    )
    coefs = fits["linear"].extract_outputs()[1].set_index("variable")["coefficient"]
    d_stocks = float(cf["stocks"].iloc[0] - row["stocks"])
    d_util = float(cf["util"].iloc[0] - row["util"])
    # linear model: one step is 0.1 * slope * (1%-of-value delta cancels), so the steps are
    # proportional to the coefficients
    assert d_stocks / d_util == pytest.approx(coefs["stocks"] / coefs["util"], rel=1e-3)


def test_counterfactual_that_missed_the_target_says_so(fits, obs):
    """Gap 40: a zero-gradient tree search reported 'No significant changes needed'."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["boost"].predict(frame)[".pred"].iloc[0])
    cf = generate_counterfactuals(
        fits["boost"],
        row,
        start + 25.0,
        features_to_vary=["brent"],
        n_counterfactuals=1,
        max_iterations=20,
    )
    assert "target not reached" in cf["changes"].iloc[0].lower()
    assert "No significant changes needed" not in cf["changes"].iloc[0]


def test_counterfactual_miss_under_one_percent_still_says_so(fits, obs):
    """Gap 40 follow-up: the flag used a 1% relative gap while the search stops at 0.01
    absolute, so a small miss (here 1.0 on a target near 300) was reported as reached."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["linear"].predict(frame)[".pred"].iloc[0])
    desired = start + 1.0
    assert 1.0 < 0.01 * abs(desired)  # the old relative rule would not have flagged it
    cf = generate_counterfactuals(
        fits["linear"],
        row,
        desired,
        features_to_vary=["brent"],
        n_counterfactuals=1,
        max_iterations=0,
    )
    assert "target not reached" in cf["changes"].iloc[0].lower()


def test_counterfactual_overshoot_is_labelled_as_overshoot(fits, obs):
    """Gap 40 follow-up: a search that went past the target is not called 'not reached'."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["linear"].predict(frame)[".pred"].iloc[0])
    cf = generate_counterfactuals(
        fits["linear"],
        row,
        start + 4.0,
        features_to_vary=["brent"],
        n_counterfactuals=1,
        max_iterations=30,
    )
    final = float(cf["prediction"].iloc[0])
    assert final > start + 4.0 + 0.01  # the fixed step goes past the target
    assert cf["changes"].iloc[0].startswith("Overshot target")


def test_small_changes_that_reached_the_target_are_listed(fits, obs):
    """Gap 40: moving brent 2.75% to reach 300 was labelled 'No significant changes needed'."""
    from py_story.analysis import generate_counterfactuals

    row, frame = obs
    start = float(fits["linear"].predict(frame)[".pred"].iloc[0])
    cf = generate_counterfactuals(
        fits["linear"],
        row,
        start + 3.0,
        features_to_vary=["brent"],
        n_counterfactuals=1,
        max_iterations=200,
    )
    assert abs(float(cf["prediction"].iloc[0]) - (start + 3.0)) < 1.0
    assert "brent" in cf["changes"].iloc[0]


# --- time-varying importance -------------------------------------------------------------------


def test_time_varying_coefficients_method_runs(fits, gasoline):
    """Gap 14: method='coefficients' raised KeyError 'feature' (the column is 'variable')."""
    from py_story.analysis import analyze_time_varying_importance

    tv = analyze_time_varying_importance(
        fits["linear"],
        gasoline,
        date_col="week",
        target_col="retail",
        window_size="12 months",
        method="coefficients",
    )
    assert len(tv) > 0
    assert {"brent", "crack"} <= set(tv["feature"])


def test_time_varying_permutation_is_seeded_and_skips_the_date(fits, gasoline):
    """Gap 14: the date column was permuted too, and the shuffle used the unseeded global RNG."""
    from py_story.analysis import analyze_time_varying_importance

    runs = []
    for seed in (0, 1):
        np.random.seed(seed)
        runs.append(
            analyze_time_varying_importance(
                fits["linear"],
                gasoline,
                date_col="week",
                target_col="retail",
                window_size="12 months",
                method="permutation",
            )
        )
    pd.testing.assert_frame_equal(runs[0], runs[1])
    assert "week" not in set(runs[0]["feature"])


def test_unparseable_window_message_lists_the_units(fits, gasoline):
    """Gap 39: an unparseable size raised 'Cannot parse window size' without naming the units."""
    from py_story.analysis import analyze_time_varying_importance

    with pytest.raises(ValueError, match="month.*year.*week.*day"):
        analyze_time_varying_importance(
            fits["linear"],
            gasoline,
            date_col="week",
            target_col="retail",
            window_size="26 fortnights",
            method="coefficients",
        )


# --- StorySet ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def story_set(evaluated, train):
    stories = {}
    for k, f in evaluated.items():
        s = ModelStory(f, train, "retail", feature_units=UNITS)
        s.analyze_importance()
        stories[k] = s
    return StorySet.from_stories(stories, target_col="retail")


def test_compare_importance_std_is_across_models_only(story_set):
    """Gap 41: the row std included the 'mean' column as a fourth value."""
    cmp = story_set.compare_importance()
    models = [c for c in cmp.columns if c not in ("mean", "std", "rank")]
    np.testing.assert_allclose(cmp["std"], cmp[models].std(axis=1))


def test_feature_effect_agreement_uses_normalised_importance(story_set):
    """Gap 42: this block printed raw importance as a percentage; feature blocks print max-normalised."""
    text = story_set.generate_consensus_story()
    cmp = story_set.compare_importance(normalize=True)
    block = text[text.index("## Feature Effect Agreement") :]
    top = cmp.index[0]
    for model in ("linear", "boost"):
        assert f"{model}: {cmp.loc[top, model] * 100:.1f}%" in block


def test_consensus_names_the_model_type_for_workflow_fits(story_set):
    """Gap 43: the suitability sentence read fit.spec, which WorkflowFit lacks."""
    text = story_set.generate_consensus_story()
    assert "nonlinearity or feature interactions" in text


def test_consensus_interpretation_does_not_promise_causality(story_set):
    """Gap 44: fixed text called stable features 'robust predictive/causal relationships'."""
    text = story_set.generate_consensus_story()
    tail = text[text.index("## Interpretation") :]
    assert "robust predictive/causal" not in tail
    assert "does not show causation" in tail
    assert "Causal analysis and experimentation" not in tail


def test_consensus_performance_names_the_split(train, story_set):
    """Gap 12: the performance table did not say whether it quoted train or test numbers."""
    held = story_set.generate_consensus_story()
    assert "test split" in held[held.index("## Performance Comparison") :]
    stories = {}
    for k, spec in _specs().items():
        fit = workflow().add_formula(FORMULA).add_model(spec).fit(train)  # never evaluated
        s = ModelStory(fit, train, "retail")
        s.analyze_importance()
        stories[k] = s
    text = StorySet.from_stories(stories, target_col="retail").generate_consensus_story()
    section = text[text.index("## Performance Comparison") :]
    assert "training split" in section and "in-sample" in section


def test_consensus_split_sentence_omitted_when_no_split_is_known(story_set, monkeypatch):
    """Gap 12 follow-up: with no split column, {None} is truthy and printed an empty
    'differ by model ()' sentence."""
    import py_story.story as story_mod

    monkeypatch.setattr(story_mod, "_stats_split", lambda stats: None)
    section = story_set.generate_consensus_story()
    section = section[section.index("## Performance Comparison") :]
    assert "differ by model" not in section
    assert "()" not in section


def test_consensus_split_sentence_names_unknown_splits(story_set, monkeypatch):
    """Gap 12 follow-up: a model with no known split is labelled, not silently dropped."""
    import py_story.story as story_mod

    first = next(iter(story_set.stories))
    calls = {"n": 0}

    def fake_split(stats):
        calls["n"] += 1
        return "test" if calls["n"] == 1 else None

    monkeypatch.setattr(story_mod, "_stats_split", fake_split)
    section = story_set.generate_consensus_story()
    section = section[section.index("## Performance Comparison") :]
    assert "differ by model" in section
    assert f"{first}: test" in section and "unknown" in section


def test_generate_all_stories_maximize_is_documented_as_ignored():
    """Gap 56: maximize= is accepted but never passed to rank_results."""
    doc = StorySet.generate_all_stories.__doc__
    assert "ignored" in doc.split("maximize")[1].split("domain_knowledge")[0].lower()


# --- LLM narrative guard -----------------------------------------------------------------------


def test_guard_catches_a_flipped_sign():
    """Gaps 51 and 57: R2 0.90 -> -0.90 passed because the regex dropped the minus sign."""
    from py_story.llm import check_enhanced_narrative

    assert not check_enhanced_narrative("R² = 0.90", "R² = -0.90", ()).ok
    assert not check_enhanced_narrative("R² = 0.90", "R² = −0.90", ()).ok
    assert check_enhanced_narrative("R² = -0.90", "R² = -0.90", ()).ok
    # a range or a hyphenated word is not a sign
    assert check_enhanced_narrative("from 5 to 10", "from 5-10", ()).ok


def test_basic_recommendations_do_not_claim_action_levers():
    """Gap 52: the no-LLM fallback called domain-knowledge features 'action levers'."""
    from py_story.llm.narrative_enhancer import NarrativeEnhancer

    enhancer = NarrativeEnhancer.__new__(NarrativeEnhancer)
    text = enhancer._generate_basic_recommendations(["stocks"], "gasoline retail model")
    assert "can be used as action levers" not in text
    assert "candidate" in text
    prompt = enhancer._build_recommendations_prompt(["stocks"], "ctx", "executive")
    assert "actionable levers" not in prompt


# --- exports -----------------------------------------------------------------------------------


def test_pdf_fallback_uses_html_extension_whatever_the_case(lin_story, tmp_path):
    """Gap 45: '.PDF' was not matched by replace('.pdf', '.html'), so HTML was written to a .PDF."""
    pytest.importorskip("plotly")
    try:
        import weasyprint  # noqa: F401

        pytest.skip("weasyprint installed: no HTML fallback")
    except ImportError:
        pass
    from py_story.export import generate_pdf_report

    for name in ("desk_report.PDF", "no_extension"):
        with pytest.warns(UserWarning, match="WeasyPrint"):
            path = generate_pdf_report(lin_story, str(tmp_path / name))
        assert path.endswith(".html")
        assert open(path, encoding="utf-8").read().lstrip().startswith("<!DOCTYPE html>")
        assert not (tmp_path / name).exists()


def test_export_docstrings_name_functions_that_exist():
    """Gap 49: the module docstrings showed story.export_pptx / export_pdf, which do not exist."""
    from py_story.export import pdf_report, pptx_report

    assert not hasattr(ModelStory, "export_pptx") and not hasattr(ModelStory, "export_pdf")
    assert "story.export_pptx" not in pptx_report.__doc__
    assert "story.export_pdf" not in pdf_report.__doc__


def test_html_recommendation_does_not_call_moderate_evidence_high_confidence():
    """Gap 46: a feature whose only evidence is one domain_knowledge string was a 'High Confidence Action'."""
    from py_story.export import html_report

    src = inspect.getsource(html_report)
    assert "High Confidence Actions" not in src
    assert "as an actionable lever for intervention" not in src


def test_dash_callbacks_import_dcc():
    """Gap 53: update_tab returns dcc.Graph but _register_callbacks never imported dcc.

    dash is not a test dependency, so the check reads the source.
    """
    from py_story.dash import interactive_dashboard as mod

    tree = ast.parse(inspect.getsource(mod))
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        if fn.name not in ("_register_callbacks", "_register_comparison_callbacks"):
            continue
        used = {
            n.value.id
            for n in ast.walk(fn)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
        }
        imported = {
            a.asname or a.name
            for n in ast.walk(fn)
            if isinstance(n, ast.ImportFrom)
            for a in n.names
        }
        for needed in ("dcc", "html"):
            if needed in used:
                assert needed in imported, f"{fn.name} uses {needed} without importing it"
