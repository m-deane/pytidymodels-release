"""step_predictor_retain: keep predictors satisfying a boolean expression over filter scores."""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.filter_scores import compute_filter_scores
from py_recipes.steps.predictor_retain import StepPredictorRetain, evaluate_retain_expression


@pytest.fixture
def data():
    rng = np.random.default_rng(11)
    n = 200
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 6)})
    df["y"] = 2.0 * df["x1"] + 0.8 * df["x2"] ** 2 + 0.3 * df["x3"] + rng.normal(size=n)
    return df


COLS = [f"x{i}" for i in range(1, 6)]


def test_retain_keeps_exactly_the_expected_set(data):
    expr = "cor_pearson > 0.3 | cor_spearman > 0.25"
    step = StepPredictorRetain(expression=expr, outcome="y").prep(data)
    raw = compute_filter_scores(data, "y", ["cor_pearson", "cor_spearman"], columns=COLS)
    expected = [
        c for c in COLS if raw.loc[c, "cor_pearson"] > 0.3 or raw.loc[c, "cor_spearman"] > 0.25
    ]
    assert step.selected_features_ == expected
    assert expected  # the fixture has an informative predictor
    scores = step.scores_.set_index("variable")
    assert list(scores.columns) == ["cor_pearson", "cor_spearman", "retained"]
    assert scores.index.tolist() == COLS  # outcome never scored
    assert scores["retained"].tolist() == [c in expected for c in COLS]
    baked = step.bake(data)
    assert list(baked.columns) == expected + ["y"]


def test_retain_and_combination_with_info_score(data):
    # x2 enters y quadratically: high gain ratio but near-zero linear correlation.
    expr = "gain_ratio > 0.05 & cor_pearson < 0.2"
    step = StepPredictorRetain(expression=expr, outcome="y").prep(data)
    raw = compute_filter_scores(data, "y", ["gain_ratio", "cor_pearson"], columns=COLS)
    expected = [
        c for c in COLS if raw.loc[c, "gain_ratio"] > 0.05 and raw.loc[c, "cor_pearson"] < 0.2
    ]
    assert step.selected_features_ == expected
    assert "x2" in expected and "x1" not in expected


def test_minimize_score_in_expression(data):
    step = StepPredictorRetain(expression="aov_pval < 0.01", outcome="y").prep(data)
    raw = compute_filter_scores(data, "y", ["aov_pval"], columns=COLS)["aov_pval"]
    assert step.selected_features_ == [c for c in COLS if raw[c] < 0.01]


def test_r_style_operator_precedence():
    table = pd.DataFrame(
        {"cor_pearson": [0.5, 0.1, np.nan, 0.1], "roc_auc": [0.5, 0.7, 0.9, 0.55]},
        index=list("abcd"),
    )
    keep = evaluate_retain_expression("cor_pearson > 0.3 | roc_auc > 0.6", table)
    assert keep.tolist() == [True, True, True, False]
    keep = evaluate_retain_expression("cor_pearson > 0.3 & roc_auc > 0.6", table)
    assert keep.tolist() == [False, False, False, False]
    keep = evaluate_retain_expression("!(roc_auc > 0.6)", table)
    assert keep.tolist() == [True, False, False, True]
    keep = evaluate_retain_expression("0.05 < cor_pearson <= 0.5 and not roc_auc >= 0.7", table)
    assert keep.tolist() == [True, False, False, True]
    keep = evaluate_retain_expression("abs(roc_auc - 0.5) * 2 >= 0.2", table)
    assert keep.tolist() == [False, True, True, False]


def test_missing_score_comparisons_are_false():
    table = pd.DataFrame({"cor_pearson": [np.nan, 0.4]}, index=["a", "b"])
    assert evaluate_retain_expression("cor_pearson > 0.3", table).tolist() == [False, True]


@pytest.mark.parametrize(
    "expr, match",
    [
        ("", "non-empty"),
        ("bogus > 1", "unknown score"),
        ("cor_pearson > ", "could not parse"),
        ("__import__('os')", "unsupported syntax"),
        ("cor_pearson.real > 1", "unsupported syntax"),
        ("cor_pearson > 'a'", "unsupported syntax"),
        ("1 > 0", "at least one score"),
    ],
)
def test_invalid_expressions_raise(expr, match):
    with pytest.raises(ValueError, match=match):
        StepPredictorRetain(expression=expr)


def test_score_options_must_match_expression():
    with pytest.raises(ValueError, match="score_options"):
        StepPredictorRetain(expression="cor_pearson > 0.1", score_options={"imp_rf": {}})


def test_score_options_are_passed(data):
    step = StepPredictorRetain(
        expression="info_gain > 0", outcome="y", score_options={"info_gain": {"n_bins": 3}}
    ).prep(data)
    ref = compute_filter_scores(
        data, "y", ["info_gain"], columns=COLS, options={"info_gain": {"n_bins": 3}}
    )
    np.testing.assert_allclose(step.scores_["info_gain"].to_numpy(), ref["info_gain"].to_numpy())


def test_no_predictor_passes_warns_and_drops_all(data):
    step = StepPredictorRetain(expression="cor_pearson > 0.99", outcome="y")
    with pytest.warns(UserWarning, match="no predictor satisfies"):
        prepped = step.prep(data)
    assert prepped.selected_features_ == []
    assert list(prepped.bake(data).columns) == ["y"]


def test_prep_on_different_data_rescores(data):
    rng = np.random.default_rng(5)
    other = data.copy()
    other["y"] = 3.0 * other["x4"] + rng.normal(size=len(other))
    step = StepPredictorRetain(expression="cor_pearson > 0.5", outcome="y")
    first = step.prep(data)
    second = step.prep(other)
    assert first.selected_features_ == ["x1"]
    assert second.selected_features_ == ["x4"]
    # Unprepared spec is unchanged (prep returns a new instance).
    assert step._is_prepared is False


def test_front_door_default_selector_excludes_outcome_and_dates(data):
    df = data.copy()
    df["date"] = pd.date_range("2020-01-01", periods=len(df), freq="D")
    df["cat"] = np.where(df["x1"] > 0, "hi", "lo")
    rec = recipe(df, "y ~ .").step_predictor_retain(expression="cor_pearson > 0.5")
    prepped = rec.prep(df)
    step = prepped.prepared_steps[0]
    assert step.outcome == "y"
    assert step.scores_["variable"].tolist() == COLS  # numeric predictors only
    baked = prepped.bake(df)
    assert set(baked.columns) == {"x1", "y", "date", "cat"}


def test_step_is_supervised_for_workflows():
    from py_workflows.supervised_steps import _SUPERVISED_STEP_TYPE_NAMES
    from py_workflows.workflow import _step_is_supervised

    assert "StepPredictorRetain" in _SUPERVISED_STEP_TYPE_NAMES
    assert _step_is_supervised(StepPredictorRetain(expression="cor_pearson > 0.1"))


_PREP_LOG = []


class _RecordingRetain(StepPredictorRetain):
    """Real StepPredictorRetain that records each fold's prepared selection."""

    def prep(self, data, training=True):
        prepared = super().prep(data, training=training)
        if training:
            _PREP_LOG.append((len(data), tuple(prepared.selected_features_)))
        return prepared


def test_retain_rescored_per_fold_inside_fit_resamples():
    from py_parsnip import linear_reg
    from py_rsample import time_series_cv
    from py_tune import fit_resamples
    from py_workflows.workflow import Workflow

    rng = np.random.default_rng(21)
    n = 120
    df = pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)}
    )
    # Regime change: y follows x1 early and x2 late.
    y = np.where(np.arange(n) < 60, 3.0 * df["x1"], 3.0 * df["x2"])
    df["y"] = y + rng.normal(scale=0.3, size=n)
    df["date"] = pd.date_range("2021-01-01", periods=n, freq="D")

    rec = recipe(df, "y ~ x1 + x2 + x3")
    rec.add_step(
        _RecordingRetain(expression="cor_pearson > 0.6", outcome="y", columns=["x1", "x2", "x3"])
    )
    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
    cv = time_series_cv(
        df, date_column="date", initial=50, assess=20, skip=0, cumulative=False, slice_limit=3
    )

    _PREP_LOG.clear()
    results = fit_resamples(wf, cv)
    metrics = results.collect_metrics()
    assert len(metrics) > 0 and np.isfinite(metrics["value"].astype(float)).all()

    # Each fold re-scored on its own analysis rows: the logged selections are
    # exactly what a fresh prep on each fold's analysis set gives.
    expected = []
    for split in cv:
        analysis = split.analysis()
        sel = StepPredictorRetain(
            expression="cor_pearson > 0.6", outcome="y", columns=["x1", "x2", "x3"]
        ).prep(analysis)
        expected.append((len(analysis), tuple(sel.selected_features_)))
    assert sorted(_PREP_LOG) == sorted(expected)
    # The regime change makes the fold selections differ.
    assert len({kept for _, kept in _PREP_LOG}) > 1
