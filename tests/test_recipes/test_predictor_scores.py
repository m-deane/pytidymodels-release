"""Filtro-style score objects and the R predictor-selection names."""

import numpy as np
import pandas as pd

from py_recipes import recipe, score_corr, score_mutual_info, score_variance
from py_workflows.supervised_steps import _SUPERVISED_STEP_TYPE_NAMES


def _frame():
    rng = np.random.default_rng(0)
    x1 = np.linspace(-1.0, 1.0, 40)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": rng.normal(size=40),
            "x3": rng.normal(scale=0.01, size=40),
            "y": 3.0 * x1 + rng.normal(scale=0.05, size=40),
        }
    )


def _kept(data, method_name, **kwargs):
    prepared = getattr(recipe(), method_name)(**kwargs).prep(data)
    return list(prepared.steps[0].selected_features_)


def test_score_result_ranks_the_signal():
    data = _frame()
    result = score_corr(data, ["x1", "x2", "x3"], "y")
    assert result.name == "corr"
    assert result.direction == "maximize"
    assert list(result.scores.columns) == ["corr"]
    assert result.fallback is False
    assert result.scores.loc["x1", "corr"] > result.scores.loc["x2", "corr"]
    variance = score_variance(data, ["x1", "x2"], "y")
    info = score_mutual_info(data, ["x1", "x2"], "y")
    assert variance.direction == "maximize"
    assert info.name == "mutual_info"
    assert list(variance.scores.index) == ["x1", "x2"]


def test_constant_correlation_is_a_fallback():
    data = _frame()
    data["flat"] = 1.0
    result = score_corr(data, ["x1", "flat"], "y")
    assert result.fallback is True
    assert np.isnan(result.scores.loc["flat", "corr"])


def test_wrappers_match_step_select_auto():
    data = _frame()
    kwargs = {"scores": ["corr", "variance"], "top_n": 2, "outcome": "y"}
    auto = _kept(data, "step_select_auto", **kwargs)
    assert _kept(data, "step_predictors_best", **kwargs) == auto
    assert _kept(data, "step_predictors_desirability", **kwargs) == auto
    assert _kept(data, "step_predictor_best", **kwargs) == auto
    assert _kept(data, "step_predictor_desirability", **kwargs) == auto


def test_desirability_defaults_to_the_three_scores():
    step = recipe().step_predictors_desirability(top_n=1, outcome="y").steps[0]
    assert step.scores == ["corr", "variance", "mutual_info"]
    best = recipe().step_predictors_best(top_n=1, outcome="y").steps[0]
    assert best.scores == ["corr"]


def test_wrapper_is_supervised_and_skips_assessment_rows():
    data = _frame()
    step = recipe().step_predictors_best(scores=["corr"], top_n=1, outcome="y").steps[0]
    assert step.is_supervised is True
    assert step.__class__.__name__ == "StepSelectAuto"
    assert "StepSelectAuto" in _SUPERVISED_STEP_TYPE_NAMES
    held_out = step.prep(data, training=False)
    baked = held_out.bake(data)
    assert list(baked.columns) == list(data.columns)
