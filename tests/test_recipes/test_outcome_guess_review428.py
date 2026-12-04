"""Review-428 regression: the ``y``/``target``/``outcome`` guess must not pick
a predictor as the outcome.

Before the fix ``select_auto._outcome_name`` (shared by
``StepPredictorRetain``) returned the first conventional name present, and
``Recipe._resolve_outcome_name`` did the same even when the formula declared a
different outcome. A predictor called ``y`` was then scored as the outcome.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.errors import MissingOutcomeError
from py_recipes.steps.predictor_retain import StepPredictorRetain
from py_recipes.steps.select_auto import StepSelectAuto, _outcome_name


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"y": rng.normal(size=n), "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["sales"] = 2.0 * d["x1"] + rng.normal(size=n) * 0.1
    return d


def test_standalone_guess_refuses_column_named_as_predictor():
    d = _frame()[["y", "x1", "x2"]]
    step = StepPredictorRetain(expression="cor_pearson > 0.0", columns=["y", "x1", "x2"])
    with pytest.raises(ValueError, match="named in columns="):
        step.prep(d)
    auto = StepSelectAuto(scores=["corr"], top_n=1, columns=["y", "x1"])
    with pytest.raises(ValueError, match="named in columns="):
        auto.prep(d)


def test_standalone_guess_refuses_ambiguous_names():
    d = _frame()[["y", "x1", "x2"]].assign(target=1.0)
    with pytest.raises(ValueError, match="several conventional outcome names"):
        _outcome_name(d)
    with pytest.raises(ValueError, match="several conventional outcome names"):
        StepPredictorRetain(expression="cor_pearson > 0.0").prep(d)


def test_standalone_unambiguous_guess_still_works():
    d = _frame()[["y", "x1", "x2"]]
    assert _outcome_name(d) == "y"
    prepped = StepPredictorRetain(expression="cor_pearson > -1.0").prep(d)
    assert prepped.outcome == "y"


def test_recipe_does_not_guess_predictor_when_formula_outcome_missing():
    d = _frame()
    rec = recipe(d, "sales ~ y + x1 + x2")
    assert rec._resolve_outcome_name(d.drop(columns="sales")) is None
    rec = rec.step_predictor_retain(expression="cor_pearson > 0.0")
    with pytest.raises((MissingOutcomeError, ValueError)):
        rec.prep(d.drop(columns="sales"))


def test_recipe_keeps_conventional_name_on_formula_lhs():
    d = _frame()
    assert recipe(d, "log(y) ~ x1")._resolve_outcome_name(d[["y", "x1"]]) == "y"
