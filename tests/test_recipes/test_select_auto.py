"""step_select_auto, shared desirability, and suggest_model_type."""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selection.desirability import derringer_desirability
from py_recipes.selection.model_type import suggest_model_type
from py_workflows.supervised_steps import _step_is_supervised
from py_workflowsets.derringer import _derringer_desirability


def _frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 3.0 * x1 + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def test_derringer_outputs_match_the_shared_function():
    series = pd.Series([0.0, 0.25, 0.5, 1.0, 1.5, np.nan])
    via_workflowsets = _derringer_desirability(series, "minimize", 0.0, 1.0, 1.0)
    via_recipes = derringer_desirability(series, "minimize", 0.0, 1.0, 1.0)
    pd.testing.assert_series_equal(via_workflowsets, via_recipes)
    expected = pd.Series([1.0, 0.75, 0.5, 0.0, 0.0, 0.0])
    pd.testing.assert_series_equal(via_recipes, expected, check_names=False)


def test_select_auto_keeps_the_signal_column():
    data = _frame()
    prepared = recipe().step_select_auto(scores=["corr"], top_n=1, outcome="y").prep(data)
    baked = prepared.bake(data)
    assert "x1" in baked.columns
    assert "x2" not in baked.columns
    assert "y" in baked.columns
    assert prepared.steps[-1].selected_features_ == ["x1"]


def test_select_auto_fits_on_training_rows_only():
    train = _frame(40, seed=1)
    prepared = recipe().step_select_auto(scores=["corr"], top_n=1, outcome="y").prep(train)
    selected = list(prepared.steps[-1].selected_features_)
    # A test frame where a different column is the signal must not change the selection.
    test = train.copy()
    test["x2"] = 5.0 * test["y"]
    baked = prepared.bake(test)
    assert list(prepared.steps[-1].selected_features_) == selected
    assert "x1" in baked.columns
    assert "x2" not in baked.columns


def test_select_auto_is_supervised():
    step = recipe().step_select_auto(outcome="y").steps[0]
    assert _step_is_supervised(step) is True
    assert step.__class__.__name__ == "StepSelectAuto"


def test_prop_terms_and_top_n_are_tunable():
    from py_parsnip import linear_reg
    from py_tune.tune import _discover_tunables_from_workflow, tune
    from py_workflows import workflow

    rec = recipe().step_select_auto(top_n=tune(), prop_terms=tune(), outcome="y")
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    discovered = _discover_tunables_from_workflow(wf)
    assert "recipe_0_top_n" in discovered
    assert "recipe_0_prop_terms" in discovered


def test_prop_terms_keeps_a_fraction():
    data = _frame()
    prepared = recipe().step_select_auto(scores=["corr"], prop_terms=1 / 3, outcome="y").prep(data)
    assert prepared.steps[-1].selected_features_ == ["x1"]


@pytest.mark.parametrize(
    "builder, expected",
    [
        (lambda: pd.Series([0, 1, 0, 1]), "binary"),
        (lambda: pd.Series([0, 1, 2, 3, 4, 8]), "count"),
        (lambda: pd.Series([0, 0, 0, 0, 2, 5, 0, 1, 0, 0]), "intermittent"),
        (lambda: pd.Series([0.2, 1.4, -0.3, 2.2]), "continuous"),
    ],
)
def test_suggest_model_type(builder, expected):
    data = pd.DataFrame({"y": builder(), "x": 1})
    result = suggest_model_type(data, "y")
    assert result["model_type"] == expected
    assert "rule" in result["evidence"]


def test_auto_ml_model_type_auto_records_suggestion(monkeypatch):
    from py_workflowsets import auto_ml
    from py_workflowsets.workflowset import WorkflowSet

    def _no_fit(self, **kwargs):
        return object()

    monkeypatch.setattr(WorkflowSet, "fit_resamples", _no_fit)
    data = pd.DataFrame({"x": np.arange(30, dtype=float), "y": np.linspace(0.0, 1.0, 30)})
    result = auto_ml(data, outcome="y", preset="quick", model_type="auto", verbose=False, n_jobs=1)
    assert result.suggested_model_type["model_type"] == "continuous"


def test_select_auto_refits_on_each_resample():
    from py_parsnip import linear_reg
    from py_recipes.steps.select_auto import StepSelectAuto
    from py_rsample import vfold_cv
    from py_tune import fit_resamples
    from py_workflows import workflow
    from py_yardstick import rmse

    seen = []
    original = StepSelectAuto.prep

    def _spy(self, data, training=True):
        seen.append(len(data))
        return original(self, data, training=training)

    StepSelectAuto.prep = _spy
    try:
        data = _frame(40, seed=3)
        wf = (
            workflow()
            .add_recipe(recipe().step_select_auto(scores=["corr"], top_n=1, outcome="y"))
            .add_model(linear_reg())
        )
        fit_resamples(wf, resamples=vfold_cv(data, v=3), metrics=rmse)
    finally:
        StepSelectAuto.prep = original

    assert seen
    assert max(seen) < len(data)


def test_auto_ml_rejects_unknown_model_type():
    from py_workflowsets import auto_ml

    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="model_type"):
        auto_ml(data, outcome="y", model_type="seasonal")
