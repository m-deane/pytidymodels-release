"""R-X06 two-stage selection helper and R-X03 selected-feature rollup."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_recipes.steps.advanced_selection import StepVif
from py_recipes.steps.lasso_selection import StepSelectLasso
from py_workflows import Workflow


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = x1 + rng.normal(0, 0.05, n)  # collinear with x1
    x3 = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    y = 2 * x3 + rng.normal(0, 0.2, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "noise": noise,
            "y": y,
        }
    )


def test_step_select_two_stage_keeps_signal():
    df = _data()
    rec = Recipe("y ~ x1 + x2 + x3 + noise").step_select_two_stage(
        first=StepVif(threshold=10.0, outcome="y"),
        second=StepSelectLasso(outcome="y", cv_type="kfold", cv=3),
    )
    prepared = rec.prep(df)
    baked = prepared.bake(df)
    assert "y" in baked.columns
    selected = prepared.selected_features()
    assert selected, "two-stage rollup should expose selected columns"
    assert any("x3" in cols for cols in selected.values())


def test_workflow_fit_selected_features_rollup():
    df = _data()
    rec = Recipe("y ~ x1 + x2 + x3 + noise").step_select_lasso(outcome="y", cv_type="kfold", cv=3)
    fit = Workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    rollup = fit.selected_features()
    assert isinstance(rollup, dict)
    assert rollup, "lasso selection should appear in the rollup"


def test_model_story_selected_features_rollup():
    """R-X03: story carries the same selection rollup as the fit."""
    from py_story import ModelStory

    df = _data()
    rec = Recipe("y ~ x1 + x2 + x3 + noise").step_select_lasso(outcome="y", cv_type="kfold", cv=3)
    fit = Workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    story = ModelStory(fit, df, target_col="y")
    assert story.selected_features() == fit.selected_features()


def test_two_stage_is_in_mcp_and_recipe():
    """R-X06: two-stage helper is a real Recipe method and catalogued for MCP."""
    from py_mcp.tools._model_constants import FEATURE_SELECTION_STEPS, STEP_CATEGORIES

    assert hasattr(Recipe, "step_select_two_stage")
    methods = {step["method"] for cat in FEATURE_SELECTION_STEPS.values() for step in cat["steps"]}
    assert "step_select_two_stage" in methods
    step_names = {name for entries in STEP_CATEGORIES.values() for name, _desc in entries}
    assert "step_select_two_stage" in step_names
