"""Dashboard wiring for the supervised ``step_predictor_retain`` recipe step.

Builds the step through the workflow executor's recipe builder and through the
bake route's ``_apply_step_to_recipe`` on a real CSV, preps it, and checks which
predictors the score expression keeps.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_recipes import Recipe  # noqa: E402

from api.routes.recipes import (  # noqa: E402
    STEP_DEFINITIONS,
    _apply_step_to_recipe,
    _bake_supported_step_types,
)
from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _data(n=200):
    rng = np.random.default_rng(7)
    strong = rng.normal(size=n)
    medium = rng.normal(size=n)
    noise1 = rng.normal(size=n)
    noise2 = rng.normal(size=n)
    y = 3.0 * strong + 1.0 * medium + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(
        {"strong": strong, "medium": medium, "noise1": noise1, "noise2": noise2, "y": y}
    )


def _executor(tmp_path):
    path = tmp_path / "retain.csv"
    _data().to_csv(path, index=False)
    return WorkflowExecutor(
        data_path=str(path), config={"column_roles": {"target": "y"}}, results_dir=tmp_path
    )


def _recipe_config(params):
    return {
        "name": "retain",
        "steps": [{"type": "step_predictor_retain", "params": params, "columns": {}}],
    }


def _kept(recipe, data):
    baked = recipe.prep(data).bake(data)
    return sorted(c for c in baked.columns if c != "y")


def test_executor_builds_and_filters_by_expression(tmp_path):
    ex = _executor(tmp_path)
    recipe = ex._create_recipe(_recipe_config({"expression": "cor_pearson > 0.5"}))
    assert len(recipe.steps) == 1
    assert type(recipe.steps[0]).__name__ == "StepPredictorRetain"
    data = pd.read_csv(tmp_path / "retain.csv")
    assert _kept(recipe, data) == ["strong"]


def test_executor_or_expression_keeps_union(tmp_path):
    ex = _executor(tmp_path)
    recipe = ex._create_recipe(
        _recipe_config({"expression": "cor_pearson > 0.5 | cor_spearman > 0.2"})
    )
    data = pd.read_csv(tmp_path / "retain.csv")
    assert _kept(recipe, data) == ["medium", "strong"]


def test_executor_missing_expression_hard_fails(tmp_path):
    ex = _executor(tmp_path)
    with pytest.raises(ValueError, match="expression"):
        ex._create_recipe(_recipe_config({}))


def test_bake_route_applies_step(tmp_path):
    data = _data()
    recipe = Recipe(formula="y ~ .", template=data)
    recipe = _apply_step_to_recipe(
        recipe, "step_predictor_retain", None, {"expression": "cor_pearson > 0.5"}
    )
    assert _kept(recipe, data) == ["strong"]
    assert "step_predictor_retain" in _bake_supported_step_types()


def test_step_definition_exposes_expression():
    definition = STEP_DEFINITIONS["step_predictor_retain"]
    assert definition.category == "Feature Selection"
    assert definition.params["expression"]["required"] is True
    from py_recipes.filter_scores import list_filter_scores

    for score in list_filter_scores()["name"]:
        assert score in definition.description
