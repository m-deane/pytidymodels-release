"""Regression: step_impute_linear "can't select all_numeric" bug (2026-08-21).

Root cause (dashboard catalog metadata, NOT py_recipes -- the library itself
always worked correctly, see test_all_numeric_selector_resolves_and_imputes
below): both the frontend catalog (recipeSteps.ts) and the backend catalog
(api/routes/recipes.py STEP_DEFINITIONS) described step_impute_linear as a
nonexistent "linear regression imputation using predictor columns" step with
a `predictors` param -- but the real py_recipes.Recipe.step_impute_linear()
is linear INTERPOLATION taking columns/limit/limit_direction, and neither
dispatch path (workflow_executor.py, api/routes/recipes.py
_apply_step_to_recipe) ever read `predictors` at all -- a dead param.

Worse, the catalog's columnSelector was 'all_outcomes', a value
useRecipeState.ts buildStep() doesn't special-case (only all_numeric /
all_numeric_predictors / all_predictors / all_nominal are), so newly-added
steps silently seeded columns=[] (empty custom selection). An empty list then
tripped this file's `_validate_recipe`-style "'columns' parameter is
required" check -- and because the visible "Predictor Columns" param was the
dead one, a user had no way to actually satisfy it. That combination is what
surfaced to the user as "can't select all_numeric etc" for this step.

Fixed by: correcting both catalogs' description/columnSelector/params to
match the real signature, and wiring limit/limit_direction through both
dispatch paths so the real params (previously entirely unexposed) take
effect once surfaced in the UI.
"""

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels2
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from py_recipes import Recipe  # noqa: E402
from py_recipes.steps.impute import StepImputeLinear  # noqa: E402
from api.routes.recipes import STEP_DEFINITIONS, _apply_step_to_recipe  # noqa: E402
from services.workflow_executor import parse_columns_config  # noqa: E402

FRONTEND_CATALOG_SRC = (
    REPO / "react-dashboard" / "frontend" / "src" / "data" / "recipeSteps.ts"
).read_text()
EXECUTOR_SRC = (
    REPO / "react-dashboard" / "backend" / "services" / "executor" / "recipe_build.py"
).read_text()


def test_real_recipe_method_signature_is_interpolation_not_regression():
    """Pin the actual py_recipes signature this whole bug was drifted from."""
    sig = inspect.signature(Recipe.step_impute_linear)
    assert set(sig.parameters) == {"self", "columns", "limit", "limit_direction"}
    assert "predictors" not in sig.parameters


def test_backend_step_definition_matches_real_signature():
    """STEP_DEFINITIONS no longer describes a nonexistent regression imputer."""
    step_def = STEP_DEFINITIONS["step_impute_linear"]
    assert set(step_def.params) == {"columns", "limit", "limit_direction"}
    assert "predictors" not in step_def.params
    assert "regression" not in step_def.description.lower()
    assert step_def.params["columns"]["required"] is True


def test_bake_preview_dispatch_forwards_limit_and_limit_direction():
    """_apply_step_to_recipe (bake-preview path) must actually USE limit/
    limit_direction, not silently drop them (the exact dead-param bug class
    documented in curatedRecipePresets.test.ts for step_rolling)."""
    recipe = _apply_step_to_recipe(
        Recipe("y ~ ."),
        "step_impute_linear",
        ["x1"],
        {"limit": 2, "limit_direction": "forward"},
    )
    added = recipe.steps[-1]
    assert isinstance(added, StepImputeLinear)
    assert added.columns == ["x1"]
    assert added.limit == 2
    assert added.limit_direction == "forward"


def test_workflow_executor_dispatch_source_forwards_limit_params():
    """Regression guard: the real-run dispatch branch (workflow_executor.py)
    must pass limit/limit_direction too, not just columns. A pure `columns=cols`
    call (the pre-fix state) would silently no-op any limit/limit_direction the
    UI now lets a user configure."""
    m = re.search(
        r'step_type == "step_impute_linear":\s*\n(.*?)recipe = recipe\.step_impute_linear\(([^)]*)\)',
        EXECUTOR_SRC,
        re.DOTALL,
    )
    assert m, "step_impute_linear dispatch branch not found in executor/recipe_build.py"
    call_args = m.group(2)
    assert "limit=" in call_args
    assert "limit_direction=" in call_args


def test_frontend_catalog_entry_matches_real_signature():
    """recipeSteps.ts must describe the real interpolation step, not the stale
    regression-imputer entry, and must use a columnSelector that
    useRecipeState.ts buildStep() actually handles (not 'all_outcomes')."""
    block_match = re.search(
        r"type:\s*'step_impute_linear'.*?(?=\n  \{\n    type:)",
        FRONTEND_CATALOG_SRC,
        re.DOTALL,
    )
    assert block_match, "step_impute_linear catalog block not found in recipeSteps.ts"
    block = block_match.group(0)

    assert "columnSelector: 'all_numeric_predictors'" in block
    assert "columnSelector: 'all_outcomes'" not in block
    assert "name: 'predictors'" not in block
    assert "name: 'limit'" in block
    assert "name: 'limit_direction'" in block
    assert "regression" not in block.lower()


def test_all_numeric_selector_resolves_and_imputes():
    """End-to-end: a real 'all_numeric' selector payload (the exact
    columns_config shape serializeStepColumns.ts sends over the wire) DOES
    work at the py_recipes layer -- proving the library itself was never
    broken; only the dashboard's catalog metadata around it was."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "x1": [1.0, np.nan, 3.0, np.nan, 5.0, 6.0, np.nan, 8.0],
            "x2": [10.0, 20.0, np.nan, 40.0, 50.0, np.nan, 70.0, 80.0],
        }
    )
    data.attrs["_recipe_outcome"] = "y"

    cols = parse_columns_config({"selector": "all_numeric"})
    prepped = Recipe(data).step_impute_linear(columns=cols).prep(data)
    baked = prepped.bake(data)

    assert not baked.isna().any().any()
