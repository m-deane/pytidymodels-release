"""
Regression tests for H-1 (ultra review 2026-06-10, report 02):

All 5 MCP recipe-step builders used to pass ``[]`` for omitted ``columns``,
which bypasses the default-selector policy in ``resolve_step_columns``
(only ``None`` triggers ``all_numeric_predictors()`` + the univariate
fallback). An explicit empty list resolves to ZERO columns, so the step
silently transformed nothing while the tool reported it as applied.

Live repro from the review: ``step_normalize([])`` left x1's mean at its
raw value; ``step_normalize(None)`` gives 0.0.

These tests assert that an omitted (or empty) ``columns`` key now actually
changes the baked frame, on every MCP surface that builds recipe steps:
  1. py_mcp/tools/modeling.py  ``_build_recipe``  (build_and_fit_workflow)
  2. py_mcp/tools/recipes.py   ``_apply_recipe_steps`` (build_recipe et al.)
  3. py_mcp/tools/composition.py ``add_recipe``
  4. py_mcp/tools/advanced.py  ``fit_nested_workflow``
  5. py_mcp/tools/workflowsets.py ``from_cross_workflowset``
"""

import numpy as np
import pandas as pd
import pytest


from test_mcp.conftest import make_mock_ctx


def make_df(n: int = 60) -> pd.DataFrame:
    """Regression frame whose predictors have means far from 0."""
    rng = np.random.default_rng(42)
    x1 = rng.normal(loc=9.0, scale=2.0, size=n)
    x2 = rng.normal(loc=-5.0, scale=1.5, size=n)
    y = 3 * x1 + 2 * x2 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _last_step_columns(recipe):
    """Return the requested-columns attribute of a Recipe's last step."""
    return recipe.steps[-1].columns


@pytest.mark.mcp
class TestModelingBuildRecipe:
    """Surface 1: modeling._build_recipe (build_and_fit_workflow)."""

    def test_omitted_columns_actually_normalizes(self):
        from py_mcp.tools.modeling import _build_recipe

        df = make_df()
        rec = _build_recipe("y ~ x1 + x2", df, [{"step": "step_normalize"}])
        baked = rec.prep(df).bake(df)

        # The default selector (all_numeric_predictors) must have applied:
        # both predictors normalized to mean ~0.
        assert abs(baked["x1"].mean()) < 1e-8
        assert abs(baked["x2"].mean()) < 1e-8
        # Outcome excluded by the default-selector policy.
        assert baked["y"].mean() == pytest.approx(df["y"].mean())

    def test_explicit_empty_list_treated_as_omitted(self):
        from py_mcp.tools.modeling import _build_recipe

        df = make_df()
        rec = _build_recipe("y ~ x1 + x2", df, [{"step": "step_normalize", "columns": []}])
        baked = rec.prep(df).bake(df)
        assert abs(baked["x1"].mean()) < 1e-8

    def test_explicit_columns_still_honored(self):
        from py_mcp.tools.modeling import _build_recipe

        df = make_df()
        rec = _build_recipe("y ~ x1 + x2", df, [{"step": "step_normalize", "columns": ["x1"]}])
        baked = rec.prep(df).bake(df)
        assert abs(baked["x1"].mean()) < 1e-8
        # x2 was NOT requested -> untouched.
        assert baked["x2"].mean() == pytest.approx(df["x2"].mean())


@pytest.mark.mcp
class TestRecipesApplyRecipeSteps:
    """Surface 2: recipes._apply_recipe_steps (build_recipe/prep_recipe/validate_recipe)."""

    def test_omitted_columns_actually_normalizes(self):
        from py_mcp.tools.recipes import _apply_recipe_steps
        from py_recipes.recipe import Recipe

        df = make_df()
        rec = _apply_recipe_steps(Recipe("y ~ x1 + x2", df), [{"step": "step_normalize"}])
        baked = rec.prep(df).bake(df)
        assert abs(baked["x1"].mean()) < 1e-8
        assert abs(baked["x2"].mean()) < 1e-8
        assert baked["y"].mean() == pytest.approx(df["y"].mean())

    def test_build_recipe_tool_end_to_end(self):
        """The user-facing build_recipe tool with an omitted-columns step."""
        from py_mcp.tools.recipes import build_recipe

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(make_df(), name="h1")

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize"}],
        )
        assert "step_normalize" in result


@pytest.mark.mcp
class TestCompositionAddRecipe:
    """Surface 3: composition.add_recipe."""

    def test_omitted_columns_resolves_to_none(self):
        from py_mcp.tools.composition import add_recipe, create_workflow

        ctx = make_mock_ctx()
        ctx.lifespan_context.datasets.register(make_df(), name="h1")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize"}],
        )

        rec = ctx.lifespan_context.workflows[wf_id]["workflow"].preprocessor
        assert _last_step_columns(rec) is None

        # And the step really transforms the baked frame.
        df = make_df()
        baked = rec.prep(df).bake(df)
        assert abs(baked["x1"].mean()) < 1e-8


@pytest.mark.mcp
class TestAdvancedFitNestedWorkflow:
    """Surface 4: advanced.fit_nested_workflow."""

    def test_omitted_columns_resolves_to_none(self):
        from py_mcp.tools.advanced import fit_nested_workflow

        rng = np.random.default_rng(7)
        frames = []
        for g in ["a", "b"]:
            df = make_df(40)
            df["group"] = g
            frames.append(df)
        data = pd.concat(frames, ignore_index=True)

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(data, name="nested_h1")

        result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
            mode="nested",
            recipe_steps=[{"step": "step_normalize"}],
        )
        assert "Fitted Successfully" in result

        model_id = result.split("`")[1]
        wf_fit = ctx.lifespan_context.models.get(model_id)
        rec = wf_fit.workflow.preprocessor
        assert _last_step_columns(rec) is None


@pytest.mark.mcp
class TestWorkflowsetsFromCross:
    """Surface 5: workflowsets.from_cross_workflowset."""

    def test_omitted_columns_resolves_to_none(self):
        from py_mcp.tools.workflowsets import from_cross_workflowset

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(make_df(), name="wfset_h1")

        from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            recipe_steps=[[{"step": "step_normalize"}]],
            dataset_id=did,
        )

        entry = next(
            v
            for v in ctx.lifespan_context.workflows.values()
            if isinstance(v, dict) and v.get("type") == "workflowset"
        )
        wf_set = entry["workflowset"]

        # Find the recipe-preprocessed workflow and check its step columns.
        from py_recipes.recipe import Recipe

        recipe_steps_cols = [
            _last_step_columns(wf.preprocessor)
            for wf in wf_set.workflows.values()
            if isinstance(wf.preprocessor, Recipe)
        ]
        assert recipe_steps_cols, "expected at least one recipe-based workflow"
        assert all(cols is None for cols in recipe_steps_cols)
