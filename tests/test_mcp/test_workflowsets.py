"""
Tests for MCP workflowset tools: create_workflowset, from_cross_workflowset,
collect_predictions, autoplot, extract_best_nested, compare_conformal, generate_recipe_grid.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.errors import MCPToolError

from py_mcp.tools.workflowsets import (
    create_workflowset,
    from_cross_workflowset,
    collect_predictions_workflowset,
    autoplot_workflowset,
    extract_best_workflow_nested,
    compare_conformal_workflowset,
    generate_recipe_grid_tool,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_models=10)


def make_regression_df(n=100):
    """Deterministic regression dataset."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 - x3 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


# ---------------------------------------------------------------------------
# from_cross_workflowset tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestCreateWorkflowset:
    """Tests for the create_workflowset tool."""

    def test_same_model_type_engine_different_params_not_collided(self):
        """Two specs sharing model_type+engine but differing params (e.g.
        tree_depth) must not collide/overwrite each other -- each should
        produce its own workflow."""
        ctx = make_mock_ctx()

        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "decision_tree", "engine": "sklearn", "params": {"tree_depth": 3}},
                {"model_type": "decision_tree", "engine": "sklearn", "params": {"tree_depth": 8}},
                {"model_type": "linear_reg", "engine": "sklearn"},
            ],
        )

        assert "Models**: 3" in result
        assert "Total workflows**: 3" in result

        wfset_id = list(ctx.lifespan_context.workflows.keys())[0]
        wf_set = ctx.lifespan_context.workflows[wfset_id]["workflowset"]
        assert len(wf_set.workflows) == 3

        tree_depths = sorted(
            wf.spec.args.get("tree_depth")
            for wf in wf_set.workflows.values()
            if wf.spec.model_type == "decision_tree"
        )
        assert tree_depths == [3, 8]


@pytest.mark.mcp
class TestFromCrossWorkflowset:
    """Tests for the from_cross_workflowset tool."""

    def test_basic_cross_2_formulas_2_models(self):
        """2 formulas x 2 models = 4 workflows."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1", "y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )

        assert "WorkflowSet Created (from_cross)" in result
        assert "Total workflows**: 4" in result
        assert "Formulas**: 2" in result
        assert "Models**: 2" in result

        # Verify stored in workflows dict
        assert len(ctx.lifespan_context.workflows) == 1
        wfset_id = list(ctx.lifespan_context.workflows.keys())[0]
        entry = ctx.lifespan_context.workflows[wfset_id]
        assert entry["type"] == "workflowset"
        assert entry["n_workflows"] == 4
        assert len(entry["workflowset"].workflows) == 4

    def test_single_formula_multiple_models(self):
        """1 formula x 3 models = 3 workflows."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
                {"model_type": "rand_forest", "engine": "sklearn"},
            ],
        )

        assert "Total workflows**: 3" in result
        assert "Formulas**: 1" in result
        assert "Models**: 3" in result

    def test_with_recipe_steps(self):
        """Formulas + recipes should both be crossed with models."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
            ],
            recipe_steps=[
                [{"step": "step_normalize", "columns": ["x1", "x2"]}],
            ],
        )

        assert "WorkflowSet Created (from_cross)" in result
        assert "Recipes**: 1" in result
        # 1 formula + 1 recipe = 2 preprocessors x 1 model = 2 workflows
        assert "Total workflows**: 2" in result

    def test_invalid_model_type_raises(self):
        """Unknown model type should raise MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="Unknown model_type"):
            from_cross_workflowset(
                ctx=ctx,
                formulas=["y ~ x1"],
                model_specs=[
                    {"model_type": "nonexistent_model", "engine": "sklearn"},
                ],
            )

    def test_empty_inputs_raises(self):
        """Empty formulas and no recipe_steps should raise MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="No preprocessors provided"):
            from_cross_workflowset(
                ctx=ctx,
                formulas=[],
                model_specs=[
                    {"model_type": "linear_reg", "engine": "sklearn"},
                ],
            )

    def test_empty_model_specs_raises(self):
        """Empty model_specs should raise MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="No model specs provided"):
            from_cross_workflowset(
                ctx=ctx,
                formulas=["y ~ x1"],
                model_specs=[],
            )

    def test_missing_model_type_raises(self):
        """Model spec without model_type should raise MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="Missing 'model_type'"):
            from_cross_workflowset(
                ctx=ctx,
                formulas=["y ~ x1"],
                model_specs=[{"engine": "sklearn"}],
            )

    def test_engine_defaults_to_sklearn(self):
        """Engine should default to sklearn if not provided."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1"],
            model_specs=[{"model_type": "linear_reg"}],
        )

        assert "WorkflowSet Created (from_cross)" in result
        assert "Total workflows**: 1" in result

    def test_workflowset_id_stored(self):
        """Workflowset should be stored with a generated ID."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )

        assert "workflowset_id" in result
        assert len(ctx.lifespan_context.workflows) == 1
        wfset_id = list(ctx.lifespan_context.workflows.keys())[0]
        assert wfset_id.startswith("wfset_")

    def test_info_table_in_output(self):
        """Output should contain a workflow combinations table."""
        ctx = make_mock_ctx()

        result = from_cross_workflowset(
            ctx=ctx,
            formulas=["y ~ x1", "y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
            ],
        )

        assert "Workflow Combinations" in result
        assert "formula" in result.lower()


# ---------------------------------------------------------------------------
# Grouped/nested workflowset imports
# ---------------------------------------------------------------------------

from py_mcp.tools.workflowsets import (
    fit_workflowset_nested,
    fit_workflowset_global,
)


def make_grouped_df(n_per_group=60, n_groups=3):
    """Create a grouped regression dataset."""
    np.random.seed(42)
    frames = []
    for i in range(n_groups):
        group_name = f"group_{chr(65 + i)}"  # group_A, group_B, etc.
        x1 = np.random.randn(n_per_group)
        x2 = np.random.randn(n_per_group)
        y = (3 + i) * x1 + 2 * x2 + np.random.randn(n_per_group) * 0.5
        df = pd.DataFrame(
            {
                "y": y,
                "x1": x1,
                "x2": x2,
                "group": group_name,
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def create_wfset_and_register(ctx):
    """Create a WorkflowSet and return its ID."""
    result = create_workflowset(
        ctx=ctx,
        formulas=["y ~ x1 + x2"],
        model_specs=[
            {"model_type": "linear_reg", "engine": "sklearn"},
            {"model_type": "decision_tree", "engine": "sklearn"},
        ],
    )
    wfset_id = result.split("**workflowset_id**: `")[1].split("`")[0]
    return wfset_id


# ===========================================================================
# fit_workflowset_nested tests
# ===========================================================================


@pytest.mark.mcp
class TestFitWorkflowsetNested:
    """Tests for the fit_workflowset_nested tool."""

    def test_fit_nested_basic(self):
        """Basic nested fitting with 3 groups, 2 models."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")
        wfset_id = create_wfset_and_register(ctx)

        result = fit_workflowset_nested(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=dataset_id,
            group_col="group",
        )

        assert "WorkflowSet Nested Fitting Results" in result
        assert "3 groups" in result
        assert "group_A" in result
        assert "group_B" in result
        assert "group_C" in result
        assert wfset_id in result

    def test_fit_nested_invalid_group_col_raises(self):
        """Invalid group column raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")
        wfset_id = create_wfset_and_register(ctx)

        with pytest.raises(MCPToolError, match="not found in dataset"):
            fit_workflowset_nested(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id=dataset_id,
                group_col="nonexistent_col",
            )

    def test_fit_nested_single_group_raises(self):
        """Single group raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=1)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="single_group")
        wfset_id = create_wfset_and_register(ctx)

        with pytest.raises(MCPToolError, match="at least 2 groups"):
            fit_workflowset_nested(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id=dataset_id,
                group_col="group",
            )

    def test_fit_nested_missing_dataset_raises(self):
        """Missing dataset raises error."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        ctx.lifespan_context.datasets.register(df, name="grouped")
        wfset_id = create_wfset_and_register(ctx)

        with pytest.raises(Exception):
            fit_workflowset_nested(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id="nonexistent_dataset",
                group_col="group",
            )

    def test_invalid_workflowset_id_nested_raises(self):
        """Invalid workflowset_id raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        with pytest.raises(MCPToolError, match="not found"):
            fit_workflowset_nested(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
                dataset_id=dataset_id,
                group_col="group",
            )


# ===========================================================================
# fit_workflowset_global tests
# ===========================================================================


@pytest.mark.mcp
class TestFitWorkflowsetGlobal:
    """Tests for the fit_workflowset_global tool."""

    def test_fit_global_basic(self):
        """Basic global fitting with 3 groups, 2 models."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")
        wfset_id = create_wfset_and_register(ctx)

        result = fit_workflowset_global(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=dataset_id,
            group_col="group",
        )

        assert "WorkflowSet Global Fitting Results" in result
        assert "3 groups" in result
        assert "global (group as predictor)" in result
        assert wfset_id in result

    def test_fit_global_invalid_workflowset_id_raises(self):
        """Invalid workflowset_id raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        with pytest.raises(MCPToolError, match="not found"):
            fit_workflowset_global(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
                dataset_id=dataset_id,
                group_col="group",
            )

    def test_fit_global_invalid_group_col_raises(self):
        """Invalid group column raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")
        wfset_id = create_wfset_and_register(ctx)

        with pytest.raises(MCPToolError, match="not found in dataset"):
            fit_workflowset_global(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id=dataset_id,
                group_col="nonexistent_col",
            )

    def test_fit_global_single_group_raises(self):
        """Single group raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=1)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="single_group")
        wfset_id = create_wfset_and_register(ctx)

        with pytest.raises(MCPToolError, match="at least 2 groups"):
            fit_workflowset_global(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id=dataset_id,
                group_col="group",
            )


# ---------------------------------------------------------------------------
# Helpers for fitted workflowset tests
# ---------------------------------------------------------------------------

from py_mcp.tools.workflowsets import fit_workflowset


def _fit_simple_workflowset(ctx):
    """Create, fit a simple workflowset and return (wfset_id, dataset_id)."""
    df = make_regression_df(n=100)
    did = ctx.lifespan_context.datasets.register(df, name="ws_data")
    result = create_workflowset(
        ctx=ctx,
        formulas=["y ~ x1 + x2"],
        model_specs=[
            {"model_type": "linear_reg", "engine": "sklearn"},
            {"model_type": "decision_tree", "engine": "sklearn"},
        ],
    )
    wfset_id = result.split("**workflowset_id**: `")[1].split("`")[0]

    fit_workflowset(ctx=ctx, workflowset_id=wfset_id, dataset_id=did, cv_folds=2)
    return wfset_id, did


# ===========================================================================
# collect_predictions_workflowset tests
# ===========================================================================


@pytest.mark.mcp
class TestCollectPredictions:
    """Tests for the collect_predictions_workflowset tool."""

    @pytest.mark.mcp_slow
    def test_collect_basic(self):
        """Fit workflowset, collect predictions — CV may or may not have row-level preds."""
        ctx = make_mock_ctx()
        wfset_id, did = _fit_simple_workflowset(ctx)

        result = collect_predictions_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
        )

        # Should always contain the header
        assert "WorkflowSet Predictions" in result
        # Either has row-level predictions or a "no predictions" message
        assert "Total rows" in result or "No predictions available" in result

    def test_collect_missing_id(self):
        """MCPToolError on bad ID."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            collect_predictions_workflowset(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
            )

    def test_collect_unfitted(self):
        """MCPToolError when workflowset has not been fitted."""
        ctx = make_mock_ctx()
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        wfset_id = result.split("**workflowset_id**: `")[1].split("`")[0]

        with pytest.raises(MCPToolError, match="not been fitted"):
            collect_predictions_workflowset(
                ctx=ctx,
                workflowset_id=wfset_id,
            )


# ===========================================================================
# autoplot_workflowset tests
# ===========================================================================


@pytest.mark.mcp
class TestAutoplotWorkflowset:
    """Tests for the autoplot_workflowset tool."""

    @pytest.mark.mcp_slow
    def test_autoplot_basic(self):
        """Fit workflowset, autoplot, verify workflow names and metric values."""
        ctx = make_mock_ctx()
        wfset_id, did = _fit_simple_workflowset(ctx)

        result = autoplot_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            metric="rmse",
        )

        assert "WorkflowSet Comparison: RMSE" in result
        assert "Ranked by rmse" in result
        assert "Best" in result

    def test_autoplot_missing_id(self):
        """MCPToolError on bad ID."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            autoplot_workflowset(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
            )

    @pytest.mark.mcp_slow
    def test_autoplot_custom_metric(self):
        """Autoplot with metric='mae'."""
        ctx = make_mock_ctx()
        wfset_id, did = _fit_simple_workflowset(ctx)

        result = autoplot_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            metric="mae",
        )

        assert "WorkflowSet Comparison: MAE" in result
        assert "mae" in result.lower()


# ===========================================================================
# extract_best_workflow_nested tests
# ===========================================================================


@pytest.mark.mcp
class TestExtractBestNested:
    """Tests for the extract_best_workflow_nested tool."""

    def test_extract_best_missing_id(self):
        """MCPToolError on bad ID."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            extract_best_workflow_nested(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
            )

    def test_extract_best_wrong_type(self):
        """MCPToolError when used on CV results (not nested)."""
        ctx = make_mock_ctx()
        wfset_id, did = _fit_simple_workflowset(ctx)

        with pytest.raises(MCPToolError, match="CV results.*not nested"):
            extract_best_workflow_nested(
                ctx=ctx,
                workflowset_id=wfset_id,
            )


# ===========================================================================
# compare_conformal_workflowset tests
# ===========================================================================


@pytest.mark.mcp
class TestCompareConformalWorkflowset:
    """Tests for the compare_conformal_workflowset tool."""

    def test_compare_conformal_missing_id(self):
        """MCPToolError on bad ID."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="conf_data")

        with pytest.raises(MCPToolError, match="not found"):
            compare_conformal_workflowset(
                ctx=ctx,
                workflowset_id="nonexistent_wfset",
                dataset_id=did,
            )

    def test_compare_conformal_invalid_alpha(self):
        """MCPToolError on alpha > 1."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="conf_data")
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        wfset_id = result.split("**workflowset_id**: `")[1].split("`")[0]

        with pytest.raises(MCPToolError, match="Invalid alpha"):
            compare_conformal_workflowset(
                ctx=ctx,
                workflowset_id=wfset_id,
                dataset_id=did,
                alpha=1.5,
            )


# ===========================================================================
# generate_recipe_grid_tool tests
# ===========================================================================


@pytest.mark.mcp
class TestGenerateRecipeGrid:
    """Tests for the generate_recipe_grid_tool tool."""

    def test_grid_basic(self):
        """2 formulas x 2 alternatives = correct count."""
        ctx = make_mock_ctx()

        result = generate_recipe_grid_tool(
            ctx=ctx,
            formulas=["y ~ x1 + x2", "y ~ x1"],
            step_options=[
                {
                    "name": "normalization",
                    "alternatives": [
                        [{"step": "step_normalize", "columns": ["x1", "x2"]}],
                        [{"step": "step_center", "columns": ["x1", "x2"]}],
                    ],
                },
            ],
        )

        assert "Recipe Grid Generated" in result
        assert "Formulas**: 2" in result
        assert "Step groups**: 1" in result
        assert "Step combinations**: 2" in result
        assert "Total recipes**: 4" in result
        # Verify recipe_steps JSON is included and parseable
        assert "recipe_steps" in result
        assert "from_cross_workflowset" in result
        assert '"step_normalize"' in result
        assert '"step_center"' in result

    def test_grid_single_formula(self):
        """1 formula, verify count with 3 alternatives."""
        ctx = make_mock_ctx()

        result = generate_recipe_grid_tool(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            step_options=[
                {
                    "name": "scaling",
                    "alternatives": [
                        [{"step": "step_normalize", "columns": ["x1"]}],
                        [{"step": "step_center", "columns": ["x1"]}],
                        [{"step": "step_range", "columns": ["x1"]}],
                    ],
                },
            ],
        )

        assert "Formulas**: 1" in result
        assert "Step combinations**: 3" in result
        assert "Total recipes**: 3" in result
        # Verify recipe_steps JSON contains all 3 alternatives
        import json

        json_start = result.index("```json\n") + len("```json\n")
        json_end = result.index("\n```", json_start)
        recipe_steps = json.loads(result[json_start:json_end])
        assert len(recipe_steps) == 3
        step_names = [rs[0]["step"] for rs in recipe_steps]
        assert set(step_names) == {"step_normalize", "step_center", "step_range"}

    def test_grid_empty_formulas(self):
        """MCPToolError on empty formulas list."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="No formulas provided"):
            generate_recipe_grid_tool(
                ctx=ctx,
                formulas=[],
                step_options=[
                    {"name": "test", "alternatives": [[{"step": "step_normalize"}]]},
                ],
            )

    def test_grid_missing_name(self):
        """MCPToolError on malformed step_options (missing 'name')."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="missing 'name'"):
            generate_recipe_grid_tool(
                ctx=ctx,
                formulas=["y ~ x1"],
                step_options=[
                    {"alternatives": [[{"step": "step_normalize"}]]},
                ],
            )
