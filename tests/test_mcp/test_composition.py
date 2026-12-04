"""
Tests for Phase 4 MCP tools: atomic workflow composition and WorkflowSet operations.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.errors import MCPToolError

from py_mcp.tools.composition import (
    create_workflow,
    add_formula,
    add_recipe,
    add_model,
    add_postprocessor,
    add_step,
    fit_workflow,
    bake_preview,
    list_selectors,
    list_workflows,
    extract_preprocessed_data,
    inspect_workflow,
    get_recipe_info,
)
from py_mcp.tools.data import (
    list_registered_datasets,
    list_datasets_info,
    transform_dataset,
    profile_for_modeling,
)
from py_mcp.tools.modeling import list_registered_models
from py_mcp.tools.recipes import generate_formula_combinations
from py_mcp.tools.workflowsets import (
    create_workflowset,
    fit_workflowset,
    rank_workflowset,
    collect_workflowset_metrics,
    fit_workflowset_models,
    extract_model_comparison,
    filter_coefficients,
    filter_stats,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


def make_regression_df(n=120):
    """Simple regression dataset."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def make_ts_df(n=200):
    """Time series regression dataset."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x1 = np.random.randn(n)
    y = 100 + 3 * x1 + np.linspace(0, 50, n) + np.random.randn(n) * 2
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


def make_panel_df(n_per_group=50):
    """Panel dataset with date + group columns."""
    np.random.seed(42)
    dfs = []
    for grp in ["A", "B", "C"]:
        dates = pd.date_range("2020-01-01", periods=n_per_group, freq="D")
        x1 = np.random.randn(n_per_group)
        y = 100 + 3 * x1 + np.random.randn(n_per_group)
        dfs.append(pd.DataFrame({"date": dates, "group": grp, "x1": x1, "y": y}))
    return pd.concat(dfs, ignore_index=True)


def _extract_id(result_text, key="workflow_id"):
    """Extract an ID from markdown tool output.

    Looks for the pattern **key**: `value` and returns value.
    Falls back to splitting on backticks.
    """
    for line in result_text.split("\n"):
        if key in line and "`" in line:
            return line.split("`")[1]
    # Fallback: first backtick-enclosed string
    if "`" in result_text:
        return result_text.split("`")[1]
    raise ValueError(f"Could not extract '{key}' from result text")


def make_nan_df(n=100):
    """Dataset with NaN values including trailing NaN in target."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    # Scatter some NaN in x2
    df.loc[5, "x2"] = np.nan
    df.loc[20, "x2"] = np.nan
    # Trailing NaN in target
    df.loc[95:, "y"] = np.nan
    return df


# ===========================================================================
# Atomic Workflow Composition
# ===========================================================================


@pytest.mark.mcp
class TestCreateWorkflow:
    """Tests for create_workflow."""

    def test_create_empty(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        assert "Workflow Created" in result
        assert "workflow_id" in result

    def test_workflow_registered(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        assert wf_id in ctx.lifespan_context.workflows


@pytest.mark.mcp
class TestAddFormula:
    """Tests for add_formula."""

    def test_basic_formula(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        assert "Formula Added" in result
        assert "y ~ x1 + x2" in result

    def test_invalid_workflow_id(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="not found"):
            add_formula(ctx=ctx, workflow_id="no_such_wf", formula="y ~ x1")


@pytest.mark.mcp
class TestAddModel:
    """Tests for add_model."""

    def test_basic_model(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_model(
            ctx=ctx,
            workflow_id=wf_id,
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Added" in result
        assert "linear_reg" in result

    def test_model_with_params(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_model(
            ctx=ctx,
            workflow_id=wf_id,
            model_type="boost_tree",
            engine="xgboost",
            model_params={"trees": 50},
        )
        assert "Model Added" in result
        assert "boost_tree" in result

    def test_invalid_model_type(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        with pytest.raises(MCPToolError, match="Unknown model_type"):
            add_model(
                ctx=ctx,
                workflow_id=wf_id,
                model_type="nonexistent_model",
                engine="sklearn",
            )

    def test_quantile_mode_reaches_set_mode(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_model(
            ctx=ctx,
            workflow_id=wf_id,
            model_type="quantile_reg",
            engine="sklearn",
            mode="quantile regression",
            quantile_levels="0.1,0.5,0.9",
        )
        assert "Model Added" in result
        entry = ctx.lifespan_context.workflows[wf_id]
        spec = entry["workflow"].spec
        assert spec.mode == "quantile regression"
        assert spec.args["quantile_levels"] == (0.1, 0.5, 0.9)
        assert entry["model_params"]["mode"] == "quantile regression"
        assert entry["model_params"]["quantile_levels"] == "0.1,0.5,0.9"

    def test_mode_inside_model_params_is_not_a_factory_kwarg(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        add_model(
            ctx=ctx,
            workflow_id=wf_id,
            model_type="quantile_reg",
            engine="sklearn",
            model_params={
                "mode": "quantile regression",
                "quantile_levels": [0.2, 0.8],
                "quantile": 0.5,
            },
        )
        spec = ctx.lifespan_context.workflows[wf_id]["workflow"].spec
        assert spec.mode == "quantile regression"
        assert spec.args["quantile_levels"] == (0.2, 0.8)
        assert spec.args["quantile"] == 0.5


@pytest.mark.mcp
class TestAddPostprocessor:
    """Tests for add_postprocessor."""

    def test_clip_lower_bound(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_postprocessor(ctx=ctx, workflow_id=wf_id, clip_lower=0)
        assert "Postprocessor Added" in result
        assert ctx.lifespan_context.workflows[wf_id]["workflow"].post.clip == (0.0, None)

    def test_missing_adjustment_raises(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        with pytest.raises(MCPToolError, match="postprocessor"):
            add_postprocessor(ctx=ctx, workflow_id=wf_id)


@pytest.mark.mcp
class TestAddRecipe:
    """Tests for add_recipe."""

    def test_basic_recipe(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        result = add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )
        assert "Recipe Added" in result
        assert "step_normalize" in result

    def test_invalid_step(self):
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        with pytest.raises(MCPToolError, match="Unknown recipe step"):
            add_recipe(
                ctx=ctx,
                workflow_id=wf_id,
                formula="y ~ x1",
                steps=[{"step": "step_nonexistent", "columns": []}],
            )

    def test_formula_recipe_conflict(self):
        """Can't add recipe after formula."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]

        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1")

        with pytest.raises(MCPToolError, match="already has a formula"):
            add_recipe(
                ctx=ctx,
                workflow_id=wf_id,
                formula="y ~ x1",
                steps=[{"step": "step_normalize", "columns": ["x1"]}],
            )


@pytest.mark.mcp
class TestFitWorkflow:
    """Tests for fit_workflow."""

    def test_formula_fit(self):
        """Fit workflow with formula + model."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="fit_test")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")

        result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)
        assert "Workflow Fitted Successfully" in result
        assert "model_id" in result
        assert "RMSE" in result

    def test_recipe_fit(self):
        """Fit workflow with recipe + model."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="recipe_fit")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")

        result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)
        assert "Workflow Fitted Successfully" in result

    def test_no_preprocessing_raises(self):
        """Workflow without formula/recipe raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")

        with pytest.raises(MCPToolError, match="no preprocessing"):
            fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)

    def test_no_model_raises(self):
        """Workflow without model raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")

        with pytest.raises(MCPToolError, match="no model"):
            fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)


@pytest.mark.mcp
class TestBakePreview:
    """Tests for bake_preview."""

    def test_basic_preview(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="bake_data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )

        result = bake_preview(ctx=ctx, workflow_id=wf_id, dataset_id=did)
        assert "Bake Preview" in result
        assert "Preview" in result

    def test_no_recipe_raises(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1")

        with pytest.raises(MCPToolError, match="no recipe"):
            bake_preview(ctx=ctx, workflow_id=wf_id, dataset_id=did)


@pytest.mark.mcp
class TestAddStep:
    """Tests for add_step -- omitted/None/[] columns must actually transform
    data via the step's default selector, not silently no-op."""

    def _baked(self, ctx, wf_id, df, dataset_id):
        wf = ctx.lifespan_context.workflows[wf_id]["workflow"]
        rec = wf.preprocessor
        return rec.prep(df).bake(df)

    def test_explicit_none_columns_actually_transforms_data(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2", steps=[])
        add_step(ctx=ctx, workflow_id=wf_id, step_name="step_normalize", columns=None)

        baked = self._baked(ctx, wf_id, df, did)
        assert abs(baked["x1"].mean()) < 1e-6
        assert abs(baked["x1"].std(ddof=0) - 1.0) < 1e-6

    def test_omitted_columns_kwarg_actually_transforms_data(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2", steps=[])
        add_step(ctx=ctx, workflow_id=wf_id, step_name="step_normalize")

        baked = self._baked(ctx, wf_id, df, did)
        assert abs(baked["x1"].mean()) < 1e-6
        assert abs(baked["x1"].std(ddof=0) - 1.0) < 1e-6

    def test_explicit_empty_list_columns_still_treated_as_default(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2", steps=[])
        add_step(ctx=ctx, workflow_id=wf_id, step_name="step_normalize", columns=[])

        baked = self._baked(ctx, wf_id, df, did)
        assert abs(baked["x1"].mean()) < 1e-6
        assert abs(baked["x1"].std(ddof=0) - 1.0) < 1e-6

    def test_step_lag_default_columns_produces_lag_feature(self):
        ctx = make_mock_ctx()
        df = make_ts_df()
        did = ctx.lifespan_context.datasets.register(df, name="ts_data")

        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_recipe(ctx=ctx, workflow_id=wf_id, formula="y ~ x1", steps=[])
        add_step(ctx=ctx, workflow_id=wf_id, step_name="step_lag", params={"lags": [1]})

        baked = self._baked(ctx, wf_id, df, did)
        lag_cols = [c for c in baked.columns if "lag" in c]
        assert len(lag_cols) > 0


@pytest.mark.mcp
class TestListSelectors:
    """Tests for list_selectors."""

    def test_returns_selectors(self):
        ctx = make_mock_ctx()
        result = list_selectors(ctx=ctx)
        assert "all_predictors" in result
        assert "all_numeric" in result
        assert "starts_with" in result


@pytest.mark.mcp
class TestListWorkflows:
    """Tests for list_workflows."""

    def test_empty(self):
        ctx = make_mock_ctx()
        result = list_workflows(ctx=ctx)
        assert "No workflows" in result

    def test_with_workflows(self):
        ctx = make_mock_ctx()
        create_workflow(ctx=ctx)
        result = list_workflows(ctx=ctx)
        assert "wf_" in result


# ===========================================================================
# WorkflowSet Operations
# ===========================================================================


@pytest.mark.mcp
class TestCreateWorkflowSet:
    """Tests for create_workflowset."""

    def test_basic_creation(self):
        ctx = make_mock_ctx()
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2", "y ~ x1"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )

        assert "WorkflowSet Created" in result
        assert "workflowset_id" in result
        assert "4" in result  # 2 formulas x 2 models

    def test_empty_formulas_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="No formulas"):
            create_workflowset(
                ctx=ctx,
                formulas=[],
                model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            )

    def test_missing_model_type_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="Missing 'model_type'"):
            create_workflowset(
                ctx=ctx,
                formulas=["y ~ x1"],
                model_specs=[{"engine": "sklearn"}],
            )

    def test_params_quantile_mode_is_applied(self):
        ctx = make_mock_ctx()
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x"],
            model_specs=[
                {
                    "model_type": "quantile_reg",
                    "engine": "sklearn",
                    "params": {
                        "mode": "quantile regression",
                        "quantile_levels": "0.1,0.9",
                    },
                }
            ],
        )
        assert "WorkflowSet Created" in result
        wfset_id = result.split("`")[1]
        wf_set = ctx.lifespan_context.workflows[wfset_id]["workflowset"]
        modes = [wf.spec.mode for wf in wf_set.workflows.values()]
        levels = [wf.spec.args["quantile_levels"] for wf in wf_set.workflows.values()]
        assert modes == ["quantile regression"]
        assert levels == [(0.1, 0.9)]


@pytest.mark.mcp
class TestFitWorkflowSet:
    """Tests for fit_workflowset."""

    def test_basic_fit(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="wfset_data")

        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        wfset_id = wfset_result.split("`")[1]

        result = fit_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
            cv_folds=3,
        )

        assert "Evaluation Results" in result

    def test_invalid_wfset_id(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        with pytest.raises(MCPToolError, match="not found"):
            fit_workflowset(
                ctx=ctx,
                workflowset_id="no_such_wfset",
                dataset_id=did,
            )

    def test_not_fitted_rank_raises(self):
        """Ranking unfitted WorkflowSet raises error."""
        ctx = make_mock_ctx()
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        wfset_id = wfset_result.split("`")[1]

        with pytest.raises(MCPToolError, match="not been evaluated"):
            rank_workflowset(ctx=ctx, workflowset_id=wfset_id)

    def test_not_fitted_collect_raises(self):
        """Collecting metrics from unfitted WorkflowSet raises error."""
        ctx = make_mock_ctx()
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        wfset_id = wfset_result.split("`")[1]

        with pytest.raises(MCPToolError, match="not been evaluated"):
            collect_workflowset_metrics(ctx=ctx, workflowset_id=wfset_id)


@pytest.mark.mcp
class TestRankWorkflowSet:
    """Tests for rank_workflowset after fitting."""

    def test_rank_after_fit(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="rank_data")

        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        wfset_id = wfset_result.split("`")[1]

        fit_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
            cv_folds=3,
        )

        result = rank_workflowset(ctx=ctx, workflowset_id=wfset_id, metric="rmse")
        assert "Ranking" in result
        assert "Best workflow" in result


@pytest.mark.mcp
class TestCollectWorkflowSetMetrics:
    """Tests for collect_workflowset_metrics after fitting."""

    def test_collect_after_fit(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="collect_data")

        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
            ],
        )
        wfset_id = wfset_result.split("`")[1]

        fit_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
            cv_folds=3,
        )

        result = collect_workflowset_metrics(ctx=ctx, workflowset_id=wfset_id)
        assert "Metrics" in result


# ===========================================================================
# Phase 5 - Model Analysis Pipeline
# ===========================================================================


def _create_and_fit_workflowset(ctx, df, formulas, model_specs):
    """Helper: create workflowset, register data, fit models."""
    did = ctx.lifespan_context.datasets.register(df, name="analysis_data")
    wfset_result = create_workflowset(
        ctx=ctx,
        formulas=formulas,
        model_specs=model_specs,
    )
    wfset_id = wfset_result.split("`")[1]
    return wfset_id, did


@pytest.mark.mcp
class TestFitWorkflowSetModels:
    """Tests for fit_workflowset_models."""

    def test_basic_fit(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        result = fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "Models Fitted" in result
        assert "model_id" in result
        # Should have 2 model_ids (1 formula x 2 models)
        model_ids = [m["model_id"] for m in ctx.lifespan_context.models.list_models()]
        assert len(model_ids) == 2

    def test_multiple_formulas(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2", "y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        result = fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "2 of 2" in result

    def test_invalid_wfset_id(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")
        with pytest.raises(MCPToolError, match="not found"):
            fit_workflowset_models(
                ctx=ctx,
                workflowset_id="bad_id",
                dataset_id=did,
            )

    def test_caches_extract_outputs(self):
        """Fitted models should have cached extract_outputs results."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        model_ids = [m["model_id"] for m in ctx.lifespan_context.models.list_models()]
        # Cache should be populated
        cached = ctx.lifespan_context.results.get(model_ids[0])
        assert cached is not None

    def test_returns_metrics(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        result = fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "rmse" in result
        assert "r_squared" in result


@pytest.mark.mcp
class TestExtractModelComparison:
    """Tests for extract_model_comparison."""

    def _fit_two_models(self, ctx):
        """Helper to fit two models and return their IDs."""
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        return [m["model_id"] for m in ctx.lifespan_context.models.list_models()]

    def test_all_sections(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = extract_model_comparison(
            ctx=ctx,
            model_ids=model_ids,
            section="all",
        )
        assert "Coefficients Comparison" in result
        assert "Model Statistics Comparison" in result

    def test_coefficients_only(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = extract_model_comparison(
            ctx=ctx,
            model_ids=model_ids,
            section="coefficients",
        )
        assert "Coefficients Comparison" in result
        assert "Statistics" not in result

    def test_stats_only(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = extract_model_comparison(
            ctx=ctx,
            model_ids=model_ids,
            section="stats",
        )
        assert "Model Statistics Comparison" in result

    def test_empty_model_ids_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="No model_ids"):
            extract_model_comparison(ctx=ctx, model_ids=[])

    def test_invalid_section_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="Invalid section"):
            extract_model_comparison(ctx=ctx, model_ids=["fake"], section="bad")

    def test_has_model_id_column(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = extract_model_comparison(
            ctx=ctx,
            model_ids=model_ids,
            section="coefficients",
        )
        assert "model_id" in result


@pytest.mark.mcp
class TestFilterCoefficients:
    """Tests for filter_coefficients."""

    def _fit_linear_models(self, ctx):
        """Helper to fit two linear models (which have p-values)."""
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2", "y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        return [m["model_id"] for m in ctx.lifespan_context.models.list_models()]

    def test_basic_filter(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_linear_models(ctx)
        result = filter_coefficients(
            ctx=ctx,
            model_ids=model_ids,
            p_value_max=0.05,
        )
        assert "Coefficient Analysis" in result
        assert "Model Summary" in result
        assert "significant" in result

    def test_includes_stats(self):
        """Stats DataFrame from extract_outputs should be included."""
        ctx = make_mock_ctx()
        model_ids = self._fit_linear_models(ctx)
        result = filter_coefficients(ctx=ctx, model_ids=model_ids)
        assert "Model Performance" in result

    def test_show_all_with_flags(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_linear_models(ctx)
        result = filter_coefficients(
            ctx=ctx,
            model_ids=model_ids,
            show_significant_only=False,
        )
        assert "Coefficient Analysis" in result
        # Should have all coefficients, not just significant
        assert "high_vif" in result

    def test_strict_p_value(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_linear_models(ctx)
        result = filter_coefficients(
            ctx=ctx,
            model_ids=model_ids,
            p_value_max=0.001,
        )
        assert "Coefficient Analysis" in result

    def test_empty_model_ids_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="No model_ids"):
            filter_coefficients(ctx=ctx, model_ids=[])

    def test_tree_model_handles_nan_pvalues(self):
        """Tree models have NaN p-values; should be handled gracefully."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "decision_tree", "engine": "sklearn"}],
        )
        fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        model_ids = [m["model_id"] for m in ctx.lifespan_context.models.list_models()]
        result = filter_coefficients(ctx=ctx, model_ids=model_ids)
        assert "n/a" in result or "tree model" in result

    def test_all_significant_flag(self):
        """For the regression data with strong signal, predictors should be significant."""
        ctx = make_mock_ctx()
        model_ids = self._fit_linear_models(ctx)
        result = filter_coefficients(
            ctx=ctx,
            model_ids=model_ids,
            p_value_max=0.05,
        )
        assert "all_significant" in result


@pytest.mark.mcp
class TestFilterStats:
    """Tests for filter_stats."""

    def _fit_two_models(self, ctx):
        """Helper to fit two models and return their IDs."""
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        return [m["model_id"] for m in ctx.lifespan_context.models.list_models()]

    def test_basic_ranking(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(ctx=ctx, model_ids=model_ids)
        assert "Model Performance Ranking" in result
        assert "Ranked by" in result
        assert "rmse" in result

    def test_rank_by_r_squared(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(ctx=ctx, model_ids=model_ids, rank_by="r_squared")
        assert "descending" in result

    def test_threshold_filtering(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(
            ctx=ctx,
            model_ids=model_ids,
            max_rmse=100.0,
            min_r_squared=0.0,
        )
        assert "Passing" in result
        assert "passes_all" in result
        assert "Thresholds" in result

    def test_strict_threshold_filters_out(self):
        """Very strict thresholds should flag models as failing."""
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(
            ctx=ctx,
            model_ids=model_ids,
            max_rmse=0.001,  # impossibly strict
        )
        assert "Passing" in result
        assert "0 of 2" in result

    def test_best_model_shown(self):
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(ctx=ctx, model_ids=model_ids)
        assert "Best model" in result

    def test_empty_model_ids_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="No model_ids"):
            filter_stats(ctx=ctx, model_ids=[])

    def test_split_train(self):
        """Should work with split='train'."""
        ctx = make_mock_ctx()
        model_ids = self._fit_two_models(ctx)
        result = filter_stats(ctx=ctx, model_ids=model_ids, split="train")
        assert "Model Performance Ranking" in result or "No stats found" in result


# ===========================================================================
# Phase 6 - Discoverability & Recipe WorkflowSets
# ===========================================================================


@pytest.mark.mcp
class TestListRegisteredModels:
    """Tests for list_registered_models."""

    def test_empty_registry(self):
        ctx = make_mock_ctx()
        result = list_registered_models(ctx=ctx)
        assert "No models registered" in result

    def test_after_fitting(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        result = create_workflow(ctx=ctx)
        wf_id = result.split("`")[1]
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")
        fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)

        result = list_registered_models(ctx=ctx)
        assert "Registered Models" in result
        assert "linear_reg" in result
        assert "sklearn" in result

    def test_shows_multiple_models(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        wfset_id, did = _create_and_fit_workflowset(
            ctx,
            df,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        fit_workflowset_models(ctx=ctx, workflowset_id=wfset_id, dataset_id=did)
        result = list_registered_models(ctx=ctx)
        assert "(2)" in result


@pytest.mark.mcp
class TestListRegisteredDatasets:
    """Tests for list_registered_datasets."""

    def test_empty_registry(self):
        ctx = make_mock_ctx()
        result = list_registered_datasets(ctx=ctx)
        assert "No datasets registered" in result

    def test_after_loading(self):
        ctx = make_mock_ctx()
        df = make_regression_df(80)
        ctx.lifespan_context.datasets.register(df, name="test_data")
        result = list_registered_datasets(ctx=ctx)
        assert "Registered Datasets" in result
        assert "test_data" in result
        assert "80" in result  # rows

    def test_shows_multiple_datasets(self):
        ctx = make_mock_ctx()
        ctx.lifespan_context.datasets.register(make_regression_df(50), name="ds1")
        ctx.lifespan_context.datasets.register(make_regression_df(100), name="ds2")
        result = list_registered_datasets(ctx=ctx)
        assert "(2)" in result


@pytest.mark.mcp
class TestWorkflowSetRecipeSupport:
    """Tests for recipe_steps in create_workflowset and fit_workflowset_models."""

    def test_create_with_recipe_steps(self):
        ctx = make_mock_ctx()
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            recipe_steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )
        assert "WorkflowSet Created" in result
        assert "step_normalize" in result

    def test_recipe_steps_stored(self):
        ctx = make_mock_ctx()
        result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            recipe_steps=[{"step": "step_normalize", "columns": ["x1"]}],
        )
        wfset_id = result.split("`")[1]
        entry = ctx.lifespan_context.workflows[wfset_id]
        assert entry["recipe_steps"] == [{"step": "step_normalize", "columns": ["x1"]}]

    def test_fit_with_recipe_steps(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="recipe_data")
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            recipe_steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )
        wfset_id = wfset_result.split("`")[1]
        result = fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "Models Fitted" in result
        model_ids = [m["model_id"] for m in ctx.lifespan_context.models.list_models()]
        assert len(model_ids) == 1

    def test_no_recipe_steps_still_works(self):
        """Omitting recipe_steps should use formula-only path."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
        )
        wfset_id = wfset_result.split("`")[1]
        entry = ctx.lifespan_context.workflows[wfset_id]
        assert entry["recipe_steps"] == []
        result = fit_workflowset_models(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "Models Fitted" in result

    def test_recipe_metadata_stored(self):
        """Fitted models should have recipe_steps in metadata."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="recipe_meta")
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[{"model_type": "linear_reg", "engine": "sklearn"}],
            recipe_steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )
        wfset_id = wfset_result.split("`")[1]
        fit_workflowset_models(ctx=ctx, workflowset_id=wfset_id, dataset_id=did)
        model_ids = [m["model_id"] for m in ctx.lifespan_context.models.list_models()]
        meta = ctx.lifespan_context.models.get_metadata(model_ids[0])
        assert "step_normalize" in meta.get("recipe_steps", [])


# ===========================================================================
# Phase 7A - GenAI Integration Tools
# ===========================================================================


@pytest.mark.mcp
class TestTransformDataset:
    """Tests for transform_dataset."""

    def test_rename_columns(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            rename_columns={"x1": "feature_1", "x2": "feature_2"},
        )
        assert "Transformed dataset" in result
        assert "Renamed 2 columns" in result
        # Verify new dataset has renamed columns
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert "feature_1" in new_df.columns
        assert "x1" not in new_df.columns

    def test_drop_columns(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            drop_columns=["x2"],
        )
        assert "Dropped 1 columns" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert "x2" not in new_df.columns

    def test_cast_to_float(self):
        ctx = make_mock_ctx()
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        did = ctx.lifespan_context.datasets.register(df, name="int_data")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            cast_types={"x": "float64"},
        )
        assert "Cast 1 columns" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert new_df["x"].dtype == np.float64

    def test_cast_to_datetime(self):
        ctx = make_mock_ctx()
        df = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "y": [1, 2]})
        did = ctx.lifespan_context.datasets.register(df, name="str_dates")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            cast_types={"date": "datetime"},
        )
        assert "Cast 1 columns" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert pd.api.types.is_datetime64_any_dtype(new_df["date"])

    def test_filter_rows(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            filter_expr="x1 > 0",
        )
        assert "Filtered" in result
        assert "rows removed" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert (new_df["x1"] > 0).all()

    def test_drop_na(self):
        ctx = make_mock_ctx()
        df = make_nan_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="nan_data")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            drop_na_columns=["y"],
        )
        assert "Dropped" in result
        assert "rows with NaN" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert new_df["y"].isna().sum() == 0

    def test_fill_na_numeric(self):
        ctx = make_mock_ctx()
        df = make_nan_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="nan_data")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            fill_na={"x2": 0},
        )
        assert "Filled NaN" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert new_df["x2"].isna().sum() == 0

    def test_fill_na_ffill(self):
        ctx = make_mock_ctx()
        df = make_nan_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="nan_data")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            fill_na={"x2": "ffill"},
        )
        assert "Filled NaN" in result

    def test_sort_by(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            sort_by=["x1"],
        )
        assert "Sorted by" in result
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert (new_df["x1"].diff().dropna() >= 0).all()

    def test_chained_transforms(self):
        ctx = make_mock_ctx()
        df = make_nan_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            fill_na={"x2": 0},
            drop_na_columns=["y"],
            sort_by=["x1"],
        )
        assert "3" in result  # 3 transforms applied
        new_id = result.split("`")[1]
        new_df = ctx.lifespan_context.datasets.get(new_id)
        assert new_df["x2"].isna().sum() == 0
        assert new_df["y"].isna().sum() == 0

    def test_invalid_column_raises(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        with pytest.raises(MCPToolError, match="not found"):
            transform_dataset(
                ctx=ctx,
                dataset_id=did,
                drop_columns=["nonexistent"],
            )

    def test_empty_result_warning(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="raw")
        with pytest.raises(MCPToolError, match="removed all|filtered"):
            transform_dataset(
                ctx=ctx,
                dataset_id=did,
                filter_expr="x1 > 999",
            )


@pytest.mark.mcp
class TestGenerateFormulaCombinations:
    """Tests for generate_formula_combinations."""

    def test_combination_basic(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
        )
        assert "Formula Combinations" in result
        assert "y ~ x1" in result

    def test_combination_min_max(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
            min_predictors=2,
            max_predictors=2,
        )
        assert "Formula Combinations" in result
        # Only 2-predictor combos: C(3,2) = 3
        assert "3 total" in result

    def test_leave_one_out(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
            mode="leave_one_out",
        )
        assert "Formula Combinations" in result
        # 3 leave-one-out formulas (each missing one predictor)
        assert "3 total" in result

    def test_positional_mode(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            mode="positional",
            predictor_positions={"1": ["a", "b"], "2": ["c", "d"]},
        )
        assert "Formula Combinations" in result
        # pos1: 2 formulas, pos1+pos2: 2*2=4 formulas = 6 total
        assert "6 total" in result

    def test_max_formulas_cap(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=5,
        )
        assert "showing 5" in result
        assert "more formulas not shown" in result

    def test_empty_predictors_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="predictors required"):
            generate_formula_combinations(
                ctx=ctx,
                outcome="y",
                mode="combination",
            )

    def test_interactions(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            include_interactions=True,
        )
        assert "I(x1*x2)" in result or "I(x2*x1)" in result

    def test_polynomials(self):
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            include_polynomials=True,
        )
        assert "I(x1**2)" in result or "I(x2**2)" in result

    def test_unknown_mode_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="Unknown mode"):
            generate_formula_combinations(
                ctx=ctx,
                outcome="y",
                predictors=["x1"],
                mode="bad_mode",
            )

    # ------------------------------------------------------------------
    # Tests for sampling_strategy
    # ------------------------------------------------------------------

    def test_sampling_strategy_first_is_default(self):
        """'first' strategy preserves prefix ordering — same as old behaviour."""
        ctx = make_mock_ctx()
        result_default = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=3,
        )
        result_first = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=3,
            sampling_strategy="first",
        )
        assert result_default == result_first

    def test_sampling_strategy_random_respects_cap(self):
        """'random' strategy returns exactly max_formulas items."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=4,
            sampling_strategy="random",
        )
        assert "showing 4" in result
        assert "Sampling strategy: `random`" in result

    def test_sampling_strategy_random_is_reproducible(self):
        """Two calls with strategy='random' produce the same formulas."""
        ctx = make_mock_ctx()
        kwargs = dict(
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=4,
            sampling_strategy="random",
        )
        r1 = generate_formula_combinations(ctx=ctx, **kwargs)
        r2 = generate_formula_combinations(ctx=ctx, **kwargs)
        assert r1 == r2

    def test_sampling_strategy_stratified_respects_cap(self):
        """'stratified' strategy returns at most max_formulas items."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=5,
            sampling_strategy="stratified",
        )
        # Count numbered lines to verify the cap
        lines = [l for l in result.splitlines() if l and l[0].isdigit()]
        assert len(lines) <= 5
        assert "Sampling strategy: `stratified`" in result

    def test_sampling_strategy_stratified_covers_all_pred_counts(self):
        """'stratified' strategy includes at least one formula per predictor count."""
        ctx = make_mock_ctx()
        # 5 predictors => pred counts 1..5.  Use a generous cap to see full coverage.
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4", "x5"],
            max_formulas=15,
            sampling_strategy="stratified",
        )
        # Extract formula lines and parse predictor counts from RHS
        selected_formulas = [
            l.split("`")[1] for l in result.splitlines() if l and l[0].isdigit() and "`" in l
        ]
        pred_counts_present = set()
        for f in selected_formulas:
            rhs = f.split("~", 1)[1].strip()
            pred_counts_present.add(rhs.count("+") + 1)
        # All five predictor counts (1-5) should be represented
        assert pred_counts_present == {1, 2, 3, 4, 5}

    def test_sampling_strategy_no_cap_no_note(self):
        """When total <= max_formulas, no sampling strategy note is shown."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            max_formulas=20,
            sampling_strategy="stratified",
        )
        assert "Sampling strategy" not in result

    def test_sampling_strategy_invalid_raises(self):
        """An unrecognised sampling_strategy raises MCPToolError."""
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="Unknown sampling_strategy"):
            generate_formula_combinations(
                ctx=ctx,
                outcome="y",
                predictors=["x1", "x2", "x3", "x4", "x5"],
                max_formulas=3,
                sampling_strategy="top_k",
            )

    # ------------------------------------------------------------------
    # Tests for predictor_subset
    # ------------------------------------------------------------------

    def test_predictor_subset_filters_combination_mode(self):
        """predictor_subset restricts formulas to only subset members."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4"],
            predictor_subset=["x1", "x2"],
        )
        # x3 and x4 should not appear in any formula
        assert "x3" not in result
        assert "x4" not in result
        assert "x1" in result or "x2" in result

    def test_predictor_subset_leave_one_out(self):
        """predictor_subset works with leave_one_out mode."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
            mode="leave_one_out",
            predictor_subset=["x1", "x2"],
        )
        # Only x1 and x2 from the subset — leave_one_out of 2 predictors:
        # formulas with len-1=1 predictor: "y ~ x1" and "y ~ x2" → 2 total
        assert "x3" not in result
        assert "2 total" in result

    def test_predictor_subset_positional_mode(self):
        """predictor_subset filters each position group in positional mode."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            mode="positional",
            predictor_positions={"1": ["a", "bc_col", "c"], "2": ["d", "ef_col"]},
            predictor_subset=["a", "d"],
        )
        # After filtering: pos1 = ["a"], pos2 = ["d"] → only 2 formulas
        # Use unambiguous column names to avoid false matches on substrings
        assert "bc_col" not in result
        assert "c" not in result
        assert "ef_col" not in result
        assert "a" in result
        assert "d" in result

    def test_predictor_subset_no_match_falls_back_to_original(self):
        """predictor_subset with no matching names falls back to original list."""
        ctx = make_mock_ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            predictor_subset=["z99"],  # no overlap
        )
        # Falls back to original predictors — x1 and x2 still present
        assert "x1" in result or "x2" in result

    # ------------------------------------------------------------------
    # Tests for deduplicate
    # ------------------------------------------------------------------

    def test_deduplicate_true_removes_exact_duplicates(self):
        """deduplicate=True removes duplicate formula strings (order-preserving)."""
        ctx = make_mock_ctx()
        # combination mode with min=max=1 produces single-predictor formulas
        result_dedup = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            min_predictors=1,
            max_predictors=1,
            deduplicate=True,
            max_formulas=50,
        )
        lines = [l for l in result_dedup.splitlines() if l and l[0].isdigit()]
        formulas = [l.split("`")[1] for l in lines if "`" in l]
        assert len(formulas) == len(set(formulas))

    def test_deduplicate_false_preserves_duplicates_if_any(self):
        """deduplicate=False does not strip duplicates (default True should)."""
        ctx = make_mock_ctx()
        # With a normal generator there are no duplicates, so just verify it runs
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            deduplicate=False,
            max_formulas=50,
        )
        assert "Formula Combinations" in result

    def test_deduplicate_default_is_true(self):
        """Calling without deduplicate should behave the same as deduplicate=True."""
        ctx = make_mock_ctx()
        r_implicit = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
        )
        r_explicit = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
            deduplicate=True,
        )
        assert r_implicit == r_explicit


@pytest.mark.mcp
class TestProfileForModeling:
    """Tests for profile_for_modeling."""

    def test_cross_sectional(self):
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="cross")
        result = profile_for_modeling(ctx=ctx, dataset_id=did)
        assert "cross_sectional" in result
        assert "linear_reg" in result
        assert "rand_forest" in result
        assert "vfold_cv" in result

    def test_time_series(self):
        ctx = make_mock_ctx()
        df = make_ts_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="ts")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")
        assert "time_series" in result
        assert "arima_reg" in result
        assert "time_series_cv" in result
        assert "step_lag" in result

    def test_panel_data(self):
        ctx = make_mock_ctx()
        df = make_panel_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="panel")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")
        assert "panel" in result
        assert "fit_nested_workflow" in result
        assert "Group columns" in result

    def test_auto_detect_target(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        result = profile_for_modeling(ctx=ctx, dataset_id=did)
        # Should auto-detect "y" column
        assert "`y`" in result

    def test_explicit_target(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="x1")
        assert "`x1`" in result

    def test_nan_detection(self):
        ctx = make_mock_ctx()
        df = make_nan_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="nan_data")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")
        assert "NaN Analysis" in result
        assert "Trailing NaN in target" in result
        assert "step_impute_median" in result

    def test_invalid_target_raises(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        with pytest.raises(MCPToolError, match="not found"):
            profile_for_modeling(ctx=ctx, dataset_id=did, target="nonexistent")

    def test_model_recommendations_match_data_type(self):
        """Time series data should not recommend rand_forest, cross-sectional should."""
        ctx = make_mock_ctx()
        # Time series
        ts_df = make_ts_df(100)
        ts_id = ctx.lifespan_context.datasets.register(ts_df, name="ts")
        ts_result = profile_for_modeling(ctx=ctx, dataset_id=ts_id, target="y")
        assert "arima_reg" in ts_result
        assert "rand_forest" not in ts_result

        # Cross-sectional
        cs_df = make_regression_df(100)
        cs_id = ctx.lifespan_context.datasets.register(cs_df, name="cs")
        cs_result = profile_for_modeling(ctx=ctx, dataset_id=cs_id)
        assert "rand_forest" in cs_result

    def test_formula_suggestions(self):
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="data")
        result = profile_for_modeling(ctx=ctx, dataset_id=did)
        assert "Suggested Formulas" in result
        assert "y ~ ." in result


# ---------------------------------------------------------------------------
# list_datasets_info tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestListDatasetsInfo:
    """Tests for the list_datasets_info tool."""

    def test_empty_registry(self):
        """Should return a helpful message when no datasets are registered."""
        ctx = make_mock_ctx()
        result = list_datasets_info(ctx=ctx)
        assert "No datasets registered" in result

    def test_single_dataset(self):
        """Should show shape, columns, dtypes, and memory for one dataset."""
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="reg")

        result = list_datasets_info(ctx=ctx)

        assert did in result
        assert "50 rows x 3 columns" in result
        assert "MB" in result
        # Check column names appear in the table
        for col in ["y", "x1", "x2"]:
            assert col in result

    def test_multiple_datasets(self):
        """All registered datasets should appear in the output."""
        ctx = make_mock_ctx()
        df1 = make_regression_df(30)
        df2 = make_ts_df(60)
        id1 = ctx.lifespan_context.datasets.register(df1, name="reg")
        id2 = ctx.lifespan_context.datasets.register(df2, name="ts")

        result = list_datasets_info(ctx=ctx)

        assert "Registered Datasets (2)" in result
        assert id1 in result
        assert id2 in result
        assert "30 rows x 3 columns" in result
        assert "60 rows" in result

    def test_shows_nan_info(self):
        """NaN counts should appear for columns that have missing values."""
        ctx = make_mock_ctx()
        df = pd.DataFrame(
            {
                "a": [1.0, 2.0, np.nan, 4.0, np.nan],
                "b": [10, 20, 30, 40, 50],
                "c": [np.nan, np.nan, np.nan, 4.0, 5.0],
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="nans")

        result = list_datasets_info(ctx=ctx)

        assert did in result
        # Column 'a' has 2 NaNs, 'c' has 3 NaNs, 'b' has 0
        # The NaN column in the table should show non-zero values
        assert "5 rows x 3 columns" in result
        # Verify the table has NaN header
        assert "NaN" in result

    def test_shows_date_range(self):
        """Datetime columns should show date range in the output."""
        ctx = make_mock_ctx()
        df = make_ts_df(100)
        did = ctx.lifespan_context.datasets.register(df, name="ts")

        result = list_datasets_info(ctx=ctx)

        assert "Date range" in result
        assert "date" in result


# ---------------------------------------------------------------------------
# extract_preprocessed_data tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestExtractPreprocessedData:
    """Tests for the extract_preprocessed_data tool."""

    def test_extract_formula_workflow(self):
        """Extract preprocessed data from a formula-based fitted workflow."""
        ctx = make_mock_ctx()
        df = make_regression_df(120)
        did = ctx.lifespan_context.datasets.register(df, name="reg")

        # Build and fit a workflow
        wf_id = _extract_id(create_workflow(ctx=ctx))
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")
        fit_result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did, test_prop=0.2)

        # Get the model_id from fit result
        model_id = None
        for line in fit_result.split("\n"):
            if "model_id" in line and "`" in line:
                model_id = line.split("`")[1]
                break
        assert model_id is not None

        result = extract_preprocessed_data(
            ctx=ctx,
            workflow_id=model_id,
            dataset_id=did,
        )

        assert "Preprocessed Data" in result
        assert "model_registry" in result
        assert "x1" in result
        assert "x2" in result
        assert "Columns and dtypes" in result

    def test_extract_recipe_workflow(self):
        """Extract preprocessed data from a recipe-based fitted workflow."""
        ctx = make_mock_ctx()
        df = make_regression_df(120)
        did = ctx.lifespan_context.datasets.register(df, name="reg")

        # Build and fit a workflow with recipe
        wf_id = _extract_id(create_workflow(ctx=ctx))
        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")
        fit_result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did, test_prop=0.2)

        model_id = None
        for line in fit_result.split("\n"):
            if "model_id" in line and "`" in line:
                model_id = line.split("`")[1]
                break
        assert model_id is not None

        result = extract_preprocessed_data(
            ctx=ctx,
            workflow_id=model_id,
            dataset_id=did,
        )

        assert "Preprocessed Data" in result
        assert "Preprocessed shape" in result

    def test_extract_missing_model_raises(self):
        """Missing model ID raises appropriate error."""
        ctx = make_mock_ctx()
        df = make_regression_df(50)
        did = ctx.lifespan_context.datasets.register(df, name="reg")

        with pytest.raises(Exception, match="not found|No fitted workflow"):
            extract_preprocessed_data(
                ctx=ctx,
                workflow_id="nonexistent_model_id",
                dataset_id=did,
            )

    def test_extract_missing_dataset_raises(self):
        """Missing dataset_id raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="dataset_id is required|not found"):
            extract_preprocessed_data(
                ctx=ctx,
                workflow_id="some_model",
            )


# ===================================================================
# Feature selection steps via add_recipe
# ===================================================================


class TestFeatureSelectionSteps:
    """Tests that feature selection steps can be added to recipes via the MCP tools."""

    def test_add_recipe_with_step_select_corr(self):
        """step_select_corr (unsupervised filter) can be added to a recipe."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        # Add a correlated column
        df["x1_copy"] = df["x1"] + np.random.randn(100) * 0.01
        ctx.lifespan_context.datasets.register(df, "corr_test")

        wf_result = create_workflow(ctx=ctx)
        wf_id = wf_result.split("`")[1]

        result = add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2 + x1_copy",
            steps=[
                {
                    "step": "step_select_corr",
                    "columns": ["x1", "x2", "x1_copy"],
                    "params": {"threshold": 0.9},
                }
            ],
        )
        assert "step_select_corr" in result
        assert "Recipe Added" in result

    def test_add_recipe_with_step_nzv(self):
        """step_nzv (unsupervised filter) can be added to a recipe."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        # Add a near-zero-variance column
        df["const_col"] = 1.0
        ctx.lifespan_context.datasets.register(df, "nzv_test")

        wf_result = create_workflow(ctx=ctx)
        wf_id = wf_result.split("`")[1]

        result = add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2 + const_col",
            steps=[{"step": "step_nzv", "columns": ["x1", "x2", "const_col"], "params": {}}],
        )
        assert "step_nzv" in result
        assert "Recipe Added" in result

    def test_add_recipe_with_step_zv(self):
        """step_zv (unsupervised filter) can be added to a recipe."""
        ctx = make_mock_ctx()
        df = make_regression_df(100)
        ctx.lifespan_context.datasets.register(df, "zv_test")

        wf_result = create_workflow(ctx=ctx)
        wf_id = wf_result.split("`")[1]

        result = add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_zv", "columns": ["x1", "x2"], "params": {}}],
        )
        assert "step_zv" in result
        assert "Recipe Added" in result


# ===========================================================================
# inspect_workflow
# ===========================================================================


@pytest.mark.mcp
class TestInspectWorkflow:
    """Tests for inspect_workflow."""

    def test_inspect_empty_workflow(self):
        """Inspecting a freshly created workflow shows Unfitted, no preprocessor, no model."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = _extract_id(result, "workflow_id")

        result = inspect_workflow(ctx=ctx, workflow_id=wf_id)
        assert "Workflow Inspection" in result
        assert "Unfitted" in result
        assert "None" in result  # No preprocessor
        assert "No model set" in result

    def test_inspect_with_formula_and_model(self):
        """Inspecting a workflow with formula + model shows both."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = _extract_id(result, "workflow_id")

        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")

        result = inspect_workflow(ctx=ctx, workflow_id=wf_id)
        assert "Unfitted" in result
        assert "Formula" in result
        assert "y ~ x1 + x2" in result
        assert "linear_reg" in result
        assert "sklearn" in result

    def test_inspect_fitted_workflow(self):
        """Inspecting a fitted model_id shows Fitted status and model details."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="inspect_fit_data")

        from py_mcp.tools.modeling import build_and_fit_workflow

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        model_id = result.split("**model_id**: `")[1].split("`")[0]

        result = inspect_workflow(ctx=ctx, workflow_id=model_id)
        assert "Fitted" in result
        assert "linear_reg" in result
        assert "sklearn" in result

    def test_inspect_missing_id(self):
        """MCPToolError on nonexistent ID."""
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="not found"):
            inspect_workflow(ctx=ctx, workflow_id="nonexistent_id_12345")

    def test_inspect_with_recipe(self):
        """Inspecting a workflow with recipe shows recipe steps."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = _extract_id(result, "workflow_id")

        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"]},
            ],
        )

        result = inspect_workflow(ctx=ctx, workflow_id=wf_id)
        assert "Recipe" in result
        assert "step_normalize" in result

    def test_inspect_workflowset(self):
        """Inspecting a workflowset shows type and workflow count."""
        ctx = make_mock_ctx()
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2", "y ~ x1"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        wfset_id = _extract_id(wfset_result, "workflowset_id")

        result = inspect_workflow(ctx=ctx, workflow_id=wfset_id)
        assert "WorkflowSet" in result
        assert "Workflow count" in result
        assert "linear_reg" in result
        assert "decision_tree" in result


# ===========================================================================
# get_recipe_info
# ===========================================================================


@pytest.mark.mcp
class TestGetRecipeInfo:
    """Tests for get_recipe_info."""

    def test_info_prepped_recipe(self):
        """get_recipe_info on a prepped recipe shows formula and step names."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="recipe_info_data")

        from py_mcp.tools.recipes import prep_recipe

        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )
        recipe_id = result.split("**Stored as**: `")[1].split("`")[0]

        result = get_recipe_info(ctx=ctx, recipe_id=recipe_id)
        assert "Recipe Info" in result
        assert "y ~ x1 + x2" in result
        assert "step_normalize" in result

    def test_info_workflow_with_recipe(self):
        """get_recipe_info on a workflow with recipe shows steps."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = _extract_id(result, "workflow_id")

        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"]}],
        )

        result = get_recipe_info(ctx=ctx, recipe_id=wf_id)
        assert "Recipe Info" in result
        assert "step_normalize" in result
        assert "Workflow Recipe" in result

    def test_info_missing_id(self):
        """MCPToolError on nonexistent ID."""
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="not found"):
            get_recipe_info(ctx=ctx, recipe_id="nonexistent_recipe_12345")

    def test_info_no_recipe(self):
        """get_recipe_info on a formula-only workflow raises MCPToolError."""
        ctx = make_mock_ctx()
        result = create_workflow(ctx=ctx)
        wf_id = _extract_id(result, "workflow_id")

        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")

        with pytest.raises(MCPToolError, match="has no recipe"):
            get_recipe_info(ctx=ctx, recipe_id=wf_id)

    def test_info_shows_step_details(self):
        """Prepped recipe with step_normalize shows the step name in output."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="step_detail_data")

        from py_mcp.tools.recipes import prep_recipe

        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"], "params": {}},
            ],
        )
        recipe_id = result.split("**Stored as**: `")[1].split("`")[0]

        result = get_recipe_info(ctx=ctx, recipe_id=recipe_id)
        assert "step_normalize" in result
        assert "Steps" in result
