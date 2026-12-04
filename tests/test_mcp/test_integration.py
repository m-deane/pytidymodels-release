"""
Integration tests for MCP server - multi-tool pipeline chains.
"""

import importlib.util

import pytest
import pandas as pd
import numpy as np


from py_mcp.tools.data import load_dataset, explore_dataset
from py_mcp.tools.modeling import (
    build_and_fit_workflow,
    predict_new_data as predict,
    extract_outputs,
    evaluate_model as evaluate,
)
from py_mcp.tools.metadata import (
    list_models,
    list_engines,
    list_metrics,
    get_model_info,
    get_available_engines,
)
from py_mcp.tools.recipes import (
    generate_formula,
    validate_workflow,
    prep_recipe,
    build_recipe,
    validate_recipe,
    juice_recipe,
)
from py_mcp.tools.evaluation import what_if_predict
from py_mcp.tools.interpretation import explain_with_shap
from py_mcp.tools.composition import (
    create_workflow,
    add_formula,
    add_recipe,
    add_model,
    fit_workflow,
    extract_preprocessed_data,
    inspect_workflow,
    get_recipe_info,
)
from py_mcp.tools.workflowsets import (
    create_workflowset,
    fit_workflowset,
    rank_workflowset,
    collect_workflowset_metrics,
)
from py_mcp.tools.tuning import compare_workflows


from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


# ---------------------------------------------------------------------------
# Integration: Full pipeline chains
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestIntegrationPipeline:
    """Test full multi-tool pipelines."""

    def test_csv_load_explore_fit_predict_evaluate(self):
        """Full pipeline: load CSV → explore → fit → predict → evaluate."""
        ctx = make_mock_ctx()

        # Step 1: Load data from inline CSV
        csv_data = "y,x1,x2\n"
        np.random.seed(42)
        for _ in range(80):
            x1 = round(np.random.randn(), 3)
            x2 = round(np.random.randn(), 3)
            y = round(3 * x1 + 2 * x2 + np.random.randn() * 0.5, 3)
            csv_data += f"{y},{x1},{x2}\n"

        load_result = load_dataset(ctx=ctx, csv_data=csv_data, name="integration_test")
        assert "Dataset loaded" in load_result
        assert "integration_test" in load_result

        # Extract dataset_id from response
        dataset_id = None
        for line in load_result.split("\n"):
            if "Dataset loaded" in line and "`" in line:
                dataset_id = line.split("`")[1]
                break
        assert dataset_id is not None

        # Step 2: Explore the dataset
        explore_result = explore_dataset(ctx=ctx, dataset_id=dataset_id)
        assert "80 rows" in explore_result
        assert "3 columns" in explore_result

        # Step 3: Fit a model
        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        assert "Model Fitted Successfully" in fit_result
        assert "linear_reg" in fit_result

        # Extract model_id
        model_id = None
        for line in fit_result.split("\n"):
            if "model_id" in line and "`" in line:
                model_id = line.split("`")[1]
                break
        assert model_id is not None

        # Step 4: Predict on same dataset
        pred_result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "Predictions" in pred_result
        assert ".pred" in pred_result

        # Step 5: Extract outputs
        extract_result = extract_outputs(ctx=ctx, model_id=model_id)
        assert "Outputs" in extract_result or "Coefficients" in extract_result

        # Step 6: Evaluate with default metrics
        eval_result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "rmse" in eval_result
        assert "mae" in eval_result
        assert "r_squared" in eval_result

    def test_multiple_models_on_same_data(self):
        """Fit two different models on the same dataset."""
        ctx = make_mock_ctx()

        # Load data
        np.random.seed(42)
        csv_data = "y,x1,x2\n"
        for _ in range(100):
            x1 = round(np.random.randn(), 3)
            x2 = round(np.random.randn(), 3)
            y = round(3 * x1 + 2 * x2 + np.random.randn() * 0.5, 3)
            csv_data += f"{y},{x1},{x2}\n"

        load_result = load_dataset(ctx=ctx, csv_data=csv_data, name="multi_model")
        dataset_id = load_result.split("`")[1]

        # Fit linear_reg
        fit1 = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        model_id_1 = fit1.split("**model_id**: `")[1].split("`")[0]

        # Fit decision_tree
        fit2 = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="decision_tree",
            engine="sklearn",
        )
        model_id_2 = fit2.split("**model_id**: `")[1].split("`")[0]

        assert model_id_1 != model_id_2

        # Both should have predictions
        pred1 = predict(ctx=ctx, model_id=model_id_1, dataset_id=dataset_id)
        pred2 = predict(ctx=ctx, model_id=model_id_2, dataset_id=dataset_id)
        assert "Predictions" in pred1
        assert "Predictions" in pred2

    def test_evaluate_with_custom_metrics(self):
        """Evaluate using custom metric selection."""
        ctx = make_mock_ctx()

        np.random.seed(42)
        csv_data = "y,x1,x2\n"
        for _ in range(80):
            x1 = round(np.random.randn(), 3)
            x2 = round(np.random.randn(), 3)
            y = round(3 * x1 + 2 * x2 + np.random.randn() * 0.5, 3)
            csv_data += f"{y},{x1},{x2}\n"

        load_dataset(ctx=ctx, csv_data=csv_data, name="metrics_test")
        dataset_id = list(ctx.lifespan_context.datasets._store.keys())[0]

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        model_id = list(ctx.lifespan_context.models._store.keys())[0]

        # Evaluate with custom metrics
        result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            metrics=["rmse", "mape"],
        )
        assert "rmse" in result
        assert "mape" in result


# ---------------------------------------------------------------------------
# Integration: Metadata → Modeling flow
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestMetadataGuidedModeling:
    """Test that metadata tools provide useful info for modeling decisions."""

    def test_list_models_then_fit(self):
        """Use list_models to discover models, then fit one."""
        # Step 1: Discover models
        models_result = list_models(category="linear")
        assert "linear_reg" in models_result

        # Step 2: Check engines
        engines_result = list_engines(model_type="linear_reg")
        assert "sklearn" in engines_result

        # Step 3: Fit the model
        ctx = make_mock_ctx()
        np.random.seed(42)
        csv_data = "y,x1,x2\n"
        for _ in range(50):
            x1 = round(np.random.randn(), 3)
            x2 = round(np.random.randn(), 3)
            y = round(3 * x1 + 2 * x2 + np.random.randn(), 3)
            csv_data += f"{y},{x1},{x2}\n"

        load_dataset(ctx=ctx, csv_data=csv_data, name="guided")
        dataset_id = list(ctx.lifespan_context.datasets._store.keys())[0]

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Fitted Successfully" in result

    def test_list_metrics_then_evaluate(self):
        """Use list_metrics to choose metrics, then evaluate."""
        metrics_info = list_metrics(category="regression")
        assert "mape" in metrics_info

        ctx = make_mock_ctx()
        np.random.seed(42)
        csv_data = "y,x1\n"
        for _ in range(60):
            x1 = round(np.random.uniform(1, 10), 3)
            y = round(2 * x1 + np.random.randn() * 0.5 + 10, 3)
            csv_data += f"{y},{x1}\n"

        load_dataset(ctx=ctx, csv_data=csv_data, name="metrics_guided")
        dataset_id = list(ctx.lifespan_context.datasets._store.keys())[0]

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
        )
        model_id = list(ctx.lifespan_context.models._store.keys())[0]

        result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            metrics=["mape", "r_squared"],
        )
        assert "mape" in result
        assert "r_squared" in result


# ---------------------------------------------------------------------------
# Integration: Phase 2 tool chains
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestPhase2Integration:
    """Test Phase 2 multi-tool chains: formula → validate → fit → explain → what-if."""

    def _setup_data_and_model(self):
        """Shared setup: load data, fit model, return (ctx, dataset_id, model_id)."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        csv_data = "y,x1,x2,x3\n"
        for _ in range(80):
            x1 = round(np.random.randn(), 3)
            x2 = round(np.random.randn(), 3)
            x3 = round(np.random.randn(), 3)
            y = round(3 * x1 + 2 * x2 + 0.5 * x3 + np.random.randn() * 0.5, 3)
            csv_data += f"{y},{x1},{x2},{x3}\n"

        load_result = load_dataset(ctx=ctx, csv_data=csv_data, name="phase2_int")
        dataset_id = load_result.split("`")[1]

        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2 + x3",
            model_type="linear_reg",
            engine="sklearn",
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]
        return ctx, dataset_id, model_id

    def test_generate_formula_then_validate_then_fit(self):
        """Use generate_formula to create formula, validate it, then fit."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        csv_data = "target,feat1,feat2\n"
        for _ in range(60):
            f1 = round(np.random.randn(), 3)
            f2 = round(np.random.randn(), 3)
            y = round(2 * f1 + f2 + np.random.randn() * 0.3, 3)
            csv_data += f"{y},{f1},{f2}\n"

        load_result = load_dataset(ctx=ctx, csv_data=csv_data, name="formula_int")
        dataset_id = load_result.split("`")[1]

        # Step 1: Generate formula
        formula_result = generate_formula(ctx=ctx, dataset_id=dataset_id, outcome="target")
        assert "target ~ feat1 + feat2" in formula_result

        # Step 2: Validate workflow
        val_result = validate_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="target ~ feat1 + feat2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "PASS" in val_result

        # Step 3: Fit
        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="target ~ feat1 + feat2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Fitted Successfully" in fit_result

    @pytest.mark.skipif(
        importlib.util.find_spec("shap") is None,
        reason="shap is not installed",
    )
    def test_fit_then_explain_then_what_if(self):
        """Full chain: fit → explain feature importance → what-if analysis."""
        ctx, dataset_id, model_id = self._setup_data_and_model()

        # Step 1: Explain feature importance
        explain_result = explain_with_shap(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
        )
        assert "SHAP" in explain_result
        assert "x1" in explain_result

        # Step 2: What-if on most important feature
        whatif_result = what_if_predict(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            feature_changes={"x1": 0.0},
        )
        assert "What-If Analysis" in whatif_result
        assert "change" in whatif_result

    def test_fit_extract_evaluate_chain(self):
        """Fit → extract_outputs → evaluate with multiple metrics."""
        ctx, dataset_id, model_id = self._setup_data_and_model()

        # Extract outputs
        extract_result = extract_outputs(ctx=ctx, model_id=model_id)
        assert "Coefficients" in extract_result

        # Evaluate with all available regression metrics
        eval_result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            metrics=["rmse", "mae", "r_squared", "mape"],
        )
        assert "rmse" in eval_result
        assert "r_squared" in eval_result


def _extract_id(text, key="model_id"):
    """Extract an ID value from markdown output like **key**: `value`."""
    for line in text.split("\n"):
        if key in line and "`" in line:
            return line.split("`")[1]
    if "`" in text:
        return text.split("`")[1]
    raise ValueError(f"Could not extract '{key}' from text")


def _extract_stored_id(text):
    """Extract recipe_id from prep_recipe output: **Stored as**: `prep_rec_xxxx`."""
    for line in text.split("\n"):
        if "Stored as" in line and "`" in line:
            return line.split("`")[1]
    raise ValueError(f"Could not extract stored recipe_id from text: {text[:200]}")


# ---------------------------------------------------------------------------
# Integration: Composed workflow pipeline
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestComposedWorkflowIntegration:
    """Test the atomic composition pipeline: create → add_recipe → add_model → fit → extract."""

    def test_recipe_workflow_full_chain(self):
        """create_workflow → add_recipe → add_model → fit → extract_preprocessed_data → evaluate."""
        ctx = make_mock_ctx()

        # Load data
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="compose_int")

        # Step 1: Create workflow
        wf_result = create_workflow(ctx=ctx)
        assert "Workflow Created" in wf_result
        wf_id = _extract_id(wf_result, "workflow_id")

        # Step 2: Add recipe with normalization
        recipe_result = add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )
        assert "Recipe Added" in recipe_result

        # Step 3: Add model
        model_result = add_model(
            ctx=ctx,
            workflow_id=wf_id,
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Added" in model_result

        # Step 4: Fit
        fit_result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did, test_prop=0.2)
        assert "Workflow Fitted Successfully" in fit_result
        model_id = _extract_id(fit_result, "model_id")

        # Step 5: Extract preprocessed data
        preproc_result = extract_preprocessed_data(
            ctx=ctx,
            workflow_id=model_id,
            dataset_id=did,
        )
        assert "Preprocessed Data" in preproc_result
        assert "Columns and dtypes" in preproc_result

        # Step 6: Evaluate
        eval_result = evaluate(ctx=ctx, model_id=model_id, dataset_id=did)
        assert "rmse" in eval_result

    def test_formula_workflow_predict_chain(self):
        """create_workflow → add_formula → add_model → fit → predict."""
        ctx = make_mock_ctx()

        np.random.seed(42)
        n = 80
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 5 + 50,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="formula_chain")

        wf_id = _extract_id(create_workflow(ctx=ctx), "workflow_id")
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="decision_tree", engine="sklearn")

        fit_result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)
        assert "Workflow Fitted Successfully" in fit_result
        model_id = _extract_id(fit_result, "model_id")

        pred_result = predict(ctx=ctx, model_id=model_id, dataset_id=did)
        assert "Predictions" in pred_result


# ---------------------------------------------------------------------------
# Integration: prep_recipe + build_recipe chain
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestRecipePreviewIntegration:
    """Test recipe preview and prep pipeline chains."""

    def test_build_recipe_preview_then_prep(self):
        """build_recipe (preview) → prep_recipe (store) chain."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="recipe_chain")

        steps = [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]

        # Preview first
        preview_result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        assert "Recipe Preview" in preview_result

        # Then prep and store
        prep_result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        assert "Recipe Prepped" in prep_result
        assert "Stored as" in prep_result

    def test_validate_then_compose_workflow(self):
        """validate_workflow → create_workflow → add_recipe → add_model → fit."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 80
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 5 + 50,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="val_compose")

        # Step 1: Validate
        val_result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            recipe_steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )
        assert "PASS" in val_result

        # Step 2: Create and compose
        wf_id = _extract_id(create_workflow(ctx=ctx), "workflow_id")
        add_recipe(
            ctx=ctx,
            workflow_id=wf_id,
            formula="y ~ x1 + x2",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")

        # Step 3: Fit
        fit_result = fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)
        assert "Workflow Fitted Successfully" in fit_result


# ---------------------------------------------------------------------------
# Integration: WorkflowSet pipeline
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestWorkflowSetIntegration:
    """Test WorkflowSet multi-model comparison pipeline."""

    def test_workflowset_fit_rank_collect(self):
        """create_workflowset → fit → collect_metrics → rank."""
        ctx = make_mock_ctx()

        np.random.seed(42)
        n = 120
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="wfset_int")

        # Step 1: Create workflowset with two models
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        assert "WorkflowSet Created" in wfset_result
        wfset_id = _extract_id(wfset_result, "workflowset_id")

        # Step 2: Fit
        fit_result = fit_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "Evaluation Results" in fit_result or "rmse" in fit_result.lower()

        # Step 3: Collect metrics
        metrics_result = collect_workflowset_metrics(
            ctx=ctx,
            workflowset_id=wfset_id,
        )
        assert "rmse" in metrics_result.lower() or "metric" in metrics_result.lower()

        # Step 4: Rank
        rank_result = rank_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
        )
        assert (
            "rank" in rank_result.lower()
            or "linear_reg" in rank_result
            or "decision_tree" in rank_result
        )


# ---------------------------------------------------------------------------
# New integration tests: recipe prep → juice pipeline
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestRecipePrepJuicePipeline:
    """Test load → prep_recipe → juice_recipe chain."""

    def test_recipe_prep_juice_pipeline(self):
        """load data → prep_recipe → juice_recipe: juiced data has correct shape."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="juice_pipeline")

        steps = [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]

        # Step 1: Prep the recipe and store it
        prep_result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        assert "Recipe Prepped" in prep_result
        assert "Stored as" in prep_result

        # Extract recipe_id from "Stored as" line
        recipe_id = _extract_stored_id(prep_result)

        # Step 2: Juice the prepped recipe
        juice_result = juice_recipe(
            ctx=ctx,
            recipe_id=recipe_id,
        )
        assert "Juiced Recipe Data" in juice_result
        assert "x1" in juice_result
        assert "x2" in juice_result


# ---------------------------------------------------------------------------
# New integration tests: validate → prep chain
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestValidateThenPrepPipeline:
    """Test validate_recipe → prep_recipe chain."""

    def test_validate_then_prep(self):
        """validate_recipe (dry run) → prep_recipe (store)."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 5 + 50,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="val_prep")

        steps = [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]

        # Step 1: Validate recipe (dry run)
        val_result = validate_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        assert "PASS" in val_result

        # Step 2: Prep recipe (full prep)
        prep_result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        assert "Recipe Prepped" in prep_result


# ---------------------------------------------------------------------------
# New integration tests: inspect_workflow after fit
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
@pytest.mark.mcp_slow
class TestInspectAfterFit:
    """Test build_and_fit_workflow → inspect_workflow chain."""

    def test_inspect_after_fit(self):
        """Fit a model then inspect the workflow shows fitted status."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 80
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 5,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="inspect_int")

        # Step 1: Fit model
        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]

        # Step 2: Inspect the fitted model
        inspect_result = inspect_workflow(ctx=ctx, workflow_id=model_id)

        assert "Workflow Inspection" in inspect_result
        assert "Fitted" in inspect_result


# ---------------------------------------------------------------------------
# New integration tests: get_recipe_info after prep
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestGetRecipeInfoAfterPrep:
    """Test prep_recipe → get_recipe_info chain."""

    def test_get_recipe_info_after_prep(self):
        """Prep a recipe, then get its info."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="recipe_info")

        steps = [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]

        # Step 1: Prep recipe
        prep_result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            steps=steps,
        )
        recipe_id = _extract_stored_id(prep_result)

        # Step 2: Get recipe info
        info_result = get_recipe_info(ctx=ctx, recipe_id=recipe_id)

        assert "Recipe Info" in info_result
        assert "step_normalize" in info_result
        assert "y ~ x1 + x2" in info_result


# ---------------------------------------------------------------------------
# New integration tests: workflowset full pipeline
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
@pytest.mark.mcp_slow
class TestWorkflowSetFullPipeline:
    """Test create_workflowset → fit → collect_metrics → rank pipeline."""

    def test_workflowset_full_pipeline(self):
        """Full workflowset pipeline: create → fit → metrics → rank."""
        ctx = make_mock_ctx()

        np.random.seed(42)
        n = 120
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="wfset_full")

        # Step 1: Create workflowset
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=["y ~ x1 + x2"],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
        )
        assert "WorkflowSet Created" in wfset_result
        wfset_id = _extract_id(wfset_result, "workflowset_id")

        # Step 2: Fit
        fit_result = fit_workflowset(
            ctx=ctx,
            workflowset_id=wfset_id,
            dataset_id=did,
        )
        assert "Evaluation" in fit_result or "rmse" in fit_result.lower()

        # Step 3: Collect metrics
        metrics_result = collect_workflowset_metrics(ctx=ctx, workflowset_id=wfset_id)
        assert "rmse" in metrics_result.lower() or "metric" in metrics_result.lower()

        # Step 4: Rank
        rank_result = rank_workflowset(ctx=ctx, workflowset_id=wfset_id)
        assert (
            "rank" in rank_result.lower()
            or "linear_reg" in rank_result
            or "decision_tree" in rank_result
        )


# ---------------------------------------------------------------------------
# New integration tests: compare_workflows pipeline
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
@pytest.mark.mcp_slow
class TestCompareWorkflowsPipeline:
    """Test compare_workflows for multi-model comparison."""

    def test_compare_workflows_pipeline(self):
        """Compare linear_reg vs decision_tree on same data."""
        ctx = make_mock_ctx()

        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 5 + 50,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="compare_data")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
            cv_folds=3,
            metrics=["rmse", "mae"],
        )

        assert "Comparison" in result or "linear_reg" in result
        assert "rmse" in result.lower() or "mae" in result.lower()


# ---------------------------------------------------------------------------
# New integration tests: model_spec inspection chain
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
class TestModelSpecInspection:
    """Test get_model_info → get_available_engines → build_and_fit chain."""

    def test_model_spec_inspection(self):
        """Use metadata tools to discover model, then fit it."""
        # Step 1: Get model info
        info_result = get_model_info(model_type="linear_reg")
        assert "linear_reg" in info_result
        assert "Engine" in info_result or "sklearn" in info_result

        # Step 2: Get available engines
        engines_result = get_available_engines(model_type="linear_reg")
        assert "sklearn" in engines_result

        # Step 3: Fit the discovered model
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n) * 3,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="spec_inspect")

        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Fitted Successfully" in fit_result


# ---------------------------------------------------------------------------
# New integration tests: formula generation then workflowset comparison
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
@pytest.mark.mcp_slow
class TestFormulaToWorkflowSetPipeline:
    """Test generate_formula → create_workflowset → fit pipeline."""

    def test_formula_to_workflowset(self):
        """Generate formula, create workflowset with it, fit and collect metrics."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "target": np.random.randn(n) * 10 + 100,
                "feat1": np.random.randn(n),
                "feat2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="formula_to_wfset")

        # Step 1: Generate formula
        formula_result = generate_formula(ctx=ctx, dataset_id=did, outcome="target")
        assert "target" in formula_result

        # Extract the formula
        formula = "target ~ feat1 + feat2"

        # Step 2: Create workflowset
        wfset_result = create_workflowset(
            ctx=ctx,
            formulas=[formula],
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "rand_forest", "engine": "sklearn"},
            ],
        )
        assert "WorkflowSet Created" in wfset_result
        wfset_id = _extract_id(wfset_result, "workflowset_id")

        # Step 3: Fit
        fit_result = fit_workflowset(ctx=ctx, workflowset_id=wfset_id, dataset_id=did)
        assert "Evaluation" in fit_result or "rmse" in fit_result.lower()


# ---------------------------------------------------------------------------
# New integration tests: fit → extract → evaluate chain
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_integration
@pytest.mark.mcp_slow
class TestFitExtractEvaluateChain:
    """Test build_and_fit_workflow → extract_outputs → evaluate with all metrics."""

    def test_fit_extract_evaluate_chain(self):
        """Fit → extract coefficients → evaluate with multiple metrics."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 80
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        did = ctx.lifespan_context.datasets.register(df, name="chain_data")

        # Step 1: Fit
        fit_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]

        # Step 2: Extract outputs
        extract_result = extract_outputs(ctx=ctx, model_id=model_id)
        assert "Coefficients" in extract_result or "Outputs" in extract_result

        # Step 3: Evaluate with all regression metrics
        eval_result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=did,
            metrics=["rmse", "mae", "r_squared", "mape"],
        )
        assert "rmse" in eval_result
        assert "mae" in eval_result
        assert "r_squared" in eval_result
        assert "mape" in eval_result
