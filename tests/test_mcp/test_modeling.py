"""
Tests for MCP modeling tools: build_and_fit_workflow, predict, extract_outputs, evaluate.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.tools.modeling import (
    build_and_fit_workflow,
    predict_new_data as predict,
    extract_outputs,
    evaluate_model as evaluate,
    set_model_engine,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx


def make_regression_df(n=100):
    """Deterministic regression dataset."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def make_ts_df(n=200):
    """Deterministic time series dataset."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(100, 150, n)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": dates,
            "value": trend + noise,
            "temperature": 15 + np.random.randn(n),
        }
    )


def make_classification_df(n=100):
    """Deterministic binary-classification dataset (y in {0, 1})."""
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 + x2 > 0).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# build_and_fit_workflow
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestBuildAndFitWorkflow:
    """Tests for the build_and_fit_workflow tool."""

    def test_linear_reg_sklearn(self):
        """Basic linear regression with sklearn engine."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="regression")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "Model Fitted Successfully" in result
        assert "linear_reg" in result
        assert "sklearn" in result
        assert "model_id" in result.lower()
        # Should have test metrics
        assert "rmse" in result.lower()
        assert "mae" in result.lower()
        # Model should be registered
        assert len(ctx.lifespan_context.models) == 1

    def test_boost_tree_xgboost(self):
        """Gradient boosting with xgboost engine."""
        ctx = make_mock_ctx()
        df = make_regression_df(150)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="boost_data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="boost_tree",
            engine="xgboost",
            model_params={"trees": 50},
        )

        assert "Model Fitted Successfully" in result
        assert "boost_tree" in result
        assert "xgboost" in result

    def test_with_date_column_time_split(self):
        """Time series split using date_column."""
        ctx = make_mock_ctx()
        df = make_ts_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="ts_data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="value ~ temperature",
            model_type="linear_reg",
            engine="sklearn",
            date_column="date",
            test_prop=0.2,
        )

        assert "Model Fitted Successfully" in result
        # Verify train/test split sizes are present
        assert "Train rows" in result
        assert "Test rows" in result

    def test_with_nonexistent_date_column_raises(self):
        """A mistyped/nonexistent date_column must fail fast, not silently
        degrade to an unvalidated positional split.

        Regression test: initial_time_split() only validates chronological
        ordering when date_column is present in data.columns (see
        py_rsample/initial_split.py). A date_column typo used to bypass that
        check entirely and still report "Model Fitted Successfully" with a
        plain positional split, giving no indication the requested
        time-aware split never happened.
        """
        ctx = make_mock_ctx()
        df = make_ts_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="ts_data")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="value ~ temperature",
                model_type="linear_reg",
                engine="sklearn",
                date_column="not_a_col",
                test_prop=0.2,
            )

        # No model should have been registered from the rejected call.
        assert len(ctx.lifespan_context.models) == 0

    def test_with_custom_test_prop(self):
        """Custom test_prop."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.3,
        )

        assert "Model Fitted Successfully" in result
        # With 100 rows and test_prop=0.3, train=70, test=30
        assert "70" in result
        assert "30" in result

    def test_with_recipe_steps(self):
        """Workflow with recipe preprocessing steps."""
        ctx = make_mock_ctx()
        df = make_regression_df(150)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="rec_data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            recipe_steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"]},
            ],
        )

        assert "Model Fitted Successfully" in result
        assert "step_normalize" in result

    def test_invalid_model_type(self):
        """Unknown model_type raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown model_type"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="totally_fake_model",
                engine="sklearn",
            )

    def test_invalid_engine(self):
        """Invalid engine raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        from py_mcp.errors import MCPToolError

        with pytest.raises(
            MCPToolError, match="Failed to create|Workflow fit failed|No engine registered"
        ):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="nonexistent_engine",
            )

    def test_invalid_dataset_id(self):
        """Non-existent dataset_id raises KeyError."""
        ctx = make_mock_ctx()

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id="no_such_dataset",
                formula="y ~ x1",
                model_type="linear_reg",
            )

    def test_invalid_recipe_step(self):
        """Unknown recipe step name raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown recipe step"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                recipe_steps=[{"step": "step_fake_nonexistent"}],
            )

    def test_dot_formula(self):
        """Formula with dot notation for all predictors."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ .",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "Model Fitted Successfully" in result


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestPredict:
    """Tests for the predict tool."""

    def _fit_model(self, ctx):
        """Helper to register data and fit a model, returning (model_id, dataset_id)."""
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        model_id = list(ctx.lifespan_context.models._store.keys())[0]
        return model_id, dataset_id

    def test_predict_with_dataset_id(self):
        """Predict using a registered dataset."""
        ctx = make_mock_ctx()
        model_id, dataset_id = self._fit_model(ctx)

        result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)

        assert "Predictions" in result
        assert ".pred" in result
        assert model_id in result

    def test_predict_with_csv_data(self):
        """Predict using inline CSV data."""
        ctx = make_mock_ctx()
        model_id, _ = self._fit_model(ctx)

        csv = "y,x1,x2\n0,1.0,2.0\n0,0.5,1.5\n0,-1.0,0.0"
        result = predict(ctx=ctx, model_id=model_id, csv_data=csv)

        assert "Predictions" in result
        assert "3" in result  # 3 rows predicted

    def test_predict_invalid_model_id(self):
        """Non-existent model_id raises error."""
        ctx = make_mock_ctx()

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            predict(ctx=ctx, model_id="no_such_model", dataset_id="x")

    def test_predict_no_data_raises(self):
        """Neither dataset_id nor csv_data raises MCPToolError."""
        ctx = make_mock_ctx()
        model_id, _ = self._fit_model(ctx)

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="No data provided"):
            predict(ctx=ctx, model_id=model_id)


# ---------------------------------------------------------------------------
# extract_outputs
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestExtractOutputs:
    """Tests for the extract_outputs tool."""

    def _fit_model(self, ctx):
        """Helper to fit a model and return model_id."""
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        return list(ctx.lifespan_context.models._store.keys())[0]

    def test_returns_three_sections(self):
        """Output has Outputs, Coefficients, Statistics sections."""
        ctx = make_mock_ctx()
        model_id = self._fit_model(ctx)

        result = extract_outputs(ctx=ctx, model_id=model_id)

        assert "Outputs" in result or "Observation" in result
        assert "Coefficient" in result
        assert "Statistic" in result

    def test_caches_results(self):
        """Second call should use cached results."""
        ctx = make_mock_ctx()
        model_id = self._fit_model(ctx)

        result1 = extract_outputs(ctx=ctx, model_id=model_id)
        # Results should now be cached
        assert ctx.lifespan_context.results.get(model_id) is not None

        result2 = extract_outputs(ctx=ctx, model_id=model_id)
        # Both calls should return content
        assert len(result1) > 0
        assert len(result2) > 0

    def test_invalid_model_id(self):
        """Non-existent model_id raises error."""
        ctx = make_mock_ctx()

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            extract_outputs(ctx=ctx, model_id="no_such_model")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestEvaluate:
    """Tests for the evaluate tool."""

    def _fit_model(self, ctx):
        """Helper to fit a model and return (model_id, test_dataset_id)."""
        df = make_regression_df(150)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        model_id = list(ctx.lifespan_context.models._store.keys())[0]

        # Register the test portion as a separate dataset
        n_test = int(len(df) * 0.2)
        test_df = df.iloc[-n_test:].copy()
        test_id = ctx.lifespan_context.datasets.register(test_df, name="test")
        return model_id, test_id

    def test_default_metrics(self):
        """Evaluate with default metrics (rmse, mae, r_squared)."""
        ctx = make_mock_ctx()
        model_id, test_id = self._fit_model(ctx)

        result = evaluate(ctx=ctx, model_id=model_id, dataset_id=test_id)

        assert "Evaluation Results" in result
        assert "rmse" in result.lower()
        assert "mae" in result.lower()
        assert "r_squared" in result.lower()

    def test_custom_metrics(self):
        """Evaluate with user-specified metrics."""
        ctx = make_mock_ctx()
        model_id, test_id = self._fit_model(ctx)

        result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=test_id,
            metrics=["rmse", "mape"],
        )

        assert "rmse" in result.lower()
        assert "mape" in result.lower()

    def test_invalid_metric_name(self):
        """Unknown metric name raises MCPToolError."""
        ctx = make_mock_ctx()
        model_id, test_id = self._fit_model(ctx)

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown metric"):
            evaluate(
                ctx=ctx,
                model_id=model_id,
                dataset_id=test_id,
                metrics=["fake_metric_xyz"],
            )

    def test_invalid_model_id(self):
        """Non-existent model_id raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        test_id = ctx.lifespan_context.datasets.register(df, name="test")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            evaluate(ctx=ctx, model_id="no_model", dataset_id=test_id)

    def test_mase_threaded_from_training_data(self):
        """R-c: mase computes because the fitted workflow's training outcome
        is threaded as train=, instead of being silently skipped."""
        ctx = make_mock_ctx()
        model_id, test_id = self._fit_model(ctx)

        # The fitted workflow must carry raw training data for mase to scale.
        wf_fit = ctx.lifespan_context.models.get(model_id)
        assert getattr(wf_fit, "_raw_training_data", None) is not None

        result = evaluate(
            ctx=ctx,
            model_id=model_id,
            dataset_id=test_id,
            metrics=["rmse", "mase"],
        )
        # mase must appear in the metrics table (not skipped-with-warning).
        assert "mase" in result.lower()
        assert "rmse" in result.lower()


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestFullPipeline:
    """End-to-end pipeline: load -> build -> predict -> extract -> evaluate."""

    def test_full_regression_pipeline(self):
        """Complete regression workflow pipeline."""
        ctx = make_mock_ctx()

        # 1. Register data
        df = make_regression_df(200)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="full_test")

        # 2. Build and fit
        build_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            test_prop=0.2,
        )
        assert "Model Fitted Successfully" in build_result
        model_id = list(ctx.lifespan_context.models._store.keys())[0]

        # 3. Predict
        pred_result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "Predictions" in pred_result

        # 4. Extract outputs
        extract_result = extract_outputs(ctx=ctx, model_id=model_id)
        assert "Coefficient" in extract_result

        # 5. Evaluate on full dataset
        eval_result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "Evaluation Results" in eval_result
        assert "rmse" in eval_result.lower()

    def test_pipeline_with_recipe(self):
        """Pipeline with recipe preprocessing."""
        ctx = make_mock_ctx()

        df = make_regression_df(200)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="rec_pipeline")

        build_result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            recipe_steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"]},
            ],
        )
        assert "Model Fitted Successfully" in build_result
        assert "step_normalize" in build_result

        model_id = list(ctx.lifespan_context.models._store.keys())[0]

        pred_result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "Predictions" in pred_result


# ---------------------------------------------------------------------------
# set_model_engine
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestSetModelEngine:
    """Tests for the set_model_engine tool."""

    def _fit_model(self, ctx, model_type="linear_reg", engine="sklearn"):
        """Helper to register data and fit a model, returning model_id."""
        df = make_regression_df(100)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type=model_type,
            engine=engine,
        )
        return list(ctx.lifespan_context.models._store.keys())[0]

    def test_set_engine_basic(self):
        """Fit linear_reg/sklearn, set engine to statsmodels, verify comparison."""
        ctx = make_mock_ctx()
        model_id = self._fit_model(ctx, model_type="linear_reg", engine="sklearn")

        result = set_model_engine(
            ctx=ctx,
            model_id=model_id,
            engine="statsmodels",
        )

        assert "Engine Changed" in result
        assert "sklearn" in result
        assert "statsmodels" in result
        assert "linear_reg" in result
        assert "build_and_fit_workflow" in result

    def test_set_engine_missing_model(self):
        """MCPToolError on nonexistent model_id."""
        ctx = make_mock_ctx()

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="not found"):
            set_model_engine(
                ctx=ctx,
                model_id="nonexistent_model_id",
                engine="sklearn",
            )

    def test_set_engine_invalid_engine(self):
        """MCPToolError when setting an invalid engine name."""
        ctx = make_mock_ctx()
        model_id = self._fit_model(ctx)

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Invalid engine"):
            set_model_engine(
                ctx=ctx,
                model_id=model_id,
                engine="totally_fake_engine",
            )

    def test_set_engine_with_args(self):
        """Set engine with engine_args dict, verify args shown in output."""
        ctx = make_mock_ctx()
        model_id = self._fit_model(ctx, model_type="linear_reg", engine="sklearn")

        result = set_model_engine(
            ctx=ctx,
            model_id=model_id,
            engine="statsmodels",
            engine_args={"alpha": 0.05},
        )

        assert "Engine Changed" in result
        assert "statsmodels" in result
        assert "alpha" in result


# ---------------------------------------------------------------------------
# Classification support (regression test for the single-model tool chain
# hard-coding regression and crashing on every classification model)
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestClassificationSupport:
    """build_and_fit_workflow / predict_new_data / evaluate_model must all
    work for classification models (e.g. naive_bayes) without crashing on
    the regression-only type="numeric" default.
    """

    def _fit_classification_model(self, ctx):
        """Fit naive_bayes via the raw Workflow API and register it directly,
        mirroring how a WorkflowFit created outside build_and_fit_workflow
        (e.g. via fit_workflow) ends up registered -- so predict_new_data and
        evaluate_model are exercised independently of build_and_fit_workflow.
        """
        from py_workflows.workflow import Workflow
        from py_parsnip.models.naive_bayes import naive_bayes

        df = make_classification_df(80)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="clf_data")

        train_df = df.iloc[:64].copy()
        spec = naive_bayes(engine="sklearn")
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
        wf_fit = wf.fit(train_df)

        model_id = ctx.lifespan_context.models.register(
            fitted_object=wf_fit,
            model_type="naive_bayes",
            engine="sklearn",
            metadata={"formula": "y ~ x1 + x2", "dataset_id": dataset_id},
        )
        return model_id, dataset_id

    def test_build_and_fit_workflow_naive_bayes_does_not_crash(self):
        """build_and_fit_workflow on naive_bayes must not raise -- it used to
        crash with 'naive_bayes does not support type=numeric' because it
        unconditionally called predict()/metric_set(rmse, mae, r_squared).
        """
        ctx = make_mock_ctx()
        df = make_classification_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="clf_data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="naive_bayes",
            engine="sklearn",
        )

        assert "Model Fitted Successfully" in result
        # Classification metrics, not the regression rmse/mae/r_squared default.
        assert "accuracy" in result.lower()
        assert "precision" in result.lower()
        assert "recall" in result.lower()
        assert "f_meas" in result.lower()
        assert "rmse" not in result.lower()

    def test_predict_new_data_naive_bayes_returns_pred_class(self):
        """predict_new_data on naive_bayes must not raise, and must return
        predicted class labels (.pred_class) rather than crashing on the
        regression-only type="numeric" default.
        """
        ctx = make_mock_ctx()
        model_id, dataset_id = self._fit_classification_model(ctx)

        result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)

        assert "Predictions" in result
        assert ".pred_class" in result

    def test_evaluate_model_naive_bayes_default_metrics(self):
        """evaluate_model on naive_bayes with default metrics must not raise,
        and must compute classification metrics (not rmse/mae/r_squared,
        which would crash against class-label predictions).
        """
        ctx = make_mock_ctx()
        model_id, dataset_id = self._fit_classification_model(ctx)

        result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id)

        assert "Evaluation Results" in result
        assert "accuracy" in result.lower()
        assert "precision" in result.lower()
        assert "recall" in result.lower()
        assert "f_meas" in result.lower()

    def test_evaluate_model_naive_bayes_mixed_class_and_prob_metrics(self):
        """evaluate_model must route class-label metrics (accuracy, f_meas)
        and probability metrics (roc_auc, log_loss, brier_score) to their
        own prediction type (type="class" vs type="prob") within a single
        call, and preserve the caller's requested metric order.
        """
        ctx = make_mock_ctx()
        model_id, dataset_id = self._fit_classification_model(ctx)

        requested = ["accuracy", "roc_auc", "log_loss", "brier_score", "f_meas"]
        result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id, metrics=requested)

        assert "Evaluation Results" in result
        for name in requested:
            assert name in result.lower()

        # Verify order is preserved and every value is a finite float (not NaN
        # from a metric silently failing / mismatched estimate shape).
        lines = [l for l in result.splitlines() if l.startswith("|") and ":--" not in l]
        data_lines = lines[1:]  # skip header row
        seen_order = [line.split("|")[1].strip() for line in data_lines]
        assert seen_order == requested
        for line in data_lines:
            value_str = line.split("|")[2].strip()
            assert np.isfinite(float(value_str)), f"non-finite metric value: {line}"

    def test_evaluate_model_naive_bayes_roc_auc_only(self):
        """A probability-only metric list must route through type="prob"
        without a class-label predict() call at all.
        """
        ctx = make_mock_ctx()
        model_id, dataset_id = self._fit_classification_model(ctx)

        result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id, metrics=["roc_auc"])

        assert "roc_auc" in result.lower()

    def test_regression_model_unaffected(self):
        """Existing regression behavior (type="numeric", .pred, rmse/mae/
        r_squared defaults) must be completely unchanged by the mode
        branching added for classification support.
        """
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="reg_data")

        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "rmse" in result.lower()
        assert "accuracy" not in result.lower()

        model_id = list(ctx.lifespan_context.models._store.keys())[0]
        pred_result = predict(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert ".pred" in pred_result
        assert ".pred_class" not in pred_result

        eval_result = evaluate(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
        assert "rmse" in eval_result.lower()
