"""
Tests for MCP recipe, formula generation, workflow validation, and recipe recommendation tools.
"""

import json

import pytest
import numpy as np
import pandas as pd


from py_mcp.tools.recipes import (
    build_recipe,
    generate_formula,
    validate_workflow,
    prep_recipe,
    recommend_recipe_steps,
    juice_recipe,
    print_recipe,
    validate_recipe,
)


from test_mcp.conftest import make_mock_ctx


def _register_regression_df(ctx):
    """Register a simple regression DataFrame and return its dataset_id."""
    np.random.seed(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": np.random.randn(n) * 10 + 100,
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "x3": np.random.randn(n),
        }
    )
    return ctx.lifespan_context.datasets.register(df, name="regression")


def _register_ts_df(ctx):
    """Register a time series DataFrame and return its dataset_id."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "value": np.cumsum(np.random.randn(n)) + 100,
            "temp": 15 + 5 * np.sin(np.arange(n) * 2 * np.pi / 30) + np.random.randn(n),
            "day_of_week": [d.dayofweek for d in dates],
        }
    )
    return ctx.lifespan_context.datasets.register(df, name="timeseries")


# ---------------------------------------------------------------------------
# build_recipe tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestBuildRecipe:
    """Tests for the build_recipe tool."""

    def test_build_recipe_normalize(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        assert "Recipe Preview" in result
        assert "step_normalize" in result
        assert "50 rows x 4 columns" in result  # original shape
        assert "Baked" in result

    def test_build_recipe_lag(self):
        ctx = make_mock_ctx()
        did = _register_ts_df(ctx)

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="value ~ temp + day_of_week",
            steps=[{"step": "step_lag", "columns": ["value"], "params": {"lags": [1, 7]}}],
        )

        assert "Recipe Preview" in result
        assert "step_lag" in result
        # Lag creates new columns
        assert "New columns" in result

    def test_build_recipe_multiple_steps(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"], "params": {}},
                {"step": "step_center", "columns": ["x3"], "params": {}},
            ],
        )

        assert "step_normalize" in result
        assert "step_center" in result

    def test_build_recipe_invalid_step(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="Unknown recipe step"):
            build_recipe(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                steps=[{"step": "step_nonexistent_fake", "columns": ["x1"], "params": {}}],
            )

    def test_build_recipe_missing_step_key(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="missing 'step' key"):
            build_recipe(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                steps=[{"columns": ["x1"]}],
            )

    def test_build_recipe_invalid_dataset(self):
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            build_recipe(
                ctx=ctx,
                dataset_id="nonexistent_id",
                formula="y ~ x1",
                steps=[{"step": "step_normalize", "columns": ["x1"], "params": {}}],
            )

    def test_build_recipe_step_pvalue_with_columns_list(self):
        """Regression test for _apply_recipe_steps's positional-binding bug:
        step_pvalue's first parameter is `outcome` (str), not `columns`.
        The old code bound the caller-supplied `columns` list positionally
        into `outcome`, which crashed deep inside prep() with
        "TypeError: unhashable type: 'list'" -- exactly the shape
        recommend_recipe_steps emits ({"step": "step_pvalue", "columns":
        [...], "params": {"threshold": 0.05}}, no `outcome` anywhere).
        """
        ctx = make_mock_ctx()
        np.random.seed(0)
        n = 80
        data = {f"x{i}": np.random.randn(n) for i in range(1, 17)}
        data["y"] = np.random.randn(n).cumsum()
        df = pd.DataFrame(data)
        did = ctx.lifespan_context.datasets.register(df, name="wide")

        predictors = [f"x{i}" for i in range(1, 17)]
        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ .",
            steps=[{"step": "step_pvalue", "columns": predictors, "params": {"threshold": 0.05}}],
        )

        assert "Recipe Preview" in result
        assert "step_pvalue" in result

    def test_build_recipe_step_pvalue_with_explicit_outcome_param(self):
        """Regression test: when the caller also supplies `outcome`
        explicitly inside `params` (the natural way to satisfy step_pvalue's
        required outcome while also restricting `columns`), the old code
        raised "got multiple values for argument 'outcome'" because it
        still tried to bind `columns` positionally into that same slot.
        """
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[
                {
                    "step": "step_pvalue",
                    "columns": ["x1", "x2"],
                    "params": {"outcome": "y", "threshold": 0.05},
                }
            ],
        )

        assert "Recipe Preview" in result

    def test_build_recipe_step_vif_with_columns_list(self):
        """Regression test: step_vif's first parameter is `threshold`
        (float), not `columns` -- the old code bound the column-name list
        positionally into `threshold`, crashing at prep() with
        "TypeError: '<=' not supported between instances of 'list' and
        'int'".
        """
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_vif", "columns": ["x1", "x2", "x3"], "params": {}}],
        )

        assert "Recipe Preview" in result
        assert "step_vif" in result

    def test_build_recipe_step_boruta_with_columns_and_empty_params(self):
        """Regression test: step_boruta has no `columns` parameter at all
        and requires `outcome` as its first (and only required) parameter
        -- exactly the shape recommend_recipe_steps emits ({"step":
        "step_boruta", "columns": [...], "params": {}}, no `outcome`
        anywhere). The old code jammed the column-name list positionally
        into `outcome`; _apply_recipe_steps must now auto-derive `outcome`
        from the recipe's formula instead.
        """
        ctx = make_mock_ctx()
        # y depends on x1, so selection keeps at least one feature whether the
        # optional BorutaPy package is installed (real Boruta rejects pure noise)
        # or the importance fallback runs. This test is about argument wiring.
        rng = np.random.default_rng(42)
        n = 120
        df = pd.DataFrame(
            {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)}
        )
        df["y"] = 5.0 * df["x1"] + rng.normal(0, 0.5, n)
        did = ctx.lifespan_context.datasets.register(df, name="regression_signal")

        result = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_boruta", "columns": ["x1", "x2", "x3"], "params": {}}],
        )

        assert "Recipe Preview" in result
        assert "step_boruta" in result


# ---------------------------------------------------------------------------
# generate_formula tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestGenerateFormula:
    """Tests for the generate_formula tool."""

    def test_explicit_predictors(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = generate_formula(
            ctx=ctx,
            dataset_id=did,
            outcome="y",
            predictors=["x1", "x2"],
        )

        assert "y ~ x1 + x2" in result
        assert "y ~ ." in result
        assert "Predictors" in result

    def test_auto_detect_columns(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = generate_formula(
            ctx=ctx,
            dataset_id=did,
            outcome="y",
        )

        assert "y ~" in result
        assert "x1" in result
        assert "x2" in result
        assert "x3" in result

    def test_exclude_datetime_columns(self):
        ctx = make_mock_ctx()
        did = _register_ts_df(ctx)

        result = generate_formula(
            ctx=ctx,
            dataset_id=did,
            outcome="value",
        )

        # date column should be auto-excluded
        assert "Auto-excluded datetime" in result
        assert "date" in result  # mentioned as excluded
        # temp and day_of_week should be predictors
        assert "temp" in result
        assert "day_of_week" in result

    def test_exclude_columns(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = generate_formula(
            ctx=ctx,
            dataset_id=did,
            outcome="y",
            exclude_columns=["x3"],
        )

        assert "y ~ x1 + x2" in result
        assert "x3" not in result.split("```")[1]  # x3 not in the formula block

    def test_interactions(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = generate_formula(
            ctx=ctx,
            dataset_id=did,
            outcome="y",
            predictors=["x1", "x2"],
            include_interactions=True,
        )

        assert "Interaction Formula" in result
        assert "x1 * x2" in result

    def test_invalid_outcome(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="not found"):
            generate_formula(
                ctx=ctx,
                dataset_id=did,
                outcome="nonexistent_col",
            )

    def test_invalid_predictors(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="not found"):
            generate_formula(
                ctx=ctx,
                dataset_id=did,
                outcome="y",
                predictors=["x1", "fake_col"],
            )


# ---------------------------------------------------------------------------
# validate_workflow tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestValidateWorkflow:
    """Tests for the validate_workflow tool."""

    def test_valid_workflow_passes(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "PASS" in result
        assert "FAIL" not in result.split("**")[2]  # Top-level status is PASS

    def test_invalid_model_type(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="nonexistent_model",
            engine="sklearn",
        )

        assert "FAIL" in result
        assert "not found" in result.lower()

    def test_invalid_engine(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="nonexistent_engine",
        )

        assert "FAIL" in result
        assert "nonexistent_engine" in result

    def test_formula_column_not_in_data(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + missing_col",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "FAIL" in result
        assert "missing_col" in result

    def test_invalid_recipe_step(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            recipe_steps=[{"step": "step_fake_nonexistent", "columns": ["x1"], "params": {}}],
        )

        assert "FAIL" in result
        assert "step_fake_nonexistent" in result

    def test_invalid_dataset_id(self):
        ctx = make_mock_ctx()

        result = validate_workflow(
            ctx=ctx,
            dataset_id="nonexistent",
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "FAIL" in result
        assert "not found" in result.lower()

    def test_nan_target_warning(self):
        ctx = make_mock_ctx()
        df = pd.DataFrame(
            {
                "y": [1.0, 2.0, np.nan, 4.0, 5.0] * 10,
                "x1": np.random.randn(50),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="nan_test")

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
        )

        # Should pass but with NaN warning
        assert "Warnings" in result
        assert "NaN" in result

    def test_valid_recipe_steps(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            recipe_steps=[
                {"step": "step_normalize", "columns": ["x1"], "params": {}},
            ],
        )

        assert "PASS" in result
        assert "1 steps valid" in result

    def test_dot_formula_passes(self):
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ .",
            model_type="linear_reg",
            engine="sklearn",
        )

        assert "PASS" in result
        assert "Dot notation" in result


# ---------------------------------------------------------------------------
# prep_recipe tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestPrepRecipe:
    """Tests for the prep_recipe tool."""

    def test_prep_recipe_basic(self):
        """Prep a recipe with normalize, verify stored and output."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        assert "Recipe Prepped" in result
        assert "step_normalize" in result
        assert "Stored as" in result
        assert "prep_rec_" in result
        # Verify stored in workflow registry
        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        assert len(stored_ids) == 1
        entry = ctx.lifespan_context.workflows[stored_ids[0]]
        assert "prepped_recipe" in entry

    def test_prep_recipe_no_store(self):
        """Prep a recipe without storing."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
            store_result=False,
        )

        assert "Recipe Prepped" in result
        assert "Stored as" not in result
        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        assert len(stored_ids) == 0

    def test_prep_recipe_column_changes(self):
        """Prep with lag step creates new columns."""
        ctx = make_mock_ctx()
        did = _register_ts_df(ctx)

        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="value ~ temp + day_of_week",
            steps=[{"step": "step_lag", "columns": ["value"], "params": {"lags": [1, 7]}}],
        )

        assert "Recipe Prepped" in result
        assert "New columns" in result

    def test_prep_recipe_invalid_step(self):
        """Invalid step raises error."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="Unknown recipe step"):
            prep_recipe(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                steps=[{"step": "step_nonexistent_fake", "columns": ["x1"], "params": {}}],
            )


# ---------------------------------------------------------------------------
# recommend_recipe_steps tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestRecommendRecipeSteps:
    """Tests for the recommend_recipe_steps tool."""

    def test_basic_cross_sectional(self):
        """Cross-sectional data should not get time series steps."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        assert "Recipe Step Recommendations" in result
        # No TS steps for cross-sectional data
        assert "step_lag" not in result
        assert "step_rolling" not in result

    def test_time_series_data(self):
        """Time series data should get step_lag and step_rolling."""
        ctx = make_mock_ctx()
        did = _register_ts_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="value",
        )

        assert "step_lag" in result
        assert "step_rolling" in result
        assert "step_date" in result

    def test_univariate_time_series_still_gets_lag_and_rolling(self):
        """Date + single numeric target (no other numeric predictors) must
        still get step_lag/step_rolling/step_naomit -- regression test for
        the bug where numeric_predictors excludes the target, so a plain
        univariate series produced an empty ts_targets list and silently
        skipped all autoregressive-feature recommendations.
        """
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "sales": np.cumsum(np.random.randn(n)) + 100,
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="univariate_ts")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="sales",
            model_type="boost_tree",
        )

        assert "step_lag" in result
        assert "step_rolling" in result
        assert "step_naomit" in result
        # ts_targets must fall back to the target column itself, not stay
        # empty and silently drop the whole lag/rolling/naomit block.
        assert '{"step": "step_lag", "columns": ["sales"]' in result
        assert '{"step": "step_rolling", "columns": ["sales"]' in result

    def test_panel_data(self):
        """Panel data (date + group columns) should get step_lag."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "group": ["A"] * 30 + ["B"] * 30,
                "target": np.random.randn(n) * 10 + 100,
                "x1": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="panel")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="target",
        )

        assert "step_lag" in result
        assert "step_date" in result

    def test_nan_columns_get_impute(self):
        """Numeric columns with NaN should get step_impute_median."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        x1 = np.random.randn(n)
        x1[::10] = np.nan  # 10% NaN
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": x1,
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="nan_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        assert "step_impute_median" in result

    def test_categorical_gets_dummy_for_linear(self):
        """Linear model should get step_dummy for categoricals."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "cat1": np.random.choice(["a", "b", "c"], n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="cat_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            model_type="linear_reg",
        )

        assert "step_dummy" in result

    def test_categorical_gets_integer_for_tree(self):
        """Tree model should get step_integer for categoricals."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "cat1": np.random.choice(["a", "b", "c"], n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="cat_tree_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            model_type="boost_tree",
        )

        assert "step_integer" in result
        # step_dummy may be named as an *alternative*; it must not be a recommended step.
        recommended = result.split("### Complete Step List", 1)[1].split("```json", 1)[1]
        recommended = recommended.split("```", 1)[0]
        assert "step_integer" in recommended
        assert "step_dummy" not in recommended

    def test_svm_gets_normalize(self):
        """SVM model should get step_normalize."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            model_type="svm_rbf",
        )

        assert "step_normalize" in result

    def test_tree_skips_normalize(self):
        """Tree model should NOT get step_normalize (unless wide range)."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            model_type="decision_tree",
        )

        assert "step_normalize" not in result

    def test_high_skew_gets_transform(self):
        """Highly skewed columns should get log or Yeo-Johnson transform."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 200
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x_skewed": np.exp(np.random.randn(n) * 2),  # high positive skew, min > 0
                "x_normal": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="skew_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        assert "step_log" in result or "step_yeojohnson" in result

    def test_many_predictors_get_filtering(self):
        """Datasets with >15 predictors should get step_nzv or step_corr."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        data = {"y": np.random.randn(n)}
        for i in range(20):
            data[f"x{i}"] = np.random.randn(n)
        df = pd.DataFrame(data)
        did = ctx.lifespan_context.datasets.register(df, name="many_pred_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        # step_corr is the unsupervised recipes filter. The wide-data
        # recommendation uses that name (not step_select_corr).
        assert "step_nzv" in result or "step_corr" in result

    def test_inference_intent_gets_pvalue(self):
        """Inference intent with many predictors should get step_pvalue."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        data = {"y": np.random.randn(n)}
        for i in range(8):
            data[f"x{i}"] = np.random.randn(n)
        df = pd.DataFrame(data)
        did = ctx.lifespan_context.datasets.register(df, name="inference_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            intent="inference",
        )

        assert "step_pvalue" in result

    def test_feature_engineering_intent_gets_boruta(self):
        """Feature engineering intent should get step_boruta."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            intent="feature_engineering",
        )

        assert "step_boruta" in result

    def test_complete_step_list_present(self):
        """Output should contain a Complete Step List section."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        assert "Complete Step List" in result

    def test_step_dicts_valid_json(self):
        """The Complete Step List should contain valid JSON with step dicts."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        n = 50
        x1 = np.random.randn(n)
        x1[0] = np.nan  # ensure at least one step is recommended
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": x1,
                "x2": np.random.randn(n),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="json_test")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
        )

        # Extract JSON from the Complete Step List section
        assert "Complete Step List" in result
        # Find the JSON block after "Complete Step List"
        marker = "Complete Step List"
        after_marker = result[result.index(marker) :]
        # Extract JSON between ```json and ```
        json_start = after_marker.index("```json\n") + len("```json\n")
        json_end = after_marker.index("\n```", json_start)
        json_str = after_marker[json_start:json_end]
        parsed = json.loads(json_str)

        assert isinstance(parsed, list)
        for item in parsed:
            assert isinstance(item, dict)
            assert "step" in item

    def test_step_corr_recommendation_is_consumable_by_build_recipe(self):
        """The step_corr recommendation for >15 predictors must build.

        load_dataset -> recommend_recipe_steps -> build_recipe. Recipe.step_corr
        is the unsupervised filter (no outcome). step_select_corr(outcome) is
        the supervised filter. The recommendation calls Recipe.step_corr.
        """
        ctx = make_mock_ctx()
        np.random.seed(0)
        n = 50
        data = {f"x{i}": np.random.randn(n) for i in range(20)}
        data["y"] = np.random.randn(n)
        df = pd.DataFrame(data)
        did = ctx.lifespan_context.datasets.register(df, name="wide")

        result = recommend_recipe_steps(
            ctx=ctx,
            dataset_id=did,
            target="y",
            model_type="linear_reg",
            intent="prediction",
        )

        marker = "Complete Step List"
        after_marker = result[result.index(marker) :]
        json_start = after_marker.index("```json\n") + len("```json\n")
        json_end = after_marker.index("\n```", json_start)
        steps = json.loads(after_marker[json_start:json_end])

        step_names = [s["step"] for s in steps]
        # Sanity check that this test actually exercises the alias.
        assert "step_corr" in step_names

        # Feeding the engine's own recommendations straight into build_recipe
        # must not raise -- this is the server's own documented "Smart recipe
        # building" chain.
        preview = build_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ .",
            steps=steps,
        )
        assert "Recipe Preview" in preview
        assert "step_corr" in preview

    def test_invalid_target_raises(self):
        """Non-existent target should raise MCPToolError."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="not found"):
            recommend_recipe_steps(
                ctx=ctx,
                dataset_id=did,
                target="nonexistent_column",
            )

    def test_invalid_dataset_raises(self):
        """Non-existent dataset should raise an error."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            recommend_recipe_steps(
                ctx=ctx,
                dataset_id="bad_id_does_not_exist",
                target="y",
            )

    def test_invalid_intent_raises(self):
        """Invalid intent should raise MCPToolError."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="Invalid intent"):
            recommend_recipe_steps(
                ctx=ctx,
                dataset_id=did,
                target="y",
                intent="magic",
            )


# ---------------------------------------------------------------------------
# juice_recipe tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestJuiceRecipe:
    """Tests for the juice_recipe tool."""

    def test_juice_basic(self):
        """Prep a recipe then juice it; verify shape info present."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        # First prep a recipe to store it
        result = prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        # Extract the recipe_id from the stored workflows
        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        assert len(stored_ids) == 1
        recipe_id = stored_ids[0]

        # Juice it
        juice_result = juice_recipe(ctx=ctx, recipe_id=recipe_id)

        assert "rows" in juice_result
        assert "columns" in juice_result
        assert "Juiced Recipe Data" in juice_result

    def test_juice_missing_recipe_id(self):
        """MCPToolError on nonexistent recipe_id."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            juice_recipe(ctx=ctx, recipe_id="nonexistent_recipe_id")

    def test_juice_not_prepped(self):
        """MCPToolError when recipe_id points to a non-prepped entry."""
        ctx = make_mock_ctx()
        # Store a workflow entry without prepped_recipe
        ctx.lifespan_context.workflows["wf_test"] = {"workflow": "some_workflow_obj"}

        with pytest.raises(Exception, match="not a prepped recipe"):
            juice_recipe(ctx=ctx, recipe_id="wf_test")

    def test_juice_shows_transformed_columns(self):
        """After step_normalize, the juiced output mentions column names."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        recipe_id = stored_ids[0]

        juice_result = juice_recipe(ctx=ctx, recipe_id=recipe_id)

        # Column names should appear in the output
        assert "x1" in juice_result
        assert "x2" in juice_result
        assert "x3" in juice_result


# ---------------------------------------------------------------------------
# print_recipe tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestPrintRecipe:
    """Tests for the print_recipe tool."""

    def test_print_prepped_recipe(self):
        """Prep a recipe then print it; verify formula and steps appear."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        recipe_id = stored_ids[0]

        result = print_recipe(ctx=ctx, recipe_id=recipe_id)

        assert "Recipe Summary" in result
        assert "y ~ x1 + x2 + x3" in result
        assert "Prepped" in result

    def test_print_missing_recipe_id(self):
        """MCPToolError on nonexistent ID."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            print_recipe(ctx=ctx, recipe_id="nonexistent_id")

    def test_print_shows_step_names(self):
        """Verify step names (e.g. 'step_normalize') appear in output."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        prep_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[
                {"step": "step_normalize", "columns": ["x1", "x2"], "params": {}},
                {"step": "step_center", "columns": ["x3"], "params": {}},
            ],
        )

        stored_ids = [k for k in ctx.lifespan_context.workflows if k.startswith("prep_rec_")]
        recipe_id = stored_ids[0]

        result = print_recipe(ctx=ctx, recipe_id=recipe_id)

        assert "step_normalize" in result
        assert "step_center" in result

    def test_print_workflow_with_recipe(self):
        """Print a workflow entry that has recipe_steps metadata."""
        ctx = make_mock_ctx()
        # Simulate a workflow entry stored by build_and_fit_workflow
        ctx.lifespan_context.workflows["wf_with_recipe"] = {
            "workflow": "mock_workflow_object",
            "formula": "y ~ x1 + x2",
            "recipe_steps": ["step_normalize", "step_dummy"],
        }

        result = print_recipe(ctx=ctx, recipe_id="wf_with_recipe")

        assert "Recipe Summary" in result
        assert "Unprepped" in result
        assert "step_normalize" in result
        assert "step_dummy" in result


# ---------------------------------------------------------------------------
# validate_recipe tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestValidateRecipe:
    """Tests for the validate_recipe tool."""

    def test_validate_success(self):
        """Valid formula + step_normalize produces success message."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        assert "PASS" in result
        assert "valid and ready" in result

    def test_validate_bad_step(self):
        """Invalid step name raises MCPToolError."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        with pytest.raises(Exception, match="Unknown recipe step"):
            validate_recipe(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                steps=[{"step": "step_nonexistent_fake", "columns": ["x1"], "params": {}}],
            )

    def test_validate_shows_columns(self):
        """Success output shows before/after columns."""
        ctx = make_mock_ctx()
        did = _register_regression_df(ctx)

        result = validate_recipe(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2 + x3",
            steps=[{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}],
        )

        assert "Original columns" in result
        assert "Baked columns" in result
        assert "x1" in result
        assert "x2" in result

    def test_validate_missing_dataset(self):
        """MCPToolError on bad dataset_id."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            validate_recipe(
                ctx=ctx,
                dataset_id="bad_dataset_id",
                formula="y ~ x1",
                steps=[{"step": "step_normalize", "columns": ["x1"], "params": {}}],
            )
