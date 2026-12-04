"""
Stress tests for MCP tools: boundary conditions, edge cases, error handling.
Verifies tools fail gracefully with actionable MCPToolError messages.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.errors import MCPToolError
from py_mcp.tools.data import load_dataset, explore_dataset, transform_dataset, profile_for_modeling
from py_mcp.tools.modeling import (
    build_and_fit_workflow,
    generate_forecast,
    predict_new_data,
    evaluate_model,
)
from py_mcp.tools.composition import create_workflow, add_formula, add_model, fit_workflow
from py_mcp.tools.evaluation import compute_conformal_intervals
from py_mcp.tools.recipes import validate_workflow, generate_formula

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_ctx():
    return _make_mock_ctx(max_datasets=20, max_dataset_memory_mb=500, max_models=10, max_results=20)


def reg(ctx, df, name="data"):
    """Register a DataFrame in the dataset registry and return its ID."""
    return ctx.lifespan_context.datasets.register(df, name=name)


def make_df(n=100):
    """Deterministic regression dataset."""
    np.random.seed(42)
    x1, x2 = np.random.randn(n), np.random.randn(n)
    return pd.DataFrame({"y": 3 * x1 + 2 * x2 + np.random.randn(n) * 0.1, "x1": x1, "x2": x2})


# ===========================================================================
# Category 1: Empty/Tiny Data
# ===========================================================================


@pytest.mark.mcp
class TestEmptyData:
    """Tests for empty or very small datasets."""

    def test_build_fit_empty_df_raises(self):
        ctx = make_ctx()
        did = reg(
            ctx,
            pd.DataFrame(
                {
                    "y": pd.Series(dtype=float),
                    "x1": pd.Series(dtype=float),
                    "x2": pd.Series(dtype=float),
                }
            ),
            "empty",
        )
        with pytest.raises(MCPToolError, match="too small|0 rows"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
            )

    def test_build_fit_5_rows_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(5), "tiny")
        with pytest.raises(MCPToolError, match="too small|5 rows"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
            )

    def test_fit_workflow_empty_raises(self):
        ctx = make_ctx()
        did = reg(
            ctx, pd.DataFrame({"y": pd.Series(dtype=float), "x1": pd.Series(dtype=float)}), "empty"
        )
        wf_result = create_workflow(ctx=ctx)
        wf_id = wf_result.split("`")[1]  # extract workflow_id
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")
        with pytest.raises(MCPToolError, match="too small|0 rows"):
            fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did)

    def test_explore_0_rows_no_crash(self):
        ctx = make_ctx()
        did = reg(
            ctx, pd.DataFrame({"y": pd.Series(dtype=float), "x1": pd.Series(dtype=float)}), "empty"
        )
        result = explore_dataset(ctx=ctx, dataset_id=did)
        assert "0 rows" in result or "0" in result

    def test_profile_0_rows_raises(self):
        ctx = make_ctx()
        did = reg(ctx, pd.DataFrame({"y": pd.Series(dtype=float)}), "empty")
        with pytest.raises(MCPToolError, match="0 rows"):
            profile_for_modeling(ctx=ctx, dataset_id=did)

    def test_profile_1_row_warns(self):
        ctx = make_ctx()
        did = reg(ctx, pd.DataFrame({"y": [1.0], "x1": [2.0]}), "one")
        result = profile_for_modeling(ctx=ctx, dataset_id=did)
        assert "1 row" in result.lower() or "warning" in result.lower()


# ===========================================================================
# Category 2: Bad Column Names
# ===========================================================================


@pytest.mark.mcp
class TestBadColumnNames:
    """Tests for datasets with spaces or special characters in column names."""

    def test_load_csv_with_spaces_loads_ok(self):
        ctx = make_ctx()
        csv = "col one,col two,target\n1,2,3\n4,5,6\n7,8,9\n"
        # Should load without crashing (may warn)
        result = load_dataset(ctx=ctx, csv_data=csv, name="spaces")
        assert "Dataset loaded" in result or "loaded" in result.lower()

    def test_load_csv_with_special_chars_loads_ok(self):
        ctx = make_ctx()
        csv = "price#1,value@2,y\n1,2,3\n4,5,6\n"
        result = load_dataset(ctx=ctx, csv_data=csv, name="special")
        assert "loaded" in result.lower()

    def test_transform_rename_fixes_spaces(self):
        ctx = make_ctx()
        df = pd.DataFrame({"col one": [1, 2, 3], "y": [4, 5, 6]})
        did = reg(ctx, df, "spaces")
        result = transform_dataset(ctx=ctx, dataset_id=did, rename_columns={"col one": "col_one"})
        assert "Renamed" in result

    def test_renamed_columns_work_in_formula(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 30
        df = pd.DataFrame(
            {
                "col_one": np.random.randn(n),
                "col_two": np.random.randn(n),
                "y": np.random.randn(n),
            }
        )
        did = reg(ctx, df, "clean")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ col_one + col_two",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Fitted Successfully" in result


# ===========================================================================
# Category 3: Boundary Parameters
# ===========================================================================


@pytest.mark.mcp
class TestBoundaryParams:
    """Tests for boundary parameter values."""

    def test_test_prop_zero_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="test_prop"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                test_prop=0.0,
            )

    def test_test_prop_one_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="test_prop"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                test_prop=1.0,
            )

    def test_test_prop_negative_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="test_prop"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                test_prop=-0.1,
            )

    def test_test_prop_gt_one_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="test_prop"):
            build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                test_prop=1.5,
            )

    def test_fit_workflow_test_prop_zero_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        wf_result = create_workflow(ctx=ctx)
        wf_id = wf_result.split("`")[1]
        add_formula(ctx=ctx, workflow_id=wf_id, formula="y ~ x1 + x2")
        add_model(ctx=ctx, workflow_id=wf_id, model_type="linear_reg", engine="sklearn")
        with pytest.raises(MCPToolError, match="test_prop"):
            fit_workflow(ctx=ctx, workflow_id=wf_id, dataset_id=did, test_prop=0.0)

    def test_horizon_zero_raises(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
                "x1": np.random.randn(n),
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="horizon"):
            generate_forecast(ctx=ctx, model_id=mid, horizon=0)

    def test_horizon_negative_raises(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
                "x1": np.random.randn(n),
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="horizon"):
            generate_forecast(ctx=ctx, model_id=mid, horizon=-5)

    def test_horizon_too_large_raises(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
                "x1": np.random.randn(n),
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="horizon|too large"):
            generate_forecast(ctx=ctx, model_id=mid, horizon=10001)

    def test_forecast_interval_alpha_out_of_range_raises(self):
        """include_intervals=True with interval_alpha > 1 must not be silently
        swallowed. conf_level = 1 - interval_alpha would be -0.5, which
        WorkflowFit.forecast() explicitly rejects; generate_forecast must
        surface that as an actionable error, not return a point-forecast-only
        table with no indication intervals were requested and failed."""
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ date",
            model_type="arima_reg",
            engine="statsmodels",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="interval_alpha"):
            generate_forecast(
                ctx=ctx, model_id=mid, horizon=5, include_intervals=True, interval_alpha=1.5
            )

    def test_forecast_interval_alpha_zero_raises(self):
        """interval_alpha=0.0 makes conf_level=1.0, also explicitly rejected
        by WorkflowFit.forecast(); must raise, not silently drop intervals."""
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ date",
            model_type="arima_reg",
            engine="statsmodels",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="interval_alpha"):
            generate_forecast(
                ctx=ctx, model_id=mid, horizon=5, include_intervals=True, interval_alpha=0.0
            )

    def test_forecast_valid_interval_alpha_still_produces_intervals(self):
        """A valid interval_alpha must still produce .pred_lower/.pred_upper
        (guards against an overly aggressive fix that blocks valid input)."""
        ctx = make_ctx()
        np.random.seed(42)
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.cumsum(np.random.randn(n)) + 100,
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ date",
            model_type="arima_reg",
            engine="statsmodels",
            date_column="date",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        fcast = generate_forecast(
            ctx=ctx, model_id=mid, horizon=5, include_intervals=True, interval_alpha=0.05
        )
        assert ".pred_lower" in fcast
        assert ".pred_upper" in fcast

    def test_conformal_alpha_zero_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(100), "data")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="alpha"):
            compute_conformal_intervals(ctx=ctx, model_id=mid, dataset_id=did, alpha=0.0)

    def test_conformal_alpha_one_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(100), "data")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        with pytest.raises(MCPToolError, match="alpha"):
            compute_conformal_intervals(ctx=ctx, model_id=mid, dataset_id=did, alpha=1.0)


# ===========================================================================
# Category 4: Type Errors
# ===========================================================================


@pytest.mark.mcp
class TestTypeErrors:
    """Tests for invalid types and nonexistent references."""

    def test_invalid_dtype_string_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="dtype|Invalid"):
            transform_dataset(ctx=ctx, dataset_id=did, cast_types={"x1": "imaginary"})

    def test_cast_nonexistent_column_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        with pytest.raises(MCPToolError, match="not found|Column"):
            transform_dataset(ctx=ctx, dataset_id=did, cast_types={"nonexistent": "float64"})

    def test_validate_missing_outcome_in_data(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="missing_y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "FAIL" in result

    def test_single_column_df_generate_formula(self):
        ctx = make_ctx()
        did = reg(ctx, pd.DataFrame({"y": [1, 2, 3, 4, 5]}), "single")
        with pytest.raises((MCPToolError, Exception)):
            generate_formula(ctx=ctx, dataset_id=did, outcome="y")

    def test_dot_formula_with_one_predictor_works(self):
        ctx = make_ctx()
        np.random.seed(42)
        df = pd.DataFrame({"y": np.random.randn(30), "x1": np.random.randn(30)})
        did = reg(ctx, df, "minimal")
        result = build_and_fit_workflow(
            ctx=ctx, dataset_id=did, formula="y ~ .", model_type="linear_reg", engine="sklearn"
        )
        assert "Model Fitted Successfully" in result


# ===========================================================================
# Category 5: NaN Edge Cases
# ===========================================================================


@pytest.mark.mcp
class TestNaNEdgeCases:
    """Tests for NaN handling edge cases."""

    def test_all_nan_column_explore_no_crash(self):
        ctx = make_ctx()
        df = pd.DataFrame({"y": [1, 2, 3], "x1": [np.nan, np.nan, np.nan]})
        did = reg(ctx, df, "nandata")
        result = explore_dataset(ctx=ctx, dataset_id=did)
        assert "3 rows" in result or "rows" in result.lower()

    def test_all_nan_column_profile_no_crash(self):
        ctx = make_ctx()
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "y": list(range(10)),
                "x1": [np.nan] * 10,
                "x2": np.random.randn(10),
            }
        )
        did = reg(ctx, df, "nandata")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")
        assert "Profile" in result or "profile" in result.lower()

    def test_constant_target_column(self):
        ctx = make_ctx()
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "y": [5.0] * 50,
                "x1": np.random.randn(50),
                "x2": np.random.randn(50),
            }
        )
        did = reg(ctx, df, "const")
        # Should either fit (with poor metrics) or raise clean error, NOT crash
        try:
            result = build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
            )
            assert isinstance(result, str)
        except MCPToolError:
            pass  # Clean error is acceptable

    def test_filter_removes_all_rows_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(50), "data")
        with pytest.raises(MCPToolError, match="removed all|0 rows|filtered"):
            transform_dataset(ctx=ctx, dataset_id=did, filter_expr="y > 999999")

    def test_dropna_removes_all_rows(self):
        ctx = make_ctx()
        df = pd.DataFrame({"y": [np.nan] * 5, "x1": [1, 2, 3, 4, 5]})
        did = reg(ctx, df, "allnan")
        # drop_na on target column removes everything
        try:
            result = transform_dataset(ctx=ctx, dataset_id=did, drop_na_columns=["y"])
            # If it doesn't raise, it should at least produce a result string
            assert isinstance(result, str)
        except MCPToolError:
            pass  # Clean error is acceptable

    def test_predict_empty_data_raises(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(50), "train")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        mid = result.split("**model_id**: `")[1].split("`")[0]
        empty_did = reg(
            ctx,
            pd.DataFrame(
                {
                    "y": pd.Series(dtype=float),
                    "x1": pd.Series(dtype=float),
                    "x2": pd.Series(dtype=float),
                }
            ),
            "empty",
        )
        with pytest.raises(MCPToolError, match="0 rows|empty"):
            predict_new_data(ctx=ctx, model_id=mid, dataset_id=empty_did)

    def test_nan_in_all_predictors_profile_handles(self):
        ctx = make_ctx()
        df = pd.DataFrame({"y": list(range(10)), "x1": [np.nan] * 10, "x2": [np.nan] * 10})
        did = reg(ctx, df, "allnan_pred")
        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")
        assert isinstance(result, str)


# ===========================================================================
# Category 6: Formula Edge Cases
# ===========================================================================


@pytest.mark.mcp
class TestFormulaEdgeCases:
    """Tests for formula validation edge cases."""

    def test_validate_missing_outcome_column(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="nonexistent ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "FAIL" in result

    def test_validate_missing_predictor_column(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ missing_col",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "FAIL" in result

    def test_validate_unknown_model_type(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="fake_model",
            engine="sklearn",
        )
        assert "FAIL" in result

    def test_validate_unknown_engine(self):
        ctx = make_ctx()
        did = reg(ctx, make_df(), "data")
        result = validate_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="fake_engine",
        )
        assert "FAIL" in result

    def test_dot_formula_excludes_datetime(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 30
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "date": pd.date_range("2020-01-01", periods=n),
            }
        )
        did = reg(ctx, df, "ts")
        result = build_and_fit_workflow(
            ctx=ctx, dataset_id=did, formula="y ~ .", model_type="linear_reg", engine="sklearn"
        )
        assert "Model Fitted Successfully" in result


# ===========================================================================
# Category 7: Large Data
# ===========================================================================


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestLargeData:
    """Tests with larger datasets to verify performance and correctness."""

    def test_fit_50k_rows(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 50000
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        did = reg(ctx, df, "large")
        result = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
        )
        assert "Model Fitted Successfully" in result

    def test_explore_10k_rows(self):
        ctx = make_ctx()
        np.random.seed(42)
        df = pd.DataFrame({"y": np.random.randn(10000), "x1": np.random.randn(10000)})
        did = reg(ctx, df, "medium")
        result = explore_dataset(ctx=ctx, dataset_id=did)
        assert "10000 rows" in result or "10,000" in result or "rows" in result.lower()

    def test_filter_large_dataset(self):
        ctx = make_ctx()
        np.random.seed(42)
        n = 10000
        df = pd.DataFrame({"y": np.random.randn(n), "x1": np.random.randn(n)})
        did = reg(ctx, df, "large")
        result = transform_dataset(ctx=ctx, dataset_id=did, filter_expr="x1 > 0")
        assert "Filtered" in result or "rows" in result.lower()
