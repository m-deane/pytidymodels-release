"""
Tests for Phase 2 MCP tools: generate_forecast, compute_conformal_intervals,
what_if_predict, get_plot, explain_with_shap.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.errors import MCPToolError

from py_mcp.tools.modeling import build_and_fit_workflow, generate_forecast
from py_mcp.tools.evaluation import (
    compute_conformal_intervals,
    what_if_predict,
    compare_forecasts,
    export_results,
)
from py_mcp.tools.visualization import get_plot
from py_mcp.tools.interpretation import explain_with_shap
from py_parsnip import ModelSpec
from py_workflows import Workflow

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


def fit_regression_model(ctx):
    """Register data, fit linear_reg, return (model_id, dataset_id)."""
    df = make_regression_df(150)
    dataset_id = ctx.lifespan_context.datasets.register(df, name="regression")
    build_and_fit_workflow(
        ctx=ctx,
        dataset_id=dataset_id,
        formula="y ~ x1 + x2",
        model_type="linear_reg",
        engine="sklearn",
        test_prop=0.2,
    )
    model_id = list(ctx.lifespan_context.models._store.keys())[0]
    return model_id, dataset_id


def fit_ts_model(ctx, start_date, n=60, freq="D", tag="a"):
    """Fit a real exp_smoothing/statsmodels workflow on a date window and
    register it directly into the model registry.

    build_and_fit_workflow() doesn't expose a per-call synthetic date
    window, so this bypasses it and fits/registers the WorkflowFit the same
    way build_and_fit_workflow does internally (see ModelRegistry.register).
    """
    dates = pd.date_range(start_date, periods=n, freq=freq)
    trend = np.linspace(100, 150, n)
    noise = np.random.RandomState(42).randn(n) * 2
    df = pd.DataFrame({"date": dates, "value": trend + noise})

    spec = ModelSpec(model_type="exp_smoothing", engine="statsmodels", args={"trend": "additive"})
    wf_fit = Workflow().add_formula("value ~ date").add_model(spec).fit(df)

    # ModelRegistry._generate_id hashes model_type/engine/timestamp(second
    # granularity)/id(registry) -- two fits of the same model_type+engine
    # completing within the same wall-clock second collide on one registry
    # slot. Tag the registry `engine` label with `tag` so two calls in this
    # helper always get distinct model_ids (the real fitted object and its
    # actual "statsmodels" engine are unaffected -- this is registry
    # bookkeeping only).
    return ctx.lifespan_context.models.register(
        wf_fit, model_type="exp_smoothing", engine=f"statsmodels_{tag}"
    )


def fit_boost_model(ctx):
    """Register data, fit boost_tree, return (model_id, dataset_id)."""
    df = make_regression_df(150)
    dataset_id = ctx.lifespan_context.datasets.register(df, name="boost_data")
    build_and_fit_workflow(
        ctx=ctx,
        dataset_id=dataset_id,
        formula="y ~ x1 + x2",
        model_type="boost_tree",
        engine="xgboost",
        model_params={"trees": 50},
        test_prop=0.2,
    )
    model_id = list(ctx.lifespan_context.models._store.keys())[0]
    return model_id, dataset_id


# ===========================================================================
# generate_forecast
# ===========================================================================


@pytest.mark.mcp
class TestGenerateForecast:
    """Tests for the generate_forecast tool."""

    def test_non_ts_model_raises(self):
        """Non-time-series model should raise a clear error."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="forecast|Forecast"):
            generate_forecast(ctx=ctx, model_id=model_id, horizon=10)

    def test_invalid_model_id(self):
        """Non-existent model_id raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            generate_forecast(ctx=ctx, model_id="no_such_model")

    def test_new_data_id_invalid_raises(self):
        """Invalid new_data_id raises error when dataset not found."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        # Even though generate_forecast will fail on non-TS model,
        # the new_data_id resolution happens first if the dataset doesn't exist
        with pytest.raises(MCPToolError):
            generate_forecast(
                ctx=ctx,
                model_id=model_id,
                horizon=10,
                new_data_id="nonexistent_dataset",
            )

    def test_new_data_id_empty_string_ignored(self):
        """Empty new_data_id is treated as no exogenous data."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        # Should still fail with "does not support forecast()" for non-TS model,
        # but should NOT fail with "dataset not found" error
        with pytest.raises(MCPToolError, match="forecast|Forecast"):
            generate_forecast(
                ctx=ctx,
                model_id=model_id,
                horizon=10,
                new_data_id="",
            )


# ===========================================================================
# compute_conformal_intervals
# ===========================================================================


@pytest.mark.mcp
class TestConformalIntervals:
    """Tests for the compute_conformal_intervals tool."""

    def test_basic_conformal(self):
        """Basic conformal prediction on linear_reg."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = compute_conformal_intervals(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            alpha=0.05,
            method="split",
        )

        assert "Conformal Prediction Intervals" in result
        assert "95%" in result
        assert model_id in result

    def test_auto_method(self):
        """Auto method selection works."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = compute_conformal_intervals(
            ctx=ctx, model_id=model_id, dataset_id=dataset_id, method="auto"
        )

        assert "Conformal Prediction Intervals" in result

    def test_invalid_alpha(self):
        """Alpha outside (0, 1) raises error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid alpha"):
            compute_conformal_intervals(
                ctx=ctx, model_id=model_id, dataset_id=dataset_id, alpha=1.5
            )

    def test_invalid_alpha_zero(self):
        """Alpha=0 raises error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid alpha"):
            compute_conformal_intervals(
                ctx=ctx, model_id=model_id, dataset_id=dataset_id, alpha=0.0
            )

    def test_invalid_method(self):
        """Invalid method raises error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid method"):
            compute_conformal_intervals(
                ctx=ctx, model_id=model_id, dataset_id=dataset_id, method="bogus"
            )

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        with pytest.raises(MCPToolError, match="not found"):
            compute_conformal_intervals(ctx=ctx, model_id="no_model", dataset_id=dataset_id)

    def test_coverage_stats(self):
        """Result includes empirical coverage when outcome is available."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = compute_conformal_intervals(ctx=ctx, model_id=model_id, dataset_id=dataset_id)

        assert "coverage" in result.lower() or "interval width" in result.lower()


# ===========================================================================
# what_if_predict
# ===========================================================================


@pytest.mark.mcp
class TestWhatIfPredict:
    """Tests for the what_if_predict tool."""

    def test_basic_what_if(self):
        """Basic what-if with feature change on all rows."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = what_if_predict(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            feature_changes={"x1": 0.0},
        )

        assert "What-If Analysis" in result
        assert "original_pred" in result
        assert "modified_pred" in result
        assert "change" in result

    def test_multiple_feature_changes(self):
        """Multiple features changed simultaneously."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = what_if_predict(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            feature_changes={"x1": 1.0, "x2": -1.0},
        )

        assert "What-If Analysis" in result
        assert "x1" in result
        assert "x2" in result

    def test_with_row_indices(self):
        """What-if on specific rows only."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = what_if_predict(
            ctx=ctx,
            model_id=model_id,
            dataset_id=dataset_id,
            feature_changes={"x1": 5.0},
            row_indices=[0, 1, 2],
        )

        assert "What-If Analysis" in result
        assert "Rows modified" in result

    def test_empty_feature_changes_raises(self):
        """Empty feature_changes dict raises error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="No feature changes"):
            what_if_predict(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                feature_changes={},
            )

    def test_invalid_feature_name(self):
        """Non-existent feature name raises error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="not found in dataset"):
            what_if_predict(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                feature_changes={"nonexistent_col": 42},
            )

    def test_invalid_row_indices(self):
        """Out-of-range row indices raise error."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid row indices"):
            what_if_predict(
                ctx=ctx,
                model_id=model_id,
                dataset_id=dataset_id,
                feature_changes={"x1": 0.0},
                row_indices=[9999],
            )

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="data")

        with pytest.raises(MCPToolError, match="not found"):
            what_if_predict(
                ctx=ctx,
                model_id="no_model",
                dataset_id=dataset_id,
                feature_changes={"x1": 0.0},
            )


# ===========================================================================
# get_plot
# ===========================================================================


@pytest.mark.mcp
class TestGetPlot:
    """Tests for the get_plot tool."""

    def test_residuals_plot(self):
        """Residuals plot returns content (image or text)."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=model_id,
            plot_type="residuals",
            dataset_id=dataset_id,
        )

        # Should return either an image or a text summary
        assert "Residual" in result or "residual" in result

    def test_invalid_plot_type(self):
        """Invalid plot_type raises error."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid plot_type"):
            get_plot(ctx=ctx, model_id=model_id, plot_type="nonexistent")

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            get_plot(ctx=ctx, model_id="no_such_model")

    def test_acf_requires_data(self):
        """ACF plot without data raises error."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        # Remove the dataset so it can't be found
        ctx.lifespan_context.datasets.clear()

        with pytest.raises(MCPToolError, match="requires data|dataset_id"):
            get_plot(ctx=ctx, model_id=model_id, plot_type="acf")

    def test_pacf_with_data(self):
        """PACF plot with data returns content."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=model_id,
            plot_type="pacf",
            dataset_id=dataset_id,
        )

        assert "PACF" in result or "pacf" in result.lower()

    def test_forecast_plot_with_data(self):
        """Forecast plot with data returns content."""
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=model_id,
            plot_type="forecast",
            dataset_id=dataset_id,
        )

        assert "Forecast" in result or "forecast" in result.lower()


# ===========================================================================
# explain_with_shap
# ===========================================================================


@pytest.mark.mcp
class TestExplainWithShap:
    """Tests for the explain_with_shap tool."""

    def test_basic_shap_linear(self):
        """SHAP on linear_reg returns feature importances."""
        shap = pytest.importorskip("shap")
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = explain_with_shap(ctx=ctx, model_id=model_id, dataset_id=dataset_id, top_n=5)

        assert "SHAP Feature Importance" in result
        assert "feature" in result.lower()
        assert "mean_abs_shap" in result

    def test_shap_top_n(self):
        """top_n limits the number of features shown."""
        shap = pytest.importorskip("shap")
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)

        result = explain_with_shap(ctx=ctx, model_id=model_id, dataset_id=dataset_id, top_n=2)

        assert "Top 2" in result

    def test_shap_boost_tree(self):
        """SHAP on boost_tree (tree explainer). May fail due to shap/xgboost version mismatch."""
        shap = pytest.importorskip("shap")
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_boost_model(ctx)

        try:
            result = explain_with_shap(ctx=ctx, model_id=model_id, dataset_id=dataset_id)
            assert "SHAP Feature Importance" in result
        except MCPToolError as exc:
            # Known shap/xgboost incompatibility with certain versions
            assert "SHAP computation failed" in str(exc)
            pytest.skip("shap/xgboost version incompatibility in this environment")

    def test_shap_invalid_model_id(self):
        """Non-existent model raises error."""
        shap = pytest.importorskip("shap")
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            explain_with_shap(ctx=ctx, model_id="no_model")

    def test_shap_no_dataset(self):
        """Missing dataset raises error."""
        shap = pytest.importorskip("shap")
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        # Clear datasets to force the error
        ctx.lifespan_context.datasets.clear()

        with pytest.raises(MCPToolError, match="No dataset|not found"):
            explain_with_shap(ctx=ctx, model_id=model_id, dataset_id="gone")


# ===========================================================================
# compare_forecasts
# ===========================================================================


@pytest.mark.mcp
class TestCompareForecasts:
    """Tests for the compare_forecasts tool."""

    def test_too_few_models_raises(self):
        """Single model ID raises MCPToolError requiring at least 2."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="at least 2"):
            compare_forecasts(ctx=ctx, model_ids=[model_id])

    def test_empty_list_raises(self):
        """Empty model list raises MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="at least 2"):
            compare_forecasts(ctx=ctx, model_ids=[])

    def test_invalid_model_id_raises(self):
        """Non-existent model ID raises MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            compare_forecasts(ctx=ctx, model_ids=["nonexistent_1", "nonexistent_2"])

    def test_non_ts_models_noted(self):
        """Non-TS models are skipped with a note, not crashing the comparison.

        When ALL models lack forecast(), the tool raises because no forecasts
        were produced.
        """
        ctx = make_mock_ctx()
        model_id_1, _ = fit_regression_model(ctx)
        model_id_2, _ = fit_boost_model(ctx)

        # Both are non-TS, so no forecasts produced -> raises
        with pytest.raises(MCPToolError, match="No models produced forecasts"):
            compare_forecasts(ctx=ctx, model_ids=[model_id_1, model_id_2])

    def test_import_works(self):
        """Verify compare_forecasts is importable from evaluation module."""
        from py_mcp.tools.evaluation import compare_forecasts as cf

        assert callable(cf)

    def test_disjoint_date_ranges_show_dates_and_warn(self):
        """Two models trained on disjoint windows must NOT be silently
        compared row-by-row by ordinal step.

        Regression test for the bug where the comparison table was built as
        `pd.DataFrame({"step": range(1, horizon+1)})` and each model's raw
        `.pred` values were assigned positionally, discarding the `date`
        column that WorkflowFit.forecast() returns. Model A trains through
        2020-02-29 (forecasts 2020-03-01..05); Model B trains through
        2020-06-29 (forecasts 2020-06-30..07-04) -- four months apart.
        """
        ctx = make_mock_ctx()
        model_a = fit_ts_model(ctx, start_date="2020-01-01", n=60, tag="a")
        model_b = fit_ts_model(ctx, start_date="2020-05-01", n=60, tag="b")

        result = compare_forecasts(
            ctx=ctx,
            model_ids=[model_a, model_b],
            horizon=5,
            include_summary_stats=False,
        )

        # The comparison table must carry real calendar dates rather than
        # an opaque step counter that hides the fact the two models
        # forecast entirely different periods.
        assert "date" in result
        assert "2020-03-01" in result
        assert "2020-06-30" in result

        # And it must surface an explicit mismatch warning instead of
        # silently pairing unrelated calendar periods in the same row.
        assert "do not fully align" in result

    def test_matching_date_ranges_no_mismatch_warning(self):
        """Two models trained on the identical window produce forecasts for
        the same calendar dates, so no mismatch warning should fire and
        every comparison row should be fully populated (no NaN gaps)."""
        ctx = make_mock_ctx()
        model_a = fit_ts_model(ctx, start_date="2020-01-01", n=60, tag="a")
        model_b = fit_ts_model(ctx, start_date="2020-01-01", n=60, tag="b")

        result = compare_forecasts(
            ctx=ctx,
            model_ids=[model_a, model_b],
            horizon=5,
            include_summary_stats=False,
        )

        assert "do not fully align" not in result
        assert "no `date` column" not in result
        assert "2020-03-01" in result


# ===========================================================================
# export_results
# ===========================================================================


@pytest.mark.mcp
class TestExportResults:
    """Tests for the export_results tool."""

    def test_export_outputs_csv(self):
        """Export outputs as CSV returns valid CSV string."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        result = export_results(
            ctx=ctx,
            model_id=model_id,
            content="outputs",
            format="csv",
        )

        # CSV should have header line and data lines
        lines = result.strip().split("\n")
        assert len(lines) > 1
        # Should contain comma-separated values
        assert "," in lines[0]

    def test_export_coefficients_markdown(self):
        """Export coefficients as markdown returns a markdown table."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        result = export_results(
            ctx=ctx,
            model_id=model_id,
            content="coefficients",
            format="markdown",
        )

        # Markdown tables have pipe characters
        assert "|" in result
        assert "Export: coefficients" in result

    def test_export_stats(self):
        """Export stats returns model statistics."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        result = export_results(
            ctx=ctx,
            model_id=model_id,
            content="stats",
            format="csv",
        )

        # Should return CSV data (or a "no data" message)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_invalid_content_raises(self):
        """Invalid content type raises MCPToolError."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid content"):
            export_results(
                ctx=ctx,
                model_id=model_id,
                content="bogus",
            )

    def test_invalid_format_raises(self):
        """Invalid format raises MCPToolError."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)

        with pytest.raises(MCPToolError, match="Invalid format"):
            export_results(
                ctx=ctx,
                model_id=model_id,
                content="outputs",
                format="json",
            )

    def test_invalid_model_id_raises(self):
        """Non-existent model_id raises MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            export_results(ctx=ctx, model_id="no_such_model")

    def test_negative_max_rows_raises(self):
        """max_rows=-1 must not be passed to DataFrame.head, which would drop one row."""
        ctx = make_mock_ctx()
        model_id, _ = fit_regression_model(ctx)
        with pytest.raises(MCPToolError, match="max_rows"):
            export_results(ctx=ctx, model_id=model_id, content="outputs", max_rows=-1)

    def test_plot_edge_below_minimum_raises(self):
        ctx = make_mock_ctx()
        model_id, dataset_id = fit_regression_model(ctx)
        with pytest.raises(MCPToolError, match="width"):
            get_plot(ctx=ctx, model_id=model_id, dataset_id=dataset_id, width=10, height=500)
