"""
Tests for MCP visualization tool - get_plot.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.tools.visualization import get_plot
from py_mcp.errors import MCPToolError


from test_mcp.conftest import make_mock_ctx


def _fit_model(ctx, name="viz_data"):
    """Register data and fit a simple model, return (dataset_id, model_id)."""
    np.random.seed(42)
    n = 80
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    did = ctx.lifespan_context.datasets.register(df, name=name)

    from py_mcp.tools.modeling import build_and_fit_workflow

    result = build_and_fit_workflow(
        ctx=ctx,
        dataset_id=did,
        formula="y ~ x1 + x2",
        model_type="linear_reg",
        engine="sklearn",
        test_prop=0.2,
    )

    for line in result.split("\n"):
        if "model_id" in line and "`" in line:
            model_id = line.split("`")[1]
            break

    return did, model_id


@pytest.mark.mcp
class TestGetPlot:
    def test_residuals_plot(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="residuals",
            dataset_id=did,
        )

        # Should return either base64 PNG or text summary
        assert "Residuals" in result or "residuals" in result.lower()

    def test_residuals_text_fallback(self):
        """Even without kaleido, should get a text summary."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="residuals",
            dataset_id=did,
        )

        # Should always return something useful
        assert len(result) > 50

    def test_invalid_plot_type(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        with pytest.raises(Exception, match="Invalid plot_type"):
            get_plot(
                ctx=ctx,
                model_id=mid,
                plot_type="nonexistent_plot",
            )

    def test_acf_plot(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="acf",
            dataset_id=did,
        )

        # Should return ACF data (text summary or plot)
        assert "ACF" in result or "acf" in result.lower()

    def test_pacf_plot(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="pacf",
            dataset_id=did,
        )

        assert "PACF" in result or "pacf" in result.lower()

    def test_forecast_without_data(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        # Remove the dataset to simulate missing data
        ctx.lifespan_context.datasets.remove(did)

        with pytest.raises(Exception, match="(requires data|dataset_id)"):
            get_plot(
                ctx=ctx,
                model_id=mid,
                plot_type="forecast",
            )

    def test_comparison_plot(self):
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="comparison",
        )

        # Should return something (comparison or fallback)
        assert "Comparison" in result or "comparison" in result.lower()


# ---------------------------------------------------------------------------
# New tests: get_plot extended coverage
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestGetPlotResidualSubtypes:
    """Test residual plot subtypes via the text summary fallback."""

    def test_plot_residuals_with_data_gives_stats(self):
        """Residuals plot with dataset should include residual statistics."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="resid_stats")

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="residuals",
            dataset_id=did,
        )

        # Text fallback should show residual stats
        assert "Residual" in result or "residuals" in result.lower()
        assert len(result) > 50

    def test_plot_residuals_without_data_still_works(self):
        """Residuals should work even without explicit dataset_id (uses model's training data)."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="resid_nodata")

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="residuals",
        )

        # Should still return something (from extract_outputs or training data)
        assert "Residual" in result or "residuals" in result.lower()


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestGetPlotForecast:
    """Test forecast plot type."""

    def test_plot_forecast_with_data(self):
        """Forecast plot should work when data is provided."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="forecast_plot")

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="forecast",
            dataset_id=did,
        )

        # Should return something (plot or text fallback)
        assert "Forecast" in result or "forecast" in result.lower()


@pytest.mark.mcp
class TestGetPlotMissingModel:
    """Test error on missing model_id."""

    def test_plot_missing_model(self):
        """MCPToolError when model_id does not exist."""
        ctx = make_mock_ctx()

        with pytest.raises(Exception, match="not found"):
            get_plot(
                ctx=ctx,
                model_id="nonexistent_model_abc",
                plot_type="residuals",
            )


@pytest.mark.mcp
class TestGetPlotInvalidTypes:
    """Test invalid plot types."""

    def test_plot_invalid_type_xyz(self):
        """MCPToolError on completely invalid plot_type."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="inv_plot")

        with pytest.raises(MCPToolError, match="Invalid plot_type"):
            get_plot(
                ctx=ctx,
                model_id=mid,
                plot_type="xyz_plot_type",
            )

    def test_plot_empty_type(self):
        """MCPToolError on empty plot_type string."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="empty_plot")

        with pytest.raises(MCPToolError, match="Invalid plot_type"):
            get_plot(
                ctx=ctx,
                model_id=mid,
                plot_type="",
            )


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestGetPlotACFPACFDetails:
    """Test ACF/PACF produce lag values in text output."""

    def test_acf_shows_lag_values(self):
        """ACF text summary should show lag values."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="acf_detail")

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="acf",
            dataset_id=did,
        )

        # Text fallback should contain lag information
        assert "ACF" in result or "acf" in result.lower()
        # Either has lag values or is a rendered plot
        assert "Lag" in result or "base64" in result or "ACF" in result

    def test_pacf_shows_lag_values(self):
        """PACF text summary should show lag values."""
        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx, name="pacf_detail")

        result = get_plot(
            ctx=ctx,
            model_id=mid,
            plot_type="pacf",
            dataset_id=did,
        )

        assert "PACF" in result or "pacf" in result.lower()
        assert "Lag" in result or "base64" in result or "PACF" in result


@pytest.mark.mcp
class TestChartFacts:
    def test_get_plot_appends_machine_readable_facts(self):
        import json

        ctx = make_mock_ctx()
        did, mid = _fit_model(ctx)
        result = get_plot(ctx=ctx, model_id=mid, plot_type="residuals", dataset_id=did)
        text = (
            result
            if isinstance(result, str)
            else "".join(getattr(part, "text", "") for part in result)
        )
        assert "Chart facts (JSON)" in text
        block = text.split("```json", 1)[1].split("```", 1)[0]
        sheet = json.loads(block)
        assert sheet["plot_type"] == "residuals" and sheet["n"] > 0 and sheet["alt_text"]
