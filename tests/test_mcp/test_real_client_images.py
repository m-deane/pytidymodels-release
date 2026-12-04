"""
F-5: plots come back as MCP image content, not base64 text.

Drives ``py_mcp.server.mcp`` through a real ``fastmcp.Client`` and checks that
``get_plot`` and ``explain_with_shap(plot=True)`` return an ``ImageContent``
block (valid PNG) plus a short ``TextContent`` part.
"""

import asyncio
import base64
import re

import pytest
from fastmcp import Client

from py_mcp.server import mcp

MAX_TEXT_CHARS = 5000
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CSV_DATA = "y,x1,x2\n" + "\n".join(
    f"{3 * i + 2 * (i % 5) + (i * 7 % 3)},{i},{i % 5}" for i in range(1, 41)
)


def _run(coro):
    return asyncio.run(coro)


async def _fit(client, model_type="linear_reg", engine="sklearn"):
    load = await client.call_tool("load_dataset", {"csv_data": CSV_DATA, "name": "imgds"})
    dataset_id = re.search(r"`(imgds_[a-zA-Z0-9_]+)`", load.content[0].text).group(1)
    fit = await client.call_tool(
        "build_and_fit_workflow",
        {
            "dataset_id": dataset_id,
            "formula": "y ~ x1 + x2",
            "model_type": model_type,
            "engine": engine,
            "test_prop": 0.2,
        },
    )
    model_id = next(
        line.split("`")[1]
        for line in fit.content[0].text.split("\n")
        if "model_id" in line and "`" in line
    )
    return dataset_id, model_id


def _assert_image_plus_short_text(result):
    kinds = [type(block).__name__ for block in result.content]
    assert "ImageContent" in kinds, kinds
    assert "TextContent" in kinds, kinds
    image = next(b for b in result.content if type(b).__name__ == "ImageContent")
    assert image.mimeType == "image/png"
    assert base64.b64decode(image.data)[:8] == PNG_MAGIC
    text_parts = [b.text for b in result.content if type(b).__name__ == "TextContent"]
    assert text_parts and all(len(t) < MAX_TEXT_CHARS for t in text_parts)
    assert all("base64" not in t for t in text_parts)


@pytest.mark.mcp
class TestPlotsAsImageContent:
    def test_get_plot_diagnostics_returns_image_block(self):
        pytest.importorskip("matplotlib")
        pytest.importorskip("scipy")

        async def _scenario():
            async with Client(mcp) as client:
                _, model_id = await _fit(client)
                return await client.call_tool(
                    "get_plot", {"model_id": model_id, "plot_type": "diagnostics"}
                )

        _assert_image_plus_short_text(_run(_scenario()))

    def test_explain_with_shap_plot_returns_image_block(self):
        pytest.importorskip("shap")
        pytest.importorskip("matplotlib")

        async def _scenario():
            async with Client(mcp) as client:
                dataset_id, model_id = await _fit(client)
                return await client.call_tool(
                    "explain_with_shap",
                    {"model_id": model_id, "dataset_id": dataset_id, "plot": True},
                )

        _assert_image_plus_short_text(_run(_scenario()))

    def test_get_plot_text_fallback_still_plain_text(self):
        """Without a renderable image the tool still returns text only."""

        async def _scenario():
            async with Client(mcp) as client:
                _, model_id = await _fit(client)
                return await client.call_tool(
                    "get_plot", {"model_id": model_id, "plot_type": "acf"}
                )

        result = _run(_scenario())
        assert all(type(b).__name__ in ("TextContent", "ImageContent") for b in result.content)
        assert any(type(b).__name__ == "TextContent" for b in result.content)


NESTED_CSV = "date,group,y,x1\n" + "\n".join(
    f"2021-01-{(i % 28) + 1:02d},{g},{3 * i + 2 * (i % 5) + (5 if g == 'B' else 0)},{i}"
    for g in ("A", "B")
    for i in range(1, 41)
)


def _real_renderer_problem():
    """Return why Plotly's real PNG renderer (kaleido) cannot run here, or None.

    No substitute renderer is used: the test renders with kaleido or skips with
    the concrete reason (e.g. kaleido missing, or headless Chrome unable to
    start inside a sandbox).
    """
    try:
        import kaleido  # noqa: F401
    except ImportError:
        return "kaleido is not installed (pip install kaleido)"
    import plotly.graph_objects as go

    try:
        png = go.Figure(go.Scatter(y=[1, 2, 3])).to_image(format="png", width=200, height=120)
    except Exception as exc:  # report the renderer's own failure verbatim
        return f"kaleido cannot render here: {type(exc).__name__}: {str(exc)[:300]}"
    if png[:8] != PNG_MAGIC:
        return "kaleido returned non-PNG bytes"
    return None


@pytest.mark.mcp
class TestGroupedForecastSummaryImage:
    def test_plot_grouped_forecast_summary_returns_image_block(self):
        problem = _real_renderer_problem()
        if problem:
            pytest.skip(problem)

        async def _scenario():
            async with Client(mcp) as client:
                load = await client.call_tool(
                    "load_dataset", {"csv_data": NESTED_CSV, "name": "nestds"}
                )
                dataset_id = re.search(r"`(nestds_[a-zA-Z0-9_]+)`", load.content[0].text).group(1)
                fit = await client.call_tool(
                    "fit_nested_workflow",
                    {
                        "dataset_id": dataset_id,
                        "formula": "y ~ x1",
                        "model_type": "linear_reg",
                        "engine": "sklearn",
                        "group_col": "group",
                        "min_group_size": 10,
                    },
                )
                model_id = next(
                    line.split("`")[1]
                    for line in fit.content[0].text.split("\n")
                    if "model_id" in line and "`" in line
                )
                return await client.call_tool(
                    "plot_grouped_forecast_summary", {"model_id": model_id}
                )

        result = _run(_scenario())
        _assert_image_plus_short_text(result)
        assert any("Nested fit" in b.text for b in result.content if hasattr(b, "text"))
