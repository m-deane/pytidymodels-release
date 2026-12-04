"""
Regression tests: py_mcp's stateful tools against a REAL fastmcp.Client.

The bug (verification pass, 2026-08-10): py_mcp's tool handlers read
``ctx.app_state``, an attribute that does not exist on the installed
fastmcp's actual ``Context`` class -- server-lifespan-scoped shared state
(the dataset/model/results registries) is reached through
``ctx.lifespan_context`` instead (see ``fastmcp.server.context.Context.
lifespan_context``). Calling a stateful tool such as ``load_dataset``
through a real ``fastmcp.Client(mcp)`` in-memory protocol client raised
``fastmcp.exceptions.ToolError`` wrapping ``AttributeError: 'Context'
object has no attribute 'app_state'``.

Every other test in this package built its mock ``Context`` with a bare
``MagicMock()`` plus ``ctx.app_state = AppState(...)``. A bare MagicMock
auto-vivifies ANY attribute access -- including a stale ``ctx.app_state``
reference -- into a fresh child mock, so the mock-based suite could not
catch this: it never round-trips a tool call through fastmcp's actual
protocol/dispatch layer, which is what constructs the real ``Context`` and
is the only place the missing attribute actually bites.

These tests drive ``py_mcp.server.mcp`` through ``fastmcp.Client``'s
in-memory transport -- the same client class a real MCP host uses -- so
they exercise the framework-constructed ``Context``, not a hand-rolled
mock, and would fail (via a raised ``ToolError``) against the pre-fix code.
"""

import asyncio
import re

import pytest
from fastmcp import Client

from py_mcp.server import mcp

CSV_DATA = (
    "date,sales,price\n"
    "2024-01-01,100,9.99\n"
    "2024-01-02,120,9.99\n"
    "2024-01-03,90,10.99\n"
    "2024-01-04,150,8.99\n"
    "2024-01-05,110,9.99\n"
    "2024-01-06,130,9.49\n"
    "2024-01-07,95,10.99\n"
    "2024-01-08,140,8.99\n"
)


def _run(coro):
    return asyncio.run(coro)


def _extract_dataset_id(load_dataset_text: str, name: str) -> str:
    match = re.search(rf"`({re.escape(name)}_[a-zA-Z0-9_]+)`", load_dataset_text)
    assert match, f"could not find dataset_id in load_dataset output: {load_dataset_text}"
    return match.group(1)


@pytest.mark.mcp
class TestRealClientStatefulTools:
    """Exercise stateful py_mcp tools through a real fastmcp.Client."""

    def test_load_dataset_via_real_client_does_not_crash(self):
        """A stateful tool call must succeed through the real protocol client.

        Pre-fix, this call raised fastmcp.exceptions.ToolError wrapping
        "'Context' object has no attribute 'app_state'" the instant
        load_dataset touched ctx.app_state.datasets.
        """

        async def _scenario():
            async with Client(mcp) as client:
                result = await client.call_tool(
                    "load_dataset",
                    {"csv_data": CSV_DATA, "name": "real_client_smoke"},
                )
                return result.content[0].text

        text = _run(_scenario())
        assert "Dataset loaded" in text
        assert "real_client_smoke" in text

    def test_load_dataset_then_dependent_tool_share_session_state(self):
        """A second stateful tool call in the SAME client session must see
        the dataset registered by the first tool call.

        This is the exact chain named in the bug report: load_dataset then
        a tool that depends on it (list_registered_datasets /
        explore_dataset). It only passes if ctx.lifespan_context resolves
        to the SAME AppState -- and therefore the same DatasetRegistry --
        across both calls within one fastmcp.Client session, matching what
        ctx.app_state was originally meant to provide.
        """

        async def _scenario():
            async with Client(mcp) as client:
                load_result = await client.call_tool(
                    "load_dataset",
                    {"csv_data": CSV_DATA, "name": "chained_smoke"},
                )
                dataset_id = _extract_dataset_id(load_result.content[0].text, "chained_smoke")

                list_result = await client.call_tool("list_registered_datasets", {})
                explore_result = await client.call_tool(
                    "explore_dataset", {"dataset_id": dataset_id}
                )
                return (
                    dataset_id,
                    list_result.content[0].text,
                    explore_result.content[0].text,
                )

        dataset_id, list_text, explore_text = _run(_scenario())

        assert dataset_id in list_text
        assert "chained_smoke" in list_text

        assert f"`{dataset_id}`" in explore_text
        assert "Shape" in explore_text
        assert "8 rows" in explore_text and "3 columns" in explore_text

    def test_build_and_fit_workflow_via_real_client_reads_registered_dataset(self):
        """A modeling tool (also stateful: reads datasets, writes models)
        must see a dataset loaded earlier in the same real-client session."""

        csv_data = "y,x1,x2\n" + "\n".join(
            f"{3 * i + 2 * (i % 5) + 1},{i},{i % 5}" for i in range(1, 41)
        )

        async def _scenario():
            async with Client(mcp) as client:
                load_result = await client.call_tool(
                    "load_dataset",
                    {"csv_data": csv_data, "name": "fit_smoke"},
                )
                dataset_id = _extract_dataset_id(load_result.content[0].text, "fit_smoke")

                fit_result = await client.call_tool(
                    "build_and_fit_workflow",
                    {
                        "dataset_id": dataset_id,
                        "formula": "y ~ x1 + x2",
                        "model_type": "linear_reg",
                        "engine": "sklearn",
                        "test_prop": 0.2,
                    },
                )
                return fit_result.content[0].text

        text = _run(_scenario())
        assert "model_id" in text.lower()
