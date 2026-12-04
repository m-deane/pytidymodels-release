"""Prompts and resources that guide agents: registered, readable, and truthful."""

import asyncio
import re

import pytest
from fastmcp import Client

from py_mcp.server import mcp

NEW_PROMPTS = {
    "split_planning",
    "causal_analysis",
    "hierarchical_forecast",
    "reproducible_experiment",
}
NEW_RESOURCES = {"guide://leakage", "guide://methods", "guide://coverage"}


def _run(coro):
    return asyncio.run(coro)


async def _inventory():
    async with Client(mcp) as client:
        tools = {t.name for t in await client.list_tools()}
        prompts = {p.name for p in await client.list_prompts()}
        resources = {str(r.uri) for r in await client.list_resources()}
        return tools, prompts, resources


@pytest.fixture(scope="module")
def inventory():
    return _run(_inventory())


def _tool_names_in(text, tools):
    """Backticked snake_case names that look like tool calls."""
    return {m for m in re.findall(r"`([a-z][a-z0-9_]*)`", text) if "_" in m} & tools


@pytest.mark.mcp
def test_new_prompts_and_resources_are_registered(inventory):
    tools, prompts, resources = inventory
    assert NEW_PROMPTS <= prompts
    assert NEW_RESOURCES <= resources


@pytest.mark.mcp
def test_every_tool_named_in_a_new_prompt_exists(inventory):
    tools, _, _ = inventory

    async def _texts():
        out = {}
        async with Client(mcp) as client:
            for name in NEW_PROMPTS | {"time_series_forecast"}:
                res = await client.get_prompt(name)
                out[name] = "\n".join(m.content.text for m in res.messages)
        return out

    texts = _run(_texts())
    known_non_tools = {
        "time_series_cv",
        "time_series_nested_cv",
        "time_series_global_cv",
        "purged_cv",
        "vfold_cv",
        "t-learner",
        "imbalanced_covariate",
        "poor_overlap",
        "group_col",
    }
    for name, text in texts.items():
        mentioned = set(re.findall(r"`([a-z][a-z0-9_]*)`", text))
        dangling = sorted(
            m for m in mentioned if "_" in m and m not in tools and m not in known_non_tools
        )
        assert dangling == [], (name, dangling)
    assert "plan_resamples" in texts["time_series_forecast"]
    assert "vfold_cv" in texts["time_series_forecast"]  # the leakage warning names the bad option
    assert "unconfoundedness" in texts["causal_analysis"].lower()


@pytest.mark.mcp
def test_prompt_arguments_are_honoured():
    async def _get():
        async with Client(mcp) as client:
            res = await client.get_prompt(
                "hierarchical_forecast",
                {"levels": "country,region,store", "horizon": "6", "date_column": "week"},
            )
            return res.messages[0].content.text

    text = _run(_get())
    assert "country > region > store" in text
    assert "['country', 'region', 'store']" in text
    assert "target_horizon=6" in text and "'week'" in text


@pytest.mark.mcp
def test_guide_resources_read_back_and_name_only_real_tools(inventory):
    tools, _, _ = inventory

    async def _read():
        out = {}
        async with Client(mcp) as client:
            for uri in NEW_RESOURCES:
                res = await client.read_resource(uri)
                out[uri] = res[0].text
        return out

    texts = _run(_read())
    assert "Leakage checklist" in texts["guide://leakage"]
    assert "reconcile_forecasts" in texts["guide://methods"]
    for uri, text in texts.items():
        mentioned = set(re.findall(r"`([a-z][a-z0-9_]*)`", text))
        non_tools = {
            "time_series_cv",
            "time_series_nested_cv",
            "time_series_global_cv",
            "purged_cv",
            "vfold_cv",
            "group_vfold_cv",
            "lag",
            "purge",
            "embargo",
            "group_by",
            "target_horizon",
            "aipw",
            "bottom_up",
            "top_down",
            "min_trace_ols",
            "min_trace_wls",
            "optimal",
            "error",
            "caveats",
            "bake",
            "mase",
            "group_columns",
        }
        dangling = sorted(
            m for m in mentioned if "_" in m and m not in tools and m not in non_tools
        )
        assert dangling == [], (uri, dangling)


@pytest.mark.mcp
def test_coverage_guide_lists_every_new_tool(inventory):
    tools, _, _ = inventory
    new_tools = {
        "plan_resamples",
        "get_engine_capabilities",
        "check_causal_assumptions",
        "estimate_treatment_effect",
        "snapshot_registered_dataset",
        "list_dataset_snapshots",
        "load_dataset_snapshot",
    }
    assert new_tools <= tools
    from py_mcp.resources.guide import COVERAGE_GUIDE, USAGE_GUIDE

    for t in new_tools - {
        "snapshot_registered_dataset",
        "list_dataset_snapshots",
        "load_dataset_snapshot",
    }:
        assert t in COVERAGE_GUIDE or t in USAGE_GUIDE, t
    assert "snapshot_registered_dataset" in COVERAGE_GUIDE
    assert "snapshot_registered_dataset" in USAGE_GUIDE
