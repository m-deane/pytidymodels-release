"""
F-26 tool annotations and F-13 tool-count drift guard, checked through a real
in-memory ``fastmcp.Client`` (what an MCP host actually sees).
"""

import ast
import asyncio
import glob
import os
import re

import pytest
from fastmcp import Client

from py_mcp.server import mcp

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
MCP_RST = os.path.join(REPO_ROOT, "docs", "api", "mcp.rst")


def _list_tools():
    async def _go():
        async with Client(mcp) as client:
            return await client.list_tools()

    return asyncio.run(_go())


@pytest.fixture(scope="module")
def tools():
    return {t.name: t for t in _list_tools()}


# ---------------------------------------------------------------------------
# F-26: annotations
# ---------------------------------------------------------------------------

READ_ONLY_SAMPLE = [
    "list_models",
    "get_model_info",
    "list_engines",
    "list_metrics",
    "list_registered_datasets",
    "explore_dataset",
    "inspect_workflow",
    "rank_workflowset",
    "get_plot",
    "tune_hyperparameters",  # computes, but changes no server or disk state
]

MUTATING_SAMPLE = [
    "load_dataset",
    "transform_dataset",
    "build_and_fit_workflow",
    "create_workflow",
    "add_formula",
    "fit_workflowset",
    "prep_recipe",
    "log_workflow_to_mlflow",
    "run_formula_search",
    "cancel_formula_search",
]


@pytest.mark.mcp
class TestToolAnnotations:
    def test_list_models_is_read_only_through_real_client(self, tools):
        """Roadmap acceptance: a real client sees readOnlyHint: true on list_models."""
        ann = tools["list_models"].annotations
        assert ann is not None
        dumped = ann.model_dump(by_alias=True, exclude_none=True)
        assert dumped["readOnlyHint"] is True
        assert dumped["idempotentHint"] is True
        assert dumped["openWorldHint"] is False

    @pytest.mark.parametrize("name", READ_ONLY_SAMPLE)
    def test_read_only_sample(self, tools, name):
        ann = tools[name].annotations
        assert ann is not None, name
        assert ann.readOnlyHint is True, name
        assert ann.openWorldHint is False, name
        # destructiveHint is meaningless when readOnlyHint is true; we leave it unset.
        assert ann.destructiveHint is None, name

    @pytest.mark.parametrize("name", MUTATING_SAMPLE)
    def test_mutating_sample(self, tools, name):
        ann = tools[name].annotations
        assert ann is not None, name
        assert ann.readOnlyHint is False, name
        assert ann.destructiveHint is not None, name

    def test_overwriting_tools_are_destructive(self, tools):
        # fit_workflowset replaces the stored results of an existing workflow set.
        assert tools["fit_workflowset"].annotations.destructiveHint is True
        # create_workflow only adds a new entry.
        assert tools["create_workflow"].annotations.destructiveHint is False

    def test_mlflow_logging_is_open_world(self, tools):
        assert tools["log_workflow_to_mlflow"].annotations.openWorldHint is True

    def test_every_registered_tool_is_classified(self, tools):
        """A new tool must be added to the annotation table, not silently unannotated."""
        from py_mcp.annotations import MUTATING_TOOLS, READ_ONLY_TOOLS

        classified = set(READ_ONLY_TOOLS) | set(MUTATING_TOOLS)
        assert not (set(READ_ONLY_TOOLS) & set(MUTATING_TOOLS))
        assert set(tools) == classified
        assert all(t.annotations is not None for t in tools.values())

    def test_read_only_tools_have_a_title(self, tools):
        assert tools["list_models"].annotations.title


# ---------------------------------------------------------------------------
# F-13: tool count cannot drift
# ---------------------------------------------------------------------------


def _decorator_count() -> int:
    """Count tool registrations: ``@mcp.tool`` decorators and ``mcp.tool()(fn)`` calls.

    Docstrings and comments are not counted (AST walk). ``optimize.py`` registers
    ``optimize_inputs`` through the call form so it can wrap the handler first.
    """
    n = 0
    for path in glob.glob(os.path.join(REPO_ROOT, "py_mcp", "tools", "*.py")):
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n += sum("mcp.tool" in ast.unparse(d) for d in node.decorator_list)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Call)
                and ast.unparse(node.func.func) == "mcp.tool"
            ):
                n += 1
    return n


def _documented_counts():
    text = open(MCP_RST, encoding="utf-8").read()
    m = re.search(r"\*\*(\d+) MCP Tools across (\d+) Modules:\*\*", text)
    assert m, "docs/api/mcp.rst lost its '**N MCP Tools across M Modules:**' line"
    intro = re.search(r"through (\d+) MCP tools", text)
    return int(m.group(1)), int(m.group(2)), int(intro.group(1)) if intro else None


# docs/api/mcp.rst is outside this workstream. These names are registered
# here and not yet written into that page. The gap must stay exactly this set.
DOCS_LAG_TOOLS = frozenset({"explain_partial_effects", "list_skills"})


@pytest.mark.mcp
class TestToolCountDrift:
    def test_live_count_matches_docs(self, tools):
        n_tools, _, n_intro = _documented_counts()
        lag = len(tools) - n_tools
        assert lag == len(DOCS_LAG_TOOLS), (
            f"in-memory client lists {len(tools)} tools, docs/api/mcp.rst says {n_tools}, "
            f"expected lag {sorted(DOCS_LAG_TOOLS)}"
        )
        assert DOCS_LAG_TOOLS <= set(tools)
        if n_intro is not None:
            assert len(tools) - n_intro == len(DOCS_LAG_TOOLS)

    def test_testing_md_matches_live_counts(self, tools):
        text = open(os.path.join(REPO_ROOT, "py_mcp", "TESTING.md"), encoding="utf-8").read()
        assert f"Verify all {len(tools)} tools" in text
        assert "Verify 12 catalog resources" in text
        assert "Verify 10 workflow prompts" in text

    def test_live_count_matches_decorators(self, tools):
        """A tool module that silently fails to import would make these differ."""
        assert len(tools) == _decorator_count()

    def test_module_count_matches_docs(self):
        from py_mcp.server import _TOOL_MODULES

        _, n_modules, _ = _documented_counts()
        assert len(_TOOL_MODULES) == n_modules
