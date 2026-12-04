"""Chapters 37, 44 and 48 teach the live MCP server and py_skills_ai."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "textbook" / "textbook" / "chapters"
SITE = ROOT / "textbook-site" / "docs" / "chapters"


def _tool_count():
    total = 0
    for path in (ROOT / "py_mcp" / "tools").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                total += sum("mcp.tool" in ast.unparse(item) for item in node.decorator_list)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Call)
                and ast.unparse(node.func.func) == "mcp.tool"
            ):
                total += 1
    return total


def _module_count():
    text = (ROOT / "py_mcp" / "server.py").read_text(encoding="utf-8")
    block = text.split("_TOOL_MODULES = [", 1)[1].split("]", 1)[0]
    return block.count('"py_mcp.tools.')


def test_chapters_match_the_site_and_name_the_live_server():
    tools = _tool_count()
    modules = _module_count()
    for name in (
        "37-submodule-deep-dives.md",
        "44-mcp-for-modelers.md",
        "48-agentic-workflows.md",
    ):
        assert (CANON / name).read_bytes() == (SITE / name).read_bytes()
    chapter_44 = (CANON / "44-mcp-for-modelers.md").read_text(encoding="utf-8")
    chapter_48 = (CANON / "48-agentic-workflows.md").read_text(encoding="utf-8")
    chapter_37 = (CANON / "37-submodule-deep-dives.md").read_text(encoding="utf-8")
    assert f"{tools} tools" in chapter_44
    assert f"{modules} modules" in chapter_44
    assert f"{tools} tools" in chapter_48
    assert f"{modules} modules" in chapter_48
    for phrase in (
        "list_optimize_engines",
        "run_signal_workflow",
        "ui://py-tidymodels",
        "py_skills_ai",
    ):
        assert phrase in chapter_44
    assert "## py_skills_ai" in chapter_37
    assert "All 20 `py_*` packages" not in chapter_37
    assert "py_skills_ai" in chapter_48
    assert "no scheduler" in chapter_48
    chapter_90 = (CANON / "90-pytidymodels-skills-standalone.md").read_text(encoding="utf-8")
    assert "m-deane/pytidymodels-skills-standalone" in chapter_90
    assert "4c363bf" in chapter_90
