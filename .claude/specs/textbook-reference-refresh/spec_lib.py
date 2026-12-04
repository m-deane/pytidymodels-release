"""Shared paths for the textbook reference-refresh inventory and acceptance checks."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEXTBOOK = ROOT / "textbook" / "textbook"
SITE = ROOT / "textbook-site" / "docs"
NAV = ROOT / "textbook" / "mkdocs.yml"

PACKAGES = (
    "py_backtest",
    "py_bayes",
    "py_causal",
    "py_core",
    "py_hardhat",
    "py_interpret",
    "py_mcp",
    "py_mlflow",
    "py_optimize",
    "py_parsnip",
    "py_recipes",
    "py_reconcile",
    "py_rsample",
    "py_sensitivity",
    "py_signals",
    "py_skills_ai",
    "py_stacks",
    "py_story",
    "py_tune",
    "py_visualize",
    "py_workflows",
    "py_workflowsets",
    "py_yardstick",
)

# Existing sphinx/api stem for each package. None means the page is absent.
API_PAGE = {
    "py_backtest": "sphinx/api/backtest.md",
    "py_bayes": "sphinx/api/bayes.md",
    "py_causal": "sphinx/api/causal.md",
    "py_core": "sphinx/api/core.md",
    "py_hardhat": "sphinx/api/hardhat.md",
    "py_interpret": "sphinx/api/interpret.md",
    "py_mcp": "sphinx/api/mcp.md",
    "py_mlflow": "sphinx/api/mlflow.md",
    "py_optimize": "sphinx/api/optimize.md",
    "py_parsnip": "sphinx/api/parsnip.md",
    "py_recipes": "sphinx/api/recipes.md",
    "py_reconcile": "sphinx/api/reconcile.md",
    "py_rsample": "sphinx/api/rsample.md",
    "py_sensitivity": "sphinx/api/sensitivity.md",
    "py_signals": "sphinx/api/tidysignals.md",
    "py_skills_ai": "sphinx/api/skills_ai.md",
    "py_stacks": "sphinx/api/stacks.md",
    "py_story": "sphinx/api/story.md",
    "py_tune": "sphinx/api/tune.md",
    "py_visualize": "sphinx/api/visualize.md",
    "py_workflows": "sphinx/api/workflows.md",
    "py_workflowsets": "sphinx/api/workflowsets.md",
    "py_yardstick": "sphinx/api/yardstick.md",
}

SECTION_ORDER = (
    "Quickstart Guides",
    "API Reference",
    "User Guide",
    "Model Reference",
    "Examples",
    "Submodule Deep Dives",
)

SECTION_OWNER = {
    "Quickstart Guides": "A",
    "Examples": "A",
    "API Reference": "B",
    "Model Reference": "B",
    "User Guide": "C",
    "Submodule Deep Dives": "C",
}

FENCE = re.compile(r"^```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
PYTHON_LANGS = {"python", "python3", "py"}


def section_files() -> dict[str, list[Path]]:
    """Return the markdown files that belong to each reference section."""
    quick = sorted((TEXTBOOK / "quickstart").glob("*.md"))
    api = sorted((TEXTBOOK / "sphinx" / "api").glob("*.md"))
    complete = TEXTBOOK / "sphinx" / "complete_api_reference.md"
    if complete.is_file():
        api.append(complete)
    return {
        "Quickstart Guides": quick,
        "API Reference": api,
        "User Guide": sorted((TEXTBOOK / "sphinx" / "user_guide").glob("*.md")),
        "Model Reference": sorted((TEXTBOOK / "sphinx" / "models").glob("*.md")),
        "Examples": sorted((TEXTBOOK / "sphinx" / "examples").glob("*.md")),
        "Submodule Deep Dives": [TEXTBOOK / "chapters" / "37-submodule-deep-dives.md"],
    }


def rel_textbook(path: Path) -> str:
    return path.relative_to(TEXTBOOK).as_posix()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def name_pattern(name: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])")


def mcp_tool_count() -> int:
    """Count functions decorated with @mcp.tool in py_mcp/tools."""
    total = 0
    tools = ROOT / "py_mcp" / "tools"
    for path in sorted(tools.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                func = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(func, ast.Attribute) and func.attr == "tool":
                    total += 1
                elif isinstance(func, ast.Name) and func.id == "tool":
                    total += 1
    return total


def site_copy(rel: str) -> Path:
    return SITE / rel


def site_mismatches(paths: list[Path]) -> list[str]:
    """Return textbook-relative paths whose site copy is missing or different."""
    bad = []
    for path in paths:
        rel = rel_textbook(path)
        copy = site_copy(rel)
        if not copy.is_file() or copy.read_bytes() != path.read_bytes():
            bad.append(rel)
    return bad


def heading_slice(text: str, heading: str) -> str:
    """Return the body of an H2 section, up to the next H2."""
    marker = f"## {heading}"
    start = text.find(marker)
    if start < 0:
        return ""
    rest = text[start + len(marker) :]
    nxt = re.search(r"\n## ", rest)
    return rest[: nxt.start()] if nxt else rest
