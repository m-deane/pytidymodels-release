"""The [mcp] extra must resolve to a fastmcp that py_mcp can actually import.

py_mcp imports four fastmcp APIs:

    fastmcp.Context
    fastmcp.FastMCP
    fastmcp.prompts.prompt.Message          <- removed in fastmcp 4.0
    fastmcp.server.context.AcceptedElicitation

The extra declared ``fastmcp>=0.4.0`` with no upper bound, so a fresh
``pip install -e ".[mcp]"`` resolved to 4.0.5 and py_mcp/prompts/workflows.py
failed to import. Verified in a clean virtualenv per version: 2.12.0, 2.14.7,
3.0.0 and 3.4.7 import all four; 4.0.5 does not; 2.10.0 ships a broken
dependency set (imports pydantic_settings without declaring it).

``all`` also omitted tabulate entirely, so ``pip install -e ".[all]"`` got
fastmcp without it and DataFrame.to_markdown degraded to whitespace output --
silently, since py_mcp falls back rather than raising.
"""

from pathlib import Path

import pytest

# tomllib is stdlib on 3.11+. The 3.10 matrix jobs use tomli, declared on
# the [dev] extra, which exposes the same loads/load API.
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _extras():
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]["optional-dependencies"]


@pytest.mark.parametrize("extra", ["mcp", "all"])
def test_fastmcp_is_capped_below_4(extra):
    """An unbounded fastmcp pin resolves to a version py_mcp cannot import."""
    specs = [s for s in _extras()[extra] if s.startswith("fastmcp")]
    assert len(specs) == 1, f"expected exactly one fastmcp spec in [{extra}], got {specs}"
    assert "<4" in specs[0], (
        f"[{extra}] declares {specs[0]!r}; fastmcp 4.0 removed fastmcp.prompts.prompt, "
        "which py_mcp/prompts imports. Lift the cap only alongside that migration."
    )


@pytest.mark.parametrize("extra", ["mcp", "all"])
def test_tabulate_is_declared(extra):
    """Without tabulate, dataframe_to_markdown degrades to whitespace silently."""
    assert any(s.startswith("tabulate") for s in _extras()[extra]), (
        f"[{extra}] must declare tabulate; pandas.DataFrame.to_markdown needs it and "
        "py_mcp falls back to to_string() rather than raising when it is absent."
    )


def test_py_mcp_imports_are_the_ones_the_cap_protects():
    """If py_mcp stops importing fastmcp.prompts.prompt, revisit the cap."""
    sources = list((PROJECT_ROOT / "py_mcp").rglob("*.py"))
    assert sources, "py_mcp sources not found"
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in sources)
    assert "fastmcp.prompts.prompt" in text, (
        "py_mcp no longer imports fastmcp.prompts.prompt -- the <4 cap in the [mcp] "
        "and [all] extras may now be liftable; re-verify the other fastmcp imports first."
    )
