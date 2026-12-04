"""py_signals is a consumer-tier package.

py_mcp is the documented consumer: ``py_mcp/tools/signals.py`` imports
py_signals to expose the MCP signal tools. No other py_* package may import
it. The package list is discovered from the tree, so a new py_* package is
checked automatically. py_backtest and py_optimize are consumer-tier siblings
and are checked too.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

PACKAGES = sorted(
    p.name for p in ROOT.glob("py_*") if (p / "__init__.py").is_file() and p.name != "py_signals"
)

# Documented consumer. Keys are packages; values are repo-relative POSIX paths
# that may import py_signals. Any other file, including a new file in py_mcp,
# is still a violation.
ALLOWED_PY_SIGNALS_CONSUMERS = {
    "py_mcp": {"py_mcp/tools/signals.py"},
}


def py_signals_imports(source: str) -> list:
    """Names of py_signals imports in ``source``, including importlib string loads."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] == "py_signals"]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] == "py_signals":
                found.append(node.module)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = getattr(func, "attr", getattr(func, "id", ""))
            arg = node.args[0]
            if (
                name in {"import_module", "__import__"}
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.split(".")[0] == "py_signals"
            ):
                found.append(arg.value)
    return found


def test_package_discovery_is_not_empty():
    assert {"py_core", "py_workflows", "py_visualize", "py_mcp"} <= set(PACKAGES)


@pytest.mark.parametrize("layer", PACKAGES)
def test_no_package_imports_py_signals(layer):
    allowed = ALLOWED_PY_SIGNALS_CONSUMERS.get(layer, frozenset())
    offenders = []
    for path in (ROOT / layer).rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        hits = py_signals_imports(path.read_text(encoding="utf-8"))
        if hits and rel not in allowed:
            offenders += [f"{rel}: {n}" for n in hits]
    assert not offenders, f"{layer} imports {offenders}"


def test_allowed_py_signals_consumer_imports_are_real():
    """The allowlist names files that actually import py_signals."""
    assert ALLOWED_PY_SIGNALS_CONSUMERS == {"py_mcp": {"py_mcp/tools/signals.py"}}
    for layer, files in ALLOWED_PY_SIGNALS_CONSUMERS.items():
        for rel in files:
            assert rel.startswith(layer + "/")
            source = (ROOT / rel).read_text(encoding="utf-8")
            assert py_signals_imports(
                source
            ), f"{rel} is allowlisted but does not import py_signals"


@pytest.mark.parametrize(
    "source",
    [
        "import py_signals",
        "import py_signals.core",
        "from py_signals import align",
        "from py_signals.tidymodels import signal_ic",
        "def f():\n    from py_signals import align\n",
        "import importlib\nimportlib.import_module('py_signals.core')",
    ],
)
def test_scanner_detects_violations(source):
    assert py_signals_imports(source)


def test_scanner_ignores_unrelated_imports():
    assert not py_signals_imports("import py_signalsish\nfrom py_core import x\nimport os")
