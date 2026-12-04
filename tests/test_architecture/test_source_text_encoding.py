"""Windows locale encoding must not be used to read repository text.

``Path.read_text()`` and ``open()`` with no ``encoding`` use the locale
encoding. On Windows that is cp1252 (Python 3.9, 3.10, and 3.12). Repository
sources are UTF-8, and several of them contain bytes cp1252 cannot decode
(the first failure on the Windows matrix was ``models.py`` byte 0x8F, the
UTF-8 variation selector in an emoji). The Tests workflow runs ``pytest -x``,
so the first such read aborts the job.

Every text read in the suite that job executes must pass ``encoding``.
``tests/test_hardhat/test_lineage.py`` is the exception: it reads a JSON
sidecar that ``py_hardhat.lineage`` writes with ``open(..., "w")`` and no
encoding, so the test stays on that same locale round-trip.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests"

# Directories the Windows matrix job does not collect
# (.github/workflows/test.yml ``pytest tests/ --ignore=...``).
_IGNORED = (
    "tests/test_mlflow/",
    "tests/test_bayes/",
    "tests/test_mcp/",
    "tests/test_interpret/",
    "tests/test_notebooks/",
)

# Reads a file written by library code that itself uses the locale encoding.
_LOCALE_OPEN_ALLOWLIST = {
    "tests/test_hardhat/test_lineage.py",
}


def _rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def _suite_sources() -> list[Path]:
    sources = []
    for path in TESTS.rglob("*.py"):
        rel = _rel(path)
        if any(rel.startswith(prefix) for prefix in _IGNORED):
            continue
        sources.append(path)
    return sources


def _open_mode(node: ast.Call) -> str:
    mode = "r"
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        if isinstance(node.args[1].value, str):
            mode = node.args[1].value
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            if isinstance(kw.value.value, str):
                mode = kw.value.value
    return mode


def _is_text_read_mode(mode: str) -> bool:
    if "b" in mode:
        return False
    return "r" in mode or "+" in mode


def _missing_encoding(path: Path) -> list[str]:
    rel = _rel(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "read_text":
            has_encoding = any(kw.arg == "encoding" for kw in node.keywords) or bool(node.args)
            if not has_encoding:
                missing.append(f"{rel}:{node.lineno}: Path.read_text() without encoding")
            continue
        if isinstance(func, ast.Name) and func.id == "open":
            if rel in _LOCALE_OPEN_ALLOWLIST:
                continue
            if any(kw.arg == "encoding" for kw in node.keywords):
                continue
            if not _is_text_read_mode(_open_mode(node)):
                continue
            missing.append(f"{rel}:{node.lineno}: open() text read without encoding")
    return missing


def test_windows_suite_text_reads_declare_encoding():
    missing = []
    for path in _suite_sources():
        missing.extend(_missing_encoding(path))
    assert not missing, (
        "Bare text reads use cp1252 on Windows and abort the matrix under pytest -x "
        "when the file contains a non-cp1252 UTF-8 byte. Pass encoding='utf-8':\n"
        + "\n".join(missing)
    )
