"""Every name ``py_signals`` and ``py_signals.tidymodels`` export is named in a
chapter, and every exported function is called in a chapter's python example."""

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"
MODULES = ("py_signals/__init__.py", "py_signals/tidymodels.py")
PYTHON_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.S)


def _exported(rel):
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return [elt.value for elt in node.value.elts]
    raise AssertionError(f"{rel} defines no literal __all__")


def _names():
    return sorted({n for rel in MODULES for n in _exported(rel) if not n.startswith("_")})


def test_every_exported_signals_name_is_named_in_a_chapter():
    text = "\n".join(p.read_text(encoding="utf-8") for p in CHAPTERS.glob("*.md"))
    untaught = [n for n in _names() if not re.search(rf"\b{re.escape(n)}\b", text)]
    assert not untaught, f"exported by py_signals but named in no chapter: {untaught}"


def test_every_exported_signals_function_is_called_in_a_chapter_example():
    code = "\n".join(
        block
        for path in CHAPTERS.glob("*.md")
        for block in PYTHON_BLOCK_RE.findall(path.read_text(encoding="utf-8"))
    )
    functions = [n for n in _names() if n == n.lower()]
    uncalled = [n for n in functions if not re.search(rf"\b{re.escape(n)}\(", code)]
    assert not uncalled, f"py_signals functions no chapter example calls: {uncalled}"
