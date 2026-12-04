"""Check chapter code against live library signatures.

Every ```python block in textbook/textbook/chapters/*.md is parsed with ``ast``. Two kinds
of call are bound against the live signature (``inspect.signature(...).bind``):

* ``<expr>.step_*(...)`` against ``py_recipes.Recipe.<method>``;
* calls to bare names imported from a ``py_*`` module in the same chapter
  (``from py_x import f`` ... ``f(...)``).

Skipped by design:

* calls inside a ``try`` block (deliberate error demos);
* calls using ``*args`` / ``**kwargs`` (arity unknowable statically);
* calls whose callee cannot be resolved (not imported from ``py_*``, import failure,
  non-callable, or no introspectable signature);
* blocks that do not parse (notebook magics, elided snippets).

Blind spots (a pass is NOT proof the call is right):

* a callee that itself swallows ``**kwargs`` (for example ``mase``) accepts any keyword,
  so a misspelt or invalid keyword is not caught;
* attribute calls on objects (``spec.set_engine(...)``, ``wf.fit(...)``) other than
  ``step_*`` are not resolved, because the receiver type is unknown statically;
* values are never checked, only names and arity.
"""

import ast
import importlib
import inspect
import re
from pathlib import Path

import pytest

CHAPTERS_DIR = Path(__file__).resolve().parents[2] / "textbook" / "textbook" / "chapters"
CHAPTERS = sorted(CHAPTERS_DIR.glob("*.md"))
FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)


def _blocks(text):
    for m in FENCE.finditer(text):
        yield text[: m.start()].count("\n") + 2, m.group(1)


def _bind(fn, n_args, kws, skip_self):
    """Return True/None (ok or unresolvable) or the TypeError message."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    dummy = [object()] if skip_self else []
    try:
        sig.bind(*dummy, *[object()] * n_args, **{k: object() for k in kws})
        return True
    except TypeError as e:
        return str(e)


def check_markdown(text, label="<snippet>"):
    """Return (n_checked, [problem strings]) for one chapter's markdown text."""
    from py_recipes import Recipe

    imported, parsed = {}, []
    for line0, src in _blocks(text):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        parsed.append((line0, tree))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("py_"):
                try:
                    mod = importlib.import_module(n.module)
                except Exception:
                    continue
                for a in n.names:
                    try:
                        obj = getattr(mod, a.name, None)
                    except Exception:
                        obj = None
                    if callable(obj):
                        imported[a.asname or a.name] = obj
    checked, problems = 0, []
    for line0, tree in parsed:
        in_try = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Try) for c in ast.walk(n)}
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call) or id(n) in in_try:
                continue
            if any(isinstance(a, ast.Starred) for a in n.args) or any(
                k.arg is None for k in n.keywords
            ):
                continue
            kws = [k.arg for k in n.keywords]
            f, where = n.func, f"{label}:{line0 + n.lineno - 1}"
            if isinstance(f, ast.Attribute) and f.attr.startswith("step_"):
                checked += 1
                fn = getattr(Recipe, f.attr, None)
                if fn is None:
                    problems.append(f"{where}: no such Recipe method {f.attr}")
                    continue
                r = _bind(fn, len(n.args), kws, True)
                if r not in (True, None):
                    problems.append(f"{where}: {f.attr}: {r}")
            elif isinstance(f, ast.Name) and f.id in imported:
                checked += 1
                r = _bind(imported[f.id], len(n.args), kws, False)
                if r not in (True, None):
                    problems.append(f"{where}: {f.id}: {r}")
    return checked, problems


def test_checker_flags_a_wrong_call():
    """Known-answer meta-test: the checker must be able to fail."""
    bad = (
        "```python\n"
        "from py_parsnip import arima_reg\n"
        "spec = arima_reg(order=(1, 1, 1))\n"
        "```\n"
    )
    checked, problems = check_markdown(bad)
    assert checked == 1 and len(problems) == 1 and "arima_reg" in problems[0]

    good = "```python\nfrom py_parsnip import arima_reg\nspec = arima_reg(non_seasonal_ar=1)\n```\n"
    assert check_markdown(good) == (1, [])

    in_try = (
        "```python\nfrom py_parsnip import arima_reg\n"
        "try:\n    arima_reg(order=(1, 1, 1))\nexcept TypeError:\n    pass\n```\n"
    )
    assert check_markdown(in_try) == (0, [])

    bad_step = "```python\nrec = recipe.step_lag(['x'], not_a_param=1)\n```\n"
    assert len(check_markdown(bad_step)[1]) == 1


def test_chapters_discovered():
    assert len(CHAPTERS) >= 40


@pytest.mark.parametrize("path", CHAPTERS, ids=[p.name for p in CHAPTERS])
def test_chapter_calls_match_live_signatures(path):
    text = path.read_text(encoding="utf-8")
    _, problems = check_markdown(text, path.name)
    assert not problems, "\n".join(problems)
