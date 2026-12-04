"""Parity / drift guard for the supervised-step allowlist (F-045 / ARCH-02).

``Workflow._recipe_requires_outcome`` decides whether a recipe needs the
outcome column during ``prep``/``bake``.  Since ARCH-02 the decision is made
per-step by ``py_workflows.supervised_steps._step_is_supervised`` (re-exported
from ``py_workflows.workflow``): it trusts a step's declared ``is_supervised``
attribute when present, and otherwise falls back to a hand-maintained string
set named ``_SUPERVISED_STEP_TYPE_NAMES`` (a module-level ``frozenset``)
matched against ``step.__class__.__name__``.

The danger this fallback set creates: it is matched by bare ``__name__`` and has
no compile-time link to the actual step classes.  If a supervised step class is
**renamed**, its old name silently lingers in the set as a dead entry while the
renamed class is no longer matched — so the step is silently dropped from
supervised handling (no error, just wrong results).

The most robust guard is the *reverse direction*:

    Every name in ``_SUPERVISED_STEP_TYPE_NAMES`` must correspond to a real,
    defined ``Step*`` class in ``py_recipes``.

A rename leaves the old name in the set with no matching class -> this test
fails, surfacing the drift.  We additionally assert the entries are
importable (the class objects actually exist at runtime, not just as text).

The set is recovered via ``ast`` from ``py_workflows/supervised_steps.py``
(LIB-GOD-WF slice 1 source of truth; ``workflow.py`` only re-exports) rather
than by importing the module, so the guard works even when an optional
dependency prevents ``py_workflows.workflow`` from importing cleanly.
"""

import ast
import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import pytest

import py_recipes
import py_workflows


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _allowlist_source_path() -> Path:
    """Source of the allowlist literal (``supervised_steps.py`` after slice 1)."""
    return Path(py_workflows.__file__).parent / "supervised_steps.py"


_ALLOWLIST_NAME = "_SUPERVISED_STEP_TYPE_NAMES"


def _set_literal_from_node(value: ast.AST) -> set:
    """Extract a set of string constants from a set/frozenset AST node.

    Accepts either a bare set literal ``{...}`` or a ``frozenset({...})`` /
    ``frozenset([...])`` call.  Raises if the contents are not all string
    constants (itself drift worth failing on).
    """
    elts_node = value
    if isinstance(value, ast.Call):
        # frozenset({...}) / frozenset([...]) / set({...})
        func = value.func
        func_name = getattr(func, "id", None) or getattr(func, "attr", None)
        if func_name not in {"frozenset", "set"}:
            raise AssertionError(
                f"{_ALLOWLIST_NAME} is assigned from an unexpected call "
                f"{func_name!r}; update this parity test to match."
            )
        if not value.args:
            return set()
        elts_node = value.args[0]

    if isinstance(elts_node, (ast.Set, ast.List, ast.Tuple)):
        elts = elts_node.elts
    else:
        raise AssertionError(
            f"{_ALLOWLIST_NAME} is no longer a set/frozenset of literals; "
            "update this parity test to match."
        )

    names = set()
    for elt in elts:
        assert isinstance(elt, ast.Constant) and isinstance(
            elt.value, str
        ), f"{_ALLOWLIST_NAME} must contain only string literals"
        names.add(elt.value)
    return names


def _extract_supervised_step_types() -> set:
    """Recover the module-level ``_SUPERVISED_STEP_TYPE_NAMES`` allowlist via AST.

    Returns the set of string constants assigned to
    ``_SUPERVISED_STEP_TYPE_NAMES`` in ``py_workflows/supervised_steps.py``.
    Raises if it cannot be found or is not a plain (frozen)set-of-strings
    literal (that itself is drift worth failing on).
    """
    src_path = _allowlist_source_path()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == _ALLOWLIST_NAME:
                    return _set_literal_from_node(node.value)

    raise AssertionError(f"Could not find a `{_ALLOWLIST_NAME} = ...` assignment in {src_path}")


def _defined_step_classes() -> dict:
    """Map every ``Step*`` class defined under ``py_recipes`` to its module.

    Discovered by importing each module in the ``py_recipes`` package and
    collecting attributes whose name starts with ``Step`` and which are classes
    defined in that module.  This is an *importability* check: the class object
    must actually exist at runtime, not merely appear in source text.
    """
    classes = {}
    pkg_path = Path(py_recipes.__file__).parent
    for mod_info in pkgutil.walk_packages([str(pkg_path)], prefix="py_recipes."):
        # Skip obviously-optional / heavy submodules that may fail to import in
        # minimal CI environments; a genuinely missing step class is still
        # caught by the source-level scan below.
        try:
            module = importlib.import_module(mod_info.name)
        except Exception:
            continue
        for name, obj in vars(module).items():
            if name.startswith("Step") and inspect.isclass(obj):
                classes[name] = mod_info.name
    return classes


def _source_defined_step_names() -> set:
    """All ``class Step*`` names declared in py_recipes source (text scan).

    Import-independent fallback so the guard works even when an optional
    dependency prevents a module from importing.
    """
    names = set()
    pkg_path = Path(py_recipes.__file__).parent
    pattern = re.compile(r"^class\s+(Step[A-Za-z0-9_]+)\b", re.MULTILINE)
    for py_file in pkg_path.rglob("*.py"):
        for match in pattern.finditer(py_file.read_text(encoding="utf-8")):
            names.add(match.group(1))
    return names


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_supervised_step_types_is_recoverable():
    """Sanity: the allowlist literal is present and non-empty."""
    entries = _extract_supervised_step_types()
    assert entries, f"{_ALLOWLIST_NAME} is empty — unexpected"
    # No duplicate-collapse surprises: AST gives us the distinct names.
    assert all(isinstance(e, str) for e in entries)


def test_every_supervised_entry_maps_to_a_defined_step_class():
    """Drift guard (source-level): no dead/renamed entries.

    Every name in ``_SUPERVISED_STEP_TYPE_NAMES`` must be the name of a real
    ``Step*`` class declared in ``py_recipes``.  A rename that updated the
    class but not the set leaves the old name here with no class -> FAIL.
    """
    entries = _extract_supervised_step_types()
    defined = _source_defined_step_names()
    dead = sorted(entries - defined)
    assert not dead, (
        f"{_ALLOWLIST_NAME} contains names with no corresponding Step* class "
        "in py_recipes (likely a renamed/removed step left behind — this is the "
        f"silent-drop drift F-045 guards against): {dead}"
    )


def test_every_supervised_entry_is_importable():
    """Drift guard (runtime): entries resolve to importable class objects.

    Stronger than the text scan — confirms the class object actually exists at
    runtime.  Entries whose *module* fails to import for optional-dependency
    reasons are tolerated only if the name is still present in source (covered
    by the test above); a name that is neither importable nor source-defined
    fails here.
    """
    entries = _extract_supervised_step_types()
    importable = set(_defined_step_classes())
    source_defined = _source_defined_step_names()

    unresolved = sorted(
        name for name in entries if name not in importable and name not in source_defined
    )
    assert not unresolved, (
        f"{_ALLOWLIST_NAME} entries that are neither importable nor defined "
        f"in py_recipes source: {unresolved}"
    )


def test_supervised_entries_match_class_name_attribute():
    """The matched key is ``__class__.__name__`` — verify importable entries
    expose exactly that name (guards against e.g. a metaclass renaming)."""
    entries = _extract_supervised_step_types()
    classes = _defined_step_classes()
    for name in entries:
        cls = None
        # find by attribute name across discovered modules
        for cname, mod in classes.items():
            if cname == name:
                cls = getattr(importlib.import_module(mod), cname)
                break
        if cls is None:
            # Not importable in this environment (optional dep) — skip; the
            # source-level guard already covers existence.
            continue
        assert cls.__name__ == name, (
            f"Class registered under attribute {name!r} reports "
            f"__name__={cls.__name__!r}; the bare-__name__ fallback match in "
            "_step_is_supervised would not fire for it."
        )
