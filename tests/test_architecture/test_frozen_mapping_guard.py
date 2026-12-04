"""
Frozen-mapping guard (roadmap R-i, systemic).

``ModelSpec.__post_init__`` deep-freezes ``self.args`` with
``_deep_freeze_dict(..., lists_to_tuples=False)``, recursively converting every
nested ``dict`` into a ``types.MappingProxyType``. A ``MappingProxyType`` is
**not** a ``dict`` instance, so any consumer that reads a value back out of
``spec.args`` and tests it with ``isinstance(x, dict)`` / ``type(x) == dict``
silently takes the wrong branch.

This is a *recurring* bug class, not a one-off — the project's own MEMORY.md
records it ("After freezing with MappingProxyType, ``isinstance(x, dict)``
fails. Use ``collections.abc.Mapping`` instead"), and the 2026-06-02 ultra-review
re-found it as TH-01 (per-coefficient priors regressed in all three PyMC engines
because ``_parse_priors`` did ``isinstance(prior_coefs_spec, dict)`` on a value
pulled from the now-deep-frozen ``spec.args``).

Fixing the individual instances (R-a..R-h) leaves the *next* unswept file
exposed. This AST test is the systemic guard: it scans every ``py_*/`` module and
**fails** if any function tests a value reached from ``spec.args`` (or any
``*.args`` attribute, or a parameter literally named ``args``) with
``isinstance(x, dict)`` or ``type(x) == dict`` / ``type(x) is dict``. The correct
spelling is ``isinstance(x, collections.abc.Mapping)``.

Legitimate *freezing*/serialization checks — code that tests a still-mutable,
not-yet-frozen value before converting it (e.g. ``ModelSpec.__post_init__``
deciding whether to freeze ``self.args``, the unpickle path in ``__setstate__``,
and the ``_deep_freeze_value`` / Blueprint dual-path checks in
``py_hardhat.blueprint``) are explicitly allowlisted; see ``_ALLOWLIST`` below.
"""

import ast
import pathlib
import warnings

import pandas as pd
import pytest

# Repository root: tests/test_architecture/<this file> -> up 2 -> repo root.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------
# (relative_posix_path, function_name) pairs whose ``isinstance(.., dict)`` is a
# *legitimate freezing-path or Blueprint dual-path* check on a still-mutable
# value, NOT a misread of an already-frozen ``spec.args`` value.
#
# Each entry must be justified — when adding to this set, document WHY the check
# operates on a raw/unfrozen value (or a Blueprint field that is deliberately
# left as a plain dict on one branch). Do NOT add engine ``_parse_*`` helpers
# here: those read values back out of the frozen ``spec.args`` and must use
# ``collections.abc.Mapping``.
_ALLOWLIST = {
    # ModelSpec freezes `self.args` here: the `dict` check runs on the *raw*,
    # caller-supplied args BEFORE deep-freezing converts nested dicts to
    # MappingProxyType. Checking for `dict` is correct — only a plain dict needs
    # freezing.
    ("py_parsnip/spec.py", "__post_init__"),
    # Unpickle path: restores `args` from the pickled plain-dict state and
    # re-freezes it. The `dict` check is on the unfrozen pickled value.
    ("py_parsnip/spec.py", "__setstate__"),
    # Blueprint deep-freeze recursion: `_deep_freeze_value`/`_deep_freeze_dict`
    # are the freezers themselves; they MUST check the raw `dict` they are about
    # to convert.
    ("py_hardhat/blueprint.py", "_deep_freeze_value"),
    ("py_hardhat/blueprint.py", "_deep_freeze_dict"),
}


def _iter_package_py_files():
    """Yield every ``*.py`` file under the ``py_*/`` source packages."""
    for pkg_dir in sorted(_REPO_ROOT.glob("py_*")):
        if not pkg_dir.is_dir():
            continue
        for path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def _is_args_source_expr(node):
    """True if ``node`` reads a value out of an ``*.args`` mapping.

    Matches:
      - ``spec.args`` / ``fit.spec.args`` / ``self.spec.args`` (attribute chain
        ending in ``.args``)
      - ``<chain>.args.get(...)``   (Call on an ``.args`` attribute)
      - ``<chain>.args[...]``       (Subscript of an ``.args`` attribute)
    """
    # Bare `.args` attribute access (any base chain).
    if isinstance(node, ast.Attribute) and node.attr == "args":
        return True
    # `.args.get(...)` / `.args.pop(...)` etc.
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        base = node.func.value
        if isinstance(base, ast.Attribute) and base.attr == "args":
            return True
    # `.args[...]`
    if isinstance(node, ast.Subscript):
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "args":
            return True
    return False


def _collect_args_tainted_locals(fn):
    """Return the set of local names in ``fn`` reached from a ``spec.args`` source.

    Seeds with any parameter literally named ``args`` (the ``_parse_priors(self,
    args, ...)`` convention used across the PyMC engines), then runs an
    assignment fixpoint: a target becomes tainted if its RHS is an ``*.args``
    source, or references / indexes / calls a method on an already-tainted name.
    """
    tainted = set()
    param_names = {a.arg for a in fn.args.args}
    param_names.update(a.arg for a in getattr(fn.args, "posonlyargs", []))
    param_names.update(a.arg for a in getattr(fn.args, "kwonlyargs", []))
    if "args" in param_names:
        tainted.add("args")

    assigns = [n for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AnnAssign))]

    changed = True
    while changed:
        changed = False
        for assign in assigns:
            rhs = assign.value
            if rhs is None:  # bare annotation, no value
                continue
            is_source = False
            if _is_args_source_expr(rhs):
                is_source = True
            elif isinstance(rhs, ast.Name) and rhs.id in tainted:
                is_source = True
            elif isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Name):
                if rhs.value.id in tainted:
                    is_source = True
            elif isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute):
                base = rhs.func.value
                if isinstance(base, ast.Name) and base.id in tainted:
                    # e.g. `args.get("prior_coefs", ...)`
                    is_source = True

            if not is_source:
                continue

            targets = assign.targets if isinstance(assign, ast.Assign) else [assign.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id not in tainted:
                    tainted.add(tgt.id)
                    changed = True
    return tainted


def _checked_against_dict(call_or_compare):
    """If the node tests a value's type against ``dict``, return that value node.

    Handles both ``isinstance(x, dict)`` (incl. ``isinstance(x, (dict, ...))``)
    and ``type(x) == dict`` / ``type(x) is dict``. Returns ``None`` otherwise.
    """
    node = call_or_compare
    # isinstance(x, dict) / isinstance(x, (dict, ...))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
        and len(node.args) == 2
    ):
        second = node.args[1]
        type_names = []
        if isinstance(second, ast.Name):
            type_names = [second.id]
        elif isinstance(second, ast.Tuple):
            type_names = [e.id for e in second.elts if isinstance(e, ast.Name)]
        if "dict" in type_names:
            return node.args[0]
    # type(x) == dict / type(x) is dict
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        op = node.ops[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            left, right = node.left, node.comparators[0]
            type_call = None
            other = None
            for a, b in ((left, right), (right, left)):
                if (
                    isinstance(a, ast.Call)
                    and isinstance(a.func, ast.Name)
                    and a.func.id == "type"
                    and len(a.args) == 1
                ):
                    type_call, other = a, b
                    break
            if type_call is not None and isinstance(other, ast.Name) and other.id == "dict":
                return type_call.args[0]
    return None


def _scan_module(path):
    """Return a list of (lineno, function_name) frozen-mapping violations."""
    rel = path.relative_to(_REPO_ROOT).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []

    violations = []
    func_nodes = [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for fn in func_nodes:
        if (rel, fn.name) in _ALLOWLIST:
            continue
        tainted = _collect_args_tainted_locals(fn)
        for node in ast.walk(fn):
            checked = _checked_against_dict(node)
            if checked is None:
                continue
            reached_from_args = (
                isinstance(checked, ast.Name) and checked.id in tainted
            ) or _is_args_source_expr(checked)
            if reached_from_args:
                violations.append((node.lineno, fn.name))
    return violations


class TestFrozenMappingGuard:
    """AST guard against ``isinstance(spec.args value, dict)`` regressions."""

    def test_no_dict_check_on_args_derived_values(self):
        """No ``py_*/`` function may type-check an args-derived value against ``dict``.

        ``spec.args`` is deep-frozen to ``MappingProxyType``; an
        ``isinstance(x, dict)`` on such a value silently takes the wrong branch.
        Use ``isinstance(x, collections.abc.Mapping)`` instead. Legitimate
        freezing-path checks are in ``_ALLOWLIST``.
        """
        all_violations = []
        for path in _iter_package_py_files():
            for lineno, fn_name in _scan_module(path):
                rel = path.relative_to(_REPO_ROOT).as_posix()
                all_violations.append(f"{rel}:{lineno} (in {fn_name}())")

        assert not all_violations, (
            "Found `isinstance(x, dict)` / `type(x) == dict` on a value reached "
            "from `spec.args`. After ModelSpec deep-freezes args to "
            "MappingProxyType this branch is silently dead — use "
            "`isinstance(x, collections.abc.Mapping)`. If the check is a "
            "legitimate freezing-path check on an UNFROZEN value, add "
            "(relative_path, function_name) to _ALLOWLIST with justification.\n"
            + "\n".join(f"  - {v}" for v in all_violations)
        )

    def test_scanner_finds_package_files(self):
        """Sanity: the scanner actually walks the source packages."""
        files = list(_iter_package_py_files())
        assert len(files) > 100, (
            f"Expected to scan >100 py_*/ files, found {len(files)} — the "
            "scanner is not reaching the source tree."
        )
        # The public model_spec facade and the ModelSpec module (which holds the
        # deep-freeze entry point) must be among the scanned files, or the guard
        # is pointed at the wrong tree.
        rels = {f.relative_to(_REPO_ROOT).as_posix() for f in files}
        assert "py_parsnip/model_spec.py" in rels
        assert "py_parsnip/spec.py" in rels


class TestFrozenMappingGuardSelfTest:
    """Verify the AST heuristic actually fires on the TH-01 regression shape."""

    def _scan_source(self, src):
        tree = ast.parse(src)
        out = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            tainted = _collect_args_tainted_locals(fn)
            for node in ast.walk(fn):
                checked = _checked_against_dict(node)
                if checked is None:
                    continue
                if (
                    isinstance(checked, ast.Name) and checked.id in tainted
                ) or _is_args_source_expr(checked):
                    out.append(node.lineno)
        return out

    def test_catches_isinstance_dict_on_args_get(self):
        """The TH-01 shape (`isinstance(args.get(...), dict)`) is flagged."""
        src = (
            "def _parse_priors(self, args, feature_names):\n"
            "    prior_coefs_spec = args.get('prior_coefs', 'normal(0,1)')\n"
            "    per_coef = isinstance(prior_coefs_spec, dict)\n"
            "    return per_coef\n"
        )
        assert self._scan_source(src) == [3]

    def test_catches_isinstance_dict_on_spec_args_direct(self):
        """Direct `isinstance(spec.args, dict)` outside the freeze path is flagged."""
        src = (
            "def consume(spec):\n"
            "    if isinstance(spec.args.get('cfg'), dict):\n"
            "        return 1\n"
            "    return 0\n"
        )
        assert self._scan_source(src) == [2]

    def test_catches_type_eq_dict(self):
        """`type(x) == dict` on an args-derived value is flagged."""
        src = (
            "def consume(self, args):\n"
            "    cfg = args.get('cfg')\n"
            "    if type(cfg) == dict:\n"
            "        return 1\n"
            "    return 0\n"
        )
        assert self._scan_source(src) == [3]

    def test_mapping_check_not_flagged(self):
        """The correct `collections.abc.Mapping` spelling is NOT flagged."""
        src = (
            "import collections.abc\n"
            "def _parse_priors(self, args, feature_names):\n"
            "    prior_coefs_spec = args.get('prior_coefs', 'normal(0,1)')\n"
            "    per_coef = isinstance(prior_coefs_spec, collections.abc.Mapping)\n"
            "    return per_coef\n"
        )
        assert self._scan_source(src) == []

    def test_unrelated_dict_check_not_flagged(self):
        """A `dict` check on a value with no `args` provenance is NOT flagged."""
        src = (
            "def build(payload):\n"
            "    cfg = payload.get('cfg')\n"
            "    if isinstance(cfg, dict):\n"
            "        return 1\n"
            "    return 0\n"
        )
        assert self._scan_source(src) == []


class TestMetricSetTrainlessWarnEveryCall:
    """R-i: ``metric_set`` warns on EVERY call when invoked without a ``train``
    series while it contains a ``requires_train`` metric (skip-with-warning).

    A module-level "warn once per process" dedup was tried and removed: it
    silently muffled the warning for every later caller in the same process,
    which hid genuine train-less misuse and broke per-call ``pytest.warns``
    assertions across the suite (e.g. group_evaluate's skip test). Warning on
    every call is the honest, observable contract.
    """

    def _data(self):
        train = pd.Series([10, 12, 11, 13, 12, 14, 13, 15], dtype=float)
        truth = pd.Series([15.0, 16.0, 17.0])
        estimate = pd.Series([15.5, 15.8, 16.9])
        return train, truth, estimate

    def test_warns_on_every_trainless_call(self):
        from py_yardstick.metrics import metric_set, rmse, mae, mase

        _, truth, estimate = self._data()
        ms = metric_set(rmse, mae, mase)

        # Every train-less call must fire the warning (no dedup).
        for _ in range(3):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = ms(truth, estimate)
                hits = [
                    str(w.message)
                    for w in caught
                    if issubclass(w.category, RuntimeWarning) and "mase" in str(w.message)
                ]
            assert len(hits) == 1, "train-less metric_set must warn on every call"

        # The metric is skipped (not crashed); plain metrics survive.
        assert set(out["metric"].values) == {"rmse", "mae"}

    def test_no_warning_when_train_supplied(self):
        from py_yardstick.metrics import (
            metric_set,
            rmse,
            mase,
            reset_trainless_metric_warnings,
        )

        train, truth, estimate = self._data()
        reset_trainless_metric_warnings()
        ms = metric_set(rmse, mase)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = ms(truth, estimate, train=train, m=1)
            trainless = [w for w in caught if "requires a training series" in str(w.message)]
        assert trainless == [], "no train-less warning when train is threaded"
        assert {"rmse", "mase"} <= set(out["metric"].values)
