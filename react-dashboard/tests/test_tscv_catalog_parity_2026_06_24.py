"""TS-CV catalog<->signature parity + executor-forwarding matrix (2026-06-24).

WHY THIS FILE EXISTS
--------------------
The two existing parity files (test_catalog_parity.py, test_recipe_step_parity.py)
assert the catalog<->Python relationship only at the STEP-TYPE and EXECUTOR-CALL
level. Neither parses the `...TS_CV_PARAMS` / `...TS_CV_WINDOW_PARAMS` spread
blocks, and Section 3 of test_catalog_parity.py explicitly SKIPS kwarg
validation for any executor call that forwards `**_ts_cv_window_kwargs(...)`
(a `**`-forward). So today NOTHING verifies that the cv_* names advertised in
the dashboard catalog are real, correctly-typed params on the Python step, nor
that the executor branch actually forwards them. This file closes that gap.

For every step that spreads TS_CV_PARAMS / TS_CV_WINDOW_PARAMS (plus the bespoke
ts_stability block), this builds a per-step PASS/DRIFT matrix proving:

  (A) Catalog<->signature: every catalog cv_* param name is an accepted,
      correctly-typed __init__ param on the Python step class AND on the
      recipe.py method (no exposed-but-unbacked param).
  (B) Executor-forwarding: the executor branch forwards windowing — either a
      `**_ts_cv_window_kwargs(...)` starred-forward (shap/permutation/genetic/
      lofo/fold_aware/lasso), literal initial=/assess=/skip=/slice_limit=/
      cumulative= kwargs (ts_stability), OR (shaprfecv) NO dedicated branch so
      it MUST fall through to the generic signature-introspecting dispatcher.
  (C) resolve_cv_splitter / WindowedTimeSeriesSplit source-of-truth: each step's
      module actually references the splitter symbol, so a future step added to
      a CV map without a splitter call is flagged (no consumed-but-unexposed).

The Python packages are the source of truth. When a test here fails, fix the
catalog (recipeSteps.ts) or the executor branch (workflow_executor.py) — never
the py_recipes step classes.
"""

import ast
import inspect
import re
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent
DASHBOARD_DIR = TESTS_DIR.parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
FRONTEND_DATA_DIR = DASHBOARD_DIR / "frontend" / "src" / "data"

sys.path.insert(0, str(BACKEND_DIR))

from py_recipes import Recipe  # noqa: E402

from py_recipes.steps.filter_supervised import (  # noqa: E402
    StepSelectShap,
    StepSelectPermutation,
)
from py_recipes.steps.advanced_selection import StepSelectLofo  # noqa: E402
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm  # noqa: E402
from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV  # noqa: E402
from py_recipes.steps.fold_aware_selection import (  # noqa: E402
    StepSelectFoldAwareImportance,
)
from py_recipes.steps.lasso_selection import StepSelectLasso  # noqa: E402
from py_recipes.steps.ts_stability_selection import StepSelectTsStability  # noqa: E402

CATALOG_SRC = (FRONTEND_DATA_DIR / "recipeSteps.ts").read_text()
# Step branches live in executor/recipe_build.py after the W3-B split.
# workflow_executor.py still holds the generic dispatcher.
_EXECUTOR_PATHS = (
    BACKEND_DIR / "services" / "workflow_executor.py",
    BACKEND_DIR / "services" / "executor" / "recipe_build.py",
)
EXECUTOR_TREES = [ast.parse(path.read_text(), filename=str(path)) for path in _EXECUTOR_PATHS]
RECIPE_METHODS = {m for m in dir(Recipe) if m.startswith("step_")}


# ---------------------------------------------------------------------------
# Step taxonomy (derived from the catalog spread + Python signature shape)
# ---------------------------------------------------------------------------

# Steps spreading ...TS_CV_PARAMS (full block: cv_type + cv_folds + windows).
FULL_TS_CV = {
    "step_select_shap": StepSelectShap,
    "step_select_permutation": StepSelectPermutation,
    "step_select_lofo": StepSelectLofo,
}
# Steps spreading ...TS_CV_WINDOW_PARAMS (window subset: no cv_type/cv_folds —
# they expose a fold-count under a different name: cv / n_splits / own cv_folds).
WINDOW_TS_CV = {
    "step_select_genetic_algorithm": StepSelectGeneticAlgorithm,
    "step_select_shaprfecv": StepSelectShapRFECV,
    "step_select_fold_aware_importance": StepSelectFoldAwareImportance,
    "step_select_lasso": StepSelectLasso,
}
# Bespoke inline window field names (initial/assess/skip/slice_limit/cumulative
# + cv_folds) — does NOT spread either constant.
BESPOKE_TS_CV = {
    "step_select_ts_stability": StepSelectTsStability,
}
BESPOKE_FIELDS = {"cv_folds", "initial", "assess", "skip", "slice_limit", "cumulative"}

# Steps whose executor branch must forward windowing via **_ts_cv_window_kwargs.
STARRED_FORWARD_STEPS = {
    "step_select_shap",
    "step_select_permutation",
    "step_select_lofo",
    "step_select_genetic_algorithm",
    "step_select_fold_aware_importance",
    "step_select_lasso",
}
# Step with NO dedicated branch — forwards via the generic dispatcher by signature.
GENERIC_DISPATCH_STEPS = {"step_select_shaprfecv"}


# ---------------------------------------------------------------------------
# Catalog parsing
# ---------------------------------------------------------------------------


def _parse_param_array(const_name: str) -> dict:
    """Parse a `export const <NAME>: StepParam[] = [ ... ];` body into
    {param_name: catalog_type}. Used for TS_CV_PARAMS."""
    m = re.search(
        rf"export const {const_name}:\s*StepParam\[\]\s*=\s*\[(.*?)\];",
        CATALOG_SRC,
        re.DOTALL,
    )
    assert m, f"could not locate {const_name} array in recipeSteps.ts"
    body = m.group(1)
    params = {}
    for pm in re.finditer(r"name:\s*'(\w+)',\s*type:\s*'(\w+)'", body):
        params[pm.group(1)] = pm.group(2)
    return params


TS_CV_PARAMS_CATALOG = _parse_param_array("TS_CV_PARAMS")
# TS_CV_WINDOW_PARAMS = TS_CV_PARAMS minus {cv_type, cv_folds} (the .filter()).
TS_CV_WINDOW_PARAMS_CATALOG = {
    k: v for k, v in TS_CV_PARAMS_CATALOG.items() if k not in ("cv_type", "cv_folds")
}


def _step_block(step_type: str) -> str:
    """Return the catalog object block for a step type (up to the next type:)."""
    m = re.search(
        rf"type:\s*'{re.escape(step_type)}'.*?(?=\n\s*type:\s*'step_|\n\s*\];)",
        CATALOG_SRC,
        re.DOTALL,
    )
    assert m, f"could not locate catalog block for {step_type}"
    return m.group(0)


def _catalog_cv_param_types(step_type: str) -> dict:
    """The cv_* param-name -> catalog-type map a step's catalog block advertises,
    resolving the spread constant (or bespoke inline fields)."""
    block = _step_block(step_type)
    if step_type in FULL_TS_CV:
        assert "...TS_CV_PARAMS" in block, f"{step_type} does not spread ...TS_CV_PARAMS"
        return dict(TS_CV_PARAMS_CATALOG)
    if step_type in WINDOW_TS_CV:
        assert (
            "...TS_CV_WINDOW_PARAMS" in block
        ), f"{step_type} does not spread ...TS_CV_WINDOW_PARAMS"
        return dict(TS_CV_WINDOW_PARAMS_CATALOG)
    # bespoke: parse the inline fields present in the block.
    out = {}
    for pm in re.finditer(r"name:\s*'(\w+)',\s*type:\s*'(\w+)'", block):
        if pm.group(1) in BESPOKE_FIELDS:
            out[pm.group(1)] = pm.group(2)
    return out


# Catalog type -> acceptable Python annotation/default kinds. We assert the
# param exists with a compatible kind (we cannot read full annotations reliably,
# so we check the default value's type when present, else accept).
_CATALOG_PYTHON_KIND = {
    "integer": (int, type(None)),
    "number": (int, float, type(None)),
    "select": (str, type(None)),
    "boolean": (bool, type(None)),
    "string": (str, type(None)),
}


def _python_param_kind_ok(catalog_type: str, default) -> bool:
    """Is the Python param's default value compatible with the catalog type?
    A param whose default is None is always compatible (optional/auto sentinel).
    """
    allowed = _CATALOG_PYTHON_KIND.get(catalog_type, (object,))
    if default is inspect.Parameter.empty:
        return True  # required param (e.g. outcome) — name match is enough
    if default is None:
        return True
    # bool is a subclass of int — guard select/string against accidental bools.
    if catalog_type in ("select", "string") and isinstance(default, bool):
        return False
    return isinstance(default, allowed)


# ---------------------------------------------------------------------------
# Executor AST helpers
# ---------------------------------------------------------------------------


def _executor_dispatch_step_names() -> set:
    names = set()
    for tree in EXECUTOR_TREES:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                if isinstance(node.left, ast.Name) and node.left.id == "step_type":
                    for comp in node.comparators:
                        if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                            names.add(comp.value)
                        elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                            for elt in comp.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    names.add(elt.value)
    return names


EXECUTOR_DISPATCH_NAMES = _executor_dispatch_step_names()


def _calls_to(method_name: str):
    """All recipe.<method_name>(...) Call nodes in the executor."""
    out = []
    for tree in EXECUTOR_TREES:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == method_name
            ):
                out.append(node)
    return out


def _dicts_updated_with_window_kwargs() -> set:
    """Names of local dict variables that receive _ts_cv_window_kwargs(...) via a
    `<name>.update(_ts_cv_window_kwargs(step_params))` statement. The shap/lasso
    branches forward windowing through this build-then-spread pattern instead of
    an inline `**_ts_cv_window_kwargs(...)` keyword, and both are valid."""
    names = set()
    for tree in EXECUTOR_TREES:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update"
                and isinstance(node.func.value, ast.Name)
                and node.args
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "_ts_cv_window_kwargs"
            ):
                names.add(node.func.value.id)
    return names


WINDOW_UPDATED_DICTS = _dicts_updated_with_window_kwargs()


def _call_forwards_ts_cv_window_kwargs(call: ast.Call) -> bool:
    """True if the call forwards windowing — either an inline
    `**_ts_cv_window_kwargs(...)` starred keyword, OR a `**<dict>` spread of a
    dict that was `.update(_ts_cv_window_kwargs(...))`-ed earlier (the
    build-then-spread pattern shap/lasso use)."""
    for kw in call.keywords:
        if kw.arg is not None:
            continue
        val = kw.value
        if isinstance(val, ast.Call):
            f = val.func
            if isinstance(f, ast.Name) and f.id == "_ts_cv_window_kwargs":
                return True  # inline **_ts_cv_window_kwargs(step_params)
        elif isinstance(val, ast.Name) and val.id in WINDOW_UPDATED_DICTS:
            return True  # **shap_kwargs / **lasso_kwargs (updated with window kwargs)
    return False


def _call_literal_kwarg_names(call: ast.Call) -> set:
    return {kw.arg for kw in call.keywords if kw.arg is not None}


# ---------------------------------------------------------------------------
# (A) Catalog <-> signature cv_* coverage
# ---------------------------------------------------------------------------

ALL_CV_STEPS = sorted({**FULL_TS_CV, **WINDOW_TS_CV, **BESPOKE_TS_CV})


@pytest.mark.parametrize("step_type", ALL_CV_STEPS)
def test_catalog_cv_params_are_backed_by_python_init(step_type):
    """Every cv_* param the catalog advertises must be an accepted, correctly-
    typed __init__ param on the Python step class (no exposed-but-unbacked)."""
    cls = {**FULL_TS_CV, **WINDOW_TS_CV, **BESPOKE_TS_CV}[step_type]
    catalog = _catalog_cv_param_types(step_type)
    assert catalog, f"{step_type}: no cv_* params parsed from catalog block"
    sig = inspect.signature(cls.__init__)
    params = sig.parameters

    missing, mistyped = [], []
    for name, ctype in catalog.items():
        if name not in params:
            missing.append(name)
            continue
        if not _python_param_kind_ok(ctype, params[name].default):
            mistyped.append(f"{name}(catalog={ctype}, py_default={params[name].default!r})")
    assert not missing, (
        f"{step_type}: catalog advertises cv params absent from "
        f"{cls.__name__}.__init__: {missing}"
    )
    assert not mistyped, f"{step_type}: catalog<->python type mismatch: {mistyped}"


@pytest.mark.parametrize("step_type", ALL_CV_STEPS)
def test_catalog_cv_params_are_backed_by_recipe_method(step_type):
    """Same coverage on the public recipe.py method signature (the surface the
    executor actually calls). Genetic's recipe method has **kwargs, which is an
    acceptable catch-all — but every other cv_* name must be explicit."""
    method = getattr(Recipe, step_type, None)
    assert method is not None, f"{step_type}: no Recipe method"
    catalog = _catalog_cv_param_types(step_type)
    sig = inspect.signature(method)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    missing = [n for n in catalog if n not in params]
    # A VAR_KEYWORD (**kwargs) legitimately absorbs any extra cv_* name.
    if has_var_kw:
        missing = []
    assert not missing, (
        f"{step_type}: recipe.{step_type}() signature missing catalog cv params "
        f"{missing} (and no **kwargs catch-all)"
    )


def test_full_steps_expose_full_block_window_minus_gap():
    """FULL steps must accept the complete TS_CV_PARAMS catalog set on __init__.
    (The catalog omits cv_gap from the spread — blocked semantics handle gap —
    but the Python __init__ still carries cv_gap; that is a superset, not drift.)"""
    expected = set(TS_CV_PARAMS_CATALOG)  # 7 names, no cv_gap
    for step_type, cls in FULL_TS_CV.items():
        params = set(inspect.signature(cls.__init__).parameters)
        assert expected <= params, (
            f"{step_type}: {cls.__name__}.__init__ missing {expected - params}"
        )
        # And cv_gap is present in the Python step even though the catalog hides it.
        assert "cv_gap" in params, f"{step_type}: cv_gap missing from Python step"


def test_window_steps_expose_window_subset():
    expected = set(TS_CV_WINDOW_PARAMS_CATALOG)  # cv_initial/assess/skip/slice_limit/window
    for step_type, cls in WINDOW_TS_CV.items():
        params = set(inspect.signature(cls.__init__).parameters)
        assert expected <= params, (
            f"{step_type}: {cls.__name__}.__init__ missing {expected - params}"
        )


def test_ts_stability_exposes_bespoke_window_fields():
    expected = BESPOKE_FIELDS
    params = set(inspect.signature(StepSelectTsStability.__init__).parameters)
    assert expected <= params, (
        f"step_select_ts_stability: StepSelectTsStability.__init__ missing "
        f"{expected - params}"
    )


# ---------------------------------------------------------------------------
# (B) Executor-forwarding coverage (closes the **kwargs blind spot)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step_type", sorted(STARRED_FORWARD_STEPS))
def test_executor_branch_forwards_ts_cv_window_kwargs(step_type):
    """The dedicated executor branch's recipe.<step>(...) call must forward
    windowing via **_ts_cv_window_kwargs(...). Guards against a refactor dropping
    the forward (the exact regression class the 2026-06-23 genetic HIGH fix was)."""
    # genetic dispatches under either of two type names but the call is to
    # recipe.step_select_genetic_algorithm(...).
    calls = _calls_to(step_type)
    assert calls, f"no recipe.{step_type}(...) call found in executor"
    forwarding = [c for c in calls if _call_forwards_ts_cv_window_kwargs(c)]
    assert forwarding, (
        f"executor's recipe.{step_type}(...) call(s) do NOT forward "
        f"**_ts_cv_window_kwargs(step_params) — windowing would silently no-op"
    )


def test_shaprfecv_has_no_dedicated_branch_so_generic_dispatch_forwards():
    """shaprfecv intentionally has NO dedicated executor branch; it MUST fall
    through to the generic signature-introspecting dispatcher (which forwards
    cv_* by signature). If a dedicated branch is ever added without a
    **_ts_cv_window_kwargs forward, this flags it."""
    assert "step_select_shaprfecv" not in EXECUTOR_DISPATCH_NAMES, (
        "step_select_shaprfecv now has a dedicated executor branch; it must "
        "forward **_ts_cv_window_kwargs(step_params) like the other CV-bearing "
        "steps, or stay branch-less so the generic dispatcher forwards cv_* by "
        "signature."
    )
    # And the generic dispatcher path is reachable because the cv_* keys are in
    # the recipe method signature.
    sig = set(inspect.signature(Recipe.step_select_shaprfecv).parameters)
    assert set(TS_CV_WINDOW_PARAMS_CATALOG) <= sig


def test_ts_stability_branch_forwards_literal_window_kwargs():
    """ts_stability uses bespoke field names — its branch must pass literal
    initial=/assess=/skip=/slice_limit=/cumulative= kwargs (NOT cv_*)."""
    calls = _calls_to("step_select_ts_stability")
    assert calls, "no recipe.step_select_ts_stability(...) call in executor"
    ok = False
    for c in calls:
        names = _call_literal_kwarg_names(c)
        if {"initial", "assess", "skip", "slice_limit", "cumulative"} <= names:
            ok = True
            break
    assert ok, (
        "executor's recipe.step_select_ts_stability(...) call does not pass all "
        "of initial=/assess=/skip=/slice_limit=/cumulative= as literal kwargs"
    )


# ---------------------------------------------------------------------------
# (C) resolve_cv_splitter / WindowedTimeSeriesSplit source-of-truth
# ---------------------------------------------------------------------------

_STEP_SOURCE_FILE = {
    "step_select_shap": "py_recipes/steps/filter_supervised.py",
    "step_select_permutation": "py_recipes/steps/filter_supervised.py",
    "step_select_lofo": "py_recipes/steps/advanced_selection.py",
    "step_select_genetic_algorithm": "py_recipes/utils/model_fitness.py",
    "step_select_shaprfecv": "py_recipes/steps/shaprfecv_selection.py",
    "step_select_fold_aware_importance": "py_recipes/steps/fold_aware_selection.py",
    "step_select_lasso": "py_recipes/steps/lasso_selection.py",
}

_REPO_ROOT = DASHBOARD_DIR.parent


@pytest.mark.parametrize("step_type", sorted(_STEP_SOURCE_FILE))
def test_step_module_references_resolve_cv_splitter(step_type):
    """Each non-bespoke CV step's module must reference resolve_cv_splitter, so a
    new step added to FULL/WINDOW maps without actually building a TS-CV splitter
    is flagged (no consumed-but-unexposed param)."""
    path = _REPO_ROOT / _STEP_SOURCE_FILE[step_type]
    assert path.exists(), f"{step_type}: source file missing at {path}"
    src = path.read_text()
    assert "resolve_cv_splitter" in src, (
        f"{step_type}: {path.name} does not reference resolve_cv_splitter — the "
        f"advertised windowing has no consumer"
    )


def test_ts_stability_module_references_windowed_split():
    path = _REPO_ROOT / "py_recipes/steps/ts_stability_selection.py"
    src = path.read_text()
    assert "WindowedTimeSeriesSplit" in src, (
        "ts_stability_selection.py does not reference WindowedTimeSeriesSplit — "
        "its bespoke window fields have no consumer"
    )


# ---------------------------------------------------------------------------
# PASS/DRIFT matrix — single aggregate that prints the per-step verdict and
# fails if ANY step has exposed-but-unforwarded or consumed-but-unexposed drift.
# ---------------------------------------------------------------------------


def _step_verdict(step_type) -> tuple:
    """Return (status, detail) for one step across checks (A)+(B)+(C)."""
    cls = {**FULL_TS_CV, **WINDOW_TS_CV, **BESPOKE_TS_CV}[step_type]
    issues = []

    # (A) catalog names backed by python init + recipe method
    catalog = _catalog_cv_param_types(step_type)
    init_params = inspect.signature(cls.__init__).parameters
    for name, ctype in catalog.items():
        if name not in init_params:
            issues.append(f"A:init-missing:{name}")
        elif not _python_param_kind_ok(ctype, init_params[name].default):
            issues.append(f"A:type:{name}")
    method = getattr(Recipe, step_type, None)
    msig = inspect.signature(method).parameters if method else {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in msig.values())
    for name in catalog:
        if name not in msig and not has_var_kw:
            issues.append(f"A:method-missing:{name}")

    # (B) executor forwards
    if step_type in STARRED_FORWARD_STEPS:
        calls = _calls_to(step_type)
        if not any(_call_forwards_ts_cv_window_kwargs(c) for c in calls):
            issues.append("B:no-starred-forward")
    elif step_type in GENERIC_DISPATCH_STEPS:
        if step_type in EXECUTOR_DISPATCH_NAMES:
            issues.append("B:unexpected-dedicated-branch")
    elif step_type in BESPOKE_TS_CV:
        calls = _calls_to(step_type)
        names_ok = any(
            {"initial", "assess", "skip", "slice_limit", "cumulative"}
            <= _call_literal_kwarg_names(c)
            for c in calls
        )
        if not names_ok:
            issues.append("B:no-literal-window-kwargs")

    # (C) splitter consumer present
    if step_type in _STEP_SOURCE_FILE:
        src = (_REPO_ROOT / _STEP_SOURCE_FILE[step_type]).read_text()
        if "resolve_cv_splitter" not in src:
            issues.append("C:no-resolver")
    elif step_type in BESPOKE_TS_CV:
        src = (_REPO_ROOT / "py_recipes/steps/ts_stability_selection.py").read_text()
        if "WindowedTimeSeriesSplit" not in src:
            issues.append("C:no-windowed-split")

    return ("DRIFT" if issues else "PASS", ";".join(issues) if issues else "ok")


def test_tscv_parity_matrix(capsys):
    """Print the 8-step PASS/DRIFT matrix and FAIL on any DRIFT."""
    rows = []
    drift = []
    for step_type in ALL_CV_STEPS:
        block = (
            "FULL"
            if step_type in FULL_TS_CV
            else "WINDOW" if step_type in WINDOW_TS_CV else "BESPOKE"
        )
        status, detail = _step_verdict(step_type)
        rows.append((step_type, block, status, detail))
        if status == "DRIFT":
            drift.append(f"{step_type}: {detail}")

    print("\n=== TS-CV catalog<->signature<->executor PASS/DRIFT matrix ===")
    print(f"{'step':<38}{'block':<9}{'status':<7}detail")
    for step_type, block, status, detail in rows:
        print(f"{step_type:<38}{block:<9}{status:<7}{detail}")
    print("=== end matrix ===\n")

    assert not drift, "TS-CV parity DRIFT detected:\n  " + "\n  ".join(drift)
