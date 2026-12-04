"""Drift guard for the React dashboard's model registry.

``CLAUDE.md``'s "Adding a New Model" checklist has six steps. Step 6 — register the
model in the dashboard's three touchpoints — is the only one with no automated
consequence when it is skipped: the library keeps working, every test stays green,
and the model simply never appears in the dashboard. Nobody notices. That is exactly
how ``adam_reg``, ``survival_reg``, ``discrim_linear``, ``discrim_quad`` and
``neural_forecast_reg`` all landed in ``py_parsnip`` unregistered.

These tests close that gap the same way ``test_deploy_manifest.py`` closes the
Dockerfile ``COPY`` gap: every model type in ``py_parsnip``'s engine registry must be
present in **all three** dashboard touchpoints, or carry a written entry in
``DASHBOARD_EXCLUSIONS`` saying why it deliberately is not. Silence is not an option
— adding a model forces a deliberate choice.

The three touchpoints are parsed *statically* rather than imported. ``MODEL_FACTORIES``
is the callable projection of ``py_core.catalog.list_models`` (optional extras may be
absent at import time), so the registered set is read from ``catalog.json`` when the
executor no longer keeps a dict literal. The source file is what is read.
"""

import ast
import json
import re
from pathlib import Path

import pytest

from py_parsnip.engine_registry import ENGINE_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = REPO_ROOT / "react-dashboard"

MODELS_ROUTE = DASHBOARD / "backend" / "api" / "routes" / "models.py"
WORKFLOW_EXECUTOR = DASHBOARD / "backend" / "services" / "workflow_executor.py"
FRONTEND_CATALOG = DASHBOARD / "frontend" / "src" / "data" / "modelDefinitions.ts"

# Models that are intentionally absent from the dashboard. Every entry needs a
# reason — this map is the *only* sanctioned way for a parsnip model not to appear
# in the dashboard, and ``test_exclusions_are_not_stale`` deletes the loophole the
# moment a model here is actually registered.
# garch_reg, markov_switch_reg, neural_forecast_reg, survival_reg, and
# unobs_comp_reg are registered. arch / lifelines / neuralforecast stay optional
# extras (fit raises ImportError until installed); the Space image does not pip
# them. An empty map is valid: every registry model must be in all three catalogs.
# chronos_reg is library-only. scripts/generate_catalog.py lists it in
# UNPUBLISHED_OPTIONAL_MODELS so it is not written into catalog.json.
# Putting it in the models array would project it into MODEL_FACTORIES.
DASHBOARD_EXCLUSIONS = {
    "chronos_reg": (
        "Chronos-2 (brulee_chronos) is the optional [chronos] extra. Its weights "
        "are not installed on the Space image. Leave chronos_reg out of the "
        "dashboard catalogs and MODEL_FACTORIES."
    ),
}

# ``py_bayes`` registers ``poisson_bayes`` / ``logistic_bayes`` into ENGINE_REGISTRY on
# import, and both are registered in the dashboard. If PyMC is unavailable the registry
# is a strict subset of reality, which is harmless for the forward direction but would
# make the reverse direction report false drift — so that test skips instead.
_OPTIONAL_REGISTRY_IMPORT_FAILURES: list = []
try:  # pragma: no cover - depends on whether the [bayes] extra is installed
    import py_bayes  # noqa: F401  (import for its ENGINE_REGISTRY side effects)
except Exception as exc:  # pragma: no cover
    _OPTIONAL_REGISTRY_IMPORT_FAILURES.append(f"py_bayes ({type(exc).__name__}: {exc})")


def _registry_model_types() -> set:
    """Distinct model types in parsnip's ``(model_type, engine_name)``-keyed registry."""
    return {key[0] for key in ENGINE_REGISTRY}


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _dict_literal_keys(tree: ast.Module, name: str) -> set:
    """String keys of the module-level ``name = {...}`` / ``name: T = {...}`` literal."""
    keys = set()
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
            continue
        if isinstance(node.value, ast.Dict):
            keys |= {
                k.value
                for k in node.value.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
    return keys


def _subscript_assign_keys(tree: ast.Module, name: str) -> set:
    """Keys added later via ``name["model"] = factory`` (the conditional registrations)."""
    keys = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == name
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                keys.add(target.slice.value)
    return keys


def _models_route_registry() -> set:
    """Model types in the backend ``MODEL_DEFINITIONS`` registry (api/routes/models.py)."""
    return _dict_literal_keys(_parse(MODELS_ROUTE), "MODEL_DEFINITIONS")


def _model_factories() -> set:
    """Model types the executor can build.

    A hand-written ``MODEL_FACTORIES`` dict (plus later ``MODEL_FACTORIES["name"]``
    assigns) is still accepted. After the catalog switch the dict is built from
    ``list_models()``, so the registered set is ``py_core/catalog.json``.
    """
    tree = _parse(WORKFLOW_EXECUTOR)
    literal = _dict_literal_keys(tree, "MODEL_FACTORIES") | _subscript_assign_keys(
        tree, "MODEL_FACTORIES"
    )
    if literal:
        return literal
    source = WORKFLOW_EXECUTOR.read_text(encoding="utf-8")
    if "list_models" not in source:
        return set()
    catalog = json.loads((REPO_ROOT / "py_core" / "catalog.json").read_text(encoding="utf-8"))
    return {row["name"] for row in catalog["models"]}


def _frontend_catalog() -> set:
    """Model types in the frontend catalog (``type: 'linear_reg',`` entries)."""
    text = FRONTEND_CATALOG.read_text(encoding="utf-8")
    return set(re.findall(r"^\s+type: '([A-Za-z0-9_]+)',\s*$", text, flags=re.MULTILINE))


def _touchpoints() -> dict:
    """Map of human-readable touchpoint path → the set of model types it registers."""
    return {
        str(MODELS_ROUTE.relative_to(REPO_ROOT)): _models_route_registry(),
        f"{WORKFLOW_EXECUTOR.relative_to(REPO_ROOT)} (MODEL_FACTORIES)": _model_factories(),
        str(FRONTEND_CATALOG.relative_to(REPO_ROOT)): _frontend_catalog(),
    }


def test_dashboard_touchpoint_files_exist():
    for path in (MODELS_ROUTE, WORKFLOW_EXECUTOR, FRONTEND_CATALOG):
        assert path.is_file(), (
            f"Missing {path.relative_to(REPO_ROOT)} — this is one of the three dashboard "
            f"model-registration touchpoints named in CLAUDE.md's 'Adding a New Model' "
            f"checklist. If it moved, update tests/test_architecture/"
            f"test_model_registry_parity.py to match."
        )


def test_parsers_discover_models():
    """Harness sanity: a silently-empty parser would make every parity test vacuous."""
    assert len(_registry_model_types()) > 50, "ENGINE_REGISTRY looks unpopulated"
    for label, found in _touchpoints().items():
        assert len(found) > 50, (
            f"parser for {label} found only {len(found)} models — the file's structure "
            f"probably changed and the parser in this test needs updating."
        )


def test_every_registry_model_is_registered_or_excluded():
    """Every parsnip model must be in all three dashboard files, or explicitly excluded."""
    registry = _registry_model_types()
    touchpoints = _touchpoints()

    missing_from = {}
    for model in sorted(registry - set(DASHBOARD_EXCLUSIONS)):
        absent = [label for label, found in touchpoints.items() if model not in found]
        if absent:
            missing_from[model] = absent

    assert not missing_from, (
        "Models present in py_parsnip's ENGINE_REGISTRY but not fully registered in the "
        "React dashboard:\n"
        + "\n".join(
            f"  - {model}: missing from\n" + "\n".join(f"      {f}" for f in files)
            for model, files in missing_from.items()
        )
        + "\n\nThis is step 6 of CLAUDE.md's 'Adding a New Model' checklist. Either add the "
        "model to every file listed above, or add it to DASHBOARD_EXCLUSIONS in this test "
        "with a written reason why the dashboard cannot carry it."
    )


def test_exclusions_name_real_models():
    """An exclusion for a model that does not exist is a typo or a stale deletion."""
    registry = _registry_model_types()
    unknown = sorted(set(DASHBOARD_EXCLUSIONS) - registry)
    assert not unknown, (
        f"DASHBOARD_EXCLUSIONS names model types that are not in py_parsnip's "
        f"ENGINE_REGISTRY: {unknown}. Either the name is misspelled, or the model was "
        f"removed from the library and its exclusion entry should be deleted."
    )


def test_exclusions_have_written_reasons():
    for model, reason in DASHBOARD_EXCLUSIONS.items():
        assert isinstance(reason, str) and len(reason.strip()) >= 20, (
            f"DASHBOARD_EXCLUSIONS['{model}'] needs a real written reason explaining why "
            f"the dashboard cannot carry the model, not a placeholder."
        )


def test_exclusions_are_not_stale():
    """A model that IS registered must not also claim an exclusion."""
    touchpoints = _touchpoints()
    stale = {}
    for model in sorted(DASHBOARD_EXCLUSIONS):
        present_in = [label for label, found in touchpoints.items() if model in found]
        if present_in:
            stale[model] = present_in

    assert not stale, (
        "DASHBOARD_EXCLUSIONS claims these models are not in the dashboard, but they are "
        "registered in:\n"
        + "\n".join(
            f"  - {model}:\n" + "\n".join(f"      {f}" for f in files)
            for model, files in stale.items()
        )
        + "\n\nRemove the stale DASHBOARD_EXCLUSIONS entry so the model is held to full "
        "three-file parity."
    )


def test_dashboard_touchpoints_agree_with_each_other():
    """Half-wired state: a model in one dashboard file but not the others."""
    touchpoints = _touchpoints()
    union = set().union(*touchpoints.values())

    partial = {}
    for model in sorted(union):
        absent = [label for label, found in touchpoints.items() if model not in found]
        if absent:
            partial[model] = absent

    assert not partial, (
        "These models are registered in some dashboard files but not others — a "
        "half-wired model either fails at run time or is invisible in the UI:\n"
        + "\n".join(
            f"  - {model}: missing from\n" + "\n".join(f"      {f}" for f in files)
            for model, files in partial.items()
        )
    )


def test_no_dashboard_model_is_absent_from_parsnip_registry():
    """Reverse direction: catches typos and models deleted from the library."""
    if _OPTIONAL_REGISTRY_IMPORT_FAILURES:
        pytest.skip(
            "ENGINE_REGISTRY is incomplete in this environment — could not import: "
            f"{_OPTIONAL_REGISTRY_IMPORT_FAILURES}. Dashboard entries backed by those "
            "packages would be reported as unknown, so this direction cannot be checked."
        )

    registry = _registry_model_types()
    unknown = {}
    for label, found in _touchpoints().items():
        extra = sorted(found - registry)
        if extra:
            unknown[label] = extra

    assert not unknown, (
        "The dashboard registers model types that py_parsnip's ENGINE_REGISTRY does not "
        "know about (a typo, or a model deleted from the library but left wired into the "
        "dashboard — it will raise at fit time):\n"
        + "\n".join(f"  - {label}: {models}" for label, models in unknown.items())
    )
