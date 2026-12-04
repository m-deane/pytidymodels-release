"""Gates that #217's catalog-parity suite does not cover.

#217 registered ``adam_reg`` / ``discrim_linear`` / ``discrim_quad`` in the three
dashboard catalogs, then two same-day hotfixes had to patch production-only
touchpoints the catalog check never sees:

- ``2a6914c6`` — ``ENGINES["smooth"]`` so ``GET /api/models/adam_reg/engines``
  is not ``[]``.
- ``7e1881a3`` — ``adam_reg`` + ``dynamic_reg`` in the runtime-estimate TS
  tier and the what-if fallback set. Without those, ADAM is costed as cheap
  sklearn (~4s) and a missing ``fit_raw`` engine falls through to a 500
  instead of the TS 422.

Those two commits added no tests. This file pins them, plus the load-bearing
#217 contracts that catalog parity also misses: ``coerce_model_params``
orders-folding, the classification-mode override, and the Space image pins
(``python:3.11-slim``, ``numpy>=2``, ``smooth``, ``nlopt<2.8``).

Stdlib-only. The helpers are compiled from source text so FastAPI / pandas /
py_parsnip do not have to be installed (same reason ``test_model_registry_parity``
parses files instead of importing the dashboard).
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = REPO_ROOT / "react-dashboard"
WORKFLOW = DASHBOARD / "backend" / "api" / "routes" / "workflow.py"
WHATIF = DASHBOARD / "backend" / "api" / "routes" / "whatif.py"
EXECUTOR = DASHBOARD / "backend" / "services" / "workflow_executor.py"
CATALOG_PARAMS = DASHBOARD / "backend" / "services" / "catalog_params.py"
MODELS_ROUTE = DASHBOARD / "backend" / "api" / "routes" / "models.py"
DOCKERFILE = DASHBOARD / "deploy" / "Dockerfile"

# Registered dashboard TS models that must sit in the slow cost / what-if
# fallback sets. neural_forecast_reg is catalogued; its torch extra is optional.
_DASHBOARD_TS_MODELS = (
    "adam_reg",
    "dynamic_reg",
    "garch_reg",
    "markov_switch_reg",
    "unobs_comp_reg",
    "neural_forecast_reg",
    "nnetar_reg",
    "vecm_reg",
    "garch_multivariate_reg",
    "stoch_vol_reg",
    "arfima_reg",
    "dynamic_factor_reg",
    "temporal_hierarchy",
)


def _exec_names(path: Path, names: set[str]) -> dict:
    """Compile selected top-level assigns / functions from ``path`` and exec them."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    kept: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                kept.append(node)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in names
        ):
            kept.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            kept.append(node)
    missing = names - {
        (
            n.targets[0].id
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            else (
                n.target.id
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                else n.name
            )
        )
        for n in kept
    }
    assert not missing, f"{path.name} is missing extracted names {sorted(missing)}"
    module = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict = {}
    exec(compile(module, str(path), "exec"), ns)
    return ns


def _string_elts(node: ast.AST) -> set[str]:
    """String constants inside a Set / List / Tuple / frozenset({...}) call."""
    found: set[str] = set()
    if isinstance(node, ast.Call) and node.args:
        node = node.args[0]
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                found.add(elt.value)
    return found


def _assign_string_set(tree: ast.AST, name: str) -> set[str]:
    """String members of ``name = {.. }`` / ``name = frozenset({..})`` anywhere in tree."""
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        value = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        if value is None:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            found = _string_elts(value)
            if found:
                return found
    raise AssertionError(f"no string-set assignment named {name!r}")


def _workflow_cost() -> dict:
    return _exec_names(
        WORKFLOW,
        {
            "_TS_MODEL_TYPES",
            "_ENSEMBLE_MODEL_TYPES",
            "_TS_BASE_SECONDS",
            "_ENSEMBLE_BASE_SECONDS",
            "_DEFAULT_BASE_SECONDS",
            "_is_ts_model",
            "_base_seconds_for_model",
        },
    )


def _whatif_ts_types() -> set[str]:
    tree = ast.parse(WHATIF.read_text(encoding="utf-8"), filename=str(WHATIF))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_is_time_series_model":
            return _assign_string_set(node, "ts_types")
    raise AssertionError("_is_time_series_model not found in whatif.py")


def _classification_only() -> set[str]:
    tree = ast.parse(EXECUTOR.read_text(encoding="utf-8"), filename=str(EXECUTOR))
    return _assign_string_set(tree, "classification_only_models")


_STUB_MODULE_NAMES = (
    "py_parsnip",
    "py_parsnip.models",
    "py_parsnip.models.linear_reg",
)


def _catalog_params_ns() -> dict:
    """Exec catalog_params.py with a stub ``linear_reg`` so pandas is not required.

    The stub is installed only for the duration of this exec. Leaving
    ``py_parsnip.models.linear_reg`` in ``sys.modules`` leaks a
    ``SimpleNamespace`` factory into later tests that do
    ``from py_parsnip.models.linear_reg import linear_reg``
    (CI: ``test_linear_reg_fit_predict_no_nan_unchanged``).
    """
    saved = {name: sys.modules.get(name) for name in _STUB_MODULE_NAMES}
    pkg = types.ModuleType("py_parsnip")
    models = types.ModuleType("py_parsnip.models")
    linear = types.ModuleType("py_parsnip.models.linear_reg")
    linear.linear_reg = lambda *args, **kwargs: SimpleNamespace(model_type="linear_reg")
    try:
        sys.modules["py_parsnip"] = pkg
        sys.modules["py_parsnip.models"] = models
        sys.modules["py_parsnip.models.linear_reg"] = linear
        ns: dict = {"__name__": "catalog_params"}
        exec(compile(CATALOG_PARAMS.read_text(encoding="utf-8"), str(CATALOG_PARAMS), "exec"), ns)
        return ns
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


# ---------------------------------------------------------------------------
# 7e1881a3 — runtime-estimate TS tier
# ---------------------------------------------------------------------------


def test_ts_cost_set_includes_registered_raw_path_models():
    types = _assign_string_set(ast.parse(WORKFLOW.read_text(encoding="utf-8")), "_TS_MODEL_TYPES")
    missing = [m for m in _DASHBOARD_TS_MODELS if m not in types]
    assert not missing, (
        f"_TS_MODEL_TYPES is missing {missing}. These are registered dashboard "
        "raw-path models; dropping them costs ADAM / the DLM in the cheap "
        "sklearn tier (~4s instead of ~30s). See 7e1881a3."
    )


def test_ts_cost_set_includes_neural_forecast():
    types = _assign_string_set(ast.parse(WORKFLOW.read_text(encoding="utf-8")), "_TS_MODEL_TYPES")
    assert "neural_forecast_reg" in types


def test_adam_and_dynamic_cost_as_time_series_not_sklearn():
    ns = _workflow_cost()
    ts = ns["_TS_BASE_SECONDS"]
    default = ns["_DEFAULT_BASE_SECONDS"]
    base = ns["_base_seconds_for_model"]
    assert ts > default, "TS tier must be slower than the sklearn default"
    for model in _DASHBOARD_TS_MODELS:
        assert ns["_is_ts_model"](model) is True
        assert base(model) == ts, (
            f"{model} costs {base(model)}s; expected the TS tier ({ts}s). "
            "7e1881a3 added it to _TS_MODEL_TYPES after #217 left it in the "
            f"sklearn default ({default}s)."
        )
    assert base("linear_reg") == default
    assert base("neural_forecast_reg") == ts


# ---------------------------------------------------------------------------
# 7e1881a3 — what-if fallback set
# ---------------------------------------------------------------------------


def test_whatif_fallback_includes_adam_and_dynamic():
    ts_types = _whatif_ts_types()
    missing = [m for m in _DASHBOARD_TS_MODELS if m not in ts_types]
    assert not missing, (
        f"whatif._is_time_series_model ts_types is missing {missing}. "
        "When the engine object is unreachable this set is the only path to "
        "the 422 'use the forecast endpoint' response; otherwise the route "
        "returns 500. See 7e1881a3."
    )
    assert "neural_forecast_reg" in ts_types


def test_whatif_fallback_fires_for_adam_when_engine_has_no_fit_raw():
    ns = _exec_names(WHATIF, {"_is_time_series_model"})
    is_ts = ns["_is_time_series_model"]

    def _fit(model_type: str, *, engine=None):
        spec = SimpleNamespace(model_type=model_type)
        model_fit = SimpleNamespace(engine=engine, spec=spec)
        return SimpleNamespace(fit=SimpleNamespace(model_fit=model_fit))

    assert is_ts(_fit("adam_reg", engine=None)) is True
    assert is_ts(_fit("dynamic_reg", engine=None)) is True
    assert is_ts(_fit("linear_reg", engine=None)) is False
    assert is_ts(_fit("neural_forecast_reg", engine=None)) is True
    # Engine with fit_raw wins before the fallback set is consulted.
    assert is_ts(_fit("linear_reg", engine=SimpleNamespace(fit_raw=lambda: None))) is True


# ---------------------------------------------------------------------------
# 2a6914c6 — ENGINES["smooth"] so adam_reg engines resolve
# ---------------------------------------------------------------------------


def test_engines_map_has_smooth_for_adam_reg():
    tree = ast.parse(MODELS_ROUTE.read_text(encoding="utf-8"), filename=str(MODELS_ROUTE))
    engines = set()
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        value = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        if value is None or not isinstance(value, ast.Dict):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "ENGINES" for t in targets):
            continue
        for key in node.value.keys if isinstance(node, ast.AnnAssign) else value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                engines.add(key.value)
    assert "smooth" in engines, (
        "ENGINES is missing 'smooth'. adam_reg declares engines=['smooth']; "
        "list_engines() drops unknown names, so GET /api/models/adam_reg/engines "
        "returned [] until 2a6914c6."
    )
    text = MODELS_ROUTE.read_text(encoding="utf-8")
    assert 'type="adam_reg"' in text
    assert 'engines=["smooth"]' in text


# ---------------------------------------------------------------------------
# #217 — coerce_model_params orders fold + extra-args split
# ---------------------------------------------------------------------------


def test_adam_reg_orders_fold_and_zero_means_none():
    coerce = _catalog_params_ns()["coerce_model_params"]

    _, params, extra = coerce(
        "adam_reg",
        {
            "error": "auto",
            "trend": "additive",
            "non_seasonal_ar": 1,
            "non_seasonal_differences": 0,
            "non_seasonal_ma": 1,
            "seasonal_period": 12,
            "ic": "AICc",
        },
    )
    assert params["orders"] == {"ar": 1, "i": 0, "ma": 1}
    assert params["error"] == "auto"
    assert params["trend"] == "additive"
    assert "non_seasonal_ar" not in params
    assert extra == {"seasonal_period": 12, "ic": "AICc"}

    _, zero_params, zero_extra = coerce(
        "adam_reg",
        {
            "non_seasonal_ar": 0,
            "non_seasonal_differences": 0,
            "non_seasonal_ma": 0,
        },
    )
    assert "orders" not in zero_params, (
        "all-zero (p, d, q) means 'no ARIMA component' and must stay "
        "orders=None / omitted, not {'ar': 0, 'i': 0, 'ma': 0}."
    )
    assert zero_extra == {}


def test_dynamic_reg_mcmc_knobs_stay_engine_extra_args():
    ns = _catalog_params_ns()
    extra_keys = ns["ENGINE_EXTRA_ARGS"]["dynamic_reg"]
    assert extra_keys == {"draws", "chains", "tune", "target_accept"}
    _, params, extra = ns["coerce_model_params"](
        "dynamic_reg",
        {"draws": 200, "chains": 2, "tune": 100, "target_accept": 0.9, "trend": True},
    )
    assert extra == {"draws": 200, "chains": 2, "tune": 100, "target_accept": 0.9}
    assert params.get("trend") is True
    for knob in extra:
        assert knob not in params


def test_catalog_params_stub_does_not_leak_into_sys_modules():
    """The linear_reg stub must not remain in sys.modules after the helper returns."""
    before = {name: sys.modules.get(name) for name in _STUB_MODULE_NAMES}
    _catalog_params_ns()
    after = {name: sys.modules.get(name) for name in _STUB_MODULE_NAMES}
    assert after == before
    leaked = sys.modules.get("py_parsnip.models.linear_reg")
    if leaked is not None:
        factory = getattr(leaked, "linear_reg", None)
        assert factory is not None
        spec = factory()
        assert hasattr(spec, "set_engine"), (
            "_catalog_params_ns left a stub linear_reg in sys.modules; "
            "later tests that call linear_reg().set_engine(...) fail."
        )


# ---------------------------------------------------------------------------
# #217 — classification_only override (dashboard defaults mode=regression)
# ---------------------------------------------------------------------------


def test_discrim_models_are_classification_only():
    only = _classification_only()
    missing = [m for m in ("discrim_linear", "discrim_quad") if m not in only]
    assert not missing, (
        f"classification_only_models is missing {missing}. The dashboard "
        "defaults mode='regression'; the sklearn discrim engine raises "
        "ValueError on anything else, so every dashboard LDA/QDA fit would "
        "crash without this override."
    )
    for keep in ("naive_bayes", "logistic_bayes"):
        assert keep in only


# ---------------------------------------------------------------------------
# #217 — Space image unlocks adam_reg
# ---------------------------------------------------------------------------


def test_space_image_is_py311_with_smooth_and_nlopt_cap():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in text, (
        "smooth (adam_reg) requires Python >= 3.11. The previous "
        "python:3.10-slim image could not install it."
    )
    assert "FROM python:3.10" not in text
    assert '"numpy>=2"' in text
    assert "numpy>=1.25.0,<2.0.0" not in text
    assert '"smooth>=1.0.8,<1.1"' in text or "smooth>=1.0.8,<1.1" in text
    assert '"nlopt<2.8"' in text or "nlopt<2.8" in text, (
        "nlopt>=2.8 declares numpy>=2 and would drop NumPy 1.x resolves "
        "for the [adam] extra. The image keeps the <2.8 cap so it matches "
        "that extra; nlopt 2.7.x installs on NumPy 2."
    )
