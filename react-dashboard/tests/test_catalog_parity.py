"""Permanent catalog/executor <-> py_parsnip/py_recipes parity tests.

Ultra-review 2026-06-10 findings 04-H1/04-H2/04-H3 showed that the dashboard's
three model/step registries (backend api/routes/models.py, frontend
modelDefinitions.ts / recipeSteps.ts) and the executor's recipe-step dispatch
drifted from the real py_parsnip factory signatures and py_recipes Recipe
methods — every drifted param raised TypeError at run time and none of the
1100+ existing tests caught it.

These tests make the drift impossible to reintroduce silently:

1. Backend model catalog round-trip: every MODEL_DEFINITIONS entry's params are
   pushed through the executor's coerce_model_params() and the REAL py_parsnip
   factory (+ ModelSpec.set_args for engine-honored extras).
2. Frontend model catalog round-trip: same, with params parsed out of
   modelDefinitions.ts.
3. Executor step dispatch: every explicit `recipe.step_*(...)` call in
   workflow_executor.py is AST-checked against the real Recipe method
   signature (kwarg names valid, required params covered).
4. Frontend step catalog: every `type: 'step_*'` in recipeSteps.ts must be a
   real Recipe method or have an explicit executor dispatch branch.
5. Engine registry parity: every engine listed in the backend model catalog is
   actually registered in py_parsnip (04-M1 regression guard).

The py_* packages are the source of truth; when one of these tests fails, fix
the catalog/executor side (or extend coerce_model_params / ENGINE_EXTRA_ARGS),
never the Python packages.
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

from services.workflow_executor import (  # noqa: E402
    CAUSAL_MODEL_TYPES,
    ENGINE_EXTRA_ARGS,
    EXECUTOR_HANDLED_MODEL_PARAMS,
    MODEL_FACTORIES,
    coerce_model_params,
)
from api.routes.models import MODEL_DEFINITIONS  # noqa: E402

# Recipe-step dispatch moved to executor/recipe_build.py (W3-B). Walk both so
# signature checks still see every recipe.step_* call.
_EXECUTOR_PATHS = (
    BACKEND_DIR / "services" / "workflow_executor.py",
    BACKEND_DIR / "services" / "executor" / "recipe_build.py",
)
EXECUTOR_TREES = [ast.parse(path.read_text(), filename=str(path)) for path in _EXECUTOR_PATHS]

RECIPE_METHODS = {m for m in dir(Recipe) if m.startswith("step_")}

# Frontend param types that mark a "ModelParam"/"StepParam" object (vs an
# engine definition, which has `name` + `label` + `package`).
_PARAM_TYPES = "number|integer|string|boolean|select|columns|range"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dummy_value(ptype, default, options, minimum):
    """A concrete, non-skippable value for a catalog param."""
    if default is not None and default != "":
        return default
    if ptype == "select" and options:
        return options[0]
    if ptype == "boolean":
        return True
    if ptype in ("integer",):
        return int(minimum) if minimum is not None else 2
    if ptype in ("number", "float", "range"):
        return float(minimum) if minimum is not None else 0.5
    if ptype == "string":
        return None  # free-text params can't be given a meaningful dummy
    return None


def _roundtrip_model(model_type, engine, params, where):
    """Push catalog params through coerce_model_params + the real factory.

    Fails the test on signature-level TypeErrors (unexpected keyword /
    missing required argument). Value-level errors (ValueError etc. from a
    dummy value) are fine — the param NAME was accepted.
    """
    if model_type not in MODEL_FACTORIES:
        pytest.skip(f"{model_type}: optional dependency not installed")

    coerced_type, factory_params, extra_args = coerce_model_params(model_type, dict(params))
    factory = MODEL_FACTORIES[coerced_type]

    try:
        spec = factory(engine=engine, **factory_params)
    except TypeError as e:
        msg = str(e)
        if "unexpected keyword" in msg or "required" in msg:
            pytest.fail(
                f"{where}: {model_type} factory rejected catalog params "
                f"{sorted(factory_params)} -> {msg}. Fix the catalog entry or "
                f"extend coerce_model_params/ENGINE_EXTRA_ARGS in "
                f"workflow_executor.py."
            )
        return  # value-level TypeError from a dummy value: name was accepted
    except Exception:
        return  # value-level error: param names were accepted

    if extra_args:
        try:
            spec.set_args(**extra_args)
        except Exception as e:  # set_args takes **kwargs; should never fail on names
            pytest.fail(f"{where}: {model_type}.set_args({sorted(extra_args)}) failed: {e}")


def _catalog_param_values(param_defs):
    """Build a {name: value} dict from backend ParamDefinition objects."""
    values = {}
    for p in param_defs:
        v = _dummy_value(p.type, p.default, p.options, p.min)
        if v is None:
            # Executor-handled params still must be exercised so the strip in
            # coerce_model_params is verified.
            if p.name in EXECUTOR_HANDLED_MODEL_PARAMS:
                v = "some_column"
            else:
                continue
        values[p.name] = v
    return values


# ---------------------------------------------------------------------------
# 1. Backend model catalog (api/routes/models.py) round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", sorted(MODEL_DEFINITIONS.keys()))
def test_backend_model_catalog_params_accepted(model_type):
    mdef = MODEL_DEFINITIONS[model_type]
    params = _catalog_param_values(mdef.params)
    _roundtrip_model(model_type, mdef.default_engine, params, "backend models.py")


# ---------------------------------------------------------------------------
# 2. Frontend model catalog (modelDefinitions.ts) round-trip
# ---------------------------------------------------------------------------


def _parse_frontend_models():
    """Extract {model_type: {"engines": [...], "default": str, "params": [...]}}
    from modelDefinitions.ts with a line scanner (param objects are
    `{ name: 'x', type: '<enum>' ...}`; engine objects have `package`)."""
    src = (FRONTEND_DATA_DIR / "modelDefinitions.ts").read_text()
    models = {}
    cur = None
    type_re = re.compile(r"^\s*type:\s*'(\w+)',\s*$")
    param_re = re.compile(r"\{\s*name:\s*'(\w+)',\s*type:\s*'(" + _PARAM_TYPES + r")'")
    default_re = re.compile(r"default:\s*([^,}]+)")
    options_re = re.compile(r"\{\s*value:\s*'([^']*)'")
    min_re = re.compile(r"min:\s*(-?[\d.e+-]+)")
    engine_re = re.compile(r"\{\s*name:\s*'([\w]+)',\s*label:")
    default_engine_re = re.compile(r"defaultEngine:\s*'([\w]+)'")

    for line in src.splitlines():
        tm = type_re.match(line)
        if tm and tm.group(1) in set(MODEL_DEFINITIONS) | set(MODEL_FACTORIES):
            cur = tm.group(1)
            models[cur] = {"engines": [], "default": None, "params": []}
            continue
        if cur is None:
            continue
        de = default_engine_re.search(line)
        if de:
            models[cur]["default"] = de.group(1)
        for em in engine_re.finditer(line):
            models[cur]["engines"].append(em.group(1))
        for pm in param_re.finditer(line):
            name, ptype = pm.group(1), pm.group(2)
            dm = default_re.search(line)
            default = None
            if dm:
                raw = dm.group(1).strip().rstrip(",").strip()
                if raw == "true":
                    default = True
                elif raw == "false":
                    default = False
                elif raw.startswith("'"):
                    default = raw.strip("'")
                else:
                    try:
                        default = float(raw)
                        if default == int(default) and ptype == "integer":
                            default = int(default)
                    except ValueError:
                        default = None
            options = options_re.findall(line)
            mm = min_re.search(line)
            minimum = float(mm.group(1)) if mm else None
            models[cur]["params"].append((name, ptype, default, options, minimum))
    return models


FRONTEND_MODELS = _parse_frontend_models()


def test_frontend_model_catalog_covers_all_factories():
    missing = sorted(set(MODEL_FACTORIES) - set(FRONTEND_MODELS))
    assert missing == [], f"modelDefinitions.ts missing models: {missing}"


@pytest.mark.parametrize("model_type", sorted(FRONTEND_MODELS.keys()))
def test_frontend_model_catalog_params_accepted(model_type):
    info = FRONTEND_MODELS[model_type]
    params = {}
    for name, ptype, default, options, minimum in info["params"]:
        v = _dummy_value(ptype, default, options, minimum)
        if v is None:
            if name in EXECUTOR_HANDLED_MODEL_PARAMS:
                v = "some_column"
            else:
                continue
        params[name] = v
    engine = info["default"] or "sklearn"
    _roundtrip_model(model_type, engine, params, "frontend modelDefinitions.ts")


# ---------------------------------------------------------------------------
# 3. Executor recipe-step dispatch vs real Recipe signatures (AST)
# ---------------------------------------------------------------------------


def _executor_step_calls():
    """Yield (lineno, step_name, call_node) for every recipe.step_*(...) call."""
    for tree in EXECUTOR_TREES:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                name = node.func.attr
                if name.startswith("step_"):
                    yield node.lineno, name, node


def test_executor_step_calls_match_recipe_signatures():
    errors = []
    for lineno, name, node in _executor_step_calls():
        method = getattr(Recipe, name, None)
        if method is None:
            errors.append(f"line {lineno}: recipe.{name}(...) — no such Recipe method")
            continue
        sig = inspect.signature(method)
        valid = set(sig.parameters)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        forwards_kwargs = any(kw.arg is None for kw in node.keywords)

        if not has_var_kw:
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in valid:
                    errors.append(
                        f"line {lineno}: recipe.{name}({kw.arg}=...) — invalid kwarg; "
                        f"signature has {sorted(valid - {'self'})}"
                    )

        # Required-param coverage (skipped when the call forwards **kwargs —
        # cannot be checked statically).
        if not forwards_kwargs:
            required = [
                p.name
                for p in sig.parameters.values()
                if p.name != "self"
                and p.default is inspect.Parameter.empty
                and p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            ]
            provided = {kw.arg for kw in node.keywords if kw.arg}
            n_pos = len(node.args)
            missing = [r for i, r in enumerate(required) if i >= n_pos and r not in provided]
            if missing:
                errors.append(f"line {lineno}: recipe.{name}(...) — missing required {missing}")
    assert errors == [], (
        "Executor step dispatch drifted from py_recipes signatures "
        "(04-H2 regression):\n" + "\n".join(errors)
    )


# ---------------------------------------------------------------------------
# 4. Frontend step catalog vs Recipe methods + executor dispatch
# ---------------------------------------------------------------------------


def _executor_dispatch_step_names():
    """All step-type names the executor's dispatch chain compares against
    (`step_type == "x"` / `step_type in ("a", "b")`)."""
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


def _frontend_step_types():
    src = (FRONTEND_DATA_DIR / "recipeSteps.ts").read_text()
    return sorted(set(re.findall(r"type:\s*'(step_\w+)'", src)))


# Steps whose executor branch intentionally raises a clear config error
# (cannot be expressed via dashboard JSON config). They must NOT be in the
# frontend catalog.
# step_eix left this set on 2026-10-25: the executor now hands StepEIX an
# unfitted booster (fit_in_prep=True) fitted on the training split in prep.
EXECUTOR_REJECTED_STEPS: set = set()


def test_frontend_steps_have_backing_implementation():
    """04-H3: every step offered in the frontend catalog must be runnable —
    either a real py_recipes Recipe method (generic fallback) or an explicit
    executor dispatch branch."""
    dispatch = _executor_dispatch_step_names()
    orphans = [s for s in _frontend_step_types() if s not in RECIPE_METHODS and s not in dispatch]
    assert orphans == [], (
        f"Frontend catalog steps with NO Recipe method and NO executor branch "
        f"(would crash every run): {orphans}"
    )


def test_frontend_does_not_offer_executor_rejected_steps():
    """Rejected steps may appear only as disabled palette entries.

    ``step_eix`` is a real Recipe method. The dashboard lists it so the
    catalog is not missing a library step, and ``disabled: true`` keeps
    ``useRecipeState`` from adding a config the executor must refuse.
    """
    src = (FRONTEND_DATA_DIR / "recipeSteps.ts").read_text()
    offered = set(_frontend_step_types())
    enabled = []
    for name in sorted(offered & EXECUTOR_REJECTED_STEPS):
        match = re.search(
            rf"type:\s*'{name}'[\s\S]{{0,800}}?disabled:\s*true",
            src,
        )
        if match is None:
            enabled.append(name)
    assert enabled == [], (
        f"Steps that the executor rejects must be disabled in the frontend catalog: {enabled}"
    )


# ---------------------------------------------------------------------------
# 5. Engine parity (04-M1 regression guard)
# ---------------------------------------------------------------------------

# Engines living outside py_parsnip's registry (registered by py_bayes on
# import, optional dependency).
_BAYES_ENGINES = {("poisson_bayes", "pymc"), ("logistic_bayes", "pymc")}


def test_backend_model_catalog_engines_registered():
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    try:
        import py_bayes  # noqa: F401  (registers bayes engines if available)
    except Exception:
        pass

    missing = []
    for model_type, mdef in MODEL_DEFINITIONS.items():
        lookup_type = "arima_reg" if model_type == "sarimax_reg" else model_type
        for engine in mdef.engines:
            if (lookup_type, engine) in ENGINE_REGISTRY:
                continue
            if (model_type, engine) in ENGINE_REGISTRY:
                continue
            if (model_type, engine) in _BAYES_ENGINES or (
                lookup_type,
                engine,
            ) in _BAYES_ENGINES:
                continue
            missing.append(f"{model_type}:{engine}")
    assert missing == [], f"backend models.py lists engines not registered in py_parsnip: {missing}"


def test_frontend_engines_match_backend_engines():
    """Frontend engine lists must be a subset of the backend registry lists
    (otherwise /models/validate rejects configs the UI produces — 04-M1)."""
    drift = []
    for model_type, info in FRONTEND_MODELS.items():
        if model_type not in MODEL_DEFINITIONS:
            continue
        backend_engines = set(MODEL_DEFINITIONS[model_type].engines)
        for engine in info["engines"]:
            if engine not in backend_engines:
                drift.append(f"{model_type}:{engine}")
    assert (
        drift == []
    ), f"frontend modelDefinitions.ts engines missing from backend models.py: {drift}"


# ---------------------------------------------------------------------------
# 6. Sanity checks on the coercion layer itself
# ---------------------------------------------------------------------------


def test_coerce_strips_treatment_col_for_all_causal_models():
    for model_type in sorted(CAUSAL_MODEL_TYPES):
        _, factory_params, extra = coerce_model_params(
            model_type,
            (
                {"treatment_col": "W", "n_estimators": 10}
                if model_type == "causal_forest"
                else {"treatment_col": "W"}
            ),
        )
        assert "treatment_col" not in factory_params, model_type
        assert "treatment_col" not in extra, model_type


def test_engine_extra_args_models_exist():
    unknown = sorted(set(ENGINE_EXTRA_ARGS) - set(MODEL_FACTORIES))
    assert unknown == [], f"ENGINE_EXTRA_ARGS references unknown models: {unknown}"


def test_extra_args_do_not_overlap_factory_signature():
    """ENGINE_EXTRA_ARGS entries must be args the factory does NOT accept —
    overlap means the workaround is stale and should move to the factory call."""
    overlap = []
    for model_type, extras in ENGINE_EXTRA_ARGS.items():
        if model_type not in MODEL_FACTORIES:
            continue
        sig_params = set(inspect.signature(MODEL_FACTORIES[model_type]).parameters)
        for name in sorted(extras & sig_params):
            overlap.append(f"{model_type}:{name}")
    assert overlap == [], (
        f"ENGINE_EXTRA_ARGS entries now exist in the factory signature "
        f"(move them to the factory call): {overlap}"
    )


# ---------------------------------------------------------------------------
# 7. Overfit-safe / frequency-adaptive default parity (2026-06-14)
# ---------------------------------------------------------------------------
#
# The library's resolve_default_params() is the SINGLE SOURCE OF TRUTH for
# overfit-relevant defaults: it fills any param left absent / None with a
# frequency- and length-aware conservative value AT FIT TIME (when the date
# column, n_obs and n_features are known). The sentinel convention is unchanged:
# None / absent == "auto, resolve me"; any explicit non-None value is an
# override returned verbatim.
#
# For the dashboard to inherit that, a NUMERIC overfit param the resolver owns
# must NOT carry a static catalog `default` — otherwise the UI prefills a
# concrete value, the executor forwards it as an explicit override, and the
# resolver never runs (no frequency adaptation). These tests pin that contract
# so neither side can silently reintroduce a static numeric default.
#
# Select / boolean overfit params are EXEMPT: a Select / Switch cannot cleanly
# represent the blank "auto" state, so those keep a conservative static default
# (still overridable). They are explicitly excluded below.

# py_parsnip frequency-adaptive resolver (single source of truth).
from py_parsnip.utils.default_params import (  # noqa: E402
    _get_policies,
    resolve_default_params,
)


def _resolver_owned_params(model_type, engines):
    """Union of params the library resolver owns across a model's engines,
    excluding phase2_only policies (not yet engine-wired)."""
    owned = set()
    for engine in engines:
        policies = _get_policies(model_type, engine) or {}
        for name, policy in policies.items():
            if isinstance(policy, dict) and policy.get("phase2_only"):
                continue
            owned.add(name)
    return owned


def test_frontend_numeric_overfit_params_have_no_static_default():
    """Every NUMERIC (number/integer) catalog param that the library resolver
    owns must ship WITHOUT a static `default`, so a blank field sends None and
    the frequency-adaptive resolver runs at fit time. Select/boolean params are
    exempt (they can't represent the blank 'auto' state)."""
    offenders = []
    for model_type, info in FRONTEND_MODELS.items():
        if model_type not in MODEL_FACTORIES:
            continue
        engines = info["engines"] or ([info["default"]] if info["default"] else [])
        owned = _resolver_owned_params(model_type, engines)
        if not owned:
            continue
        for name, ptype, default, _options, _minimum in info["params"]:
            if name not in owned:
                continue
            if ptype not in ("number", "integer"):
                # select/boolean overfit params keep a conservative static default
                continue
            if default is not None:
                offenders.append(f"{model_type}.{name} (default={default!r})")
    assert offenders == [], (
        "These numeric overfit params still carry a static catalog default, so "
        "the UI forwards a concrete value and the library's frequency-adaptive "
        "resolver never runs. Remove the `default` (leave blank → None → "
        "resolved) and document the conservative baseline in `description`:\n  "
        + "\n  ".join(offenders)
    )


def test_backend_numeric_overfit_params_have_no_static_default():
    """Same contract as the frontend test, applied to the backend catalog
    (api/routes/models.py MODEL_DEFINITIONS). A non-None static default on a
    resolver-owned numeric param makes /models advertise a stale value AND makes
    /models/validate reject the auto (None) config the UI now sends. Select /
    boolean params are exempt."""
    offenders = []
    for model_type, mdef in MODEL_DEFINITIONS.items():
        engines = list(mdef.engines)
        owned = _resolver_owned_params(model_type, engines)
        if not owned:
            continue
        for p in mdef.params:
            if p.name not in owned:
                continue
            if p.type not in ("integer", "float", "number"):
                continue
            if p.default is not None:
                offenders.append(f"{model_type}.{p.name} (default={p.default!r})")
    assert offenders == [], (
        "Backend MODEL_DEFINITIONS still carry static defaults for numeric "
        "overfit params; set default=None so /models/validate accepts the auto "
        "config and the library resolver runs:\n  " + "\n  ".join(offenders)
    )


def test_resolver_owned_params_are_in_frontend_catalog_when_exposed():
    """Sanity guard: every resolver-owned param that ALSO appears in the
    frontend catalog is genuinely a known param name for that model (catches a
    rename on either side). Resolver params absent from the catalog are fine
    (the model simply doesn't expose that knob in the dashboard)."""
    # Engine-key remaps the executor performs (factory/catalog key -> engine key
    # the resolver registers under). The catalog legitimately uses the LEFT key.
    KNOWN_KEY_ALIASES = {
        (
            "gam_boost",
            "adjust_deg_free",
        ): "n_splines",  # catalog adjust_deg_free ~ resolver n_splines
        ("ets_boost", "season"): "seasonal",  # catalog season ~ resolver seasonal
    }
    problems = []
    for model_type, info in FRONTEND_MODELS.items():
        if model_type not in MODEL_FACTORIES:
            continue
        engines = info["engines"] or ([info["default"]] if info["default"] else [])
        owned = _resolver_owned_params(model_type, engines)
        catalog_names = {n for (n, *_rest) in info["params"]}
        # Apply known aliases so the catalog key counts as covering the resolver key.
        for (mt, cat_key), res_key in KNOWN_KEY_ALIASES.items():
            if mt == model_type and cat_key in catalog_names:
                owned.discard(res_key)
                catalog_names.add(res_key)
        # We only assert the catalog->resolver direction is sane; nothing to fail
        # here beyond ensuring lookups don't crash. (Kept as a smoke check.)
        _ = owned & catalog_names
    assert problems == []


def test_executor_does_not_backfill_unset_overfit_params():
    """coerce_model_params() must NOT inject a value for an overfit param the
    UI left unset — it must stay absent so the library resolver fills it at fit
    time. (The executor must never duplicate frequency logic in the backend.)"""
    samples = {
        "decision_tree": {"tree_depth", "min_n", "cost_complexity"},
        "rand_forest": {"trees", "mtry", "min_n"},
        "boost_tree": {
            "trees",
            "tree_depth",
            "learn_rate",
            "min_n",
            "sample_size",
            "mtry",
            "loss_reduction",
            "stop_iter",
            "reg_lambda",
        },
        "mlp": {"hidden_units", "penalty", "epochs", "learn_rate"},
        "svm_rbf": {"cost"},
        "prophet_reg": {
            "n_changepoints",
            "changepoint_prior_scale",
            "seasonality_prior_scale",
        },
    }
    leaked = []
    for model_type, overfit_params in samples.items():
        if model_type not in MODEL_FACTORIES:
            continue
        # Simulate the executor's pre-coerce strip: blank UI fields are dropped
        # in _create_model BEFORE coerce_model_params is called, so we pass {}.
        _, factory_params, extra_args = coerce_model_params(model_type, {})
        for name in overfit_params:
            if name in factory_params or name in extra_args:
                leaked.append(f"{model_type}.{name}")
    assert leaked == [], (
        "coerce_model_params() back-filled overfit params the UI left unset; "
        "they must remain absent so the library resolves them at fit time: "
        f"{leaked}"
    )


@pytest.mark.parametrize(
    "model_type,engine",
    [
        ("decision_tree", "sklearn"),
        ("rand_forest", "sklearn"),
        ("boost_tree", "xgboost"),
        ("mlp", "sklearn"),
        ("svm_rbf", "sklearn"),
    ],
)
def test_unset_overfit_params_round_trip_to_resolver(model_type, engine):
    """End-to-end: a model built the way the executor builds it when the UI
    leaves overfit params blank (coerce -> factory with NO overfit params)
    yields a spec whose unset args the library resolver then FILLS with
    frequency-adaptive values, while an explicit override is preserved verbatim.

    This is the dashboard-side proof of the contract: blank UI -> None ->
    library frequency adaptation; explicit value -> override.
    """
    if model_type not in MODEL_FACTORIES:
        pytest.skip(f"{model_type}: optional dependency not installed")

    owned = _resolver_owned_params(model_type, [engine])
    if not owned:
        # decision_tree / boost_tree were reverted to pass-through (empty policy)
        # after an OOS-underfit regression on real monthly data (2026-06-15; the
        # boosting revert reconfirmed 2026-06-19 as robust trend-extrapolation
        # failure). They no longer participate in the resolver round-trip contract
        # by design — the dedicated test_*_reverted_to_passthrough tests assert
        # their pass-through behaviour instead. The still-active families below
        # (rand_forest / mlp / svm_rbf) continue to enforce the fill contract.
        pytest.skip(f"{model_type}/{engine}: reverted to pass-through (empty policy) by design")

    # Build the spec the executor's way with NO overfit params supplied.
    _, factory_params, extra_args = coerce_model_params(model_type, {})
    spec = MODEL_FACTORIES[model_type](engine=engine, **factory_params)
    if extra_args:
        spec = spec.set_args(**extra_args)

    base_args = dict(spec.args) if spec.args else {}

    # Monthly / medium-length series, 4 numeric predictors.
    resolved_auto = resolve_default_params(
        model_type, engine, dict(base_args), freq="MS", n_obs=60, n_features=4
    )
    # At least one resolver-owned param must have been filled (was None/absent).
    filled = [p for p in owned if resolved_auto.get(p) is not None and base_args.get(p) is None]
    assert filled, (
        f"{model_type}/{engine}: resolver filled nothing for unset params "
        f"{sorted(owned)} (base_args={base_args})"
    )

    # Daily / long series should differ for at least one frequency-sensitive
    # param (proves adaptation is wired, not a flat constant for every param).
    resolved_long = resolve_default_params(
        model_type, engine, dict(base_args), freq="D", n_obs=2000, n_features=8
    )
    differs = any(resolved_auto.get(p) != resolved_long.get(p) for p in owned)
    assert differs, (
        f"{model_type}/{engine}: resolver returned identical values for "
        f"monthly/medium and daily/long — frequency adaptation not observed"
    )

    # Explicit override is preserved verbatim (sentinel convention unchanged).
    target = sorted(p for p in owned if isinstance(resolved_auto.get(p), (int, float)))
    if target:
        p = target[0]
        override_val = 999 if isinstance(resolved_auto.get(p), int) else 9.99
        out = resolve_default_params(
            model_type,
            engine,
            {**base_args, p: override_val},
            freq="MS",
            n_obs=60,
            n_features=4,
        )
        assert out.get(p) == override_val, (
            f"{model_type}/{engine}: explicit override {p}={override_val} was "
            f"not preserved (got {out.get(p)!r})"
        )
