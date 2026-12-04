"""
Core sensitivity dispatcher.

Provides the single ``sensitivity()`` free function used by all attachment
methods on ``ModelFit`` / ``WorkflowFit`` / ``NestedWorkflowFit`` /
``WorkflowSet``. The dispatcher:

1. Validates the requested method.
2. Constructs a :class:`PreprocessBridge` for the fit.
3. Resolves user-facing variable names to baked column bindings.
4. Applies the perturb-strategy fallback rules.
5. Hands off to the engine registry.
"""

from typing import Any, Optional, Sequence
import inspect
import logging
import time
import warnings

import pandas as pd

from py_sensitivity.caveats import sensitivity_caveats
from py_sensitivity.engines import ENGINE_REGISTRY
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge
from py_sensitivity.result import SensitivityResult

logger = logging.getLogger(__name__)

# Methods supported by the dispatcher.
SUPPORTED_METHODS = frozenset(
    {
        "pfi",
        "pdp",
        "pdp_2d",
        "ice",
        "ale",
        "ale_2d",
        "oat",
        "tornado",
        "elasticity",
        "morris",
        "h_statistic",
    }
)

# Default perturb strategy per method. See the integration plan for the
# rationale behind each choice. Overridden to "raw" for every method when the
# fit is a raw-path time-series fit and ``perturb`` is not passed.
_DEFAULT_PERTURB = {
    "pfi": "baked",
    "pdp": "raw",
    "pdp_2d": "baked",
    "ice": "raw",
    "ale": "baked",
    "ale_2d": "baked",
    "morris": "raw",
    "oat": "raw",
    "tornado": "raw",
    "elasticity": "raw",
    "h_statistic": "baked",
}


# Methods whose engines accept only perturb='baked'. They keep the table
# default on time-series fits, so they still raise IncompatibleMethodError there.
_BAKED_ONLY = frozenset({"pdp_2d", "ale_2d", "h_statistic"})

# Methods that always shock the raw primary column and re-bake it.
_RAW_ONLY_ON_RECIPE = frozenset({"oat", "tornado", "elasticity"})


# Arguments the dispatcher itself supplies to every engine. They are not
# method options, so they are excluded when the allow-list is read from an
# engine's signature.
_DISPATCHER_ARGS = frozenset(
    {
        "fit",
        "bridge",
        "data",
        "target",
        "bindings",
        "perturb",
        "n_repeats",
        "sample_size",
        "random_state",
        "n_jobs",
    }
)

# Keys the MCP tool (py_mcp/tools/sensitivity.py) sends to every method as one
# shared bag. Methods without such an option ignore them, as before.
_SHARED_BAG_KWARGS = frozenset(
    {
        "grid_resolution",
        "n_bins",
        "n_trajectories",
        "shock_pct",
    }
)


def allowed_method_kwargs(method: str) -> frozenset:
    """
    Keyword options ``sensitivity(method=...)`` accepts through ``**method_kwargs``.

    Read from the engine's own signature (its named parameters, minus the ones
    the dispatcher supplies and the ``**`` catch-all), so the list follows the
    engine and cannot drift. The MCP shared-bag keys are accepted for every
    method.
    """
    engine = ENGINE_REGISTRY[method]
    own = {
        name
        for name, param in inspect.signature(engine).parameters.items()
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        and name not in _DISPATCHER_ARGS
    }
    return frozenset(own | _SHARED_BAG_KWARGS)


def _check_method_kwargs(method: str, method_kwargs: dict) -> None:
    """Raise ``SensitivityError`` for a keyword the method does not take.

    A keyword passed as ``None`` means "not set" and is not checked, so a
    caller that sends one shared keyword set to every method (for example the
    dashboard's ``groups=None``) keeps working; a misspelt key with a value
    still raises.
    """
    supplied = {k for k, v in method_kwargs.items() if v is not None}
    unknown = sorted(supplied - allowed_method_kwargs(method))
    if unknown:
        raise SensitivityError(
            f"Unknown keyword argument(s) for method {method!r}: {unknown}. "
            f"Allowed: {sorted(allowed_method_kwargs(method))}."
        )


def sensitivity(
    fit: Any,
    data: pd.DataFrame,
    method: str = "pfi",
    variables: Optional[Sequence[str]] = None,
    target: Optional[str] = None,
    perturb: Optional[str] = None,
    *,
    n_repeats: int = 10,
    sample_size: Optional[int] = None,
    history_buffer: Optional[pd.DataFrame] = None,
    exclude_deterministic: bool = True,
    exclude_features: Optional[Sequence[str]] = None,
    random_state: Optional[int] = 42,
    n_jobs: int = 1,
    caveats: bool = True,
    **method_kwargs: Any,
) -> SensitivityResult:
    """
    Run a sensitivity analysis on a fitted model.

    Parameters
    ----------
    fit:
        A ``ModelFit`` or ``WorkflowFit`` (or anything that exposes the
        same ``predict``/``fit_data`` surface).
    data:
        Raw evaluation DataFrame including the outcome column.
    method:
        Which sensitivity method to run; one of :data:`SUPPORTED_METHODS`
        (``'pfi'``, ``'pdp'``, ``'pdp_2d'``, ``'ice'``, ``'ale'``,
        ``'ale_2d'``, ``'oat'``, ``'tornado'``, ``'elasticity'``,
        ``'morris'``, ``'h_statistic'``).
    variables:
        User-facing variable names to score. ``None`` = all resolvable
        non-deterministic variables.
    target:
        Outcome column name. If ``None``, attempts to read it from the
        workflow's formula or from a ``_target`` attribute on ``data``.
    perturb:
        Perturbation strategy: ``'baked'`` or ``'raw'``. Defaults are
        method-specific (PFI defaults to ``'baked'``), except that a raw-path
        time-series fit defaults to ``'raw'`` for every method except the
        baked-only ``pdp_2d``, ``ale_2d`` and ``h_statistic``. An explicit
        value always wins. Datetime columns of ``data`` are never default
        variables on a fit with no recipe, and naming one in ``variables``
        raises ``SensitivityError``. A ``'raw'`` request on
        a workflow with no time-series engine, no history-dependent
        steps and no constructed columns (a formula interaction or an
        ``I()`` term) runs as ``'baked'``; it warns only when ``'raw'``
        was passed explicitly. Constructed columns stay on ``'raw'`` so
        the preprocessor rebuilds them.
    n_repeats:
        Permutation repeats for PFI (default 10).
    sample_size:
        Optional subsample of ``data`` to speed up the run.
    history_buffer:
        Required when ``perturb='raw'`` AND the workflow contains
        history-dependent steps (lag/rolling). Falls back to the workflow's
        stored ``_raw_training_data`` when ``None``.
    exclude_deterministic:
        Drop calendar-derived features (Fourier / date / holiday) from the
        sweep. Default True.
    exclude_features:
        Explicit blocklist of user-facing names to drop.
    random_state:
        Seed for reproducibility.
    n_jobs:
        Forwarded to the underlying engine where supported.
    caveats:
        Keyword-only, default ``True``. Run :func:`sensitivity_caveats` on
        ``data`` after the engine finishes and store the result in
        ``metadata['caveats']`` (engine caveats first, such as Morris
        ``morris_off_support``, then correlated-feature, small-sample and
        sparse-ALE-bin findings). ``metadata['caveats_scanned']`` is set to
        ``True`` so the MCP layer does not scan twice. An empty list means
        scanned and clean. Pass ``caveats=False`` to skip the scan, which is
        quadratic in the number of features; the metadata then holds only
        what the engine wrote. A failure inside the scan is logged at debug
        level and never breaks the result. ``caveats`` is a core option, not
        an engine option, so it is not in :func:`allowed_method_kwargs`.
    **method_kwargs:
        Method options, forwarded to the selected engine. A key the method
        does not take raises :class:`SensitivityError` naming the allowed keys
        (see :func:`allowed_method_kwargs`).
    """
    if method not in SUPPORTED_METHODS:
        raise SensitivityError(
            f"Method {method!r} is not supported in this phase. "
            f"Supported methods: {sorted(SUPPORTED_METHODS)}"
        )

    _check_method_kwargs(method, method_kwargs)

    # Resolve perturb strategy
    perturb_requested = perturb is not None
    if perturb is not None and perturb not in ("baked", "raw"):
        raise SensitivityError(f"Invalid perturb={perturb!r}. Use 'baked' or 'raw'.")

    # Construct the bridge once; engines reuse it.
    bridge = PreprocessBridge(fit, history_buffer=history_buffer)

    if perturb is None:
        # Raw-path time-series fits cannot be scored on baked columns.
        perturb = (
            "raw"
            if (bridge.is_raw_path() and method not in _BAKED_ONLY)
            else _DEFAULT_PERTURB.get(method, "baked")
        )

    # Apply the silent fallback for raw on a non-TS workflow with no history.
    # The shock engines always shock the raw column and re-bake, so on a recipe
    # fit their run is raw whatever is requested; skip the fallback there.
    if not (method in _RAW_ONLY_ON_RECIPE and bridge.has_recipe):
        perturb = _maybe_fallback_to_baked(perturb, bridge, warn=perturb_requested)

    # Resolve target column
    target = target or _infer_target(fit, data)
    if target is None:
        raise SensitivityError("Could not infer target column. Pass target='...' explicitly.")

    _check_outcome_variables(
        fit, bridge, method, perturb, variables, exclude_features, method_kwargs.get("groups")
    )

    # Resolve variables
    bindings = bridge.resolve_variables(
        user_names=variables,
        exclude_deterministic=exclude_deterministic,
        exclude_features=exclude_features,
        data=data,
    )
    if not bindings:
        raise SensitivityError(
            "No variables resolved for sensitivity analysis. "
            "Check that variables=... matches columns the workflow was fit on."
        )

    if (
        perturb == "baked"
        and method not in _BAKED_ONLY
        and bridge.has_constructed_columns()
        and all(binding.primary_column in data.columns for binding in bindings)
    ):
        # A baked edit of x1 leaves the column x1:x2 at its observed values,
        # so the parents look unused. Rebuild from the raw inputs instead.
        warnings.warn(
            "perturb='baked' leaves constructed columns "
            f"{bridge.constructed_columns()} at their observed values, so this "
            "run uses perturb='raw' and rebuilds them from the raw inputs.",
            UserWarning,
            stacklevel=2,
        )
        perturb = "raw"

    # Dispatch to engine
    engine = ENGINE_REGISTRY[method]

    if n_jobs not in (None, 1) and not _engine_accepts_n_jobs(engine):
        warnings.warn(
            f"{method}: n_jobs={n_jobs!r} is ignored; this method runs in one process.",
            UserWarning,
            stacklevel=2,
        )

    start = time.perf_counter()
    result = engine(
        fit=fit,
        bridge=bridge,
        data=data,
        target=target,
        bindings=bindings,
        perturb=perturb,
        n_repeats=n_repeats,
        sample_size=sample_size,
        random_state=random_state,
        n_jobs=n_jobs,
        **method_kwargs,
    )
    duration_ms = int((time.perf_counter() - start) * 1000)

    # Stamp run metadata
    result.metadata.setdefault("duration_ms", duration_ms)
    result.metadata.setdefault("excluded_features", list(exclude_features or []))
    result.metadata.setdefault("exclude_deterministic", exclude_deterministic)
    result.metadata.setdefault("target", target)

    if caveats:
        _attach_caveats(result, method, data, bindings, target, method_kwargs)

    return result


def _attach_caveats(
    result: SensitivityResult,
    method: str,
    data: pd.DataFrame,
    bindings: Sequence[Any],
    target: str,
    method_kwargs: dict,
) -> None:
    """Store suitability caveats on ``result.metadata['caveats']``.

    Engine caveats stay first. The scan never breaks a valid result: on any
    failure ``caveats_scanned`` is left unset so a downstream layer may retry.
    """
    try:
        engine_caveats = list(result.metadata.get("caveats") or [])
        scanned = sensitivity_caveats(
            method,
            data,
            features=[b.name for b in bindings],
            target=target,
            n_bins=method_kwargs.get("n_bins"),
        )
        result.metadata["caveats"] = engine_caveats + scanned
        result.metadata["caveats_scanned"] = True
    except Exception as exc:  # never let a caveat scan break a valid result
        logger.debug("sensitivity caveats unavailable: %s", exc)


# ---------------------------------------------------------------------- #
# Helpers                                                                #
# ---------------------------------------------------------------------- #


def _check_outcome_variables(
    fit: Any,
    bridge: PreprocessBridge,
    method: str,
    perturb: str,
    variables: Optional[Sequence[str]],
    exclude_features: Optional[Sequence[str]],
    groups: Any,
) -> None:
    """
    Refuse the outcome column as an analysed variable where it is meaningless.

    The outcome is what the model predicts, so it is not a column of the
    baked feature matrix: perturbing it there changes nothing and used to
    report an importance of exactly 0. One case is meaningful and stays
    allowed: a raw perturbation on a recipe that builds at least one fitted
    model input from the outcome (``step_lag`` on the outcome). There the raw
    outcome column is shuffled or shocked and re-baked, the lagged features
    move, and the result measures how much the model leans on the outcome's
    own history. A run is raw when ``perturb`` resolved to ``'raw'``, and
    always for the engines that perturb the raw column whatever ``perturb``
    says (``oat`` / ``tornado`` / ``elasticity`` on a recipe fit, ``morris``).
    """
    excluded = set(exclude_features or [])
    outcomes = bridge.outcome_names()
    named = [(n, "variables=") for n in (variables or []) if n not in excluded]
    if isinstance(groups, dict):
        for members in groups.values():
            named.extend((m, "groups=") for m in members)
    bad = [(n, where) for n, where in named if n in outcomes]
    if not bad:
        return

    names = sorted({n for n, _ in bad})
    where = " / ".join(sorted({w for _, w in bad}))
    derived = bridge.outcome_derived_columns()
    try:
        from py_sensitivity.engines._common import estimator_feature_columns, extract_estimator

        fit_cols = estimator_feature_columns(fit, extract_estimator(fit))
    except Exception:
        fit_cols = None
    if fit_cols is not None:
        derived = [c for c in derived if c in set(fit_cols)]

    if not derived:
        raise SensitivityError(
            f"{where} names the outcome column {names}. The outcome is what the "
            f"model predicts and this fit builds no model input from it, so it "
            f"is not an input to the model and cannot be a sensitivity variable "
            f"(method={method!r}, perturb={perturb!r}). Drop it from {where}."
        )
    if perturb == "raw" or method in _RAW_ONLY_ON_RECIPE or method == "morris":
        return
    raise SensitivityError(
        f"{where} names the outcome column {names}, which is not a column of the "
        f"baked feature matrix that method={method!r} with perturb={perturb!r} "
        f"perturbs. To measure the features the recipe builds from the outcome, "
        f"either name them directly ({derived[:10]}{' ...' if len(derived) > 10 else ''}), "
        f"or use perturb='raw', which perturbs the raw outcome column and re-bakes."
    )


def _engine_accepts_n_jobs(engine: Any) -> bool:
    """True when the engine names ``n_jobs`` rather than swallowing it in ``**``."""
    parameter = inspect.signature(engine).parameters.get("n_jobs")
    if parameter is None:
        return False
    return parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)


def _maybe_fallback_to_baked(perturb: str, bridge: PreprocessBridge, warn: bool = True) -> str:
    """
    When ``perturb='raw'`` is requested on a fit that is not raw-path, has no
    history-dependent steps, and has no constructed columns, fall back to
    ``'baked'``. On a plain formula ``y ~ x1 + x2`` the two strategies score
    the same columns. A formula interaction or an ``I()`` term stays on raw:
    a baked edit would hold that column at its observed values. The warning
    is emitted only when the caller asked for ``perturb='raw'``
    (``warn=True``). A method whose default is ``'raw'`` falls back quietly.
    """
    if perturb != "raw":
        return perturb
    if bridge.is_raw_path():
        return perturb
    if bridge.required_history() > 0:
        return perturb
    # x1 and x1:x2 are not the same column. Falling back to a baked edit
    # would hold the interaction at its observed values.
    if bridge.has_constructed_columns():
        return perturb
    if not warn:
        return "baked"

    warnings.warn(
        "perturb='raw' requested on a non-time-series workflow with no "
        "history-dependent recipe steps; falling back to perturb='baked' "
        "(functionally identical, but cheaper).",
        UserWarning,
        stacklevel=3,
    )
    return "baked"


def _infer_target(fit: Any, data: pd.DataFrame) -> Optional[str]:
    """
    Best-effort target inference.

    Order of attempts:
    1. ``fit.formula`` left-hand side ("y ~ x1+x2" -> "y").
    2. ``fit.pre`` if it is a string formula (same parse).
    3. ``fit.workflow.formula`` (some Workflow shapes store it here).
    4. Recipe formula via ``fit.pre.recipe.formula``.
    5. ``fit.fit_data['outcome_col']`` for the bare ModelFit case.
    6. ``ModelFit.blueprint.roles['outcome']`` (canonical for raw fits).
    7. ``ModelFit.blueprint.formula`` left-hand side.
    """
    # 1. Workflow-level formula attr
    formula = getattr(fit, "formula", None)
    if isinstance(formula, str) and "~" in formula:
        return formula.split("~")[0].strip()

    # 2. fit.pre as formula
    pre = getattr(fit, "pre", None)
    if isinstance(pre, str) and "~" in pre:
        return pre.split("~")[0].strip()

    # 3. workflow.formula nested
    workflow = getattr(fit, "workflow", None)
    if workflow is not None:
        wf_formula = getattr(workflow, "formula", None)
        if isinstance(wf_formula, str) and "~" in wf_formula:
            return wf_formula.split("~")[0].strip()

    # 4. Recipe formula
    if pre is not None:
        recipe_obj = getattr(pre, "recipe", None)
        if recipe_obj is not None:
            rec_formula = getattr(recipe_obj, "formula", None)
            if isinstance(rec_formula, str) and "~" in rec_formula:
                return rec_formula.split("~")[0].strip()

    # 5. fit_data fallback
    model_fit = getattr(fit, "fit", fit)
    fit_data = getattr(model_fit, "fit_data", None) or {}
    outcome = fit_data.get("outcome_col") or fit_data.get("target_col")
    if outcome:
        return outcome

    # 6 + 7. Inspect the blueprint directly (canonical for bare ModelFit)
    blueprint = getattr(model_fit, "blueprint", None)
    if blueprint is not None:
        roles = getattr(blueprint, "roles", None)
        if roles is not None:
            outcomes = roles.get("outcome")
            if outcomes:
                return next(iter(outcomes))

        bp_formula = getattr(blueprint, "formula", None)
        if isinstance(bp_formula, str) and "~" in bp_formula:
            return bp_formula.split("~")[0].strip()

    return None
