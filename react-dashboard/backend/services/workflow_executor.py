"""
Workflow Executor Service
Executes py-tidymodels workflows with real model training and evaluation.
"""

import ast as _ast
import gc
import importlib
import json
import logging
import math
import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import traceback

import pandas as pd
import numpy as np

try:  # private pandas helper that to_dict("records") itself uses
    from pandas.core.dtypes.cast import maybe_box_native
except ImportError:  # pragma: no cover - frame_records then uses to_dict
    maybe_box_native = None

# orjson is a C-speed JSON serializer that handles numpy scalars/arrays natively
# (with OPT_SERIALIZE_NUMPY) and writes NaN/Inf as JSON ``null`` per RFC 8259,
# so save_results() can serialize the raw result dict in a single C pass instead
# of rebuilding the whole structure in Python first. Optional: if it is not
# importable we transparently fall back to the stdlib ``json`` path below.
try:  # pragma: no cover - exercised via fallback only when orjson is absent
    import orjson

    _HAS_ORJSON = True
except ImportError:  # pragma: no cover
    orjson = None
    _HAS_ORJSON = False

# py-tidymodels imports
from py_core.catalog import list_models
from py_workflows import Workflow
from py_workflows.parallel_utils import parallel_map, validate_n_jobs
from services.postprocessor_payload import adjust_output_records, postprocessor_kwargs
from py_workflowsets import WorkflowSet, WorkflowSetResults
from py_workflowsets.workflow_set import global_resamples_from_group_splits

# Re-export. catalog_params lazy-imports MODEL_FACTORIES, so this import
# must stay at module level and must not be inside coerce's call path.
from services.catalog_params import (  # noqa: E402
    CAUSAL_MODEL_TYPES,
    ENGINE_EXTRA_ARGS,
    EXECUTOR_HANDLED_MODEL_PARAMS,
    _parse_int_list,
    coerce_model_params,
)
from services.date_window import apply_date_window  # noqa: E402
from services.as_of import (  # noqa: E402
    apply_as_of,
    exclude_vintage_from_roles,
    repeated_dates_without_as_of,
)
from services.csv_dates import parse_date_like_columns  # noqa: E402
from services.executor.recipe_build import create_recipe
from services.executor.result_serialize import serialize_execution_results
from services.executor.classification import (
    accuracy_rows,
    add_classification_test_columns,
    is_classification_fit,
    predict_test,
)
from services.executor.tune_dispatch import dispatch_fit_and_tune

from py_parsnip.quantile_mode import parse_quantile_levels
from py_recipes import Recipe
from py_rsample import (
    initial_time_split,
    time_series_cv,
    vfold_cv,
    initial_split,
    time_series_nested_cv,
    time_series_global_cv,
    group_vfold_cv,
    purged_cv,
    combinatorial_purged_cv,
    walk_forward_cv,
    sliding_index,
    sliding_period,
)
from py_tune import (
    tune_grid,
    fit_resamples,
    finalize_workflow,
    INT_PARAMS as _TUNE_INT_PARAMS,
)
from py_tune.bayes import BayesControl
from py_tune.sim_anneal import SimAnnealControl
from py_tune.genetic import GeneticControl
from py_tune.racing import RaceControl
from py_yardstick import (
    metric_set,
    rmse,
    mae,
    mape,
    smape,
    r_squared,
    adjusted_r_squared,
    rse,
    mase,
    mda,
    rsq_trad,
    durbin_watson,
)

# SHAP integration (optional - may require shap package)
try:
    from py_interpret.shap_engine import ShapEngine

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Metric registry for unified metric handling
from services.metric_registry import (
    normalize_metric_name,
    create_metric_set_from_names,
    get_metric_function,
    is_rankable_metric,
)

logger = logging.getLogger(__name__)


def _missing_sign_cell(value: Any) -> bool:
    try:
        return value is pd.NA or value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


_NATIVE_CELL_TYPES = frozenset({str, int, float, bool, type(None)})


def _column_cells(column: pd.Series) -> List[Any]:
    """One column's cells exactly as ``to_dict("records")`` puts them in a row.

    ``to_dict`` iterates each column and passes object and extension cells
    through ``maybe_box_native``. Numpy numbers go through ``tolist`` (the same
    Python ``int``/``float``/``bool`` values), text columns are read in one call
    instead of cell by cell, and a text column holding only built-in types skips
    the boxing, which leaves those values unchanged.
    """
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        return column.to_numpy().tolist()
    if dtype == np.dtype(object) or isinstance(dtype, pd.StringDtype):
        cells = column.to_numpy(dtype=object).tolist()
        if set(map(type, cells)) <= _NATIVE_CELL_TYPES:
            return cells
        return list(map(maybe_box_native, cells))
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return list(map(maybe_box_native, column))
    return list(column)


def frame_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """``frame.to_dict("records")``, built column by column.

    The records are the exact ``to_dict("records")`` result (same values and
    types, ``pd.Timestamp`` kept), built from one list per column instead of
    row tuples. A frame with duplicate column names uses ``to_dict`` itself.

    The cyclic garbage collector is paused meanwhile. Every output row holds a
    ``pd.Timestamp``, which the collector tracks, so each row dict is tracked
    too, and building a few hundred thousand of them otherwise triggers repeated
    collections that rescan the growing list. The rows hold no reference
    cycles, so pausing the collector frees nothing late.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        if maybe_box_native is None or not frame.columns.is_unique or frame.shape[1] == 0:
            return frame.to_dict("records")
        columns = frame.columns.tolist()
        cells = [_column_cells(frame.iloc[:, i]) for i in range(len(columns))]
        return [dict(zip(columns, row)) for row in zip(*cells)]
    finally:
        if was_enabled:
            gc.enable()


def compose_model_id(frame: pd.DataFrame) -> List[str]:
    """Build ``"<wflow_id> | <model>"`` for every row, column-wise.

    Same strings as the old ``frame.apply(lambda r: f"{r.get('wflow_id', 'wf')}
    | {r.get('model', 'model')}", axis=1)``, which built a row Series per
    output row. A frame with no non-numeric column keeps the row-wise path,
    because there ``apply`` upcasts every row to one numeric dtype.
    """
    if frame.select_dtypes(exclude="number").shape[1] == 0:
        return frame.apply(
            lambda r: f"{r.get('wflow_id', 'wf')} | {r.get('model', 'model')}",
            axis=1,
        ).tolist()
    n_rows = len(frame)
    wflow_ids = frame["wflow_id"].tolist() if "wflow_id" in frame.columns else ["wf"] * n_rows
    models = frame["model"].tolist() if "model" in frame.columns else ["model"] * n_rows
    return [f"{wf} | {model}" for wf, model in zip(wflow_ids, models)]


def coefficient_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """Serialize coefficient rows, turning unset sign cells into JSON null.

    ``attach_sign_columns`` stores a missing expected sign as ``pd.NA``.
    A dataframe round-trip turns that into ``NaN``, and orjson's string
    fallback would otherwise persist the literal ``<NA>``.
    """
    if frame is None or len(frame) == 0:
        return []
    records = frame_records(frame)
    for record in records:
        for column in ("expected_sign", "sign_consistent"):
            if column in record and _missing_sign_cell(record[column]):
                record[column] = None
    return records


class _RecipeStepConfigError(ValueError):
    """A configured recipe step is invalid (unknown type or missing required
    param).  Always a hard config error: propagated regardless of the
    strict_recipe_steps policy so the backend never silently runs a different
    recipe than the one the user configured (GAP-03/USE-01)."""


_EIX_ENGINES = ("xgboost", "lightgbm")


def _build_eix_booster(step_params: Dict[str, Any]):
    """Build the UNFITTED booster a dashboard step_eix fits inside prep().

    Params: ``engine`` ('xgboost' | 'lightgbm', default xgboost), ``trees``
    (default 50) and ``tree_depth`` (default 3). Raises _RecipeStepConfigError
    for an unknown engine or a missing optional dependency.
    """
    engine = str(step_params.get("engine") or "xgboost").lower()
    trees = int(step_params.get("trees", 50))
    depth = int(step_params.get("tree_depth", 3))
    if engine not in _EIX_ENGINES:
        raise _RecipeStepConfigError(
            f"step_eix engine must be one of {list(_EIX_ENGINES)}, got '{engine}'"
        )
    try:
        if engine == "xgboost":
            from xgboost import XGBRegressor

            return XGBRegressor(n_estimators=trees, max_depth=depth, random_state=0, n_jobs=1)
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=trees, max_depth=depth, random_state=0, n_jobs=1, verbose=-1
        )
    except ImportError as e:
        raise _RecipeStepConfigError(
            f"step_eix engine '{engine}' is not installed on this server: {e}"
        ) from e


# Named selectors the frontend may send. Mapping the string to the real
# py_recipes selector callable preserves the user's *outcome-inclusion*
# intent -- collapsing every selector to None (the old behaviour) lost the
# difference between all_numeric (includes the outcome) and
# all_numeric_predictors (excludes it). See findings 19#2 / 38#2. Module-level
# (not tied to a WorkflowExecutor instance) so the bake-preview endpoint
# (api/routes/recipes.py) can share the exact same resolution the real
# executor uses instead of maintaining a second, drifting implementation.
SELECTOR_NAMES = {
    "all_predictors",
    "all_numeric_predictors",
    "all_nominal_predictors",
    "all_numeric",
    "all_nominal",
    "all_outcomes",
    "all_float",
    "all_integer",
    "all_string",
    "all_datetime",
}


def resolve_selector_name(name: str):
    """Return the py_recipes selector callable for a named selector.

    Raises:
        ValueError: if ``name`` is not a known selector. Callers that want
        the step's own default must omit the selector key entirely (empty
        columns_config → None) rather than passing an unknown name.
    """
    if name not in SELECTOR_NAMES:
        raise ValueError(
            f"Unknown column selector '{name}'. " f"Valid selectors: {sorted(SELECTOR_NAMES)}"
        )
    try:
        import py_recipes.selectors as _sel

        fn = getattr(_sel, name, None)
        if fn is None:
            raise ValueError(
                f"Selector '{name}' is listed but not importable from py_recipes.selectors"
            )
        # Selectors are zero-arg factories returning a callable selector.
        return fn()
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not resolve selector '{name}': {e}") from e


def parse_columns_config(columns_config: Dict[str, Any]):
    """Convert the frontend's column selector format to py_recipes format.

    Shared by the real executor (WorkflowExecutor._parse_columns delegates
    here) and the bake-preview endpoint, so a preview can never show
    different columns than the run it's previewing.

    Frontend sends:
      - {"all_of": ["col1", "col2"]} -> ["col1", "col2"]
      - {"columns": ["col1", "col2"]} -> ["col1", "col2"] (explicit pick)
      - {"selector": "all_numeric_predictors"} -> the real selector callable
      - {"type": "pattern_combo", "include_contains": [...], ...} ->
        a make_pattern_selector(**filtered) callable
      - {} -> None (use the step's own default)

    Unknown named selectors raise ValueError (they used to silently fall
    back to None / step defaults, which silently changed the recipe).

    py_recipes expects:
      - columns=["col1", "col2"] for specific columns
      - columns=<selector callable> for a named selector
      - columns=None for the step's default applicable columns
    """
    if not columns_config:
        return None

    if isinstance(columns_config, dict) and columns_config.get("type") == "pattern_combo":
        from py_recipes import make_pattern_selector

        _pattern_keys = (
            "include_contains",
            "include_starts_with",
            "include_ends_with",
            "exclude_contains",
            "exclude_starts_with",
            "exclude_ends_with",
        )
        filtered: Dict[str, Any] = {}
        for key in _pattern_keys:
            value = columns_config.get(key)
            if value:
                filtered[key] = value
        if "include_combine" in columns_config:
            filtered["include_combine"] = columns_config["include_combine"]
        if "ignore_case" in columns_config:
            filtered["ignore_case"] = columns_config["ignore_case"]
        return make_pattern_selector(**filtered)

    if "all_of" in columns_config:
        cols = columns_config["all_of"]
        return cols if cols else None

    if "columns" in columns_config:
        cols = columns_config["columns"]
        return cols if cols else None

    if "selector" in columns_config:
        sel_name = columns_config["selector"]
        if not isinstance(sel_name, str) or not sel_name:
            raise ValueError(
                f"Invalid selector value {sel_name!r}; expected a non-empty selector name"
            )
        return resolve_selector_name(sel_name)

    if isinstance(columns_config, list):
        return columns_config if columns_config else None

    if isinstance(columns_config, str):
        return resolve_selector_name(columns_config)

    return None


def _generic_recipe_step(recipe, step_type, step_params, outcome_col, cols=None):
    """GAP-07: best-effort generic dispatch for recipe steps that exist as Recipe
    methods but lack an explicit branch in the dispatcher.

    Introspects the method signature and forwards only the matching params from
    ``step_params`` (plus ``outcome`` and the resolved ``columns``/``column``
    selection when accepted). This lets the dashboard run the ~19 steps the
    catalog offered but the explicit chain did not handle, without silently
    substituting a different recipe: if the method does not exist,
    ``AttributeError`` is raised so the caller surfaces a clear config error;
    if the call fails (bad params), the caller's ``except Exception`` surfaces
    it. Never fabricates or silently drops a step.

    Returns the updated recipe.
    """
    import inspect

    method = getattr(recipe, step_type, None)
    if method is None or not callable(method):
        raise AttributeError(f"Recipe has no method '{step_type}'")
    accepted = set(inspect.signature(method).parameters.keys())
    kwargs = {k: v for k, v in (step_params or {}).items() if k in accepted}
    ignored = sorted(set(step_params or {}) - accepted)
    if ignored:
        # Surface rather than silently drop params the step does not take, so a
        # mistyped or stale config is visible in the run's warnings.
        warnings.warn(
            f"{step_type}: ignoring parameters it does not accept: {ignored}",
            UserWarning,
            stacklevel=2,
        )
    if "outcome" in accepted and "outcome" not in kwargs and outcome_col:
        kwargs["outcome"] = outcome_col
    if cols is not None:
        if "columns" in accepted and "columns" not in kwargs:
            kwargs["columns"] = cols
        elif "column" in accepted and "column" not in kwargs and len(cols) == 1:
            kwargs["column"] = cols[0]
    return method(**kwargs)


def _instantiate_two_stage_selector(name: str, outcome: str, params: dict):
    """Build a recipe-step instance for ``step_select_two_stage`` from a catalog name."""
    key = (name or "").strip().lower().replace("step_select_", "").replace("step_", "")
    extra = params or {}
    threshold = extra.get("first_threshold", extra.get("threshold"))
    if key in ("vif",):
        from py_recipes.steps.advanced_selection import StepVif

        kwargs = {"outcome": outcome}
        if threshold not in (None, ""):
            kwargs["threshold"] = float(threshold)
        return StepVif(**kwargs)
    if key in ("corr", "correlation", "select_corr"):
        from py_recipes.steps.feature_selection import StepSelectCorr

        kwargs = {"outcome": outcome}
        if threshold not in (None, ""):
            kwargs["threshold"] = float(threshold)
        return StepSelectCorr(**kwargs)
    if key in ("pvalue", "p_value"):
        from py_recipes.steps.advanced_selection import StepPvalue

        kwargs = {"outcome": outcome}
        if threshold not in (None, ""):
            kwargs["threshold"] = float(threshold)
        return StepPvalue(**kwargs)
    if key in ("lasso",):
        from py_recipes.steps.lasso_selection import StepSelectLasso

        return StepSelectLasso(
            outcome=outcome,
            cv_type=extra.get("cv_type", extra.get("second_cv_type", "timeseries")),
            top_n=extra.get("second_top_n") or extra.get("top_n"),
        )
    if key in ("ridge",):
        from py_recipes.steps.practical_selection import StepSelectRidge

        return StepSelectRidge(
            outcome=outcome, top_n=extra.get("second_top_n") or extra.get("top_n")
        )
    raise ValueError(
        f"Unknown two-stage selector {name!r}. Use vif, corr, pvalue, lasso, or ridge."
    )


def _collect_selected_features(fitted_workflows: dict) -> dict:
    """R-X03: per-workflow recipe selection rollup for the dashboard payload."""
    out = {}
    for wf_id, fit in (fitted_workflows or {}).items():
        getter = getattr(fit, "selected_features", None)
        if not callable(getter):
            continue
        try:
            feats = getter()
        except Exception:
            continue
        if feats:
            out[str(wf_id)] = feats
    return out


# The step_date catalog entry (data/recipeSteps.ts) offers preset MODE tokens
# ('all'/'basic'/'week'/'seasonal') rather than a library-valid feature list.
# Sent verbatim, py_recipes.StepDate now raises (it used to silently iterate
# the string character-by-character and produce zero features). Translate the
# presets into real feature lists here so the catalog's UI keeps working.
_STEP_DATE_FEATURE_PRESETS = {
    "all": ["year", "month", "day", "dayofweek", "quarter", "week", "is_weekend"],
    "basic": ["year", "month", "day"],
    "week": ["week", "dayofweek", "is_weekend"],
    "seasonal": ["quarter", "month"],
}


def resolve_step_date_features(features):
    """Translate a step_date catalog preset token (or pass through an already
    explicit list/None) into a library-valid `features` list."""
    if isinstance(features, str):
        return _STEP_DATE_FEATURE_PRESETS.get(features, [features])
    return features


def _ts_cv_window_kwargs(step_params: dict) -> dict:
    """Collect optional time_series_cv-style windowing kwargs the dashboard may
    send for CV-bearing feature-selection steps (cv_initial / cv_assess / cv_skip
    / cv_slice_limit / cv_window). Only keys actually present (and non-None) are
    returned, so each step's own defaults apply when the user leaves them blank.
    """
    out = {}
    for k in ("cv_initial", "cv_assess", "cv_skip", "cv_slice_limit", "cv_window"):
        v = (step_params or {}).get(k, None)
        if v is not None and v != "":
            out[k] = v
    return out


def _coerce_slice_limit(value: Any) -> Optional[int]:
    """Normalize the dashboard's walk-forward ``slices`` value into the
    ``slice_limit`` argument expected by ``time_series_cv`` / its group variants.

    The frontend sends ``cv.slices`` (the "Number of Slices" control). The
    library treats ``slice_limit=None`` as "all computable folds", so any
    absent / blank / non-positive value collapses to ``None`` rather than a
    misleading 0-fold cap. A valid positive value is returned as ``int``.
    """
    if value is None or value == "":
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _coerce_gap(value: Any) -> Any:
    """Purge / embargo / min_train value: a row or date count (int) or a period
    string such as "2 weeks" (passed through for the library to parse)."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    return int(text) if text.lstrip("-").isdigit() else text


def _coerce_rebalance(value: Any) -> Any:
    """walk_forward_cv ``rebalance``: "weekly"/"monthly"/"quarterly" or a positive
    int (every n-th unique date). Digit strings from JSON forms become ints."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return value


def _fit_one_standard_workflow(item: Tuple[str, Any, pd.DataFrame]) -> Tuple[str, Any]:
    """Fit one standard-path workflow. Module-level so loky can pickle it."""
    wf_id, wf, train_frame = item
    return wf_id, wf.fit(train_frame)


def resolve_standard_fit_workers(n_jobs: int, n_workflows: int) -> int:
    """Workers for a standard multi-model fit.

    One workflow stays in-process (a lone large tree still uses its own
    threads). Several workflows resolve ``n_jobs`` the way ``validate_n_jobs``
    does, including the cap at the workflow count.
    """
    if n_workflows <= 1:
        return 1
    return validate_n_jobs(n_jobs, n_workflows, verbose=False)


def prefit_standard_workflows(
    workflows: Dict[str, Any],
    train_data: pd.DataFrame,
    n_jobs: int,
    effective_workers: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, BaseException]]:
    """Fit standard-path workflows on ``train_data`` when more than one worker runs.

    Returns ``(fits_by_id, errors_by_id)``. An empty fits dict means the caller
    should fit each workflow itself (sequential path, or a single workflow).
    """
    items = list(workflows.items())
    if effective_workers is None:
        effective_workers = resolve_standard_fit_workers(n_jobs, len(items))
    if effective_workers <= 1 or len(items) <= 1:
        return {}, {}

    packed = [(wf_id, wf, train_data) for wf_id, wf in items]
    fitted_or_exc = parallel_map(
        _fit_one_standard_workflow,
        packed,
        n_jobs=effective_workers,
        return_exceptions=True,
        desc="Fitting workflows",
    )
    prefitted: Dict[str, Any] = {}
    errors: Dict[str, BaseException] = {}
    for (wf_id, _wf, _frame), result in zip(packed, fitted_or_exc):
        if isinstance(result, BaseException):
            errors[wf_id] = result
        else:
            prefitted[result[0]] = result[1]
    return prefitted, errors


def should_run_cv_metrics(
    cv_config: dict,
    has_tunable_params: bool,
    tuning_method: str = "",
) -> bool:
    """Decide whether the executor should run the CV-metrics (fit_resamples)
    pass. Pure helper — no side effects.

    H-P3-1: the CV-metrics pass used to be always on whenever ``cv.type`` was
    set, which made a 10-group linear_reg nested fit take ~3 min. Now gated
    on explicit opt-in:

    - ``cv.enabled`` is False → never run (hard override).
    - no CV type configured → never run.
    - at least one tunable param → run (grid/random/bayes need it).
    - tuning_method is ``fit_resamples`` (user explicitly asked for CV-only
      evaluation) → run.
    - ``cv.enabled`` is True (explicit) → run.
    - ``cv.type`` is ``time_series_cv`` → run (walk-forward validation was
      explicitly requested in the split panel; a walk-forward-only run with no
      tuning must still validate).
    - ``cv.include_cv_metrics`` is True → run.
    - otherwise → skip. Default is False so nested/global fits without
      tunables stay fast.
    """
    if cv_config.get("enabled") is False:
        return False
    cv_type = cv_config.get("type") or cv_config.get("cv_type")
    has_type = bool(cv_type)
    if not has_type:
        return False
    if has_tunable_params:
        return True
    if (tuning_method or "").lower() in ("fit_resamples", "resamples"):
        return True
    if cv_config.get("enabled") is True:
        return True
    # Walk-forward validation is an explicit opt-in from the split panel: when the
    # user configures time_series_cv there, the run should validate even without
    # tuning. The frontend sets enabled:true for this case, but infer it from the
    # type too so the walk-forward block is honoured regardless of the enabled flag.
    if cv_type == "time_series_cv":
        return True
    if bool(cv_config.get("include_cv_metrics", False)):
        return True
    return False


def _compute_expanded_test_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    wf_id: str,
    fit_mode: str = "standard",
    n_predictors: int = 1,
    y_train: Optional[pd.Series] = None,
) -> dict:
    """Compute expanded test metrics using all available regression metrics.

    Returns a dict suitable for appending to workflow_stats.
    """
    # Handle non-finite values: drop rows where either truth or prediction is
    # NaN or +/-inf. np.isfinite masking (rather than isna() alone) prevents an
    # inf prediction — which step_pct_change / log-transform inverses can emit —
    # from corrupting test RMSE/MAE into inf, matching the finite-value handling
    # used for train metrics. pd.to_numeric(errors="coerce") turns any
    # unparseable value into NaN so the isfinite check stays robust on object
    # dtypes.
    true_vals = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype="float64")
    pred_vals = pd.to_numeric(y_pred, errors="coerce").to_numpy(dtype="float64")
    mask = np.isfinite(true_vals) & np.isfinite(pred_vals)
    y_true_clean = y_true[mask].reset_index(drop=True)
    y_pred_clean = y_pred[mask].reset_index(drop=True)

    if len(y_true_clean) == 0:
        return {"wflow_id": wf_id, "model_id": wf_id, "fit_mode": fit_mode}

    residuals = y_true_clean - y_pred_clean

    metrics = {
        "wflow_id": wf_id,
        "model_id": wf_id,
        "fit_mode": fit_mode,
        # Core metrics
        "test_rmse": float(np.sqrt(np.mean(residuals**2))),
        "test_mae": float(np.mean(np.abs(residuals))),
        "test_rsq": float(
            1 - np.sum(residuals**2) / max(np.sum((y_true_clean - y_true_clean.mean()) ** 2), 1e-10)
        ),
    }

    # MAPE / SMAPE - handle zero actuals gracefully
    try:
        mape_result = mape(y_true_clean, y_pred_clean)
        metrics["test_mape"] = float(mape_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    try:
        smape_result = smape(y_true_clean, y_pred_clean)
        metrics["test_smape"] = float(smape_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    # RSE
    try:
        rse_result = rse(y_true_clean, y_pred_clean)
        metrics["test_rse"] = float(rse_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    # R-squared traditional
    try:
        rsq_trad_result = rsq_trad(y_true_clean, y_pred_clean)
        metrics["test_rsq_trad"] = float(rsq_trad_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    # Adjusted R-squared
    try:
        adj_r2_result = adjusted_r_squared(y_true_clean, y_pred_clean, n_predictors=n_predictors)
        metrics["test_adj_rsq"] = float(adj_r2_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    # MDA (Mean Directional Accuracy) - needs at least 2 points
    try:
        if len(y_true_clean) >= 2:
            mda_result = mda(y_true_clean, y_pred_clean)
            metrics["test_mda"] = float(mda_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    # MASE - needs training data
    if y_train is not None:
        try:
            mase_result = mase(y_true_clean, y_pred_clean, train=y_train)
            val = float(mase_result["value"].iloc[0])
            if not np.isnan(val):
                metrics["test_mase"] = val
        except (ValueError, ZeroDivisionError, KeyError, IndexError):
            pass

    # Durbin-Watson diagnostic (takes residuals, not truth/estimate)
    try:
        dw_result = durbin_watson(residuals)
        metrics["test_durbin_watson"] = float(dw_result["value"].iloc[0])
    except (ValueError, ZeroDivisionError, KeyError, IndexError):
        pass

    return metrics


# C4-server: maps the wide ``test_*`` keys produced by
# ``_compute_expanded_test_metrics`` onto the long-format ``metric`` names the
# rest of the stack (yardstick, extract_outputs(), results.py's
# ``_stat_value``/``_build_landscape_from_stats``) already uses for train-split
# rows. Keeping this table in sync with ``_compute_expanded_test_metrics`` is
# the only manual step when a new test_* key is added there.
_TEST_METRIC_KEY_TO_NAME: Dict[str, str] = {
    "test_rmse": "rmse",
    "test_mae": "mae",
    "test_mape": "mape",
    "test_smape": "smape",
    "test_rse": "rse",
    "test_rsq": "rsq",
    "test_rsq_trad": "rsq_trad",
    "test_adj_rsq": "adj_rsq",
    "test_mda": "mda",
    "test_mase": "mase",
    "test_durbin_watson": "durbin_watson",
}


def _test_metrics_to_long_rows(
    test_metrics: Dict[str, Any],
    group: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Expand a wide ``_compute_expanded_test_metrics()`` dict into long-format
    stats rows (``{metric, value, split, wflow_id, model_id, group}``).

    C4-server: the wide dict (``{wflow_id, model_id, test_rmse, test_mae, ...}``)
    is appended directly to ``stats``/``model_stats`` at every call site, but
    every downstream reader of ``stats`` (``results.py``'s ``_stat_value``,
    ``_build_landscape_from_stats``, the leaderboard) expects the SAME
    long-format contract that ``extract_outputs()`` emits for train-split rows:
    one row per metric with explicit ``metric``/``value``/``split`` columns.
    Without this expansion those readers can never find a ``split="test"`` row
    (the wide dict has no ``metric``/``value``/``split`` keys at all), so the
    leaderboard's test_rmse/rank always come back null even though the wide
    row is technically present in ``stats``. This returns the equivalent long
    rows *in addition to* (not instead of) the wide dict, which some callers
    (e.g. the standard-path ``SimpleResults.rank_results``) still read
    directly by column name.
    """
    wflow_id = test_metrics.get("wflow_id")
    model_id = test_metrics.get("model_id", wflow_id)
    rows: List[Dict[str, Any]] = []
    for key, metric_name in _TEST_METRIC_KEY_TO_NAME.items():
        if key not in test_metrics:
            continue
        value = test_metrics[key]
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            continue
        row = {
            "metric": metric_name,
            "value": float(value),
            "split": "test",
            "wflow_id": wflow_id,
            "model_id": model_id,
        }
        if group is not None:
            row["group"] = group
        rows.append(row)
    return rows


def _align_truth_to_conformal(
    cdf: pd.DataFrame,
    test_data: pd.DataFrame,
    target_col: str,
    group_column: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Align the real truth values to a conformal-prediction frame.

    The yardstick interval metrics (interval_coverage / interval_width /
    winkler_score) need the ground truth for each interval. ``conformal_predict``
    returns ``.pred``/``.pred_lower``/``.pred_upper`` (and possibly ``date`` /
    the group column) but NOT the outcome, so we recover it from ``test_data``.

    Alignment strategy (real values only — no fabrication):
      1. If both frames carry ``date`` (+ the group column when grouped), merge
         the truth on those keys (robust to per-group reordering by nested fits).
      2. Otherwise fall back to POSITIONAL alignment, but only when the row
         counts match exactly (true for split conformal on ``test_data``).
      3. If neither is reliable, return None so the caller skips calibration for
         this frame rather than computing coverage against misaligned truth.
    """
    if target_col is None or target_col not in test_data.columns:
        return None

    truth_source = test_data[[target_col]].copy()

    # Key-based merge when a shared date key exists.
    if "date" in cdf.columns and "date" in test_data.columns:
        keys = ["date"]
        merge_left = cdf[["date"]].copy()
        merge_right = test_data[["date", target_col]].copy()
        if group_column and group_column in cdf.columns and group_column in test_data.columns:
            keys = ["date", group_column]
            merge_left = cdf[["date", group_column]].copy()
            merge_right = test_data[["date", group_column, target_col]].copy()
        try:
            # Preserve cdf row order; drop duplicate keys to keep a 1:1 join.
            merge_right = merge_right.drop_duplicates(subset=keys)
            merged = merge_left.merge(merge_right, on=keys, how="left")
            truth = pd.to_numeric(merged[target_col], errors="coerce").to_numpy(dtype=float)
            if len(truth) == len(cdf) and not np.all(np.isnan(truth)):
                return truth
        except Exception:
            pass

    # Positional fallback — only valid when counts match exactly.
    if len(cdf) == len(truth_source):
        truth = pd.to_numeric(truth_source[target_col], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isnan(truth)):
            return truth

    return None


def _conformal_value_columns(cdf: pd.DataFrame) -> Optional[Tuple[str, str, str]]:
    """Resolve (pred, lower, upper) column names on a conformal frame."""
    pred_col = next(
        (c for c in (".pred", "prediction", "yhat", "forecast") if c in cdf.columns),
        None,
    )
    lower_col = next((c for c in (".pred_lower", "lower", "yhat_lower") if c in cdf.columns), None)
    upper_col = next((c for c in (".pred_upper", "upper", "yhat_upper") if c in cdf.columns), None)
    if lower_col is None or upper_col is None:
        return None
    return pred_col or lower_col, lower_col, upper_col


def _compute_interval_calibration(
    cdf: pd.DataFrame,
    truth: np.ndarray,
    alpha: float,
    model_id: str,
    wflow_id: str,
) -> Optional[Dict[str, Any]]:
    """Compute REAL interval-calibration metrics for one (model, alpha) frame.

    Uses the canonical yardstick implementations (no re-implementation):
    ``interval_coverage`` (empirical coverage), ``interval_width`` (mean width),
    and ``winkler_score`` (interval score). Returns a calibration record or None
    when the frame has no usable lower/upper columns or no valid rows.

    HONESTY HOLD: every number here is a yardstick metric on the run's real
    intervals and real truth — nothing is fabricated. ``nominal_coverage`` is the
    target ``1 - alpha`` so the frontend can plot empirical vs nominal.
    """
    from py_yardstick.metrics import (
        interval_coverage,
        interval_width,
        winkler_score,
    )

    cols = _conformal_value_columns(cdf)
    if cols is None:
        return None
    _, lower_col, upper_col = cols

    lower = pd.to_numeric(cdf[lower_col], errors="coerce").to_numpy(dtype=float)
    upper = pd.to_numeric(cdf[upper_col], errors="coerce").to_numpy(dtype=float)

    n = min(len(truth), len(lower), len(upper))
    if n == 0:
        return None
    truth_n, lower_n, upper_n = truth[:n], lower[:n], upper[:n]

    valid = ~(np.isnan(truth_n) | np.isnan(lower_n) | np.isnan(upper_n))
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None

    cov = interval_coverage(truth_n, lower_n, upper_n)["value"].iloc[0]
    width = interval_width(lower_n, upper_n)["value"].iloc[0]
    wink = winkler_score(truth_n, lower_n, upper_n, alpha=alpha)["value"].iloc[0]

    def _f(v):
        if v is None:
            return None
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv

    return {
        "model_id": model_id,
        "wflow_id": wflow_id,
        "alpha": float(alpha),
        "nominal_coverage": float(1.0 - alpha),
        "coverage": _f(cov),
        "interval_width": _f(width),
        "winkler_score": _f(wink),
        "n": n_valid,
    }


def _outcome_is_transformed(wf_fit, target_col: str, raw_data: pd.DataFrame) -> bool:
    """Return True if the fitted workflow's preprocessor changes the scale of the
    outcome column (e.g. a step_normalize / step_center / step_log that includes
    the target).

    Scale-mismatch bug (findings 19#1, 38#1): when a recipe transforms the
    outcome, the library's ``predict()`` and ``extract_outputs()`` both operate on
    the *baked* outcome scale, but the dashboard's test-split assembly was reading
    raw ``test_data[target]`` as the actuals. That mixes scales inside a single
    ``actuals`` column and makes test R²/RMSE meaningless. This helper detects the
    condition so the caller can bake the outcome to the prediction scale instead.

    Real check (no heuristics): bake a small slice of the raw data through the
    fitted preprocessor and compare the resulting target column to the raw target.
    If the values differ materially the outcome is transformed.
    """
    if not target_col or target_col not in raw_data.columns:
        return False
    pp = None
    try:
        pp = wf_fit.extract_preprocessor()
    except Exception:
        return False
    if pp is None or not hasattr(pp, "bake"):
        return False
    try:
        sample = raw_data.head(min(len(raw_data), 50))
        baked = pp.bake(sample)
    except Exception:
        return False
    if baked is None or target_col not in getattr(baked, "columns", []):
        # Outcome dropped/renamed by the recipe — predictions are on a different
        # representation than the raw target; treat as transformed so the caller
        # falls back to the baked-outcome path (or flags the inconsistency).
        return True
    try:
        raw_vals = pd.to_numeric(sample[target_col], errors="coerce").to_numpy(dtype=float)
        baked_vals = pd.to_numeric(baked[target_col], errors="coerce").to_numpy(dtype=float)
    except Exception:
        return False
    if len(raw_vals) == 0 or len(baked_vals) == 0:
        return False
    # step_lag and similar steps drop leading rows. That shortens the bake
    # without rescaling the outcome. Compare the overlapping tail.
    n = min(len(raw_vals), len(baked_vals))
    raw_vals = raw_vals[-n:]
    baked_vals = baked_vals[-n:]
    mask = ~(np.isnan(raw_vals) | np.isnan(baked_vals))
    if not mask.any():
        return False
    # Compare on a tolerance scaled to the raw target's spread.
    scale = np.nanstd(raw_vals[mask])
    tol = max(abs(scale) * 1e-6, 1e-9)
    return bool(np.max(np.abs(raw_vals[mask] - baked_vals[mask])) > tol)


def _baked_outcome_for_test(
    wf_fit, target_col: str, test_data: pd.DataFrame, n_rows: int
) -> Optional[np.ndarray]:
    """Return the test-split outcome on the *baked* (prediction) scale.

    Used when ``_outcome_is_transformed`` is True so that the single ``actuals``
    column stays internally consistent with ``fitted`` (predictions) across both
    train and test splits. Returns None (the caller then flags the mismatch)
    if the baked outcome cannot be produced — never fabricates values.
    """
    if not target_col or target_col not in test_data.columns:
        return None
    try:
        pp = wf_fit.extract_preprocessor()
    except Exception:
        return None
    if pp is None or not hasattr(pp, "bake"):
        return None
    try:
        baked = pp.bake(test_data)
    except Exception:
        return None
    if baked is None or target_col not in getattr(baked, "columns", []):
        return None
    vals = pd.to_numeric(baked[target_col], errors="coerce").to_numpy(dtype=float)
    if len(vals) == 0:
        return None
    # Tail-align with predictions (recipe steps such as step_lag drop leading rows).
    if len(vals) != n_rows:
        vals = vals[-n_rows:]
    if len(vals) != n_rows:
        return None
    return vals


def _extract_hyperparameters(source, model_id, wflow_id, model_type=None, group=None):
    """Extract hyperparameters from a fitted model's spec.args.

    ``source`` can be a WorkflowFit, ModelFit, Workflow (unfitted), or
    ModelSpec.  The function walks common attribute paths to locate
    ``spec.args`` and ``spec.engine``.

    Returns a list of stat-row dicts with ``metric`` prefixed by
    ``hyperparam_`` plus an ``engine`` row.
    """
    rows: list = []
    spec = None

    # Locate the ModelSpec from various container types
    try:
        if hasattr(source, "fit") and hasattr(source.fit, "spec"):
            # WorkflowFit -> ModelFit -> ModelSpec
            spec = source.fit.spec
        elif hasattr(source, "spec") and source.spec is not None:
            # Workflow (unfitted) or ModelFit directly
            spec = source.spec
    except Exception:
        pass

    if spec is None:
        return rows

    # Extract args (MappingProxyType -> dict)
    try:
        spec_args = dict(spec.args) if spec.args else {}
    except Exception:
        spec_args = {}

    for param_name, param_value in spec_args.items():
        # Convert non-JSON-safe values to string representation
        if param_value is None:
            safe_value = "None"
        elif isinstance(param_value, (int, float, bool)):
            safe_value = param_value
        elif isinstance(param_value, str):
            safe_value = param_value
        else:
            safe_value = str(param_value)

        row = {
            "metric": f"hyperparam_{param_name}",
            "value": safe_value,
            "split": "",
            "model_id": model_id,
            "model": model_type or getattr(spec, "model_type", ""),
            "wflow_id": wflow_id,
        }
        if group is not None:
            row["group"] = str(group)
        rows.append(row)

    # Also add engine as a stat row
    engine = getattr(spec, "engine", None)
    if engine:
        row = {
            "metric": "engine",
            "value": engine,
            "split": "",
            "model_id": model_id,
            "model": model_type or getattr(spec, "model_type", ""),
            "wflow_id": wflow_id,
        }
        if group is not None:
            row["group"] = str(group)
        rows.append(row)

    return rows


def _factories_from_catalog() -> Dict[str, Callable]:
    """Resolve ``list_models()`` factory paths to callables.

    The catalog row is ``name`` / ``engines`` / ``category`` / ``factory``.
    ``factory`` is a dotted path such as ``py_parsnip.linear_reg``. Optional
    extras leave a ``None`` export (neuralprophet, econml); those rows are
    omitted so the executor still imports. Callers keep a name-to-callable map.
    """
    factories: Dict[str, Callable] = {}
    for row in list_models():
        module_name, attr = str(row["factory"]).rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            factory = getattr(module, attr)
        except ImportError:
            continue
        if not callable(factory):
            continue
        factories[str(row["name"])] = factory
    return factories


# Callable projection of py_core.catalog.list_models(). Identity lives in
# catalog.json; this dict is only the imported factories.
MODEL_FACTORIES = _factories_from_catalog()
HAS_NEURALPROPHET = "neural_prophet_reg" in MODEL_FACTORIES
HAS_CAUSAL = "causal_forest" in MODEL_FACTORIES
HAS_META_LEARNERS = all(
    name in MODEL_FACTORIES
    for name in ("tlearner_reg", "slearner_reg", "xlearner_reg", "rlearner_reg")
)
BAYESIAN_AVAILABLE = "poisson_bayes" in MODEL_FACTORIES and "logistic_bayes" in MODEL_FACTORIES


class _ExpressionTransform:
    """Picklable transformation for ``step_mutate``: evaluates a pandas
    ``DataFrame.eval`` expression (e.g. ``"col_a * col_b"`` or
    ``"log(price)"``) against the recipe data.  A module-level class (not a
    lambda) so recipes containing it survive pickling for parallel fits."""

    # The expression arrives from an HTTP request. ``DataFrame.eval`` permits
    # attribute access and method calls (``col.to_csv('/path')`` writes a
    # file), so only a side-effect-free subset is allowed: column names,
    # numeric literals, arithmetic, comparisons, boolean logic and the
    # element-wise math functions pandas.eval supports, called by bare name.
    _ALLOWED_NODES = (
        _ast.Expression,
        _ast.BoolOp, _ast.And, _ast.Or,
        _ast.UnaryOp, _ast.Not, _ast.USub, _ast.UAdd, _ast.Invert,
        _ast.BinOp, _ast.Add, _ast.Sub, _ast.Mult, _ast.Div, _ast.FloorDiv,
        _ast.Mod, _ast.Pow, _ast.BitAnd, _ast.BitOr, _ast.BitXor,
        _ast.Compare, _ast.Eq, _ast.NotEq, _ast.Lt, _ast.LtE, _ast.Gt, _ast.GtE,
        _ast.Name, _ast.Load, _ast.Constant, _ast.Call,
    )
    _ALLOWED_FUNCS = frozenset({
        "sin", "cos", "tan", "exp", "log", "expm1", "log1p", "log10", "sqrt",
        "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan", "arccosh",
        "arcsinh", "arctanh", "abs", "arctan2",
    })
    _BACKTICK_RE = re.compile(r"`([^`]*)`")

    def __init__(self, expression: str):
        self.expression = expression
        self._validate(columns=None)

    def _validate(self, columns):
        """Raise ValueError unless the expression is in the safe subset.

        With ``columns=None`` only the syntax tree is checked; with a column
        list every bare name must be a column or an allowed function."""
        expr = self.expression
        col_names = None if columns is None else {str(c) for c in columns}
        backticked = set()

        def _swap(match):
            name = match.group(1)
            if col_names is not None and name not in col_names:
                raise ValueError(f"step_mutate expression {expr!r}: unknown column `{name}`")
            key = f"_bt{len(backticked)}_"
            backticked.add(key)
            return key

        rewritten = self._BACKTICK_RE.sub(_swap, expr)
        try:
            tree = _ast.parse(rewritten, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"step_mutate expression {expr!r} is not valid: {exc.msg}") from None
        func_nodes = set()
        for node in _ast.walk(tree):
            if not isinstance(node, self._ALLOWED_NODES):
                raise ValueError(
                    f"step_mutate expression {expr!r}: {type(node).__name__} is not allowed "
                    "(use column names, numbers, arithmetic, comparisons and "
                    "math functions such as log(x) or sqrt(x))"
                )
            if isinstance(node, _ast.Call):
                if (not isinstance(node.func, _ast.Name)
                        or node.func.id not in self._ALLOWED_FUNCS or node.keywords):
                    raise ValueError(
                        f"step_mutate expression {expr!r}: only these functions are allowed: "
                        f"{sorted(self._ALLOWED_FUNCS)}"
                    )
                func_nodes.add(id(node.func))
            if isinstance(node, _ast.Constant) and not isinstance(
                node.value, (int, float, complex, bool)
            ):
                raise ValueError(f"step_mutate expression {expr!r}: only numeric literals are allowed")
            if (isinstance(node, _ast.Name) and col_names is not None
                    and id(node) not in func_nodes and node.id not in backticked
                    and node.id not in col_names):
                raise ValueError(
                    f"step_mutate expression {expr!r}: unknown column '{node.id}'"
                )

    def __call__(self, df):
        self._validate(columns=df.columns)
        return df.eval(self.expression)

    def __repr__(self):  # pragma: no cover - debug nicety
        return f"_ExpressionTransform({self.expression!r})"


class WorkflowCancelled(Exception):
    """Raised when a dashboard workflow job is cooperatively cancelled mid-run."""


class WorkflowExecutor:
    """Executes py-tidymodels workflows from dashboard configuration."""

    def __init__(
        self,
        data_path: str,
        config: Dict[str, Any],
        results_dir: Path,
        on_progress: Optional[Callable[[float, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        """
        Initialize the workflow executor.

        Args:
            data_path: Path to the uploaded data file
            config: Workflow configuration from frontend
            results_dir: Directory to save results
            on_progress: Callback for progress updates (0-100, message)
            cancel_check: Optional zero-arg callable returning True when the
                job has been cancelled. Checked at progress checkpoints
                (ultrareview CANCEL-SOFT cooperative cancellation).
        """
        self.data_path = Path(data_path)
        self.config = config
        self.results_dir = results_dir
        self._cancel_check = cancel_check or (lambda: False)
        _user_progress = on_progress or (lambda p, m: None)

        def _progress_with_cancel(progress: float, message: str) -> None:
            self._raise_if_cancelled()
            _user_progress(progress, message)

        self.on_progress = _progress_with_cancel

        # Load data
        self.data = self._load_data()

        # 04-H4: causal models (causal_forest + meta-learners) require a binary
        # column literally named `treatment` in the training data. Map the
        # user-selected treatment column (model param `treatment_col` or
        # column_roles.treatment) onto that contract before any split/fit.
        self._apply_treatment_column()

        # Columns that a `~ .` recipe formula must NOT expand to when the config
        # declares a specific predictor subset.  Populated by _create_recipe()
        # and enforced on the real fit/predict data via _restrict_to_allowlist()
        # (see "dot-formula-expansion-bypasses-predictor-allowlist").  Restricting
        # only the recipe *template* is ineffective because the workflow bakes /
        # molds `~ .` against the data passed to .fit(), not the template.
        self._recipe_dropped_undeclared: set = set()

        # Run-level warnings surfaced to the frontend (metadata["warnings"]).
        # Populated by _add_run_warning() for non-fatal conditions the user
        # should see — e.g. a walk-forward CV request downgraded to vfold_cv
        # because no date column was found. logger.warning() alone is invisible
        # to dashboard users, so these are also collected here.
        self._run_warnings: List[str] = []

    def _raise_if_cancelled(self) -> None:
        """Abort execution if the owning job was cancelled."""
        try:
            cancelled = bool(self._cancel_check())
        except Exception:
            cancelled = False
        if cancelled:
            raise WorkflowCancelled("Workflow job cancelled by user")

    def _add_run_warning(self, message: str) -> None:
        """Record a non-fatal warning for surfacing in the run result metadata.

        De-duplicates so a per-group fallback hit once per group does not flood
        the surfaced list with the same message. Also logs at warning level so
        the condition stays visible in server logs.
        """
        if message not in self._run_warnings:
            self._run_warnings.append(message)
        logger.warning(message)

    def _load_data(self) -> pd.DataFrame:
        """Load data from file.

        Performance note: pd.read_csv with parse_dates=True attempts to parse
        all columns as dates, which is slow for large files.  We only convert
        columns whose names contain 'date' or 'time', which is faster and more
        targeted.  Parquet files preserve dtypes natively and need no conversion.
        """
        if self.data_path.suffix == ".csv":
            # Only text columns are converted: numeric columns named
            # "date_month" or "lead_time" stay numbers.
            return parse_date_like_columns(pd.read_csv(self.data_path, parse_dates=True))
        elif self.data_path.suffix == ".parquet":
            return pd.read_parquet(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")

    def _configured_treatment_column(self) -> Optional[str]:
        """Return the treatment column configured for causal models, if any.

        Sources (first match wins):
        1. ``treatment_col`` param on any configured causal model
           (causal_forest / slearner_reg / tlearner_reg / xlearner_reg /
           rlearner_reg) — both the ``{"type": "fixed", "value": ...}`` and
           plain-value param shapes are accepted.
        2. ``column_roles.treatment`` in the workflow config.

        Raises ValueError if different causal models name different columns.
        """
        found: List[str] = []
        for model_config in self.config.get("models", []) or []:
            if model_config.get("model_type") not in CAUSAL_MODEL_TYPES:
                continue
            raw = (model_config.get("params") or {}).get("treatment_col")
            if isinstance(raw, dict):
                raw = raw.get("value")
            if raw is not None and str(raw).strip():
                found.append(str(raw).strip())

        role = self.config.get("column_roles", {}).get("treatment")
        if role and str(role).strip():
            found.append(str(role).strip())

        if not found:
            return None
        unique = sorted(set(found))
        if len(unique) > 1:
            raise ValueError(
                f"Conflicting treatment columns configured for causal models: "
                f"{unique}. All causal models in a run must use the same "
                "treatment column."
            )
        return unique[0]

    def _apply_treatment_column(self) -> None:
        """04-H4: plumb the user-selected treatment column to the causal-engine
        contract (a binary 0/1 column literally named ``treatment``).

        - Renames the configured column to ``treatment`` in ``self.data``.
        - Validates the column exists and is binary (0/1 or bool).
        - Updates ``column_roles.predictors`` so the renamed column survives the
          predictor allowlist (engines drop ``treatment`` from the molded
          predictors themselves, so it never leaks into the covariate set).

        No-op when no causal model is configured or no treatment column is set
        (a CSV that already contains a ``treatment`` column keeps working).
        """
        has_causal = any(
            (m.get("model_type") in CAUSAL_MODEL_TYPES)
            for m in (self.config.get("models", []) or [])
        )
        if not has_causal:
            return

        t_col = self._configured_treatment_column()
        roles = self.config.setdefault("column_roles", {})

        if t_col is None:
            # Back-compat: a column already named `treatment` still works.
            if "treatment" in self.data.columns:
                t_col = "treatment"
            else:
                raise ValueError(
                    "Causal models (causal_forest / s/t/x/r-learners) require a "
                    "treatment column. Set the model's 'Treatment Column' "
                    "parameter (treatment_col) to a binary 0/1 column in your "
                    "data, or include a column named 'treatment'."
                )

        if t_col not in self.data.columns:
            raise ValueError(
                f"Configured treatment column '{t_col}' not found in the data. "
                f"Available columns: {list(self.data.columns)}"
            )

        target = roles.get("target")
        if t_col == target:
            raise ValueError(f"Treatment column '{t_col}' cannot be the same as the target column.")
        for role_name in ("date", "group"):
            if t_col == roles.get(role_name):
                raise ValueError(
                    f"Treatment column '{t_col}' cannot also be the {role_name} column."
                )

        # Validate binary 0/1 (bool allowed; cast to int for the engines).
        values = pd.unique(self.data[t_col].dropna())
        allowed = {0, 1, 0.0, 1.0, True, False}
        if len(values) == 0 or any(v not in allowed for v in values):
            raise ValueError(
                f"Treatment column '{t_col}' must be binary (0/1). "
                f"Found values: {sorted(map(str, values))[:10]}"
            )

        if t_col != "treatment":
            if "treatment" in self.data.columns:
                raise ValueError(
                    f"Cannot rename treatment column '{t_col}' to 'treatment': "
                    "the data already contains a different column named "
                    "'treatment'. Rename or drop one of them."
                )
            self.data = self.data.rename(columns={t_col: "treatment"})
            logger.info(f"Causal models: renamed treatment column '{t_col}' -> 'treatment'")

        if self.data["treatment"].isna().any():
            raise ValueError(
                "Treatment column contains missing values; causal engines "
                "require complete binary 0/1 assignments."
            )
        self.data["treatment"] = self.data["treatment"].astype(int)

        # Keep the treatment column inside the predictor allowlist so the
        # restriction logic (declared-predictors mode) does not drop it from
        # the fit data. Engines exclude `treatment` from covariates themselves.
        predictors = list(roles.get("predictors", []) or [])
        if predictors:
            predictors = ["treatment" if p == t_col else p for p in predictors]
            if "treatment" not in predictors:
                predictors.append("treatment")
            roles["predictors"] = predictors

    def _warn_repeated_dates_without_as_of(self) -> None:
        """Add a run warning when repeated dates are fitted with no as-of snapshot."""
        if self._as_of_meta is not None:
            return
        roles = self.config.get("column_roles") or {}
        message = repeated_dates_without_as_of(
            self.data,
            roles.get("date"),
            roles.get("group"),
            list(roles.get("exclude") or []),
        )
        if message:
            self._add_run_warning(message)

    def _apply_as_of(self) -> None:
        """Keep the latest vintage known at the configured as-of date.

        No-op when ``config['as_of']`` is missing. The vintage column is
        removed from predictors so it cannot enter the fit.
        """
        spec = self.config.get("as_of") or None
        self._as_of_meta = None
        if not spec:
            return
        roles = self.config.get("column_roles") or {}
        filtered, meta = apply_as_of(
            self.data,
            spec,
            date_column=spec.get("date_column") or roles.get("date"),
            group_column=spec.get("group_column") or roles.get("group"),
        )
        if meta is None:
            return
        self.data = filtered
        self._as_of_meta = meta
        self.config["column_roles"] = exclude_vintage_from_roles(roles, meta["vintage_column"])
        logger.info(
            "As-of %s (%s): %s -> %s rows",
            meta.get("as_of_date"),
            meta.get("selection"),
            meta.get("rows_before"),
            meta.get("rows_after"),
        )

    def _apply_date_window(self) -> None:
        """Apply an optional modeling date window before the train/test split.

        Reads ``config['date_window']``. When the key is missing, or neither
        an explicit range nor trim-to-common-start is set, ``self.data`` is
        left unchanged.
        """
        window = self.config.get("date_window") or {}
        self._date_window_stats = None
        if not window:
            return
        roles = self.config.get("column_roles") or {}
        filtered, stats = apply_date_window(
            self.data,
            date_column=window.get("date_column") or roles.get("date"),
            group_column=window.get("group_column") or roles.get("group"),
            start=window.get("start"),
            end=window.get("end"),
            trim_to_common_start=bool(window.get("trim_to_common_start")),
        )
        self._date_window_stats = stats
        if stats.get("applied"):
            self.data = filtered
            logger.info(
                "Date window: %s -> %s rows (common_start=%s)",
                stats.get("rows_before"),
                stats.get("rows_after"),
                stats.get("common_start"),
            )

    def _apply_nan_handling(self):
        """Apply user-configured NaN target handling before splitting.

        Modifies self.data in-place (replaces with filtered copy) based on
        the nan_handling config sent by the frontend.  Strategies:

        - "none"               : Do nothing (default).
        - "drop_na"            : Drop all rows where the target column is NaN.
        - "truncate"           : Remove rows beyond the last non-NaN target date.
        - "truncate_and_drop"  : Truncate trailing NaN, then drop any remaining.
        """
        # `nan_handling` is an Optional Pydantic field on WorkflowConfig, so
        # model_dump() serializes it to None (not an absent key) when the UI
        # sends nothing. Coerce None -> {} so the unset case is a clean no-op
        # instead of an AttributeError on `.get()`.
        nan_config = self.config.get("nan_handling") or {}

        if not nan_config.get("enabled", False):
            return

        strategy = nan_config.get("strategy", "none")
        target_col = nan_config.get("target_column") or self.config.get("column_roles", {}).get(
            "target"
        )
        date_col = nan_config.get("date_column") or self.config.get("column_roles", {}).get("date")

        if not target_col or target_col not in self.data.columns:
            logger.warning(f"NaN handling: target column '{target_col}' not found, skipping")
            return

        if strategy == "none":
            return

        original_rows = len(self.data)
        nan_count = int(self.data[target_col].isna().sum())

        if nan_count == 0:
            logger.info(f"NaN handling: no NaN values in '{target_col}', no action needed")
            return

        # --- Truncate trailing NaN rows (beyond last non-NaN date) ----------
        if strategy in ("truncate", "truncate_and_drop"):
            if date_col and date_col in self.data.columns:
                max_actual_date = self.data.loc[self.data[target_col].notna(), date_col].max()
                self.data = self.data[self.data[date_col] <= max_actual_date].copy()
                truncated_count = original_rows - len(self.data)
                logger.info(
                    f"NaN handling: truncated {truncated_count} rows " f"beyond {max_actual_date}"
                )
            else:
                logger.warning(
                    "NaN handling: truncate strategy requires a date column, "
                    "falling back to drop_na"
                )
                strategy = "drop_na"

        # --- Drop remaining NaN rows ----------------------------------------
        if strategy in ("drop_na", "truncate_and_drop"):
            before_drop = len(self.data)
            self.data = self.data.dropna(subset=[target_col]).copy()
            dropped_count = before_drop - len(self.data)
            logger.info(
                f"NaN handling: dropped {dropped_count} rows " f"with NaN in '{target_col}'"
            )

        total_removed = original_rows - len(self.data)
        logger.info(
            f"NaN handling ({strategy}): "
            f"{original_rows} -> {len(self.data)} rows ({total_removed} removed)"
        )

    @staticmethod
    def _resolve_primary_metric(
        metrics_config: Optional[Dict[str, Any]], default: str = "rmse"
    ) -> str:
        """Resolve the primary optimization/ranking metric from a metrics config.

        Canonicalize aliases (``rsq`` → ``r_squared``) before comparing.
        An explicit ``metrics.primary`` wins even when the UI forgot to put it
        in ``metrics.all``. Only an absent or unknown primary falls back to
        the first canonical rankable entry of ``all``, then ``default``.

        Diagnostic tests (registry ``rankable=False``: ljung_box, runs_test,
        shapiro_wilk, adf_test) are still computed and shown but are skipped
        when falling back to ``all``; an explicit diagnostic ``primary`` raises
        ``ValueError`` because it cannot rank models.
        """
        metrics_config = metrics_config or {}
        raw_all = list(metrics_config.get("all") or [])
        canonical_all: list[str] = []
        for name in raw_all:
            canon = normalize_metric_name(str(name)) if name else None
            if canon and canon not in canonical_all and is_rankable_metric(canon):
                canonical_all.append(canon)
        primary = metrics_config.get("primary")
        if primary:
            canon_primary = normalize_metric_name(str(primary))
            if canon_primary:
                if not is_rankable_metric(canon_primary):
                    raise ValueError(
                        f"Primary metric {primary!r} is a diagnostic test (a test "
                        "statistic and a p-value), not a score, so it cannot rank "
                        "models. Choose a loss such as rmse as the primary metric."
                    )
                return canon_primary
        if canonical_all:
            return canonical_all[0]
        return default

    def _extract_param_info(self, models_config: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Extract tuning parameter ranges from model configs.

        Scans all model configs for parameters with type='tune' and builds
        the param_info dict expected by grid_regular().

        Returns:
            Dict mapping param names to their specs, e.g.
            {'penalty': {'range': (0.001, 10.0), 'trans': 'log'}}
        """
        # Parameters that should always be integers
        INT_PARAMS = {
            # Tree-based & ensemble
            "trees",
            "tree_depth",
            "min_n",
            "stop_iter",
            "mtry",
            "neighbors",
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "n_neighbors",
            # Neural / MLP
            "epochs",
            "hidden_units",
            "num_hidden_layers",
            "d_hidden",
            "batch_size",
            # ARIMA / SARIMA orders
            "non_seasonal_ar",
            "non_seasonal_differences",
            "non_seasonal_ma",
            "seasonal_ar",
            "seasonal_differences",
            "seasonal_ma",
            # Time series general
            "seasonal_period",
            "n_changepoints",
            "window_size",
            "n_lags",
            "lags",
            "differentiation",
            "min_periods",
            # STL LOESS degrees (0 or 1)
            "trend_deg",
            "seasonal_deg",
            "low_pass_deg",
            # Other models
            "max_rules",
            "num_comp",
            "num_terms",
            "prod_degree",
            "degree",
            "n_splines",
            # Bayesian
            "chains",
            "draws",
        }

        param_info: Dict[str, Dict[str, Any]] = {}
        for model_config in models_config:
            params = model_config.get("params", {})
            model_type = model_config.get("model_type") or model_config.get("type") or ""
            engine = model_config.get("engine")
            from py_parsnip.engine_capabilities import unsupported_params

            blocked = unsupported_params(model_type, engine)
            for name, value in params.items():
                if name in blocked:
                    continue
                if isinstance(value, dict) and value.get("type") == "tune":
                    tune_range = value.get("range")
                    tune_scale = value.get("scale", "linear")
                    if tune_range and len(tune_range) == 2:
                        spec: Dict[str, Any] = {
                            "range": (float(tune_range[0]), float(tune_range[1])),
                        }
                        if tune_scale == "log":
                            spec["trans"] = "log"
                        if name in INT_PARAMS:
                            spec["type"] = "int"
                        param_info[name] = spec
        return param_info

    def _per_workflow_models(
        self, wf: Any, models_config: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter the combined multi-model config list down to the entries
        that match `wf`'s own model type (falls back to the full list if
        none match, matching tune_grid's existing `wf_models or models_config`
        behaviour).
        """
        wf_spec = getattr(wf, "spec", None)
        wf_model_type = getattr(wf_spec, "model_type", "") if wf_spec else ""
        wf_models = [mc for mc in models_config if mc.get("model_type") == wf_model_type]
        return wf_models or models_config

    def _per_workflow_param_info(
        self, wf: Any, models_config: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Filter the combined multi-model param_info down to the params that
        actually belong to `wf`'s own model type.

        `_extract_param_info(models_config)` merges every configured model's
        tunable params into one flat dict keyed by param name. When a
        WorkflowSet contains more than one model TYPE (e.g. linear_reg +
        decision_tree with both tuned), that merged dict mixes params that
        don't apply to any single workflow (e.g. `penalty` alongside
        `tree_depth`). Passing it unfiltered to a per-workflow tune_* call
        injects irrelevant kwargs into that workflow's model spec, which
        fails at fit time for every fold -- silently dropping the whole
        workflow out of the tuning results (only a backend log.warning, no
        surfaced error). tune_grid already avoids this by filtering
        models_config to `wf_model_type` before extracting param_info (see
        the tune_grid branch above); this mirrors that same filtering for
        the other tune_* methods.
        """
        return self._extract_param_info(self._per_workflow_models(wf, models_config))

    def _build_tune_grid(
        self,
        models_config: List[Dict[str, Any]],
        grid_levels: int,
        max_total: int = 0,
        param_info: Optional[Dict] = None,
    ) -> Optional["pd.DataFrame"]:
        """Build a parameter grid DataFrame from model configs.

        Returns None if no tunable parameters found.
        Falls back to random sampling when the full factorial grid would exceed max_total combinations.

        param_info: pre-computed param info dict (skips _extract_param_info when provided).
        """
        if param_info is None:
            param_info = self._extract_param_info(models_config)
        if not param_info:
            return None

        n_params = len(param_info)
        theoretical_size = int(grid_levels**n_params) if n_params > 0 else 1

        if max_total > 0 and theoretical_size > max_total:
            logger.warning(
                f"Grid size {theoretical_size} ({n_params} params × {grid_levels} levels) exceeds "
                f"max {max_total}. Falling back to random sample of {max_total} combinations."
            )
            from py_tune import grid_random

            grid_df = grid_random(param_info, size=max_total, seed=42)
        else:
            from py_tune import grid_regular

            grid_df = grid_regular(param_info, levels=grid_levels)

        logger.info(
            f"Built tuning grid: {len(grid_df)} combinations from {n_params} params "
            f"({', '.join(param_info.keys())}) x {grid_levels} levels"
        )
        return grid_df

    @staticmethod
    def _resolve_conformal_alphas(execution_config: Dict[str, Any]) -> List[float]:
        """Resolve the conformal alpha sweep from execution config (GAP-06).

        Accepts either a single ``conformal_alpha`` (legacy, float) or a list of
        ``conformal_alphas`` (e.g. ``[0.05, 0.1, 0.2]`` as in notebook 06). The
        list form takes precedence when both are present. Values are validated
        to lie in the open interval (0, 1), de-duplicated (preserving order) and
        sorted ascending so coverage bands nest predictably. Falls back to
        ``[0.05]`` when nothing usable is configured.
        """
        raw = execution_config.get("conformal_alphas", None)
        if raw is None:
            single = execution_config.get("conformal_alpha", 0.05)
            raw = [single]
        elif not isinstance(raw, (list, tuple)):
            raw = [raw]

        cleaned: List[float] = []
        for value in raw:
            try:
                a = float(value)
            except (TypeError, ValueError):
                logger.warning(f"Ignoring non-numeric conformal alpha: {value!r}")
                continue
            if not (0.0 < a < 1.0):
                logger.warning(f"Ignoring out-of-range conformal alpha {a} (must be in (0, 1))")
                continue
            if a not in cleaned:
                cleaned.append(a)

        if not cleaned:
            logger.warning("No valid conformal alphas configured; defaulting to [0.05]")
            cleaned = [0.05]

        return sorted(cleaned)

    def _create_model(self, model_config: Dict[str, Any]) -> Any:
        """Create a model specification from config."""
        model_type = model_config["model_type"]
        engine = model_config.get("engine", "sklearn")
        mode = model_config.get("mode", "regression")  # Default to regression
        params = model_config.get("params", {})

        if model_type not in MODEL_FACTORIES:
            raise ValueError(f"Unknown model type: {model_type}")

        factory = MODEL_FACTORIES[model_type]

        # Parameters that should not be 0 (sklearn validation).
        # stop_iter included because the UI uses 0 = "early stopping disabled",
        # which maps to the factory/engine default of None.
        non_zero_params = {
            "mtry",
            "max_features",
            "min_n",
            "min_samples_split",
            "min_samples_leaf",
            "trees",
            "n_estimators",
            "tree_depth",
            "max_depth",
            "neighbors",
            "n_neighbors",
            "stop_iter",
        }

        # Extract fixed parameters (not tuning)
        fixed_params = {}
        for name, value in params.items():
            if isinstance(value, dict):
                if value.get("type") == "fixed":
                    val = value.get("value")
                    # Skip invalid values
                    if val is None or val == "" or (name in non_zero_params and val == 0):
                        continue
                    fixed_params[name] = val
                # Skip tune() parameters - handled by tune_grid
            else:
                # Skip invalid values
                if value is None or value == "" or (name in non_zero_params and value == 0):
                    continue
                fixed_params[name] = value

        # Ultrareview FEAT-CAP / CAT-NOOP: drop unsupported knobs via the shared
        # capability matrix so they cannot enter fixed args or tune grids.
        from py_parsnip.engine_capabilities import drop_unsupported_inplace

        for dropped in drop_unsupported_inplace(model_type, engine, fixed_params):
            logger.warning(
                f"Ignoring {dropped} for {model_type}/{engine} " f"(not supported by this engine)"
            )

        # 04-H1: reconcile catalog/UI param names with the real factory
        # signature (single source of truth: coerce_model_params).  Also
        # strips executor-handled plumbing params (treatment_col) and splits
        # off engine-honored extras the factory cannot accept.
        # Mode and quantile levels are set_mode arguments, not factory kwargs.
        param_mode = fixed_params.pop("mode", None)
        quantile_levels = fixed_params.pop("quantile_levels", None)
        if param_mode not in (None, ""):
            mode = param_mode

        model_type, fixed_params, extra_args = coerce_model_params(model_type, fixed_params)
        factory = MODEL_FACTORIES[model_type]

        # Enforce classification mode for classification-only models
        classification_only_models = {
            "naive_bayes",
            "logistic_bayes",
            "discrim_linear",
            "discrim_quad",
            "C5_rules",
        }
        if model_type in classification_only_models and mode != "classification":
            logger.info(
                f"Model {model_type} requires classification mode; overriding mode='{mode}' to 'classification'"
            )
            mode = "classification"

        # Create model and set mode
        model = factory(engine=engine, **fixed_params)
        if mode == "quantile regression":
            model = model.set_mode(mode, quantile_levels=parse_quantile_levels(quantile_levels))
        else:
            model = model.set_mode(mode)

        # Apply engine-honored args the factory does not accept (see
        # ENGINE_EXTRA_ARGS — these are read from spec.args by the engine).
        if extra_args:
            model = model.set_args(**extra_args)

        # MCMC engines draw from the run's seed, so the same config gives the
        # same posterior (the engines read ``random_seed`` from spec.args).
        if str(engine).startswith("pymc") and model.args.get("random_seed") is None:
            run_seed = (self.config.get("execution") or {}).get("random_seed", 42)
            if run_seed is not None:
                model = model.set_args(random_seed=int(run_seed))

        # Propagate date column to model spec so TS engines can find it
        date_col = self.config.get("column_roles", {}).get("date")
        if date_col:
            model = model.set_args(date_col=date_col)

        return model

    def _constant_columns(self) -> List[str]:
        """Return names of columns whose non-null values are all identical
        (single distinct level). Such columns are degenerate predictors —
        collinear with the intercept — and must be excluded from a ``~ .``
        expansion (finding 20#2: a constant single-level 'group' column was
        admitted as a categorical predictor). Computed on the raw data only;
        does not touch declared predictors (the caller restricts those
        separately)."""
        const_cols = []
        for c in self.data.columns:
            try:
                if self.data[c].nunique(dropna=True) <= 1:
                    const_cols.append(c)
            except Exception:
                # Unhashable/exotic dtype — leave it in rather than guess.
                continue
        return const_cols

    def _create_formula(
        self,
        recipe_config: Dict[str, Any],
        exclude_columns: Optional[List[str]] = None,
        preserve_dot: bool = False,
    ) -> str:
        """Create formula string from recipe config.

        Args:
            recipe_config: Recipe configuration dict
            exclude_columns: Optional list of columns to exclude from predictors.
                            Used to exclude group column during nested fitting.
            preserve_dot: If True, keep ``target ~ .`` as dot notation instead of
                         expanding to explicit column names.  Used when the formula
                         will be passed to a Recipe whose steps may rename or remove
                         columns (PCA, VIF, corr filter, etc.).  The core library's
                         ``mold()`` handles dot expansion correctly at bake time
                         using the actual post-recipe columns.
        """
        formula = recipe_config.get("formula", "")
        if not formula:
            # Build from column roles
            target = self.config["column_roles"].get("target", "y")
            predictors = self.config["column_roles"].get("predictors", [])

            if predictors:
                # Filter out excluded columns from predictor list
                if exclude_columns:
                    predictors = [p for p in predictors if p not in exclude_columns]
                formula = f"{target} ~ {' + '.join(predictors)}" if predictors else f"{target} ~ ."
            elif preserve_dot:
                # Keep dot notation — recipe template already has datetime/excluded
                # columns removed, so mold() will expand correctly at bake time.
                formula = f"{target} ~ ."
            else:
                # Using dot notation - expand to explicit columns, always
                # excluding date column and any datetime-typed columns to
                # prevent "DateTime64DType could not be promoted" errors.
                all_cols = list(self.data.columns)
                date_col = self.config.get("column_roles", {}).get("date")
                non_numeric_dt = [
                    c for c in all_cols if pd.api.types.is_datetime64_any_dtype(self.data[c])
                ]
                excluded_set = set(
                    (exclude_columns or [])
                    + [target]
                    + ([date_col] if date_col else [])
                    + non_numeric_dt
                    # Drop constant single-level columns (finding 20#2)
                    + self._constant_columns()
                )
                predictors = [c for c in all_cols if c not in excluded_set]
                formula = f"{target} ~ {' + '.join(predictors)}" if predictors else f"{target} ~ ."
        else:
            # Formula was provided explicitly
            if " ~ ." in formula or formula.endswith("~.") or formula.endswith("~ ."):
                formula_target = formula.split("~")[0].strip()
                # Use the real target from column_roles if the formula uses a
                # placeholder like "outcome" that doesn't exist in the data.
                # Templates ship with "outcome ~ ." which the frontend may not
                # substitute before sending to the backend.
                roles_target = self.config.get("column_roles", {}).get("target")
                if roles_target and roles_target in self.data.columns:
                    target = roles_target
                elif formula_target in self.data.columns:
                    target = formula_target
                else:
                    # Last resort: use roles_target even if missing
                    target = roles_target or formula_target
                    logger.warning(
                        f"Formula target '{formula_target}' and column_roles target "
                        f"'{roles_target}' not found in data columns. "
                        f"Using '{target}' anyway."
                    )

                # Honour the config's predictor allowlist even when the recipe/
                # formula explicitly uses `~ .` (findings 18#2/18#3, 20#1, 21#1).
                # The dot must NOT silently expand to every column in a wide
                # dataset when the user declared a specific predictor subset.
                declared_predictors = (
                    self.config.get("column_roles", {}).get("predictors", []) or []
                )
                declared_predictors = [
                    p
                    for p in declared_predictors
                    if p in self.data.columns and p != target and p not in (exclude_columns or [])
                ]

                if preserve_dot:
                    # Recipe path: keep dot notation. The recipe template is
                    # restricted to declared predictors in _create_recipe(), so
                    # mold()'s dot-expansion already honours the allowlist.
                    formula = f"{target} ~ ."
                elif declared_predictors:
                    # Formula-only path with an explicit allowlist: expand the dot
                    # to ONLY the declared predictors rather than all columns.
                    formula = f"{target} ~ {' + '.join(declared_predictors)}"
                else:
                    all_cols = list(self.data.columns)
                    date_col = self.config.get("column_roles", {}).get("date")
                    # Also exclude any non-numeric columns (datetime, object) that
                    # would cause dtype promotion errors in the model matrix
                    non_numeric_cols = [
                        c for c in all_cols if pd.api.types.is_datetime64_any_dtype(self.data[c])
                    ]
                    excl = (
                        [target]
                        + (exclude_columns or [])
                        + ([date_col] if date_col else [])
                        + non_numeric_cols
                        # Drop constant single-level columns (finding 20#2)
                        + self._constant_columns()
                    )
                    excluded_set = set(excl)
                    predictors = [c for c in all_cols if c not in excluded_set]
                    formula = (
                        f"{target} ~ {' + '.join(predictors)}" if predictors else f"{target} ~ ."
                    )
        return formula

    # Backward-compatible aliases: the resolution logic itself now lives in
    # the module-level SELECTOR_NAMES/resolve_selector_name/parse_columns_config
    # (so api/routes/recipes.py's bake-preview endpoint can share the EXACT
    # same selector/pattern_combo resolution the real run uses instead of
    # maintaining a second, drifting implementation -- see findings on
    # _parse_bake_columns dropping named selectors and pattern_combo).
    _SELECTOR_NAMES = SELECTOR_NAMES

    def _resolve_selector_name(self, name: str):
        return resolve_selector_name(name)

    def _parse_columns(self, columns_config: Dict[str, Any]):
        return parse_columns_config(columns_config)

        return None

    @staticmethod
    def _resolve_cols_to_list(cols, template_data, outcome_col) -> List[str]:
        """Resolve a columns spec (None / list / selector callable) to a
        concrete list of column names against the recipe template.

        Needed by per-column steps (step_ns / step_bs / step_spline_b /
        step_harmonic) whose library signature takes a single ``column`` —
        iterating directly over a selector callable raises TypeError (04-H2
        adjacent fix)."""
        if isinstance(cols, (list, tuple)):
            return list(cols)
        from py_recipes.selectors import all_numeric_predictors, resolve_selector

        selector = cols if cols is not None else all_numeric_predictors()
        try:
            return resolve_selector(selector, template_data, outcome=outcome_col)
        except Exception as e:
            logger.warning(f"Could not resolve column selector for per-column step: {e}")
            return []

    def _create_recipe(
        self, recipe_config: Dict[str, Any], exclude_columns: Optional[List[str]] = None
    ) -> Recipe:
        """Create a Recipe from config. Body: ``executor/recipe_build.py``."""
        return create_recipe(self, recipe_config, exclude_columns=exclude_columns)

    def _restrict_to_allowlist(self, data: pd.DataFrame) -> pd.DataFrame:
        """Drop undeclared predictor columns before a recipe-based fit/predict.

        Enforces the predictor allowlist on the REAL fit path.  When a recipe
        uses a ``target ~ .`` formula and the config declares a specific
        ``column_roles.predictors`` subset, ``_create_recipe`` restricts the
        recipe *template* and records the undeclared columns in
        ``self._recipe_dropped_undeclared``.  That template restriction alone is
        ineffective because ``Workflow.fit()`` bakes / molds the dot formula
        against the data handed to ``.fit()`` (the full wide frame), not the
        template — re-admitting every column and producing a massively
        over-parameterised model (the overfit detector then fires correctly).

        Subsetting the fit/predict frame here keeps the dot expansion confined to
        the declared predictors (+ outcome, group, date), matching the template.
        Columns the recipe never restricted are left untouched, and the original
        frame is returned unchanged when there is nothing to drop.
        """
        if not self._recipe_dropped_undeclared:
            return data
        drop = [c for c in self._recipe_dropped_undeclared if c in data.columns]
        if not drop:
            return data
        return data.drop(columns=drop)

    def _finalize_tuned_workflows(
        self,
        cv_results_data: "Union[_TuneResultsCollection, WorkflowSetResults]",
        wf_set,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        metric: str,
        outputs: List[Dict[str, Any]],
        coefficients: List[Dict[str, Any]],
        stats: List[Dict[str, Any]],
        model_stats: List[Dict[str, Any]],
        has_group: bool,
        group_column: Optional[str],
        workflow_errors: List[Dict[str, Any]],
    ) -> Tuple[
        List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]
    ]:
        """Re-fit each tuned workflow with its best hyperparameters (BE-1).

        The standard fit path fits every workflow with UNTUNED defaults before
        tuning runs.  This method, called after tuning, applies
        ``select_best -> finalize_workflow -> fit`` for each tuned workflow,
        replaces the persisted fitted object in ``self._fitted_workflows``, and
        rebuilds that workflow's rows in the outputs/coefficients/stats lists so
        the dashboard reflects the tuned model rather than the defaults.

        Returns the updated (outputs, coefficients, stats, model_stats) lists.
        """
        target_col = self.config.get("column_roles", {}).get("target") or self.config.get(
            "column_roles", {}
        ).get("outcome")
        date_col = self.config.get("column_roles", {}).get("date")

        for entry in cv_results_data.results:
            wf_id = entry.get("wflow_id")
            tune_result = entry.get("tune_results")
            if not wf_id or tune_result is None:
                continue
            if wf_set is None or wf_id not in getattr(wf_set, "workflows", {}):
                continue
            if not hasattr(tune_result, "select_best"):
                continue

            try:
                best_params = tune_result.select_best(metric)
            except Exception as e:
                logger.warning(f"select_best failed for {wf_id} (keeping untuned fit): {e}")
                continue
            if not best_params:
                continue

            try:
                original_wf = wf_set.workflows[wf_id]
                final_wf = finalize_workflow(original_wf, best_params)
                final_fit = final_wf.fit(train_data)
            except Exception as e:
                logger.warning(f"Finalized refit failed for {wf_id} (keeping untuned fit): {e}")
                workflow_errors.append(
                    {
                        "wflow_id": wf_id,
                        "error": f"Finalization with best params {best_params} failed: {e}",
                    }
                )
                continue

            # Replace persisted fitted object so forecast/SHAP/what-if use the tuned model
            self._fitted_workflows[wf_id] = final_fit
            logger.info(f"Finalized {wf_id} with best params: {best_params}")

            # Rebuild output/coef/stats rows for this workflow.  Drop the stale
            # (untuned) rows first, identified by wflow_id.
            outputs = [r for r in outputs if r.get("wflow_id") != wf_id]
            coefficients = [r for r in coefficients if r.get("wflow_id") != wf_id]
            stats = [r for r in stats if r.get("wflow_id") != wf_id]
            model_stats = [r for r in model_stats if r.get("wflow_id") != wf_id]

            try:
                out_df, coef_df, stats_df = final_fit.extract_outputs()
                if out_df is not None and len(out_df) > 0:
                    out_df = out_df.copy()
                    out_df["wflow_id"] = wf_id
                    out_df["model_id"] = wf_id
                    if "split" not in out_df.columns:
                        out_df["split"] = "train"
                    outputs.extend(out_df.to_dict("records"))
                if coef_df is not None and len(coef_df) > 0:
                    coef_df = coef_df.copy()
                    coef_df["wflow_id"] = wf_id
                    coef_df["model_id"] = wf_id
                    coefficients.extend(coefficient_records(coef_df))
                if stats_df is not None and len(stats_df) > 0:
                    stats_df = stats_df.copy()
                    stats_df["wflow_id"] = wf_id
                    stats_df["model_id"] = wf_id
                    new_stats = stats_df.to_dict("records")
                    stats.extend(new_stats)
                    model_stats.extend(new_stats)
            except Exception as e:
                logger.warning(f"Could not extract outputs for finalized {wf_id}: {e}")

            # Record the finalized hyperparameters
            try:
                hp_rows = _extract_hyperparameters(final_fit, model_id=wf_id, wflow_id=wf_id)
                if hp_rows:
                    stats.extend(hp_rows)
                    model_stats.extend(hp_rows)
            except Exception as e:
                logger.debug(f"Could not extract hyperparams for finalized {wf_id}: {e}")

            # Recompute test predictions/metrics for the tuned model.
            # Use history-aware predict (lag recipes) and refuse silent
            # tail-alignment of actuals (ultrareview DASH-TUNE-LAG).
            try:
                test_preds = predict_test(final_fit, test_data)
                y_pred = (
                    test_preds[".pred"] if ".pred" in test_preds.columns else test_preds.iloc[:, 0]
                )
                n_preds_rows = len(y_pred)
                if n_preds_rows > 0 and target_col and target_col in test_data.columns:
                    test_target = test_data[target_col]
                    if len(test_target) != n_preds_rows:
                        # Prefer evaluate()'s lag-context + alignment contract
                        # over silently scoring a truncated tail of actuals.
                        logger.warning(
                            f"Tuned finalize for {wf_id}: predict returned "
                            f"{n_preds_rows} rows vs {len(test_target)} test "
                            f"rows — falling back to evaluate() for alignment."
                        )
                        evaluated = final_fit.evaluate(test_data, outcome_col=target_col, inplace=True)
                        eval_out, _, _ = evaluated.extract_outputs()
                        if eval_out is not None and "split" in eval_out.columns:
                            test_eval = eval_out[eval_out["split"] == "test"].copy()
                        else:
                            test_eval = pd.DataFrame()
                        if len(test_eval) == 0:
                            raise ValueError(
                                f"Tuned finalize for {wf_id}: could not align "
                                f"test predictions ({n_preds_rows}) with "
                                f"actuals ({len(test_target)})"
                            )
                        y_pred = (
                            test_eval["forecast"]
                            if "forecast" in test_eval.columns
                            and test_eval["forecast"].notna().any()
                            else test_eval.get(
                                "fitted",
                                test_eval.iloc[:, 0],
                            )
                        )
                        test_target = test_eval["actuals"]
                        n_preds_rows = len(y_pred)
                        # evaluate()'s rows are not predict()'s rows: drop the
                        # predict-frame probabilities rather than misattach them.
                        test_preds = None
                        date_vals = test_eval["date"] if "date" in test_eval.columns else None
                        grp_vals = test_eval["group"] if "group" in test_eval.columns else None
                    else:
                        date_vals = (
                            test_data[date_col]
                            if date_col and date_col in test_data.columns
                            else None
                        )
                        grp_vals = (
                            test_data[group_column]
                            if has_group and group_column and group_column in test_data.columns
                            else None
                        )

                    test_out = pd.DataFrame(
                        {
                            "actuals": np.asarray(test_target),
                            "fitted": np.asarray(y_pred),
                            # B3: held-out predictions are out-of-sample forecasts.
                            # Mirror them into `forecast` so the contract
                            # `fitted (training) / forecast (test)` holds and the
                            # dashboard forecast view / CSV export carry real values
                            # for test rows (not an empty column).
                            "forecast": np.asarray(y_pred),
                        }
                    )
                    if is_classification_fit(final_fit):
                        add_classification_test_columns(test_out, test_preds)
                    else:
                        test_out["residuals"] = test_out["actuals"] - test_out["fitted"]
                    test_out["split"] = "test"
                    test_out["wflow_id"] = wf_id
                    test_out["model_id"] = wf_id
                    if date_vals is not None:
                        test_out["date"] = np.asarray(date_vals)
                    if grp_vals is not None:
                        test_out["group"] = pd.Series(grp_vals).astype(str).values
                    outputs.extend(test_out.to_dict("records"))

                    if is_classification_fit(final_fit):
                        cls_rows = accuracy_rows(test_target, y_pred, wf_id)
                        stats.extend(cls_rows)
                        model_stats.extend(cls_rows)
                        continue
                    y_train = train_data[target_col] if target_col in train_data.columns else None
                    test_metrics = _compute_expanded_test_metrics(
                        pd.Series(np.asarray(test_target)).reset_index(drop=True),
                        pd.Series(np.asarray(y_pred)),
                        wf_id,
                        fit_mode="standard",
                        n_predictors=max(len(self.config["column_roles"].get("predictors", [])), 1),
                        y_train=y_train,
                    )
                    if "test_rmse" in test_metrics:
                        stats.append(test_metrics)
                        model_stats.append(test_metrics)
                        # C4-server: also emit long-format split="test" rows so
                        # the leaderboard/_stat_value can find real test metrics.
                        long_rows = _test_metrics_to_long_rows(test_metrics)
                        stats.extend(long_rows)
                        model_stats.extend(long_rows)
            except Exception as e:
                logger.warning(f"Could not recompute test metrics for finalized {wf_id}: {e}")

        return outputs, coefficients, stats, model_stats

    def _resolve_date_column(self):
        """Resolve the date column from config, with auto-detection fallback."""
        date_column = self.config.get("column_roles", {}).get("date")
        if date_column and date_column in self.data.columns:
            return date_column
        # Auto-detect: find first datetime column in data
        for col in self.data.columns:
            if pd.api.types.is_datetime64_any_dtype(self.data[col]):
                logger.info(f"Auto-detected date column for CV: '{col}'")
                return col
        return None

    def _require_date_column(self, cv_type: str) -> str:
        """Date column for CV types that cannot run on row order alone.

        Raises instead of downgrading to random folds: purged/embargoed and
        sliding resamples exist to prevent look-ahead leakage, and a silent
        vfold_cv fallback would reintroduce it.
        """
        date_column = self._resolve_date_column()
        if not date_column:
            raise ValueError(
                f"{cv_type} requires a date column but none was found or configured. "
                "Set column_roles.date, or use vfold_cv for non-chronological data."
            )
        return date_column

    def _sorted_by_date(self, date_column):
        """Chronologically ordered copy of the data (stable); row order if no date."""
        if not date_column:
            return self.data
        return self.data.sort_values(date_column, kind="mergesort")

    def _in_file_order(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``frame``'s rows in the order they have in ``self.data``.

        A time split runs on the date-sorted copy, which interleaves a panel
        stored series by series. Putting each side back in file order keeps
        the series blocks a recipe without ``group_by`` relies on. Returns
        ``frame`` unchanged when ``self.data``'s index has repeated labels.
        """
        if not self.data.index.is_unique or not frame.index.isin(self.data.index).all():
            return frame
        position = pd.Series(np.arange(len(self.data)), index=self.data.index)
        order = np.argsort(position.loc[frame.index].to_numpy(), kind="mergesort")
        return frame.iloc[order]

    def _create_cv_splits(self, data: Optional[pd.DataFrame] = None):
        """Create cross-validation splits from config.

        ``data`` builds the folds from that frame instead of the whole file;
        tuning passes the training rows so the held-out test rows stay out of
        hyperparameter selection.
        """
        if data is not None:
            whole = self.data
            self.data = data
            try:
                return self._create_cv_splits()
            finally:
                self.data = whole
        cv_config = self.config.get("cv", {})
        cv_type = cv_config.get("type", "vfold_cv")
        _exec_cfg = self.config.get("execution", {})
        seed = int(_exec_cfg.get("random_seed", 42))
        target_col = self.config.get("column_roles", {}).get("target")
        # Walk-forward "Number of Slices" → time_series_cv slice_limit. The
        # frontend sends `slices`; None means "all computable folds" (library
        # default). _coerce_slice_limit normalizes "", strings, and 0.
        slice_limit = _coerce_slice_limit(cv_config.get("slices"))
        # drop_na_target is forwarded only when the config states it; otherwise the
        # library default (drop NaN-target rows) applies unchanged.
        drop_na_kw = (
            {"drop_na_target": bool(cv_config["drop_na_target"])}
            if cv_config.get("drop_na_target") is not None
            else {}
        )

        if cv_type == "time_series_cv":
            date_column = self._resolve_date_column()
            if not date_column:
                self._add_run_warning(
                    "Walk-forward validation (time_series_cv) was requested but no "
                    "date column was found in the data. Validation was downgraded to "
                    "random 5-fold cross-validation (vfold_cv), which is not "
                    "chronological. Set a date column to run true walk-forward "
                    "validation."
                )
                return vfold_cv(self.data, v=5, seed=seed, target=target_col, **drop_na_kw)
            return time_series_cv(
                self._sorted_by_date(date_column),
                date_column=date_column,
                initial=cv_config.get("initial", 100),
                assess=cv_config.get("assess", 30),
                skip=cv_config.get("skip", 0),
                cumulative=cv_config.get("cumulative", True),
                slice_limit=slice_limit,
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "vfold_cv":
            # Ultrareview DASH-CV-PARAMS: honour repeats + strata from the catalog.
            strata = cv_config.get("strata")
            if strata is True:
                strata = target_col
            elif strata is False:
                strata = None
            return vfold_cv(
                self.data,
                v=cv_config.get("v", 10),
                repeats=int(cv_config.get("repeats") or 1),
                strata=strata,
                seed=seed,
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "sliding_window":
            date_column = self._resolve_date_column()
            if not date_column:
                self._add_run_warning(
                    "Sliding-window validation was requested but no date column was "
                    "found in the data. Validation was downgraded to random 5-fold "
                    "cross-validation (vfold_cv), which is not chronological. Set a "
                    "date column to run true sliding-window validation."
                )
                return vfold_cv(self.data, v=5, seed=seed, target=target_col, **drop_na_kw)
            return time_series_cv(
                self._sorted_by_date(date_column),
                date_column=date_column,
                initial=cv_config.get("initial", 100),
                assess=cv_config.get("assess", 30),
                skip=cv_config.get("skip", 0),
                # The catalog's "Expanding Window" toggle (cv_config["cumulative"]).
                # Default False = fixed-size rolling window.
                cumulative=bool(cv_config.get("cumulative", False)),
                slice_limit=slice_limit,
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "initial_time_split":
            date_column = self._resolve_date_column()
            split_kwargs = dict(
                prop=cv_config.get("prop", 0.8),
                lag=cv_config.get("lag", 0),
                target=target_col,
                **drop_na_kw,
            )
            if date_column:
                split_kwargs["date_column"] = date_column
            return initial_time_split(self._sorted_by_date(date_column), **split_kwargs)
        elif cv_type == "global_cv":
            date_column = self._resolve_date_column()
            group_column = self.config.get("column_roles", {}).get("group")
            if not date_column:
                self._add_run_warning(
                    "Global walk-forward validation (global_cv) was requested but no "
                    "date column was found in the data. Validation was downgraded to "
                    "random 5-fold cross-validation (vfold_cv), which is not "
                    "chronological. Set a date column to run true walk-forward "
                    "validation."
                )
                return vfold_cv(self.data, v=5, seed=seed, target=target_col, **drop_na_kw)
            if group_column:
                return time_series_global_cv(
                    self.data,
                    group_col=group_column,
                    date_column=date_column,
                    initial=cv_config.get("initial", 100),
                    assess=cv_config.get("assess", 30),
                    skip=cv_config.get("skip", 0),
                    cumulative=cv_config.get("cumulative", True),
                    slice_limit=slice_limit,
                    target=target_col,
                    **drop_na_kw,
                )
            else:
                # Fall back to regular time series CV if no group column
                logger.warning("global_cv requires a group column; falling back to time_series_cv")
                return time_series_cv(
                    self._sorted_by_date(date_column),
                    date_column=date_column,
                    initial=cv_config.get("initial", 100),
                    assess=cv_config.get("assess", 30),
                    slice_limit=slice_limit,
                    target=target_col,
                    **drop_na_kw,
                )
        elif cv_type in ("nested_cv", "time_series_nested_cv"):
            # Per-group time-series CV (id 'nested_cv'; single-level, NOT nested
            # outer x inner CV): requires both a date column and a group column.
            # time_series_nested_cv returns a dict {group -> TimeSeriesCV}; the
            # standard (non-per-group) executor path expects a single CV object,
            # so guide the user to the nested/global fit mode rather than silently
            # downgrading to random folds.
            date_column = self._resolve_date_column()
            group_column = self.config.get("column_roles", {}).get("group")
            if not date_column:
                raise ValueError(
                    "nested_cv (per-group time series CV) requires "
                    "a date column but none was found or configured. "
                    "Set column_roles.date or use vfold_cv/group_vfold_cv instead."
                )
            if not group_column:
                raise ValueError(
                    "nested_cv (per-group time series CV) requires "
                    "a group column but none was configured. "
                    "Set column_roles.group, or use time_series_cv for a single series."
                )
            return time_series_nested_cv(
                self.data,
                group_col=group_column,
                date_column=date_column,
                initial=cv_config.get("initial", 100),
                assess=cv_config.get("assess", 30),
                skip=cv_config.get("skip", 0),
                cumulative=cv_config.get("cumulative", True),
                slice_limit=slice_limit,
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "group_vfold_cv":
            # Grouped k-fold: holds out whole groups per fold (no row leakage
            # across groups). Requires a group column.
            group_column = self.config.get("column_roles", {}).get("group")
            if not group_column:
                raise ValueError(
                    "group_vfold_cv requires a group column but none was configured. "
                    "Set column_roles.group, or use vfold_cv for ungrouped folds."
                )
            return group_vfold_cv(
                self.data,
                group_col=group_column,
                v=cv_config.get("v", 5),
                seed=seed,
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "purged_cv":
            # Blocked K-fold with purge/embargo gaps. A date column is optional
            # (the library falls back to row order), so there is no downgrade.
            date_column = self._resolve_date_column()
            return purged_cv(
                self._sorted_by_date(date_column),
                date_column=date_column,
                v=int(cv_config.get("v", 5)),
                purge=_coerce_gap(cv_config.get("purge", 0)),
                embargo=_coerce_gap(cv_config.get("embargo", 0)),
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "combinatorial_purged_cv":
            date_column = self._require_date_column(cv_type)
            return combinatorial_purged_cv(
                self._sorted_by_date(date_column),
                date_column=date_column,
                n_groups=int(cv_config.get("n_groups", 6)),
                k_test=int(cv_config.get("k_test", 2)),
                horizon=int(cv_config.get("horizon", 0)),
                embargo=int(cv_config.get("embargo", 0)),
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "walk_forward_cv":
            date_column = self._require_date_column(cv_type)
            return walk_forward_cv(
                self._sorted_by_date(date_column),
                date_column=date_column,
                rebalance=_coerce_rebalance(cv_config.get("rebalance", "monthly")),
                embargo=_coerce_gap(cv_config.get("embargo", 0)),
                retrain_every=int(cv_config.get("retrain_every", 1)),
                min_train=_coerce_gap(cv_config.get("min_train", 0)),
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "sliding_index":
            date_column = self._require_date_column(cv_type)
            return sliding_index(
                self._sorted_by_date(date_column),
                date_column,
                lookback=int(cv_config.get("lookback", 0)),
                assess_start=int(cv_config.get("assess_start", 1)),
                assess_stop=int(cv_config.get("assess_stop", 1)),
                complete=bool(cv_config.get("complete", True)),
                step=int(cv_config.get("step", 1)),
                skip=int(cv_config.get("skip", 0)),
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type == "sliding_period":
            date_column = self._require_date_column(cv_type)
            return sliding_period(
                self._sorted_by_date(date_column),
                date_column,
                str(cv_config.get("period", "month")),
                lookback=int(cv_config.get("lookback", 0)),
                assess_start=int(cv_config.get("assess_start", 1)),
                assess_stop=int(cv_config.get("assess_stop", 1)),
                complete=bool(cv_config.get("complete", True)),
                step=int(cv_config.get("step", 1)),
                skip=int(cv_config.get("skip", 0)),
                every=int(cv_config.get("every", 1)),
                target=target_col,
                **drop_na_kw,
            )
        elif cv_type in ("loo_cv", "mc_cv", "bootstrap", "bootstraps"):
            # Genuinely unsupported in py_rsample's current public API.  Raise a
            # visible error instead of silently downgrading to random 5-fold CV
            # (which would produce subtly wrong, leakage-prone metrics for TS data).
            raise ValueError(
                f"CV type '{cv_type}' is not supported by the backend. "
                "Supported types: time_series_cv, sliding_window, vfold_cv, "
                "group_vfold_cv, nested_cv, global_cv, initial_time_split, purged_cv, "
                "combinatorial_purged_cv, walk_forward_cv, sliding_index, sliding_period."
            )
        else:
            raise ValueError(
                f"Unknown CV type '{cv_type}'. Supported types: time_series_cv, "
                "sliding_window, vfold_cv, group_vfold_cv, nested_cv, global_cv, "
                "initial_time_split, purged_cv, combinatorial_purged_cv, "
                "walk_forward_cv, sliding_index, sliding_period."
            )

    # CV types whose splits are built from a single date-ordered frame, so each
    # group's own rows can be split independently (nested fits).
    _PER_GROUP_ADVANCED_CV_TYPES = (
        "purged_cv",
        "combinatorial_purged_cv",
        "walk_forward_cv",
        "sliding_index",
        "sliding_period",
    )

    def _advanced_cv_for_frame(
        self,
        cv_type: str,
        frame: pd.DataFrame,
        cv_config: Dict[str, Any],
        target_col: Optional[str],
        drop_na_kw: Dict[str, Any],
    ):
        """Build one of the advanced resamplers on ``frame`` (a single group's rows).

        Parameters mirror the whole-dataset branches of ``_create_cv_splits``.
        """
        if cv_type == "purged_cv":
            date_column = self._resolve_date_column()
            if date_column:
                frame = frame.sort_values(date_column, kind="mergesort")
            return purged_cv(
                frame,
                date_column=date_column,
                v=int(cv_config.get("v", 5)),
                purge=_coerce_gap(cv_config.get("purge", 0)),
                embargo=_coerce_gap(cv_config.get("embargo", 0)),
                target=target_col,
                **drop_na_kw,
            )
        date_column = self._require_date_column(cv_type)
        frame = frame.sort_values(date_column, kind="mergesort")
        if cv_type == "combinatorial_purged_cv":
            return combinatorial_purged_cv(
                frame,
                date_column=date_column,
                n_groups=int(cv_config.get("n_groups", 6)),
                k_test=int(cv_config.get("k_test", 2)),
                horizon=int(cv_config.get("horizon", 0)),
                embargo=int(cv_config.get("embargo", 0)),
                target=target_col,
                **drop_na_kw,
            )
        if cv_type == "walk_forward_cv":
            return walk_forward_cv(
                frame,
                date_column=date_column,
                rebalance=_coerce_rebalance(cv_config.get("rebalance", "monthly")),
                embargo=_coerce_gap(cv_config.get("embargo", 0)),
                retrain_every=int(cv_config.get("retrain_every", 1)),
                min_train=_coerce_gap(cv_config.get("min_train", 0)),
                target=target_col,
                **drop_na_kw,
            )
        window_kw = dict(
            lookback=int(cv_config.get("lookback", 0)),
            assess_start=int(cv_config.get("assess_start", 1)),
            assess_stop=int(cv_config.get("assess_stop", 1)),
            complete=bool(cv_config.get("complete", True)),
            step=int(cv_config.get("step", 1)),
            skip=int(cv_config.get("skip", 0)),
            target=target_col,
            **drop_na_kw,
        )
        if cv_type == "sliding_index":
            return sliding_index(frame, date_column, **window_kw)
        return sliding_period(
            frame,
            date_column,
            str(cv_config.get("period", "month")),
            every=int(cv_config.get("every", 1)),
            **window_kw,
        )

    def _create_per_group_cv_splits(self, data: pd.DataFrame, group_col: str) -> Dict[str, Any]:
        """Create cross-validation splits for each group.

        Returns a dict mapping group names to CV split objects.
        Used for fit_nested_resamples and fit_global_resamples.
        """
        cv_config = self.config.get("cv", {})
        cv_type = cv_config.get("type", "vfold_cv")
        date_column = self._resolve_date_column()
        _exec_cfg = self.config.get("execution", {})
        seed = int(_exec_cfg.get("random_seed", 42))
        target_col = self.config.get("column_roles", {}).get("target")
        # Walk-forward "Number of Slices" → per-group time_series_cv slice_limit.
        slice_limit = _coerce_slice_limit(cv_config.get("slices"))

        drop_na_kw = (
            {"drop_na_target": bool(cv_config["drop_na_target"])}
            if cv_config.get("drop_na_target") is not None
            else {}
        )

        if cv_type in self._PER_GROUP_ADVANCED_CV_TYPES and (
            self.config.get("workflow_set", {}).get("fit_mode") == "global"
        ):
            # A global model trains on every group and fit_global_resamples
            # indexes each split positionally into the full date-sorted panel.
            # Split each group's own rows with the chosen resampler, then map
            # every fold back to full-panel row positions, unioned across groups
            # fold by fold (fold k = every group's fold k).
            if cv_type != "purged_cv":
                self._require_date_column(cv_type)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resamples = global_resamples_from_group_splits(
                    data,
                    group_col,
                    date_column,
                    lambda frame: self._advanced_cv_for_frame(
                        cv_type, frame, cv_config, target_col, drop_na_kw
                    ),
                )
            for w in caught:
                if issubclass(w.category, UserWarning):
                    self._add_run_warning(str(w.message))
            if not resamples:
                self._add_run_warning(
                    f"CV type '{cv_type}' with fit_mode='global' could not be split "
                    "per group (no group produced a usable split); validation fell "
                    "back to one whole-dataset split over all groups stacked together."
                )
            return resamples

        cv_by_group = {}
        groups = data[group_col].unique()

        for group in groups:
            group_data = data[data[group_col] == group]
            if date_column and date_column in group_data.columns:
                # The walk-forward resamplers need date order; a series can be
                # stored out of order (e.g. a vintage file ordered by as-of date).
                group_data = group_data.sort_values(date_column, kind="mergesort")

            if len(group_data) < 20:
                # Skip groups with too little data
                logger.warning(f"Group {group} has only {len(group_data)} rows, skipping CV")
                continue

            try:

                def _clamp_cv_val(val, max_rows):
                    """Clamp CV value to max_rows only if it's an int (not a period string like '2 years')."""
                    if isinstance(val, int):
                        return min(val, max_rows)
                    return val  # string period like "2 years" — pass through

                # LCA-03: mirror the standard-path None-guard. Time-series
                # per-group CV needs a real date column; without one,
                # time_series_cv raises and the error was silently swallowed
                # downstream (per-group CV metrics dropped to None). Fall back to
                # vfold_cv per group instead, like _create_cv_splits does.
                _ts_cv_types = (
                    "time_series_cv",
                    "sliding_window",
                    "nested_cv",
                    "time_series_nested_cv",
                )
                if cv_type in _ts_cv_types and not date_column:
                    self._add_run_warning(
                        f"Per-group walk-forward validation (CV type '{cv_type}') was "
                        "requested but no date column was found in the data. Per-group "
                        "validation was downgraded to random k-fold cross-validation "
                        "(vfold_cv), which is not chronological. Set a date column to "
                        "run true walk-forward validation."
                    )
                    v = min(cv_config.get("v", 5), len(group_data) // 2)
                    cv_by_group[group] = vfold_cv(
                        group_data, v=max(2, v), seed=seed, target=target_col
                    )
                    continue

                if cv_type == "time_series_cv":
                    # Adjust CV parameters for group data size
                    initial = _clamp_cv_val(cv_config.get("initial", 100), len(group_data) // 2)
                    assess = _clamp_cv_val(cv_config.get("assess", 30), len(group_data) // 4)

                    cv_by_group[group] = time_series_cv(
                        group_data,
                        date_column=date_column,
                        initial=initial,
                        assess=assess,
                        skip=cv_config.get("skip", 0),
                        cumulative=cv_config.get("cumulative", True),
                        slice_limit=slice_limit,
                        target=target_col,
                    )
                elif cv_type == "sliding_window":
                    # sliding_window = time_series_cv with cumulative=False
                    initial = _clamp_cv_val(cv_config.get("initial", 100), len(group_data) // 2)
                    assess = _clamp_cv_val(cv_config.get("assess", 30), len(group_data) // 4)

                    cv_by_group[group] = time_series_cv(
                        group_data,
                        date_column=date_column,
                        initial=initial,
                        assess=assess,
                        skip=cv_config.get("skip", 0),
                        cumulative=False,
                        slice_limit=slice_limit,
                        target=target_col,
                    )
                elif cv_type in ("nested_cv", "time_series_nested_cv"):
                    # LCA-01/LCA-02: data is ALREADY filtered to a single group
                    # here, so nested CV degenerates to single-series time-series
                    # CV. The previous code called time_series_nested_cv with
                    # group_col=None, which raises ValueError ("Group column
                    # 'None' not found") AND returns the wrong shape
                    # (Dict[str, TimeSeriesCV] instead of a single TimeSeriesCV
                    # that fit_nested_resamples expects). Both errors were
                    # silently swallowed, dropping per-group nested CV metrics.
                    # Also accept the frontend's 'nested_cv' spelling (the
                    # standard-path sibling already handles both).
                    initial = _clamp_cv_val(cv_config.get("initial", 50), len(group_data) // 2)
                    assess = _clamp_cv_val(cv_config.get("assess", 20), len(group_data) // 4)
                    cv_by_group[group] = time_series_cv(
                        group_data,
                        date_column=date_column,
                        initial=initial,
                        assess=assess,
                        skip=cv_config.get("skip", 0),
                        cumulative=cv_config.get("cumulative", True),
                        slice_limit=slice_limit,
                        target=target_col,
                    )
                elif cv_type in self._PER_GROUP_ADVANCED_CV_TYPES:
                    cv_by_group[group] = self._advanced_cv_for_frame(
                        cv_type, group_data, cv_config, target_col, drop_na_kw
                    )
                elif cv_type == "group_vfold_cv":
                    # I10: group_vfold_cv holds out WHOLE groups per fold, so it is a
                    # whole-dataset split — filtering to a single group here is
                    # meaningless (a single group cannot be held out against itself).
                    # The per-group evaluators (fit_global_resamples /
                    # fit_nested_resamples) also read cv_splits.date_column to re-sort
                    # each fold, which a VFoldCV does not have, so a per-group VFoldCV
                    # built here crashed every fold with
                    # "'VFoldCV' object has no attribute 'date_column'" and silently
                    # dropped all CV metrics. The run_workflow guard routes
                    # group_vfold_cv to the standard CV path before reaching here; this
                    # raise is a defensive backstop so a future caller that bypasses the
                    # guard fails loudly instead of fabricating empty CV metrics.
                    raise ValueError(
                        "group_vfold_cv is a whole-dataset split (it holds out entire "
                        "groups per fold) and cannot be created per single group. Use "
                        "the standard CV path (do not set cv.per_group), or use "
                        "vfold_cv for per-group random folds, or fit_mode='standard'."
                    )
                elif cv_type == "vfold_cv":
                    # Per-group random k-fold is a legitimate within-group split.
                    v = min(cv_config.get("v", 5), len(group_data) // 2)
                    cv_by_group[group] = vfold_cv(
                        group_data, v=max(2, v), seed=seed, target=target_col
                    )
                elif cv_type in ("loo_cv", "mc_cv", "bootstrap", "bootstraps"):
                    raise ValueError(
                        f"Per-group CV type '{cv_type}' is not supported by the backend."
                    )
                else:
                    raise ValueError(
                        f"Unknown per-group CV type '{cv_type}'. Supported: time_series_cv, "
                        "sliding_window, nested_cv, time_series_nested_cv, vfold_cv, "
                        "purged_cv, combinatorial_purged_cv, walk_forward_cv, "
                        "sliding_index, sliding_period. (group_vfold_cv is a "
                        "whole-dataset split and must use the standard CV path.)"
                    )

            except ValueError:
                # Configuration errors (unsupported CV type) must surface, not be
                # silently swallowed into an empty per-group split set.
                raise
            except Exception as e:
                logger.warning(f"Could not create CV for group {group}: {e}")

        return cv_by_group

    def _create_metrics(self) -> Any:
        """Create metric set from config using metric registry."""
        metrics_config = self.config.get("metrics", {})
        metric_names = list(metrics_config.get("all", ["rmse", "mae", "r_squared"]))
        # The chosen primary must be computed even when `all` omitted it.
        chosen = self._resolve_primary_metric(metrics_config)
        if chosen and chosen not in metric_names:
            metric_names.append(chosen)

        # Normalize metric names using the registry
        normalized_names = []
        for name in metric_names:
            canonical = normalize_metric_name(name)
            if canonical and canonical not in normalized_names:
                normalized_names.append(canonical)
            elif not canonical:
                logger.warning(f"Unknown metric '{name}', skipping")

        # If no valid metrics, use defaults
        if not normalized_names:
            logger.warning("No valid metrics found, using defaults: rmse, mae, r_squared")
            normalized_names = ["rmse", "mae", "r_squared"]

        # Always ensure core CV metrics are included so dashboard tabs have data.
        # smape, mape, mda are included regardless of frontend config so the
        # CV SMAPE / CV MAPE / CV MDA columns always populate in Model Comparison.
        _core_metrics = ["rmse", "mae", "r_squared", "smape", "mape", "mda"]
        for _m in _core_metrics:
            if _m not in normalized_names:
                normalized_names.append(_m)

        # Create metric set from normalized names
        # The tuning/resampling loop (py_tune) threads each fold's training
        # outcome into the metric set, so train-requiring metrics (rmsse, mase)
        # are computable and must not be filtered out.
        metric_set_fn = create_metric_set_from_names(normalized_names, has_train_series=True)
        if metric_set_fn is None:
            # Fallback to default metrics
            logger.warning("Failed to create metric set, using default: rmse, mae, r_squared")
            return metric_set(rmse, mae, r_squared)

        return metric_set_fn

    # Performance notes (kept with execute; the method itself stays short):
    # Execute the workflow and return results.
    #
    # Returns:
    # Dictionary with outputs, coefficients, stats, cv_results, model_stats
    #
    # Performance notes (BE13 review findings):
    # -------------------------------------------
    # 1. **Model fitting is the dominant cost** (~80-95% of total time).
    # The wf.fit() / wf_set.fit_nested() calls invoke py-tidymodels
    # model training. No safe shortcut here -- these are the real fits.
    #
    # 2. **DataFrame copies are intentional** in the global/nested paths
    # (lines ~1467-1485). These .copy() calls prevent SettingWithCopyWarning
    # and ensure we don't mutate the original extract_outputs() results.
    # Cost is negligible compared to model fitting.
    #
    # 3. **pd.concat + to_dict("records")** (lines ~1553, 1711) converts
    # DataFrames to JSON-serializable dicts. This is O(n_rows): ~0.1s at
    # 100k rows, but it scales linearly and becomes significant at the
    # panel/nested scale seen in production (1M+ output rows -> ~2s for
    # to_dict alone, and the result list is then held fully in memory).
    # See save_results() for the dominant serialization cost at that
    # scale (recursive convert_types walk + json.dump).
    #
    # 4. **SHAP computation** can be slow for large test sets. Already limited
    # to 100 samples (line ~2107). Further reduction would degrade quality.
    #
    # 5. **Conformal prediction** is fast (O(n) per method). Not a bottleneck.
    #
    # 6. **Formula compilation** (formulaic mold/forge) is cached internally
    # by py_hardhat after the first call per formula. No redundant work.
    #
    # 7. **Potential optimization: skip unnecessary inspect.signature calls**
    # (lines ~1966, 1991). These use Python introspection on each iteration
    # but are only called once per execution, so impact is negligible.
    #
    # Safe optimizations applied:
    # - Improved progress granularity (single-workflow runs report mid-fit).
    # - Avoided redundant DataFrame creation for single-metric stats.
    #
    def execute(self) -> Dict[str, Any]:
        """Execute the workflow and return outputs, coefficients, stats, and CV.

        Fit and tuning live in ``executor/tune_dispatch``. Result assembly lives
        in ``executor/result_serialize``. Recipe construction lives in
        ``executor/recipe_build``.
        """
        try:
            self.on_progress(5, "Loading data and configuration...")

            # Vintage as-of, then the date window, both before any split.
            # Absent as_of leaves the loaded rows unchanged.
            self._apply_as_of()
            self._apply_date_window()
            self._warn_repeated_dates_without_as_of()

            # Storage for fitted workflow objects (standard path) so that
            # _persist_fitted_object() can access them after execute() returns.
            self._fitted_workflows = {}

            # Get configurations
            recipes_config = self.config.get("recipes", [])
            models_config = self.config.get("models", [])
            tuning_config = self.config.get("tuning", {})
            workflow_set_config = self.config.get("workflow_set", {})

            # Apply user-configured NaN target handling before any splitting
            self._apply_nan_handling()

            # Safety net: replace inf/-inf with NaN in all numeric columns.
            # Recipe steps like step_pct_change can produce inf values that
            # crash statsmodels ("exog contains inf or nans").
            import numpy as np

            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            inf_mask = np.isinf(self.data[numeric_cols])
            inf_count = int(inf_mask.sum().sum())
            if inf_count > 0:
                self.data[numeric_cols] = self.data[numeric_cols].replace([np.inf, -np.inf], np.nan)
                logger.warning(
                    f"Replaced {inf_count} inf/-inf values with NaN in "
                    f"numeric columns before splitting"
                )

            # Safety net: if target column still has NaN values, drop them
            # automatically to prevent "Input y contains NaN" errors
            target_col = self.config.get("column_roles", {}).get("target")
            if target_col and target_col in self.data.columns:
                nan_count = int(self.data[target_col].isna().sum())
                if nan_count > 0:
                    before = len(self.data)
                    self.data = self.data.dropna(subset=[target_col]).copy()
                    logger.warning(
                        f"Auto-dropped {nan_count} rows with NaN in target "
                        f"column '{target_col}' ({before} -> {len(self.data)} rows)"
                    )

            # Drop user-excluded columns / groups BEFORE any predictor-NaN safety
            # net. Previously the NaN drop considered excluded columns (e.g. an
            # all-NaN metadata column), which could wipe usable rows and defeat
            # later imputation (ultrareview DASH-NAN).
            user_excluded = self.config.get("column_roles", {}).get("exclude", [])
            if user_excluded:
                drop_cols = [c for c in user_excluded if c in self.data.columns]
                if drop_cols:
                    logger.info(f"Dropping user-excluded columns from data: {drop_cols}")
                    self.data = self.data.drop(columns=drop_cols)

            excluded_groups = self.config.get("column_roles", {}).get("excluded_groups", [])
            group_column = self.config.get("column_roles", {}).get("group")
            if excluded_groups and group_column and group_column in self.data.columns:
                before_len = len(self.data)
                self.data = self.data[~self.data[group_column].isin(excluded_groups)]
                logger.info(
                    f"Excluded {before_len - len(self.data)} rows from {len(excluded_groups)} excluded groups: {excluded_groups}"
                )

            # Predictor-NaN safety net — ONLY when recipes will not handle NaNs.
            # Imputation / naomit steps must see the original missing values;
            # dropping here silently defeats them.
            _NAN_HANDLING_STEPS = {
                "step_impute_mean",
                "step_impute_median",
                "step_impute_mode",
                "step_impute_knn",
                "step_impute_bag",
                "step_impute_linear",
                "step_impute_roll",
                "step_impute_mice",
                "step_impute_locf",
                "step_naomit",
            }
            recipes_handle_nans = any(
                (step.get("type") or "") in _NAN_HANDLING_STEPS
                for rec in (recipes_config or [])
                for step in (rec.get("steps") or [])
            )
            if not recipes_handle_nans:
                date_col = self.config.get("column_roles", {}).get("date")
                group_col = self.config.get("column_roles", {}).get("group")
                declared_predictors = (
                    self.config.get("column_roles", {}).get("predictors", []) or []
                )
                non_predictor = {target_col, date_col, group_col} - {None}
                if declared_predictors:
                    predictor_cols = [
                        c
                        for c in declared_predictors
                        if c in self.data.columns
                        and c not in non_predictor
                        and pd.api.types.is_numeric_dtype(self.data[c])
                    ]
                else:
                    predictor_cols = [
                        c
                        for c in self.data.select_dtypes(include=[np.number]).columns
                        if c not in non_predictor
                    ]
                if predictor_cols:
                    pred_nan_count = int(self.data[predictor_cols].isna().sum().sum())
                    if pred_nan_count > 0:
                        before = len(self.data)
                        self.data = self.data.dropna(subset=predictor_cols).copy()
                        dropped = before - len(self.data)
                        logger.warning(
                            f"Auto-dropped {dropped} rows with NaN in predictor "
                            f"columns ({pred_nan_count} total NaN values, "
                            f"{before} -> {len(self.data)} rows)"
                        )
            else:
                logger.info(
                    "Skipping predictor-NaN auto-drop because recipe steps will "
                    "handle missing values (imputation / naomit)."
                )

            self.on_progress(10, "Creating models...")

            # Per-workflow errors (recipe creation failures, fit failures, skipped steps)
            workflow_errors = []
            self._skipped_steps = []

            # Create models
            models = []
            model_failures = []
            for model_config in models_config:
                try:
                    model = self._create_model(model_config)
                    models.append((model_config["name"], model))
                except Exception as e:
                    logger.warning(f"Failed to create model {model_config.get('name')}: {e}")
                    name = model_config.get("name") or model_config.get("model_type", "unknown")
                    model_failures.append(f"{name}: {e}")
                    workflow_errors.append(
                        {"wflow_id": name, "error": f"Model creation failed: {e}"}
                    )

            if not models:
                raise ValueError(
                    "No valid models could be created. " + "; ".join(model_failures)
                    if model_failures
                    else "No valid models could be created"
                )

            self.on_progress(20, "Creating recipes...")

            # Excludes already applied above (before predictor-NaN safety net).
            # Determine fit mode early to properly exclude group column from formulas
            # when doing nested fitting (group column won't exist in per-group data)
            has_group = group_column is not None and group_column in self.data.columns
            fit_mode = workflow_set_config.get("fit_mode", "auto")
            if fit_mode == "auto":
                fit_mode = "nested" if has_group else "standard"

            # Exclude group column from formula during nested fitting
            # (user-excluded columns already dropped from self.data above)
            exclude_columns = [group_column] if (fit_mode == "nested" and has_group) else None

            logger.info(
                f"Early fit mode detection: fit_mode={fit_mode}, group_column={group_column}, exclude_columns={exclude_columns}"
            )

            # Create recipes/formulas - check if any have steps
            recipes = []
            formulas = []
            use_recipes = False

            for recipe_config in recipes_config:
                steps = recipe_config.get("steps", [])
                if steps:
                    # Has steps - create a full Recipe object
                    try:
                        recipe = self._create_recipe(recipe_config, exclude_columns=exclude_columns)
                        # Auto-append step_naomit if recipe has NaN-producing steps
                        # but user didn't include one explicitly
                        nan_producing = {
                            "step_lag",
                            "step_lead",
                            "step_diff",
                            "step_pct_change",
                            "step_rolling",
                            "step_ewm",
                            "step_expanding",
                        }
                        step_types = {s.get("type") for s in steps}
                        if step_types & nan_producing and "step_naomit" not in step_types:
                            recipe = recipe.step_naomit()
                            logger.info(
                                f"Auto-appended step_naomit to recipe "
                                f"'{recipe_config.get('name')}' (has NaN-producing steps)"
                            )
                        use_recipes = True
                        recipes.append((recipe_config["name"], recipe))
                    except Exception as e:
                        logger.warning(
                            f"Failed to create recipe '{recipe_config.get('name')}': {e}"
                        )
                        logger.warning(f"Full traceback:\n{traceback.format_exc()}")
                        workflow_errors.append(
                            {
                                "wflow_id": recipe_config.get("name", "unknown"),
                                "error": f"Recipe creation failed: {e}",
                            }
                        )
                        # Fall back to formula-only for this recipe so remaining recipes aren't lost
                        try:
                            formula = self._create_formula(
                                recipe_config, exclude_columns=exclude_columns
                            )
                            formulas.append((recipe_config["name"], formula))
                            logger.info(
                                f"Fell back to formula-only for recipe '{recipe_config.get('name')}'"
                            )
                        except Exception:
                            pass  # Skip entirely if even formula creation fails
                else:
                    # No steps - just use formula
                    try:
                        formula = self._create_formula(
                            recipe_config, exclude_columns=exclude_columns
                        )
                        formulas.append((recipe_config["name"], formula))
                    except Exception as e:
                        logger.warning(
                            f"Failed to create formula for '{recipe_config.get('name')}': {e}"
                        )
                        workflow_errors.append(
                            {
                                "wflow_id": recipe_config.get("name", "unknown"),
                                "error": f"Formula creation failed: {e}",
                            }
                        )

            # Surface skipped recipe steps as workflow warnings
            if self._skipped_steps:
                for skip in self._skipped_steps:
                    workflow_errors.append(
                        {
                            "wflow_id": skip["recipe"],
                            "error": f"Step skipped: {skip['step']} — {skip['error']}",
                        }
                    )

            if not recipes and not formulas:
                # Default formula - also exclude group column if nested,
                # and always exclude datetime columns
                target = self.config["column_roles"].get("target", "y")
                all_cols = list(self.data.columns)
                date_col = self.config.get("column_roles", {}).get("date")
                non_numeric_dt = [
                    c for c in all_cols if pd.api.types.is_datetime64_any_dtype(self.data[c])
                ]
                excluded_set = set(
                    (exclude_columns or [])
                    + [target]
                    + ([date_col] if date_col else [])
                    + non_numeric_dt
                )
                predictors = [c for c in all_cols if c not in excluded_set]
                default_formula = (
                    f"{target} ~ {' + '.join(predictors)}" if predictors else f"{target} ~ ."
                )
                formulas = [("default", default_formula)]

            self.on_progress(30, "Setting up cross-validation...")

            # Create CV splits
            cv = self._create_cv_splits()

            # Create metric set
            metrics = self._create_metrics()

            self.on_progress(40, "Creating workflow set...")

            # Create WorkflowSet
            mode = workflow_set_config.get("mode", "cross")

            if mode == "cross":
                # Cross all recipes/formulas with all models
                if recipes and not formulas:
                    # All recipes (no fallbacks)
                    wf_set = WorkflowSet.from_cross(
                        recipes=[r[1] for r in recipes],
                        models=[m[1] for m in models],
                    )
                elif formulas and not recipes:
                    # All formulas (no recipes or all fell back)
                    wf_set = WorkflowSet.from_cross(
                        formulas=[f[1] for f in formulas],
                        models=[m[1] for m in models],
                    )
                else:
                    # Mix of recipes and formulas — build individual workflows
                    workflows = []
                    for recipe_name, recipe in recipes:
                        for model_name, model in models:
                            wf = Workflow().add_recipe(recipe).add_model(model)
                            workflows.append((f"{recipe_name}_{model_name}", wf))
                    for formula_name, formula in formulas:
                        for model_name, model in models:
                            wf = Workflow().add_formula(formula).add_model(model)
                            workflows.append((f"{formula_name}_{model_name}", wf))
                    wf_set = WorkflowSet.from_workflows(workflows)
            else:
                # Individual workflows
                workflows = []
                for recipe_name, recipe in recipes:
                    for model_name, model in models:
                        wf = Workflow().add_recipe(recipe).add_model(model)
                        workflows.append((f"{recipe_name}_{model_name}", wf))
                for formula_name, formula in formulas:
                    for model_name, model in models:
                        wf = Workflow().add_formula(formula).add_model(model)
                        workflows.append((f"{formula_name}_{model_name}", wf))
                wf_set = WorkflowSet.from_workflows(workflows)

            expected_signs = self.config.get("expected_signs") or {}
            if expected_signs:
                for wf_id, wf in list(wf_set.workflows.items()):
                    wf_set.workflows[wf_id] = wf.add_expected_signs(expected_signs)

            post_kwargs = postprocessor_kwargs(self.config.get("postprocessor"))
            if post_kwargs:
                for wf_id, wf in list(wf_set.workflows.items()):
                    wf_set.workflows[wf_id] = wf.add_postprocessor(**post_kwargs)

            dispatched = dispatch_fit_and_tune(
                self,
                cv=cv,
                fit_mode=fit_mode,
                group_column=group_column,
                has_group=has_group,
                metrics=metrics,
                models_config=models_config,
                tuning_config=tuning_config,
                wf_set=wf_set,
                workflow_errors=workflow_errors,
                workflow_set_config=workflow_set_config,
            )
            return serialize_execution_results(
                self,
                coefficients=dispatched["coefficients"],
                cv_fold_metrics=dispatched["cv_fold_metrics"],
                cv_results=dispatched["cv_results"],
                cv_results_data=dispatched["cv_results_data"],
                fit_mode=fit_mode,
                fitted_workflows_bound=dispatched["fitted_workflows_bound"],
                fitted_workflows_value=dispatched["fitted_workflows"],
                formulas=formulas,
                group_column=group_column,
                has_group=has_group,
                has_tunable_params=dispatched["has_tunable_params"],
                model_stats=dispatched["model_stats"],
                models=models,
                outputs=dispatched["outputs"],
                ranked_results=dispatched["ranked_results"],
                recipes=recipes,
                results=dispatched["results"],
                run_cv=dispatched["run_cv"],
                stats=dispatched["stats"],
                test_data=dispatched["test_data"],
                tuning_method=dispatched["tuning_method"],
                use_recipes=use_recipes,
                wf_set=wf_set,
                workflow_errors=workflow_errors,
            )

        except Exception as e:
            logger.error(f"Workflow execution failed: {e}")
            logger.error(traceback.format_exc())
            raise

    def save_results(self, results: Dict[str, Any], job_id: str) -> Path:
        """Save results to disk.

        Fast path (orjson): the result dict is serialized in a single C pass.
        orjson with ``OPT_SERIALIZE_NUMPY`` handles numpy scalars/arrays
        natively and writes NaN/Inf as JSON ``null`` (RFC 8259), so the old
        recursive ``convert_types`` Python walk — which rebuilt the *entire*
        nested structure in memory and roughly doubled peak RSS for the result
        payload before json.dump ran — is no longer needed.  Only pandas/numpy
        datetime sentinels (``Timestamp``, ``NaT``, ``datetime64``) need the
        ``_orjson_default`` callback, and that fires once per such leaf rather
        than for every value.  The C-encoded ``bytes`` are written straight to
        the file handle, so we never hold both a rebuilt dict *and* a serialized
        string in memory at once.

        Fallback path (stdlib json): kept byte-for-byte equivalent to the prior
        implementation for the rare environment where orjson is unavailable —
        recursive ``convert_types`` walk + ``json.dump(default=str)``.  Both
        paths emit the SAME top-level keys and the SAME row contents (numbers
        may render as ``1.0`` vs ``1``; NaN/NaT always become ``null``).
        """
        result_path = self.results_dir / f"{job_id}.json"

        # Quick win #8: avoid writing a byte-identical model_stats / stats
        # duplicate to disk. In the aliased fit paths model_stats IS the same
        # list object as stats, so the saved JSON would carry ~3 MB twice and
        # re-parse it on every read. When they are the same object, serialize
        # model_stats as null and let the results loaders (api/routes/results.py
        # + story.py) re-inflate the alias on read. This is a SERIALIZATION-only
        # concern: we shallow-copy so the caller's in-memory dict still holds the
        # real list (in-memory consumers such as _execute_workflow keep working).
        # When model_stats genuinely differs (CV merge / tuned path build fresh
        # lists), the objects are not identical and nothing is changed.
        if results.get("model_stats") is results.get("stats") and results.get("stats") is not None:
            results = {**results, "model_stats": None}

        if _HAS_ORJSON:
            # Single C-speed pass over the raw dict. ``default`` only handles
            # the datetime sentinels orjson + OPT_SERIALIZE_NUMPY can't reach.
            def _orjson_default(obj):
                if obj is pd.NaT:
                    return None
                if isinstance(obj, pd.Timestamp):
                    return None if pd.isna(obj) else obj.isoformat()
                if isinstance(obj, np.datetime64):
                    return None if pd.isna(obj) else pd.Timestamp(obj).isoformat()
                # Last-resort coercion mirrors the old ``default=str`` fallback
                # in json.dump so unexpected custom objects don't crash the save.
                return str(obj)

            payload = orjson.dumps(
                results,
                default=_orjson_default,
                option=orjson.OPT_SERIALIZE_NUMPY,
            )
            # Binary write — avoids decoding the C bytes to a Python str first.
            with open(result_path, "wb") as f:
                f.write(payload)

            return result_path

        # ------------------------------------------------------------------
        # Fallback: stdlib json with a recursive numpy/NaN/Timestamp walker.
        # ------------------------------------------------------------------
        def convert_types(obj):
            # Handle NaT/NaN early - these are falsy sentinels, not real values
            if obj is pd.NaT:
                return None
            if isinstance(obj, np.ndarray):
                return [convert_types(v) for v in obj.tolist()]
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                if np.isnan(obj):
                    return None
                return float(obj)
            elif isinstance(obj, float):
                # Catch plain Python float('nan') / float('inf') which json.dump
                # writes as NaN/Infinity (invalid JSON)
                if math.isnan(obj) or math.isinf(obj):
                    return None
                return obj
            elif isinstance(obj, pd.Timestamp):
                if pd.isna(obj):
                    return None
                return obj.isoformat()
            elif isinstance(obj, np.datetime64):
                if pd.isna(obj):
                    return None
                return pd.Timestamp(obj).isoformat()
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(v) for v in obj]
            return obj

        results = convert_types(results)

        with open(result_path, "w") as f:
            json.dump(results, f, default=str)

        return result_path


def execute_workflow_sync(
    data_path: str,
    config: Dict[str, Any],
    results_dir: Path,
    job_id: str,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Synchronous wrapper for workflow execution.
    Use this when calling from async context with run_in_executor.
    """
    executor = WorkflowExecutor(
        data_path=data_path,
        config=config,
        results_dir=results_dir,
        on_progress=on_progress,
        cancel_check=cancel_check,
    )

    results = executor.execute()

    # Persist the fitted workflow objects via joblib for the forecast, What-If,
    # SHAP and PDP routes. A fit that could not be saved is recorded in the
    # results (a run warning and metadata) before they are written, so those
    # routes can name the cause instead of guessing.
    save_failures = _persist_fitted_object(executor, results, results_dir, job_id)
    _record_fit_save_failures(results, save_failures)
    executor.save_results(results, job_id)

    # Persist test data for PDP/ALE/What-If endpoints
    _persist_test_data(executor, results_dir, job_id)

    return results


def _dump_failure(obj: Any) -> Optional[str]:
    """Why ``obj`` cannot be written with joblib, or None when it can."""
    import io

    import joblib

    try:
        joblib.dump(obj, io.BytesIO())
    except Exception as exc:  # noqa: BLE001 - any pickling error means "cannot save"
        return f"{type(exc).__name__}: {exc}"
    return None


def _fit_model_type(wf_fit: Any) -> Optional[str]:
    spec = getattr(getattr(wf_fit, "fit", None), "spec", None)
    return getattr(spec, "model_type", None)


def _persist_fitted_object(
    executor: WorkflowExecutor,
    results: Dict[str, Any],
    results_dir: Path,
    job_id: str,
) -> List[Dict[str, Any]]:
    """
    Persist the fitted workflow/workflowset object using joblib.dump so that the
    /forecast/generate, /whatif, /interpret, and /results/pdp endpoints can reload
    and use them.

    Supports standard-path, global-path, and nested-path fitted workflows.
    Nested-path workflows are stored as "{wf_id}__{group}" keys.

    A fit that cannot be pickled does not cost the others theirs: the file is
    written without it. Returns one ``{"key", "wflow_id", "model_type",
    "error"}`` record per fit left out (empty when everything was saved).
    """
    import joblib

    failures: List[Dict[str, Any]] = []
    fitted_wfs = getattr(executor, "_fitted_workflows", {}) or {}
    if not fitted_wfs:
        logger.info(
            f"Fitted object persistence skipped for {job_id}: " "no fitted workflows collected."
        )
        return failures

    nested_fits = getattr(executor, "_nested_fits", None) or {}

    def _wflow_of(key: str) -> str:
        for wf_id in nested_fits:
            if key.startswith(f"{wf_id}__"):
                return wf_id
        return key

    pkl_path = results_dir / f"{job_id}_fitted.pkl"
    to_save = dict(fitted_wfs)
    try:
        joblib.dump(to_save, pkl_path)
    except Exception as exc:  # noqa: BLE001
        # A failed dump leaves a truncated file that later loads raise
        # EOFError on; remove it, then save every fit that can be saved.
        pkl_path.unlink(missing_ok=True)
        logger.warning(f"Could not persist every fitted workflow for {job_id}: {exc}")
        for key, wf_fit in fitted_wfs.items():
            reason = _dump_failure(wf_fit)
            if reason is not None:
                to_save.pop(key)
                failures.append(
                    {
                        "key": key,
                        "wflow_id": _wflow_of(key),
                        "model_type": _fit_model_type(wf_fit),
                        "error": reason,
                    }
                )
        if not failures:
            # Each fit saves alone but not together (for example a disk
            # error): nothing is kept, and every fit is reported.
            failures = [
                {
                    "key": key,
                    "wflow_id": _wflow_of(key),
                    "model_type": _fit_model_type(wf_fit),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                for key, wf_fit in fitted_wfs.items()
            ]
            to_save = {}
        if to_save:
            try:
                joblib.dump(to_save, pkl_path)
            except Exception as exc2:  # noqa: BLE001
                pkl_path.unlink(missing_ok=True)
                logger.warning(f"Could not persist fitted object for {job_id}: {exc2}")
                failures.extend(
                    {
                        "key": key,
                        "wflow_id": _wflow_of(key),
                        "model_type": _fit_model_type(wf_fit),
                        "error": f"{type(exc2).__name__}: {exc2}",
                    }
                    for key, wf_fit in to_save.items()
                )
                to_save = {}
    if not to_save:
        return failures

    keys_preview = list(to_save.keys())[:10]
    suffix = f" ... and {len(to_save) - 10} more" if len(to_save) > 10 else ""
    logger.info(
        f"Persisted {len(to_save)} fitted workflow(s) to {pkl_path} " f"({keys_preview}{suffix})."
    )

    if nested_fits:
        from services.fit_store import dump_nested_fits

        failed_wfs = {f["wflow_id"] for f in failures}
        kept_nested = {k: v for k, v in nested_fits.items() if k not in failed_wfs}
        if kept_nested:
            nested_path = results_dir / f"{job_id}_nested.pkl"
            try:
                # Per-group fits already in _fitted.pkl are stored once, as
                # references the loaders resolve (services/fit_store.py).
                n_refs = dump_nested_fits(kept_nested, to_save, nested_path)
                logger.info(
                    f"Persisted {len(kept_nested)} NestedWorkflowFit object(s) to "
                    f"{nested_path} ({n_refs} per-group fit(s) stored as references "
                    f"into {pkl_path.name})"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Could not persist nested fits for {job_id}: {exc}")
                failures.extend(
                    {
                        "key": wf_id,
                        "wflow_id": wf_id,
                        "model_type": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    for wf_id in kept_nested
                )
    return failures


def _record_fit_save_failures(results: Dict[str, Any], failures: List[Dict[str, Any]]) -> None:
    """Put the fits the run could not save into the results, before they are written.

    One run warning per workflow in ``workflow_errors`` and the full list in
    ``metadata["fit_save_failures"]`` (read by the SHAP and Forecast routes).
    """
    if not failures:
        return
    from services.fit_store import SAVE_FAILURES_KEY

    metadata = results.setdefault("metadata", {})
    metadata[SAVE_FAILURES_KEY] = list(failures)
    errors = results.get("workflow_errors")
    if not isinstance(errors, list):
        errors = []
        results["workflow_errors"] = errors
    by_wf: Dict[str, List[Dict[str, Any]]] = {}
    for failure in failures:
        by_wf.setdefault(failure["wflow_id"], []).append(failure)
    for wf_id, items in by_wf.items():
        model = next((f["model_type"] for f in items if f.get("model_type")), None)
        what = f"The fitted {model} model" if model else "The fitted model"
        if len(items) > 1:
            what += f" ({len(items)} saved fits)"
        errors.append(
            {
                "wflow_id": wf_id,
                "error": (
                    f"{what} could not be saved ({items[0]['error']}), so SHAP, partial "
                    "dependence, Forecast and What-If cannot use it after the run. "
                    "The run's metrics and outputs are unaffected."
                ),
                "kind": "warning",
            }
        )
    if results.get("status") == "completed":
        results["status"] = "completed_with_errors"


def _persist_test_data(
    executor: WorkflowExecutor,
    results_dir: Path,
    job_id: str,
) -> None:
    """
    Persist test data as parquet for PDP/ALE/SHAP endpoints.
    This allows computing proper partial dependence from the fitted model.
    """
    try:
        test_data = getattr(executor, "_test_data", None)
        if test_data is None or not isinstance(test_data, pd.DataFrame) or len(test_data) == 0:
            logger.info(f"Test data persistence skipped for {job_id}: no test data available")
            return

        parquet_path = results_dir / f"{job_id}_testdata.parquet"
        test_data.to_parquet(parquet_path, index=False)
        logger.info(f"Persisted test data ({len(test_data)} rows) to {parquet_path}")

    except Exception as e:
        logger.warning(f"Could not persist test data for {job_id}: {e}")


class _TuneResultsCollection:
    """
    Wrapper that aggregates multiple per-workflow TuneResults into a structure
    that serialize_tune_landscape can handle uniformly.

    Mimics the WorkflowSetResults.results list format so the existing inner
    TuneResults extraction logic works unchanged.
    """

    def __init__(self, results_list):
        self.results = []
        for i, tr in enumerate(results_list):
            wf_id = getattr(tr, "_wflow_id", f"wf_{i}")
            self.results.append({"tune_results": tr, "wflow_id": wf_id})

    def collect_metrics(self, summarize: bool = True) -> pd.DataFrame:
        """Aggregate metrics from all wrapped TuneResults.

        Each TuneResults.collect_metrics() returns fold-level rows with
        columns like ``metric``, ``value``, ``.config``, etc.  When
        *summarize* is True we group by ``(wflow_id, .config, metric)`` and
        return ``mean``, ``std``, ``n`` – preserving ALL configs so the
        tuning landscape can visualize the full parameter space.
        """
        all_dfs = []
        for entry in self.results:
            tr = entry["tune_results"]
            wf_id = entry["wflow_id"]
            if not hasattr(tr, "collect_metrics"):
                continue
            try:
                df = tr.collect_metrics()
            except Exception:
                continue
            if df is None or len(df) == 0:
                continue
            df = df.copy()
            df["wflow_id"] = wf_id

            # Merge parameter values from the grid so each config row
            # carries the actual hyperparameter values for visualization.
            grid = getattr(tr, "grid", None)
            if grid is not None and hasattr(grid, "columns") and ".config" in df.columns:
                param_cols = [c for c in grid.columns if c != ".config"]
                if param_cols and ".config" in grid.columns:
                    df = df.merge(grid, on=".config", how="left", suffixes=("", "_grid"))

            all_dfs.append(df)
        if not all_dfs:
            return pd.DataFrame()
        combined = pd.concat(all_dfs, ignore_index=True)
        if summarize and "value" in combined.columns and "metric" in combined.columns:
            combined["value"] = pd.to_numeric(combined["value"], errors="coerce")
            # Group by config to preserve all configs (not just the best)
            group_cols = ["wflow_id", "metric"]
            if ".config" in combined.columns:
                group_cols = ["wflow_id", ".config", "metric"]
            summary = (
                combined.groupby(group_cols)["value"]
                .agg([("mean", "mean"), ("std", "std"), ("n", "count")])
                .reset_index()
            )
            # Carry forward parameter columns from the first row of each config
            param_cols = [
                c
                for c in combined.columns
                if c not in {"wflow_id", ".config", "metric", "value", "std", "n", "mean"}
                and not c.startswith(".")
            ]
            if param_cols and ".config" in combined.columns:
                param_df = (
                    combined.groupby(["wflow_id", ".config"])[param_cols].first().reset_index()
                )
                summary = summary.merge(param_df, on=["wflow_id", ".config"], how="left")
            return summary
        return combined


def _collect_metrics_safe(obj) -> Optional[pd.DataFrame]:
    """
    Call collect_metrics() on a TuneResults or WorkflowSetResults, handling
    the difference in signatures: TuneResults takes no args while
    WorkflowSetResults accepts summarize=True.
    """
    if not hasattr(obj, "collect_metrics"):
        return None
    try:
        return obj.collect_metrics(summarize=True)
    except TypeError:
        # TuneResults.collect_metrics() takes no arguments
        return obj.collect_metrics()


def _collect_fold_level_metrics_safe(obj) -> Optional[pd.DataFrame]:
    """
    Collect GENUINE per-fold (un-summarized) CV metrics.

    HONESTY HOLD (I9): this is the only source of real per-fold trajectories for
    the leaderboard sparklines. Unlike ``_collect_metrics_safe`` (which calls
    ``collect_metrics(summarize=True)`` and aggregates every fold into a single
    mean/std, DESTROYING the per-fold series) this requests the un-summarized
    fold-level frame so each resample/fold keeps its own row. We never average
    or interpolate here — if the un-summarized frame is unavailable, callers get
    ``None`` and the sparkline stays an explicit "pending", never a fabricated
    trajectory.

    Accepted input shapes (all from ``collect_metrics(summarize=False)``):
      * LONG with a ``.resample`` fold label and a ``metric``/``value`` pair
        (tune / fit_resamples, ``_TuneResultsCollection``);
      * LONG with a ``fold`` column and a ``metric``/``value`` pair
        (``WorkflowSet.fit_global_resamples``: ``wflow_id, group, fold,
        metric, value, preprocessor, model``);
      * WIDE with a ``fold`` index column and one column per metric (nested
        resamples).

    Returns a long-format frame normalized to columns
    ``wflow_id, group, metric, fold, value`` (plus ``.config`` when present),
    or ``None`` when no genuine fold-level data exists.
    """
    if not hasattr(obj, "collect_metrics"):
        return None

    # Request the UN-summarized frame. Three shapes exist across the stack:
    #   * tune / fit_resamples (_TuneResultsCollection): LONG format with a
    #     ``.resample`` fold label and a ``metric``/``value`` pair.
    #   * global resamples (fit_global_resamples): LONG format with a ``fold``
    #     column and a ``metric``/``value`` pair.
    #   * nested resamples: WIDE format with a ``fold`` index column and one
    #     column per metric.
    raw: Optional[pd.DataFrame] = None
    try:
        raw = obj.collect_metrics(summarize=False)
    except TypeError:
        # TuneResults.collect_metrics() takes no arguments but already returns
        # fold-level (un-summarized) rows.
        try:
            raw = obj.collect_metrics()
        except Exception:
            return None
    except Exception:
        return None

    if raw is None or not isinstance(raw, pd.DataFrame) or len(raw) == 0:
        return None

    raw = raw.copy()
    cols = set(raw.columns)

    # --- LONG format (tune / fit_resamples / global resamples) ---------------
    # Requires a real per-fold identifier (``.resample`` or ``fold``). Without
    # one the frame is already aggregated and provides NO genuine per-fold
    # series.
    if {"metric", "value"}.issubset(cols) and (".resample" in cols or "fold" in cols):
        fold_col = ".resample" if ".resample" in cols else "fold"
        keep = ["metric", "value", fold_col]
        if "wflow_id" in cols:
            keep.append("wflow_id")
        if "group" in cols:
            keep.append("group")
        if ".config" in cols:
            keep.append(".config")
        long_df = raw[keep].rename(columns={fold_col: "fold"})
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        long_df = long_df.dropna(subset=["value"])
        if len(long_df) == 0:
            return None
        if "group" not in long_df.columns:
            long_df["group"] = None
        if ".config" not in long_df.columns:
            long_df[".config"] = None
        return long_df

    # --- WIDE format (nested resamples) -------------------------------------
    # Requires a real ``fold`` index column and no metric/value pair (that
    # shape is LONG, handled above). Melt the per-metric columns into long
    # format so the leaderboard can read each fold's value directly.
    if "fold" in cols:
        id_cols = [c for c in ("fold", "wflow_id", "group") if c in cols]
        metric_cols = [
            c
            for c in raw.columns
            if c not in id_cols
            and c not in ("preprocessor", "model", "n", "n_groups", "mean", "std")
            and not str(c).startswith(".")
        ]
        if not metric_cols:
            return None
        long_df = raw.melt(
            id_vars=id_cols,
            value_vars=metric_cols,
            var_name="metric",
            value_name="value",
        )
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        long_df = long_df.dropna(subset=["value"])
        if len(long_df) == 0:
            return None
        if "group" not in long_df.columns:
            long_df["group"] = None
        long_df[".config"] = None
        return long_df

    # No genuine per-fold identifier present -> no real trajectory available.
    return None


def _merge_grid_into_metrics(tune_result, metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge parameter columns from TuneResults.grid into the metrics DataFrame
    via the .config join key.  If .config is missing or the grid is empty,
    returns the original metrics_df unchanged.
    """
    grid = getattr(tune_result, "grid", None)
    if grid is None or not isinstance(grid, pd.DataFrame) or grid.empty:
        return metrics_df
    if ".config" not in metrics_df.columns or ".config" not in grid.columns:
        return metrics_df

    # Summarise metrics per config (mean/std/n across resamples) before merging
    # so the grid join is 1:1 per config×metric.
    if ".resample" in metrics_df.columns and "metric" in metrics_df.columns:
        agg = (
            metrics_df.groupby([".config", "metric"])["value"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"count": "n"})
        )
    else:
        agg = metrics_df

    merged = agg.merge(grid, on=".config", how="left")
    # Recover integer types that pandas may have coerced to float during merge
    for col in merged.columns:
        if col in _TUNE_INT_PARAMS and merged[col].dtype in (float, "float64"):
            non_null = merged[col].dropna()
            if len(non_null) > 0 and (non_null == non_null.astype(int)).all():
                merged[col] = merged[col].astype("Int64")  # nullable int
    return merged


def _tune_selection_params(
    tune_results: Any,
    method: str,
    primary_metric: str,
    reserved_cols: set,
    failure_level: int,
) -> Optional[Dict[str, Any]]:
    """Parameters a TuneResults selector picks, as JSON-ready plain values.

    ``method`` is ``"select_best"`` or ``"select_by_one_std_err"``. Returns None
    when the object has no such selector, the selector fails, or it selects
    nothing. Reserved columns and missing values (None, NaN) are dropped.
    """
    selector = getattr(tune_results, method, None)
    if selector is None:
        return None
    try:
        selected = selector(metric=primary_metric)
    except Exception as e:
        logger.log(failure_level, f"Could not get {method} params: {e}")
        return None
    if selected is None or len(selected) == 0:
        return None
    row = selected.iloc[0] if hasattr(selected, "iloc") else selected
    params: Dict[str, Any] = {}
    for k, v in row.items():
        if k in reserved_cols or v is None or v is pd.NA:
            continue
        if isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, (float, np.floating)):
            if np.isnan(v):
                continue
            v = float(v)
        params[k] = v
    return params


def serialize_tune_landscape(
    tune_results_obj: Any,
    primary_metric: str = "rmse",
) -> Optional[Dict[str, Any]]:
    """
    Serialise tune_grid/tune_bayes/etc. results into a tune_landscape dict
    that can be stored in the job result JSON.

    Called from the executor after tuning completes. Returns a dict with:
    - combinations: list of {params, metric, mean, std, n, wflow_id?}
    - best_params: dict of best hyperparameters (of the first workflow)
    - one_se_params: dict of 1-SE-rule hyperparameters (if available)
    - best_wflow_id / one_se_wflow_id: the workflow those two came from (None
      for a single TuneResults)
    - selections: one {wflow_id, best_params, one_se_params} per workflow,
      each picked by that workflow's own TuneResults

    Handles:
    - TuneResults (single-workflow tuning) — merges .grid for param columns
    - _TuneResultsCollection (per-workflow tuning with multiple TuneResults)
    - WorkflowSetResults (from wf_set.tune_grid()) — extracts inner TuneResults
    """
    if tune_results_obj is None:
        return None

    try:
        # -----------------------------------------------------------
        # 1. Extract inner TuneResults list (if present)
        # -----------------------------------------------------------
        # Both _TuneResultsCollection and WorkflowSetResults store a
        # .results list of dicts with "tune_results" and "wflow_id".
        inner_tune_results = None
        inner_wflow_ids = None
        if hasattr(tune_results_obj, "results") and isinstance(tune_results_obj.results, list):
            inner_tune_results = []
            inner_wflow_ids = []
            for i, r in enumerate(tune_results_obj.results):
                if isinstance(r, dict) and "tune_results" in r:
                    inner_tune_results.append(r["tune_results"])
                    inner_wflow_ids.append(r.get("wflow_id", f"workflow_{i}"))
            if not inner_tune_results:
                inner_tune_results = None
                inner_wflow_ids = None

        # Pick the first inner TuneResults for best/1-SE selection
        source_obj = inner_tune_results[0] if inner_tune_results else tune_results_obj

        # -----------------------------------------------------------
        # 2. Build the combined metrics DataFrame with param columns
        # -----------------------------------------------------------
        reserved_cols = {
            "metric",
            "mean",
            "std",
            "n",
            "value",
            "wflow_id",
            "model",
            "preprocessor",
            "source",
            "group",
            "model_id",
            "split",
            ".metric",
            ".estimator",
            ".config",
            ".resample",
        }

        if inner_tune_results:
            # Multiple TuneResults — merge grid for each, concat with wflow_id
            all_dfs = []
            for i, tr in enumerate(inner_tune_results):
                try:
                    df = _collect_metrics_safe(tr)
                    if df is not None and len(df) > 0:
                        df = _merge_grid_into_metrics(tr, df)
                        df["wflow_id"] = inner_wflow_ids[i]
                        all_dfs.append(df)
                except Exception as e:
                    logger.warning(
                        f"serialize_tune_landscape: dropping workflow "
                        f"'{inner_wflow_ids[i]}' from tune_landscape — metrics merge failed: {e}"
                    )
            if not all_dfs:
                return None
            metrics_df = pd.concat(all_dfs, ignore_index=True)
        else:
            # Single object (TuneResults or WorkflowSetResults)
            metrics_df = _collect_metrics_safe(source_obj)
            if metrics_df is None or len(metrics_df) == 0:
                return None
            # For a bare TuneResults, merge in the grid params
            metrics_df = _merge_grid_into_metrics(source_obj, metrics_df)

        # -----------------------------------------------------------
        # Deduplicate to primary metric only
        # Each combination row should represent one parameter config, not one config×metric.
        # Keeping all metrics would produce N_configs × N_metrics rows and confuse the frontend.
        # -----------------------------------------------------------
        available_metrics: list = []
        if "metric" in metrics_df.columns:
            available_metrics = sorted(metrics_df["metric"].unique().tolist())
            if primary_metric in metrics_df["metric"].values:
                metrics_df = metrics_df[metrics_df["metric"] == primary_metric].reset_index(
                    drop=True
                )
            elif available_metrics:
                first_metric = available_metrics[0]
                logger.warning(
                    f"Primary metric '{primary_metric}' not in landscape metrics {available_metrics}. "
                    f"Falling back to '{first_metric}'."
                )
                metrics_df = metrics_df[metrics_df["metric"] == first_metric].reset_index(drop=True)

        # -----------------------------------------------------------
        # 3. Build combinations list
        # -----------------------------------------------------------
        combinations = []
        for _, row in metrics_df.iterrows():
            row_dict = row.to_dict()

            metric_name = row_dict.get("metric", primary_metric)
            mean_val = row_dict.get("mean", row_dict.get("value", 0))
            std_val = row_dict.get("std")
            n_val = row_dict.get("n")

            # Extract parameter columns (everything not in reserved_cols).
            # After concatenating workflows, a row holds NaN for every parameter
            # its own workflow does not tune. iterrows() can hand that NaN back
            # as a plain Python float, so both float kinds are checked: the
            # parameter is absent from this row, not zero and not null.
            params = {}
            for k, v in row_dict.items():
                if k not in reserved_cols and v is not None and v is not pd.NA:
                    if isinstance(v, (np.integer,)):
                        v = int(v)
                    elif isinstance(v, (float, np.floating)):
                        if np.isnan(v):
                            continue
                        # Recover whole-number floats to int for known integer params
                        if k in _TUNE_INT_PARAMS and v == int(v):
                            v = int(v)
                        else:
                            v = float(v)
                    params[k] = v

            combo = {
                "params": params,
                "metric": str(metric_name),
                "mean": float(mean_val) if mean_val is not None else 0.0,
                "std": (
                    float(std_val)
                    if std_val is not None
                    and not (isinstance(std_val, float) and np.isnan(std_val))
                    else None
                ),
                "n": int(n_val) if n_val is not None else None,
                # Store .config for fallback param lookup (not sent to frontend)
                "_config": row_dict.get(".config"),
            }
            # Include wflow_id, group, and model when available so frontend filters work
            wf_id = row_dict.get("wflow_id")
            if wf_id is not None:
                combo["wflow_id"] = str(wf_id)

            group_val = row_dict.get("group")
            if group_val is not None and str(group_val) not in ("", "global", "None"):
                combo["group"] = str(group_val)

            model_val = row_dict.get("model")
            if model_val is not None:
                combo["model"] = str(model_val)

            combinations.append(combo)

        # Fallback: if all params are empty, rebuild param lookup directly from
        # each TuneResults.grid and match on the stored .config key.
        if all(not c.get("params") for c in combinations):
            grid_lookup = {}
            tr_list = inner_tune_results if inner_tune_results else [source_obj]
            for tr in tr_list:
                grid = getattr(tr, "grid", None)
                if grid is not None and isinstance(grid, pd.DataFrame) and not grid.empty:
                    param_cols = [c for c in grid.columns if c != ".config"]
                    if param_cols and ".config" in grid.columns:
                        for _, grow in grid.iterrows():
                            cfg_key = grow.get(".config")
                            if cfg_key is not None:
                                grid_lookup[cfg_key] = {
                                    k: (
                                        int(v)
                                        if isinstance(v, (np.integer,))
                                        else (
                                            (
                                                int(v)
                                                if k in _TUNE_INT_PARAMS and v == int(v)
                                                else float(v)
                                            )
                                            if isinstance(v, (np.floating,)) and not np.isnan(v)
                                            else v
                                        )
                                    )
                                    for k, v in grow.items()
                                    if k != ".config" and v is not None
                                }
            if grid_lookup:
                for combo in combinations:
                    cfg = combo.get("_config")
                    if cfg is not None and cfg in grid_lookup:
                        combo["params"] = grid_lookup[cfg]

        # Remove internal _config key before returning
        for combo in combinations:
            combo.pop("_config", None)

        # -----------------------------------------------------------
        # 4-5. Best and 1-SE params
        # -----------------------------------------------------------
        # The top-level pair comes from the first TuneResults, as before, and
        # now names the workflow it belongs to. ``selections`` holds the same
        # pair for every workflow, each picked by that workflow's own tuner, so
        # a chart can mark a workflow's own best instead of every row that
        # happens to share the first workflow's parameter values.
        best_params = _tune_selection_params(
            source_obj, "select_best", primary_metric, reserved_cols, logging.WARNING
        )
        one_se_params = _tune_selection_params(
            source_obj, "select_by_one_std_err", primary_metric, reserved_cols, logging.DEBUG
        )
        source_wflow_id = str(inner_wflow_ids[0]) if inner_tune_results else None

        selections = []
        if inner_tune_results:
            for tr, wf_id in zip(inner_tune_results, inner_wflow_ids):
                if tr is source_obj:
                    wf_best, wf_one_se = best_params, one_se_params
                else:
                    wf_best = _tune_selection_params(
                        tr, "select_best", primary_metric, reserved_cols, logging.WARNING
                    )
                    wf_one_se = _tune_selection_params(
                        tr, "select_by_one_std_err", primary_metric, reserved_cols, logging.DEBUG
                    )
                if wf_best is None and wf_one_se is None:
                    continue
                selections.append(
                    {"wflow_id": str(wf_id), "best_params": wf_best, "one_se_params": wf_one_se}
                )

        return {
            "combinations": combinations,
            "available_metrics": available_metrics,
            "best_params": best_params,
            "one_se_params": one_se_params,
            "best_wflow_id": source_wflow_id if best_params is not None else None,
            "one_se_wflow_id": source_wflow_id if one_se_params is not None else None,
            "selections": selections,
        }

    except Exception as e:
        logger.warning(f"Failed to serialize tune landscape: {e}")
        traceback.print_exc()
        return None
