"""
What-If prediction routes for interactive feature modification and sensitivity analysis.

Allows users to modify feature values and see how predictions change,
with optional conformal prediction intervals and baseline comparison.
"""

from fastapi import APIRouter, HTTPException
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field
import logging
import numpy as np
import pandas as pd

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from services.as_of import apply_as_of
from py_sensitivity import build_importance_resamples, importance_over_resamples
from py_sensitivity.exceptions import SensitivityError

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class WhatIfPredictRequest(BaseModel):
    """Request for a single what-if prediction."""
    workflow_id: str = Field(
        ..., description="Job ID from workflow execution"
    )
    model_id: Optional[str] = Field(
        None, description="Specific model/workflow ID, or best if None"
    )
    group_val: Optional[str] = Field(
        None,
        description=(
            "For nested/grouped workflows, the group value whose per-group "
            "fit should be used. Ignored for standard/global workflows."
        ),
    )
    features: Dict[str, Any] = Field(
        ..., description="Feature name -> value pairs for prediction"
    )
    baseline_features: Optional[Dict[str, Any]] = Field(
        None, description="Baseline feature values for delta comparison"
    )
    include_intervals: bool = Field(
        True, description="Whether to include conformal prediction intervals"
    )
    alpha: float = Field(
        0.05, description="Significance level for prediction intervals", gt=0, lt=1
    )
    as_of: Optional[Dict[str, Any]] = Field(
        None, description="Optional vintage snapshot applied to retained training rows"
    )
    date_column: Optional[str] = Field(
        None, description="Observation date column used with as_of"
    )
    group_column: Optional[str] = Field(
        None, description="Panel id column used with as_of"
    )


class WhatIfPredictResponse(BaseModel):
    """Response from a what-if prediction."""
    prediction: float = Field(..., description="Predicted value")
    prediction_lower: Optional[float] = Field(
        None, description="Lower prediction interval bound"
    )
    prediction_upper: Optional[float] = Field(
        None, description="Upper prediction interval bound"
    )
    baseline_prediction: Optional[float] = Field(
        None, description="Prediction from baseline features"
    )
    delta: Optional[float] = Field(
        None, description="Difference: prediction - baseline_prediction"
    )
    baseline_error: Optional[str] = Field(
        None,
        description=(
            "Set when baseline_features was provided but the baseline prediction "
            "itself raised (e.g. a jointly out-of-domain marginal-default "
            "combination tripping a step_boxcox/step_log domain check, or an "
            "interaction term). baseline_prediction/delta are null in that case. "
            "This is distinct from baseline_prediction/delta being null because "
            "no baseline_features was requested at all (baseline_error is null "
            "there) — the frontend must not render both as an identical 'no "
            "change' result."
        ),
    )
    features_used: Dict[str, Any] = Field(
        ..., description="Actual feature values used (after filling defaults)"
    )
    model_id: str = Field(
        ..., description="Model/workflow ID that generated the prediction"
    )
    group_val: Optional[str] = Field(
        None,
        description="Group value whose per-group fit was used (nested workflows only)",
    )


class FeatureInfo(BaseModel):
    """Rich metadata for a single feature."""
    name: str = Field(..., description="Feature name")
    type: str = Field(
        ..., description="Feature type: 'numeric', 'categorical', or 'datetime'"
    )
    available: bool = Field(
        True,
        description=(
            "Whether real statistics could be computed from the training data. "
            "False means no training data was retained for this feature, so all "
            "stat fields are null and the frontend should not fabricate slider "
            "bounds or defaults."
        ),
    )
    min: Optional[float] = Field(None, description="Minimum value (numeric only)")
    max: Optional[float] = Field(None, description="Maximum value (numeric only)")
    mean: Optional[float] = Field(None, description="Mean value (numeric only)")
    std: Optional[float] = Field(None, description="Standard deviation (numeric only)")
    percentiles: Optional[Dict[str, float]] = Field(
        None, description="Percentiles: p25, p50, p75 (numeric only)"
    )
    categories: Optional[List[str]] = Field(
        None, description="Unique categories (categorical only)"
    )
    distribution: Optional[Dict[str, float]] = Field(
        None, description="Category distribution as proportions (categorical only)"
    )


class FeatureMetadataResponse(BaseModel):
    """Response with feature metadata for a fitted workflow."""
    features: List[FeatureInfo] = Field(..., description="List of feature metadata")
    outcome: str = Field(..., description="Outcome/target variable name")
    date_column: Optional[str] = Field(
        None, description="Date column name if detected"
    )
    model_id: str = Field(..., description="Model/workflow ID")
    group_val: Optional[str] = Field(
        None,
        description="Group value whose per-group fit was used (nested workflows only)",
    )
    available_groups: List[str] = Field(
        default_factory=list,
        description=(
            "Group values available for this nested/grouped workflow (empty "
            "for standard/global workflows). Read directly from the per-group "
            "fits persisted on disk."
        ),
    )


class SensitivityRequest(BaseModel):
    """Request for sensitivity analysis (sweep or py_sensitivity methods)."""
    workflow_id: str = Field(..., description="Job ID of the executed workflow")
    model_id: Optional[str] = Field(None, description="Specific model/workflow ID")
    group_val: Optional[str] = Field(
        None,
        description=(
            "For nested/grouped workflows, the group value whose per-group "
            "fit should be used. Ignored for standard/global workflows."
        ),
    )
    # Ultrareview FEAT-SENS: "sweep" keeps the legacy one-feature OAT-style
    # curve; other values call WorkflowFit.sensitivity / py_sensitivity.
    method: str = Field(
        "sweep",
        description=(
            "Sensitivity method: 'sweep' (legacy one-feature curve) or one of "
            "pfi, pdp, oat, tornado, elasticity."
        ),
    )
    vary_feature: Optional[str] = Field(
        None,
        description="Feature name to vary (required for sweep/pdp/oat; optional for global methods)",
    )
    baseline_features: Dict[str, Any] = Field(
        default_factory=dict,
        description="Base feature values to hold constant (sweep path)",
    )
    vary_min: Optional[float] = Field(
        None,
        description=(
            "Explicit lower bound of the sweep. Required when training data is "
            "unavailable for vary_feature (no fabricated range is used)."
        ),
    )
    vary_max: Optional[float] = Field(
        None,
        description=(
            "Explicit upper bound of the sweep. Required when training data is "
            "unavailable for vary_feature (no fabricated range is used)."
        ),
    )
    n_points: int = Field(
        50, description="Number of points across the range", ge=2, le=500
    )
    include_intervals: bool = Field(
        False, description="Whether to include conformal prediction intervals"
    )
    alpha: float = Field(
        0.05, description="Significance level for prediction intervals", gt=0, lt=1
    )
    as_of: Optional[Dict[str, Any]] = Field(
        None, description="Optional vintage snapshot applied to retained training rows"
    )
    date_column: Optional[str] = Field(
        None, description="Observation date column used with as_of"
    )
    group_column: Optional[str] = Field(
        None, description="Panel id column used with as_of"
    )
    groups: Optional[Dict[str, List[str]]] = Field(
        None,
        description=(
            "Named permutation groups for method='pfi'. Each member must be a "
            "predictor of the fit. Ignored when omitted."
        ),
    )
    feature_level: Optional[Literal["original", "derived"]] = Field(
        None,
        description=(
            "method='pfi' only. 'original' (library default) permutes source "
            "predictors and rolls dummies/derived columns up to them; 'derived' "
            "permutes each baked model column."
        ),
    )
    rollup: bool = Field(
        True,
        description="feature_level='derived' only: sum derived importances per parent.",
    )


class SensitivityScoreRow(BaseModel):
    feature: str
    importance: Optional[float] = None
    rank: Optional[int] = None
    importance_std: Optional[float] = None
    direction: Optional[str] = None
    is_group: bool = False


class SensitivityResponse(BaseModel):
    """Response from sensitivity analysis."""
    feature: str = Field("", description="Feature that was varied (curve methods)")
    values: List[float] = Field(default_factory=list, description="Feature values at each point")
    predictions: List[float] = Field(default_factory=list, description="Predicted values at each point")
    pred_lower: Optional[List[float]] = Field(
        None, description="Lower prediction interval bounds"
    )
    pred_upper: Optional[List[float]] = Field(
        None, description="Upper prediction interval bounds"
    )
    model_id: str = Field(..., description="Model/workflow ID used")
    group_val: Optional[str] = Field(
        None,
        description="Group value whose per-group fit was used (nested workflows only)",
    )
    method: str = Field("sweep", description="Method that produced this result")
    kind: str = Field(
        "curve",
        description="'curve' for sweep/pdp/oat; 'scores' for pfi/tornado/elasticity",
    )
    scores: Optional[List[SensitivityScoreRow]] = Field(
        None, description="Per-feature importance rows for score methods"
    )
    feature_level: Optional[str] = Field(
        None, description="PFI feature level that produced the scores"
    )


# ============================================================================
# Helper Functions
# ============================================================================


# job_id -> ((modification time in ns, size) of the file read, fitted_workflows).
# Bounded: the oldest entry is dropped when a fourth job is loaded.
_fitted_wf_cache: dict = {}
_CACHE_MAX = 3


def _load_fitted_workflows(job_id: str) -> dict:
    """Load joblib-persisted fitted workflows for a job.

    Returns a dict of wflow_id -> WorkflowFit.
    Uses a bounded in-memory cache to avoid repeated pkl deserialization. An
    entry is reused only while the file still has the modification time and
    size it was read at, so a rewrite of ``{job}_fitted.pkl`` (a residual fit,
    a re-run under the same id) is picked up without the writer clearing
    anything.
    Raises HTTPException if not found.
    """
    validate_safe_id(job_id, "job_id")

    import joblib

    pkl_path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)

    try:
        stat = pkl_path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        signature = None

    cached = _fitted_wf_cache.get(job_id)
    if cached is not None:
        if signature is not None and cached[0] == signature:
            logger.debug(f"What-If pkl cache HIT for {job_id}")
            return cached[1]
        # The file changed or is gone: the cached fits no longer describe it.
        del _fitted_wf_cache[job_id]

    if signature is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No fitted workflow found for job '{job_id}'. "
                "The workflow must be executed first. Standard, global, and "
                "nested (per-group) workflows all support what-if analysis; "
                "for grouped fits pass 'group_val' to target a specific group."
            ),
        )

    try:
        fitted_wfs = joblib.load(pkl_path)
    except (FileNotFoundError, PermissionError) as e:
        logger.error(f"Cannot access fitted workflows for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Cannot access fitted workflow file: {e}",
        )
    except Exception as e:
        logger.error(f"Failed to load fitted workflows for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load fitted workflow: {e}",
        )

    if not isinstance(fitted_wfs, dict) or not fitted_wfs:
        raise HTTPException(
            status_code=404,
            detail=f"Fitted workflow file for job '{job_id}' is empty or invalid.",
        )

    # Cache the deserialized result (evict oldest if over limit)
    if len(_fitted_wf_cache) >= _CACHE_MAX:
        oldest = next(iter(_fitted_wf_cache))
        del _fitted_wf_cache[oldest]
    _fitted_wf_cache[job_id] = (signature, fitted_wfs)
    logger.info(f"What-If pkl cache STORE for {job_id} (cache size: {len(_fitted_wf_cache)})")

    return fitted_wfs


# Separator the executor uses to build nested/grouped composite keys
# ("{wf_id}__{group}"); kept in sync with
# react-dashboard/backend/services/workflow_executor.py:2787.
_GROUP_KEY_SEP = "__"


def _split_composite_key(key: str) -> tuple:
    """Split a persisted fitted-workflow key into (base_wf_id, group_val).

    Nested/grouped fits are persisted under "{wf_id}__{group}" composite keys
    (see workflow_executor._persist_fitted_object). Plain (standard/global)
    fits have no separator and return (key, None).
    """
    if _GROUP_KEY_SEP in key:
        base, group = key.rsplit(_GROUP_KEY_SEP, 1)
        if base:
            return base, group
    return key, None


def _list_groups(fitted_wfs: dict, base_wf_id: str) -> List[str]:
    """List the group values persisted for a given base workflow id.

    Reads the per-group composite keys already on disk (no refitting); returns
    an empty list for non-grouped (standard/global) workflows.
    """
    groups = []
    for key in fitted_wfs.keys():
        base, group = _split_composite_key(key)
        if group is not None and base == base_wf_id:
            groups.append(group)
    return groups


def _resolve_base_wf_id(fitted_wfs: dict, model_id: Optional[str]) -> str:
    """Resolve the base (group-stripped) workflow id for the request.

    Falls back to the first base id when model_id is None.
    """
    if model_id:
        base, _ = _split_composite_key(model_id)
        return base
    # Default to the first base workflow id present.
    first_key = next(iter(fitted_wfs))
    base, _ = _split_composite_key(first_key)
    return base


def _persisted_model_id(fitted_wfs: dict, model_id: Optional[str]) -> Optional[str]:
    """Map a model id as the results carry it onto the persisted fit key.

    A nested run labels its rows ``"<wflow_id> | <model type>"`` while its fits
    are persisted under ``"<wflow_id>"`` / ``"<wflow_id>__<group>"``.
    """
    if not model_id or model_id in fitted_wfs or " | " not in model_id:
        return model_id
    wflow_id = model_id.split(" | ")[0].strip()
    if wflow_id in fitted_wfs or _list_groups(fitted_wfs, wflow_id):
        return wflow_id
    return model_id


def _pooled_group_column(
    wf_fit, frame: Optional[pd.DataFrame], group_val: Optional[str]
) -> Optional[str]:
    """Column of ``frame`` whose rows name ``group_val`` for a pooled fit.

    A pooled fit is one model fitted on every group (a global fit, or a
    standard fit on panel data). The group column the fit declares wins;
    otherwise the first text column holding ``group_val`` is used.
    """
    if frame is None or group_val is None or len(frame) == 0:
        return None
    wanted = str(group_val)
    declared = [
        getattr(wf_fit, attr, None) for attr in ("group_col", "group_column", "_group_col")
    ]
    candidates = [c for c in declared if isinstance(c, str) and c in frame.columns]
    candidates += [
        c
        for c in frame.columns
        if c not in candidates
        and (
            frame[c].dtype == object
            or isinstance(frame[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(frame[c])
        )
    ]
    for col in candidates:
        if (frame[col].astype(str) == wanted).any():
            return col
    return None


def _per_group_refusal(fitted_wfs: dict, base_wf_id: str) -> HTTPException:
    """422 for a model fitted once per group when no group was chosen."""
    groups = sorted(_list_groups(fitted_wfs, base_wf_id))
    shown = ", ".join(groups[:5]) + (", ..." if len(groups) > 5 else "")
    return HTTPException(
        status_code=422,
        detail=(
            f"Model '{base_wf_id}' was fitted once per group, so there is no pooled "
            f"model to score. Choose a group ({shown})."
        ),
    )


def _select_workflow(
    fitted_wfs: dict,
    model_id: Optional[str] = None,
    group_val: Optional[str] = None,
):
    """Select a specific WorkflowFit from the fitted workflows dict.

    Supports standard/global fits (plain "{wf_id}" keys) and nested/grouped
    fits, whose per-group WorkflowFit objects are persisted under
    "{wf_id}__{group}" composite keys by the executor. ``group_val`` (or a
    composite ``model_id``) selects a specific group's fit; each per-group fit
    is itself a standard WorkflowFit carrying its own ``_raw_training_data``,
    so the prediction/sensitivity paths work unchanged.

    ``model_id`` may be the id the results carry ("<wflow_id> | <model type>"
    for a nested run). A group of a pooled fit (one model fitted on every
    group: a global fit, or a standard fit on panel data) has no fit of its
    own, so the pooled fit is returned under its plain key and the caller
    narrows the rows to the group.

    A model fitted once per group (a nested run) has no pooled model: the
    executor also keeps its first group's fit under the plain key, and
    scoring every group with that fit is wrong. With no ``group_val`` such a
    model is refused with a 422 asking for a group.

    Returns (wflow_id, workflow_fit) tuple where wflow_id is the actual key
    used (composite for grouped fits).
    """
    model_id = _persisted_model_id(fitted_wfs, model_id)
    if group_val is None and model_id and _list_groups(fitted_wfs, model_id):
        raise _per_group_refusal(fitted_wfs, model_id)

    # If model_id already encodes a group, honour it directly.
    if model_id and model_id in fitted_wfs and group_val is None:
        return model_id, fitted_wfs[model_id]

    base_wf_id = _resolve_base_wf_id(fitted_wfs, model_id)

    # Group-specific selection: build/resolve the composite key.
    if group_val is not None:
        composite = f"{base_wf_id}{_GROUP_KEY_SEP}{group_val}"
        if composite in fitted_wfs:
            return composite, fitted_wfs[composite]
        available_groups = _list_groups(fitted_wfs, base_wf_id)
        pooled_fit = fitted_wfs.get(base_wf_id) if not available_groups else None
        if pooled_fit is not None and _pooled_group_column(
            pooled_fit, _get_training_data(pooled_fit), group_val
        ):
            return base_wf_id, pooled_fit
        raise HTTPException(
            status_code=404,
            detail=(
                f"Group '{group_val}' not found for model '{base_wf_id}'. "
                f"Available groups: {available_groups}"
                if available_groups
                else (
                    f"Model '{base_wf_id}' is not a grouped/nested workflow, "
                    f"so group '{group_val}' cannot be selected."
                )
            ),
        )

    if model_id:
        # Plain key lookup.
        if model_id in fitted_wfs:
            return model_id, fitted_wfs[model_id]
        # A per-group model named without a stored group: ask for a group
        # rather than score with whichever group's fit comes first.
        if _list_groups(fitted_wfs, base_wf_id):
            raise _per_group_refusal(fitted_wfs, base_wf_id)
        available = list(fitted_wfs.keys())
        raise HTTPException(
            status_code=404,
            detail=(
                f"Model '{model_id}' not found. "
                f"Available models: {available}"
            ),
        )

    # Default to first available workflow (group-stripped if grouped).
    wf_id = next(iter(fitted_wfs))
    return wf_id, fitted_wfs[wf_id]


def _get_training_data(wf_fit) -> Optional[pd.DataFrame]:
    """Extract training data from a WorkflowFit, if available."""
    raw_data = getattr(wf_fit, "_raw_training_data", None)
    if raw_data is not None and isinstance(raw_data, pd.DataFrame) and len(raw_data) > 0:
        return raw_data
    return None


def _cap_training_as_of(
    training_data: Optional[pd.DataFrame],
    as_of: Any,
    date_column: Optional[str],
    group_column: Optional[str],
) -> Optional[pd.DataFrame]:
    """Re-apply an as-of snapshot to retained training rows.

    Absent ``as_of`` returns the same frame. The fit-time filter is the
    primary guarantee; this catches a what-if call that names a snapshot.
    """
    if training_data is None:
        return None
    try:
        filtered, _meta = apply_as_of(
            training_data,
            as_of,
            date_column=date_column,
            group_column=group_column,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return filtered


# Coefficient/output keys that are bookkeeping columns, never model predictors.
# Used when recovering the feature list from a stored result JSON (no live fit).
_NON_PREDICTOR_TERMS = frozenset(
    {
        "intercept",
        "(intercept)",
        "_intercept",
        "const",
        "constant",
    }
)
_RESULT_META_COLUMNS = frozenset(
    {
        "variable",
        "term",
        "coefficient",
        "estimate",
        "std_error",
        "t_stat",
        "statistic",
        "p_value",
        "vif",
        "importance",
        "model",
        "model_group_name",
        "group",
        "wflow_id",
        "model_id",
        "ci_0.025",
        "ci_0.975",
        "lower_ci",
        "upper_ci",
    }
)


def _features_from_stored_result(
    job_id: str,
    model_id: Optional[str],
    group_val: Optional[str],
) -> Optional[FeatureMetadataResponse]:
    """Build feature metadata from a stored result JSON when no live fit exists.

    Imported/hydrated results have only a ``{job_id}.json`` on disk (no
    ``{job_id}_fitted.pkl``), so the live-fit path 404s. The stored result still
    records the real predictor names in its ``coefficients`` table (the
    ``variable``/``term`` column), the real outcome in ``stats``/``outputs``, and
    the group/date roles in the output rows. We recover the predictor *names* and
    the outcome/date/groups from those tables.

    HONESTY HOLD: a stored result does NOT retain the raw per-feature training
    values, so no min/max/mean/percentile statistics can be computed. Every
    returned feature therefore carries ``available=False`` with null stats — the
    same no-fabrication contract the live path uses when training data is absent
    (F3). The frontend renders free-text inputs (not sliders with bogus bounds)
    for these features, which is what makes What-If work for imported results
    instead of erroring.

    Returns None when the stored result cannot yield a predictor list (so the
    caller can re-raise the original 404 rather than emit an empty metadata
    response).
    """
    from api.routes.results import _load_results as _load_result_json

    try:
        results = _load_result_json(job_id)
    except HTTPException:
        return None
    if not isinstance(results, dict):
        return None

    coefficients = results.get("coefficients") or []
    outputs = results.get("outputs") or []
    stats_rows = results.get("stats") or results.get("model_stats") or []

    # Resolve the base (group-stripped) workflow id the caller asked for so we
    # only keep that model's coefficient rows when multiple models are present.
    base_model_id = None
    if model_id:
        base_model_id, _ = _split_composite_key(model_id)

    def _row_matches_model(row: Dict[str, Any]) -> bool:
        if base_model_id is None:
            return True
        row_wf = row.get("wflow_id")
        row_model = row.get("model_id")
        for candidate in (row_wf, row_model):
            if not candidate:
                continue
            cand_base, _ = _split_composite_key(str(candidate))
            if cand_base == base_model_id or str(candidate) == model_id:
                return True
        return False

    # --- Recover predictor names from the coefficients table. ---
    predictor_names: List[str] = []
    seen: set = set()
    group_col = None
    date_column = None
    for row in coefficients:
        if not isinstance(row, dict):
            continue
        if not _row_matches_model(row):
            continue
        term = row.get("variable") or row.get("term")
        if term is None:
            continue
        term = str(term)
        if term.strip().lower() in _NON_PREDICTOR_TERMS:
            continue
        if term in seen:
            continue
        seen.add(term)
        predictor_names.append(term)

    # The group column name (if any) appears as a real, non-meta key on each
    # coefficient/output row carrying the group value (e.g. "country"/"store").
    sample_row = None
    for row in coefficients or outputs:
        if isinstance(row, dict):
            sample_row = row
            break
    if sample_row is not None:
        for key in sample_row.keys():
            if key in _RESULT_META_COLUMNS:
                continue
            if key in ("date", "actuals", "fitted", "forecast", "residuals", "split"):
                if key == "date":
                    date_column = "date"
                continue
            # A non-meta column present alongside a populated "group" value is
            # the group key; never treat it as a predictor slider.
            if sample_row.get("group") not in (None, "") and key not in seen:
                group_col = group_col or key

    # Detect a date column from the output rows if not already found.
    if date_column is None and outputs:
        first_out = next((o for o in outputs if isinstance(o, dict)), None)
        if first_out is not None:
            for key in first_out.keys():
                if key == "date" or "date" in key.lower() or "time" in key.lower():
                    date_column = key
                    break

    # Strip the group/date columns out of the predictor list (they are roles,
    # not what-if sliders).
    predictor_names = [
        p for p in predictor_names if p != group_col and p != date_column
    ]

    if not predictor_names:
        return None

    # --- Recover the outcome name. ---
    outcome = "y"
    for row in stats_rows:
        if not isinstance(row, dict):
            continue
        formula = row.get("formula")
        if isinstance(formula, str) and "~" in formula:
            outcome = formula.split("~", 1)[0].strip()
            break
    else:
        # outputs use "actuals" as the materialised outcome column; fall back to
        # the metadata target if present.
        meta = results.get("metadata") or {}
        roles = meta.get("column_roles") or {}
        outcome = roles.get("target") or outcome

    # --- Recover available groups from the output/coefficient rows. ---
    available_groups: List[str] = []
    if group_col:
        gseen: set = set()
        for row in outputs or coefficients:
            if not isinstance(row, dict):
                continue
            if not _row_matches_model(row):
                continue
            g = row.get("group")
            if g in (None, ""):
                g = row.get(group_col)
            if g not in (None, "") and str(g) not in gseen:
                gseen.add(str(g))
                available_groups.append(str(g))

    features = [
        FeatureInfo(name=name, type="numeric", available=False)
        for name in predictor_names
    ]

    resolved_group = group_val if (group_val and available_groups) else None

    return FeatureMetadataResponse(
        features=features,
        outcome=outcome,
        date_column=date_column,
        model_id=model_id or (base_model_id or job_id),
        group_val=resolved_group,
        available_groups=available_groups,
    )


def _get_feature_columns(wf_fit) -> List[str]:
    """Get predictor column names from a WorkflowFit.

    Returns raw (pre-encoding) feature names suitable for building
    single-row DataFrames for prediction.  Tries multiple sources:
    training data columns, blueprint, recipe, or formula parsing.
    """
    outcome = _get_outcome_column(wf_fit)

    # Best source: raw training data columns (excludes outcome + datetime)
    raw_data = getattr(wf_fit, "_raw_training_data", None)
    if raw_data is not None and isinstance(raw_data, pd.DataFrame) and len(raw_data) > 0:
        exclude = {outcome}
        cols = []
        for col in raw_data.columns:
            if col in exclude:
                continue
            if pd.api.types.is_datetime64_any_dtype(raw_data[col]):
                continue
            cols.append(col)
        if cols:
            return cols

    # Try blueprint directly on the ModelFit (wf_fit.fit.blueprint)
    fit_obj = getattr(wf_fit, "fit", None)
    if fit_obj is not None:
        blueprint = getattr(fit_obj, "blueprint", None)
        if blueprint is not None:
            roles = getattr(blueprint, "roles", {})
            predictors = roles.get("predictor", ())
            if predictors:
                # Filter out Intercept and dummy-encoded columns
                raw_cols = []
                for p in predictors:
                    if p == "Intercept":
                        continue
                    # Dummy columns have brackets like country[T.Denmark]
                    if "[" in p:
                        base = p.split("[")[0]
                        if base not in raw_cols:
                            raw_cols.append(base)
                    else:
                        if p not in raw_cols:
                            raw_cols.append(p)
                if raw_cols:
                    return raw_cols

    # Try recipe preprocessor
    pre = getattr(wf_fit, "pre", None)
    if pre is not None and hasattr(pre, "var_info"):
        var_info = pre.var_info
        if isinstance(var_info, pd.DataFrame) and "role" in var_info.columns:
            predictors = var_info[var_info["role"] == "predictor"]["variable"].tolist()
            if predictors:
                return predictors

    # Try formula parsing as last resort
    formula = getattr(wf_fit, "formula", None)
    if formula and isinstance(formula, str) and "~" in formula:
        rhs = formula.split("~", 1)[1].strip()
        if rhs != ".":
            cols = [c.strip() for c in rhs.split("+")]
            return [c for c in cols if c and not c.startswith("I(")]

    return []


def _get_outcome_column(wf_fit) -> str:
    """Get the outcome/target variable name from a WorkflowFit."""
    # Try formula parsing first (most reliable, always present)
    formula = getattr(wf_fit, "formula", None)
    if formula and isinstance(formula, str) and "~" in formula:
        return formula.split("~", 1)[0].strip()

    # Try blueprint roles (wf_fit.fit.blueprint, not wf_fit.fit.model_fit.blueprint)
    fit_obj = getattr(wf_fit, "fit", None)
    if fit_obj is not None:
        blueprint = getattr(fit_obj, "blueprint", None)
        if blueprint is not None:
            roles = getattr(blueprint, "roles", {})
            outcomes = roles.get("outcome", ())
            if outcomes:
                return outcomes[0] if isinstance(outcomes, (tuple, list)) else str(outcomes)

    return "y"


def _filter_training_data_to_group(
    wf_fit, training_data: pd.DataFrame, group_val: str
) -> pd.DataFrame:
    """Filter training data to a specific group for group-specific feature stats."""
    group_col = _pooled_group_column(wf_fit, training_data, group_val)
    if group_col is not None:
        return training_data[training_data[group_col].astype(str) == str(group_val)]
    return training_data


def _get_date_column(wf_fit, training_data: Optional[pd.DataFrame]) -> Optional[str]:
    """Detect the date column from a WorkflowFit or training data."""
    # Check blueprint roles (wf_fit.fit.blueprint)
    fit_obj = getattr(wf_fit, "fit", None)
    if fit_obj is not None:
        blueprint = getattr(fit_obj, "blueprint", None)
        if blueprint is not None:
            roles = getattr(blueprint, "roles", {})
            time_index = roles.get("time_index", ())
            if time_index:
                return time_index[0] if isinstance(time_index, (tuple, list)) else str(time_index)

    # Check training data for datetime columns
    if training_data is not None:
        for col in training_data.columns:
            if pd.api.types.is_datetime64_any_dtype(training_data[col]):
                return col
            if "date" in col.lower() or "time" in col.lower():
                return col

    return None


def _find_pred_col(result: pd.DataFrame) -> str:
    """Find the prediction column in a model result DataFrame."""
    for candidate in (".pred", "prediction", "yhat", "forecast"):
        if candidate in result.columns:
            return candidate
    for c in result.columns:
        if pd.api.types.is_numeric_dtype(result[c]):
            return c
    raise HTTPException(
        status_code=500,
        detail="Could not find prediction column in model output.",
    )


def _build_feature_metadata(
    feature_cols: List[str],
    training_data: Optional[pd.DataFrame],
) -> List[FeatureInfo]:
    """Build rich feature metadata from column names and training data."""
    features = []

    for col in feature_cols:
        if training_data is not None and col in training_data.columns:
            series = training_data[col]

            if pd.api.types.is_datetime64_any_dtype(series):
                features.append(FeatureInfo(
                    name=col,
                    type="datetime",
                    available=True,
                ))
            elif pd.api.types.is_numeric_dtype(series):
                clean = series.dropna()
                n = len(clean)
                if n == 0:
                    # Column present but entirely NaN — no real stats to report.
                    features.append(FeatureInfo(
                        name=col,
                        type="numeric",
                        available=False,
                    ))
                    continue
                features.append(FeatureInfo(
                    name=col,
                    type="numeric",
                    available=True,
                    min=float(clean.min()),
                    max=float(clean.max()),
                    mean=float(clean.mean()),
                    std=float(clean.std()) if n > 1 else None,
                    percentiles={
                        "p25": float(clean.quantile(0.25)),
                        "p50": float(clean.quantile(0.50)),
                        "p75": float(clean.quantile(0.75)),
                    },
                ))
            else:
                clean = series.dropna()
                if len(clean) == 0:
                    features.append(FeatureInfo(
                        name=col,
                        type="categorical",
                        available=False,
                    ))
                    continue
                categories = [str(c) for c in clean.unique().tolist()]
                # Compute proportional distribution
                vc = series.value_counts(normalize=True)
                distribution = {str(k): float(v) for k, v in vc.items()}
                features.append(FeatureInfo(
                    name=col,
                    type="categorical",
                    available=True,
                    categories=categories,
                    distribution=distribution,
                ))
        else:
            # No training data retained for this feature. Do NOT fabricate
            # min/max/mean stats (F3): emit available=False with null stats so
            # the frontend can fall back to a free-text input instead of a
            # slider with bogus [0, 1] bounds.
            features.append(FeatureInfo(
                name=col,
                type="numeric",
                available=False,
            ))

    return features


def _get_default_value(
    col: str,
    training_data: Optional[pd.DataFrame],
) -> Any:
    """Get a sensible default value for a feature column."""
    if training_data is not None and col in training_data.columns:
        series = training_data[col]
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            return float(clean.median()) if len(clean) > 0 else 0.0
        else:
            mode_val = series.mode()
            return mode_val.iloc[0] if len(mode_val) > 0 else ""
    return 0.0


def _build_prediction_dataframe(
    features: Dict[str, Any],
    feature_cols: List[str],
    training_data: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Build a single-row DataFrame from feature values for prediction.

    Fills missing features with defaults (median for numeric, mode for categorical).
    """
    row = {}
    for col in feature_cols:
        if col in features:
            row[col] = features[col]
        else:
            row[col] = _get_default_value(col, training_data)
    return pd.DataFrame([row])


def _try_conformal_predict(
    wf_fit,
    pred_df: pd.DataFrame,
    alpha: float,
) -> Optional[pd.DataFrame]:
    """Attempt conformal prediction. Returns DataFrame or None on failure."""
    if not hasattr(wf_fit, "conformal_predict"):
        return None
    try:
        return wf_fit.conformal_predict(pred_df, alpha=alpha, method="auto")
    except Exception as e:
        logger.debug(f"Conformal prediction not available: {e}")
        return None


def _extract_predictions(
    result: pd.DataFrame,
) -> Dict[str, Optional[float]]:
    """Extract prediction, lower, and upper from a prediction DataFrame."""
    pred_col = _find_pred_col(result)
    prediction = float(result[pred_col].iloc[0])

    lower = None
    upper = None
    for lower_candidate in (".pred_lower", "lower", "yhat_lower"):
        if lower_candidate in result.columns:
            val = result[lower_candidate].iloc[0]
            if pd.notna(val):
                lower = float(val)
            break
    for upper_candidate in (".pred_upper", "upper", "yhat_upper"):
        if upper_candidate in result.columns:
            val = result[upper_candidate].iloc[0]
            if pd.notna(val):
                upper = float(val)
            break

    return {"prediction": prediction, "lower": lower, "upper": upper}


def _build_features_used(pred_df: pd.DataFrame) -> Dict[str, Any]:
    """Build features_used dict from the prediction DataFrame."""
    features_used = {}
    for col in pred_df.columns:
        val = pred_df[col].iloc[0]
        if isinstance(val, (np.integer,)):
            features_used[col] = int(val)
        elif isinstance(val, (np.floating,)):
            features_used[col] = float(val)
        else:
            features_used[col] = val
    return features_used


# ============================================================================
# Route Handlers
# ============================================================================


def _is_time_series_model(wf_fit) -> bool:
    """Check if a fitted workflow uses a time series engine (fit_raw path)."""
    fit_obj = getattr(wf_fit, "fit", None)
    if fit_obj is not None:
        model_fit = getattr(fit_obj, "model_fit", fit_obj)
        engine = getattr(model_fit, "engine", None)
        if engine is not None and hasattr(engine, "fit_raw"):
            return True
        # Check spec for known TS model types
        spec = getattr(model_fit, "spec", None)
        if spec is not None:
            model_type = getattr(spec, "model_type", "")
            ts_types = {
                "arima_reg", "prophet_reg", "exp_smoothing", "arima_boost",
                "prophet_boost", "lm_boost", "stl_boost", "ets_boost",
                "gam_boost", "hybrid_model", "tbats_reg", "theta_reg",
                "croston_reg", "stl_reg", "neural_prophet_reg", "varmax_reg",
                "seasonal_reg", "sarimax_reg", "naive_reg",
                "recursive_reg", "window_reg",
                "adam_reg", "dynamic_reg",
                "garch_reg", "markov_switch_reg", "unobs_comp_reg",
                "neural_forecast_reg",
                "nnetar_reg", "vecm_reg", "dynamic_factor_reg", "temporal_hierarchy",
                "garch_multivariate_reg", "stoch_vol_reg", "arfima_reg",
            }
            if model_type in ts_types:
                return True
    return False


def _try_predict_safe(wf_fit, pred_df, wf_id: str):
    """Try prediction with graceful handling for time series models."""
    try:
        result = wf_fit.predict(pred_df)
        return result
    except Exception as e:
        if _is_time_series_model(wf_fit):
            raise HTTPException(
                status_code=422,
                detail=f"What-If prediction is not supported for time series model '{wf_id}'. "
                       f"Time series models (ARIMA, Prophet, hybrid boosted models) require "
                       f"temporal context (date sequences) and cannot predict from isolated feature vectors. "
                       f"Use the forecast endpoint instead. Original error: {e}"
            )
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed for '{wf_id}': {e}"
        )


@router.post("/predict", response_model=WhatIfPredictResponse)
def whatif_predict(request: WhatIfPredictRequest) -> WhatIfPredictResponse:
    # H7: declared sync so FastAPI runs the blocking joblib.load + predict work
    # in its threadpool instead of stalling the event loop.
    """
    Generate a what-if prediction by specifying feature values.

    Loads the fitted workflow, creates a single-row DataFrame from the
    provided features, and returns the prediction with optional conformal
    intervals and baseline comparison.
    """
    fitted_wfs = _load_fitted_workflows(request.workflow_id)
    wf_id, wf_fit = _select_workflow(
        fitted_wfs, request.model_id, group_val=request.group_val
    )
    _, resolved_group = _split_composite_key(wf_id)

    # Early check for pure time series models
    if _is_time_series_model(wf_fit):
        raise HTTPException(
            status_code=422,
            detail=f"What-If prediction is not supported for time series model '{wf_id}'. "
                   f"Time series models (ARIMA, Prophet, hybrid boosted models) require "
                   f"temporal context and cannot predict from isolated feature vectors. "
                   f"Use the forecast endpoint or select a non-time-series model."
        )

    feature_cols = _get_feature_columns(wf_fit)
    if not feature_cols:
        raise HTTPException(
            status_code=500,
            detail="Could not determine feature columns from the fitted workflow.",
        )

    training_data = _cap_training_as_of(
        _get_training_data(wf_fit),
        request.as_of,
        request.date_column,
        request.group_column,
    )
    # A group of a pooled fit: defaults come from that group's own rows.
    if request.group_val and resolved_group is None and training_data is not None:
        training_data = _filter_training_data_to_group(wf_fit, training_data, request.group_val)

    # Build primary prediction DataFrame
    pred_df = _build_prediction_dataframe(
        request.features, feature_cols, training_data
    )

    # Generate prediction (with intervals if requested)
    prediction_lower = None
    prediction_upper = None

    # The baseline row is scored the same way as the prediction. A conformal
    # point is not always the plain predict() value, so scoring the baseline
    # with predict() alone gave a non-zero delta for identical inputs.
    baseline_df = None
    baseline_build_error: Optional[Exception] = None
    if request.baseline_features is not None:
        try:
            baseline_df = _build_prediction_dataframe(
                request.baseline_features, feature_cols, training_data
            )
        except Exception as e:
            baseline_build_error = e
    baseline_conformal: Optional[float] = None

    if request.include_intervals:
        conformal_result = None
        if baseline_df is not None:
            # One call for both rows; a baseline row the model cannot score
            # must not cost the prediction its interval, so fall through.
            both = _try_conformal_predict(
                wf_fit, pd.concat([pred_df, baseline_df], ignore_index=True), request.alpha
            )
            if both is not None and len(both) == 2:
                conformal_result = both
                baseline_conformal = float(both[_find_pred_col(both)].iloc[1])
        if conformal_result is None:
            conformal_result = _try_conformal_predict(wf_fit, pred_df, request.alpha)
        if conformal_result is not None:
            vals = _extract_predictions(conformal_result)
            prediction_value = vals["prediction"]
            prediction_lower = vals["lower"]
            prediction_upper = vals["upper"]
        else:
            # Fall back to standard predict
            try:
                result = wf_fit.predict(pred_df)
            except Exception as e:
                logger.error(f"What-if prediction failed for {wf_id}: {e}")
                raise HTTPException(
                    status_code=500, detail=f"Prediction failed: {e}"
                )
            prediction_value = float(result[_find_pred_col(result)].iloc[0])
    else:
        try:
            result = wf_fit.predict(pred_df)
        except Exception as e:
            logger.error(f"What-if prediction failed for {wf_id}: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
        prediction_value = float(result[_find_pred_col(result)].iloc[0])

    # Baseline comparison
    baseline_prediction = None
    delta = None
    baseline_error = None
    if request.baseline_features is not None:
        try:
            if baseline_build_error is not None:
                raise baseline_build_error
            if baseline_conformal is not None:
                baseline_prediction = baseline_conformal
            else:
                baseline_result = wf_fit.predict(baseline_df)
                baseline_prediction = float(
                    baseline_result[_find_pred_col(baseline_result)].iloc[0]
                )
            delta = prediction_value - baseline_prediction
        except Exception as e:
            # Do NOT swallow this silently: baseline_features is not guaranteed
            # to be a jointly-valid combination even when request.features (the
            # primary prediction) succeeds — e.g. an interaction term feeding a
            # domain-restricted step (step_boxcox/step_log) can be in-domain for
            # a user-adjusted row but out-of-domain for the raw marginal
            # defaults/medians. Surface the failure on the response instead of
            # returning baseline_prediction=None/delta=None indistinguishably
            # from a legitimate zero-impact result.
            logger.warning(f"Baseline prediction failed: {e}")
            baseline_error = str(e)

    features_used = _build_features_used(pred_df)

    return WhatIfPredictResponse(
        prediction=prediction_value,
        prediction_lower=prediction_lower,
        prediction_upper=prediction_upper,
        baseline_prediction=baseline_prediction,
        delta=delta,
        baseline_error=baseline_error,
        features_used=features_used,
        model_id=wf_id,
        group_val=resolved_group,
    )


@router.get("/features/{workflow_id}", response_model=FeatureMetadataResponse)
def get_features(
    workflow_id: str,
    model_id: Optional[str] = None,
    group_val: Optional[str] = None,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    vintage_column: Optional[str] = None,
    as_of_date: Optional[str] = None,
    as_of_selection: str = "latest",
) -> FeatureMetadataResponse:
    # H7: declared sync so FastAPI threadpools the blocking joblib.load.
    """
    Get feature metadata for a fitted workflow.

    Returns each feature's name, type, statistical summary (min, max, mean,
    std, percentiles for numeric; categories and distribution for categorical),
    plus the outcome column and date column if detected.

    A nested workflow asked for without group_val is described by its first
    group (sorted), named in the response's group_val: it has no pooled fit.

    When group_val is provided for a nested/grouped workflow, the per-group fit
    persisted on disk is selected directly, so feature statistics (ranges,
    medians, distributions) come from that group's own training data. If only a
    combined fit is reachable, the training data is filtered to the group as a
    fallback. available_groups lists the groups discoverable on disk.

    Imported/hydrated results have a stored ``{job_id}.json`` but no live
    ``{job_id}_fitted.pkl``. In that case the live-fit lookup 404s; we fall back
    to recovering the predictor *names* (and outcome/date/groups) from the stored
    result so What-If still works for imported results. Recovered features carry
    ``available=False`` (no fabricated stats) since the raw training values are
    not retained on disk.
    """
    try:
        fitted_wfs = _load_fitted_workflows(workflow_id)
    except HTTPException as exc:
        # Only the "no fitted workflow on disk" 404 is recoverable from the
        # stored result; re-raise validation/permission/corruption errors.
        if exc.status_code == 404:
            fallback = _features_from_stored_result(workflow_id, model_id, group_val)
            if fallback is not None:
                return fallback
        raise
    if group_val is None and model_id:
        # A model fitted once per group has no pooled feature statistics: its
        # first group (sorted) is described, and named in ``group_val``.
        per_group = sorted(_list_groups(fitted_wfs, _persisted_model_id(fitted_wfs, model_id)))
        if per_group:
            group_val = per_group[0]
    wf_id, wf_fit = _select_workflow(fitted_wfs, model_id, group_val=group_val)
    base_wf_id, resolved_group = _split_composite_key(wf_id)
    available_groups = _list_groups(fitted_wfs, base_wf_id)

    feature_cols = _get_feature_columns(wf_fit)
    if not feature_cols:
        raise HTTPException(
            status_code=500,
            detail="Could not determine feature columns from the fitted workflow.",
        )

    as_of = None
    if vintage_column or as_of_date:
        as_of = {
            "vintage_column": vintage_column,
            "as_of_date": as_of_date,
            "selection": as_of_selection,
        }
    training_data = _cap_training_as_of(
        _get_training_data(wf_fit), as_of, date_column, group_column
    )

    # When a group was requested but the selected fit is not itself the
    # group-specific fit (resolved_group is None), filter the combined training
    # data to the group so feature stats remain group-specific.
    if group_val and resolved_group is None and training_data is not None:
        training_data = _filter_training_data_to_group(wf_fit, training_data, group_val)

    features = _build_feature_metadata(feature_cols, training_data)
    outcome = _get_outcome_column(wf_fit)
    date_column = _get_date_column(wf_fit, training_data)

    return FeatureMetadataResponse(
        features=features,
        outcome=outcome,
        date_column=date_column,
        model_id=wf_id,
        group_val=resolved_group or (group_val if available_groups else None),
        available_groups=available_groups,
    )


def _normalize_importance_groups(
    groups: Optional[Dict[str, List[str]]],
    predictors: List[str],
) -> Optional[Dict[str, List[str]]]:
    """Return a cleaned group map, or 400 when a member is not a predictor."""
    if not groups:
        return None
    known = list(predictors)
    known_set = set(known)
    seen = set()
    normalized: Dict[str, List[str]] = {}
    for name, members in groups.items():
        label = str(name).strip()
        if not label:
            raise HTTPException(
                status_code=400, detail="Each importance group needs a name."
            )
        if not isinstance(members, (list, tuple)) or len(members) == 0:
            raise HTTPException(
                status_code=400,
                detail="Group '%s' needs at least one predictor." % label,
            )
        cleaned: List[str] = []
        for member in members:
            column = str(member)
            if column not in known_set:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Group '%s' member '%s' is not a predictor of this fit. "
                        "Available predictors: %s" % (label, column, known)
                    ),
                )
            if column in seen:
                raise HTTPException(
                    status_code=400,
                    detail="Predictor '%s' is listed in more than one group." % column,
                )
            seen.add(column)
            cleaned.append(column)
        normalized[label] = cleaned
    return normalized


@router.post("/sensitivity", response_model=SensitivityResponse)
def whatif_sensitivity(request: SensitivityRequest) -> SensitivityResponse:
    # H7: declared sync so FastAPI threadpools the blocking joblib.load + predict.
    """
    Run sensitivity analysis.

    ``method='sweep'`` (default) keeps the legacy one-feature prediction curve.
    Other methods (``pfi``, ``pdp``, ``oat``, ``tornado``, ``elasticity``) call
    ``WorkflowFit.sensitivity`` / ``py_sensitivity`` (ultrareview FEAT-SENS).
    """
    method = (request.method or "sweep").lower().strip()
    _LIBRARY_METHODS = {"pfi", "pdp", "oat", "tornado", "elasticity"}
    if method not in ({"sweep"} | _LIBRARY_METHODS):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported sensitivity method '{request.method}'. "
                f"Use one of: sweep, {', '.join(sorted(_LIBRARY_METHODS))}."
            ),
        )
    if request.groups and method != "pfi":
        raise HTTPException(
            status_code=400,
            detail="groups is only supported when method is 'pfi'.",
        )

    fitted_wfs = _load_fitted_workflows(request.workflow_id)
    wf_id, wf_fit = _select_workflow(
        fitted_wfs, request.model_id, group_val=request.group_val
    )
    _, resolved_group = _split_composite_key(wf_id)

    if method in _LIBRARY_METHODS:
        return _sensitivity_via_library(
            request=request,
            wf_id=wf_id,
            wf_fit=wf_fit,
            resolved_group=resolved_group,
            method=method,
        )

    # ---- legacy sweep path ----
    if not request.vary_feature:
        raise HTTPException(
            status_code=400,
            detail="vary_feature is required when method='sweep'.",
        )

    feature_cols = _get_feature_columns(wf_fit)
    if not feature_cols:
        raise HTTPException(
            status_code=500,
            detail="Could not determine feature columns from the fitted workflow.",
        )

    if request.vary_feature not in feature_cols:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Feature '{request.vary_feature}' not found in model predictors. "
                f"Available features: {feature_cols}"
            ),
        )

    training_data = _cap_training_as_of(
        _get_training_data(wf_fit),
        request.as_of,
        request.date_column,
        request.group_column,
    )
    # A group of a pooled fit: the range and defaults come from that group's rows.
    if request.group_val and resolved_group is None and training_data is not None:
        training_data = _filter_training_data_to_group(wf_fit, training_data, request.group_val)

    # Determine sweep range. Precedence:
    #   1. Explicit vary_min/vary_max from the request.
    #   2. Real min/max from this fit's training data.
    # If neither is available, fail explicitly rather than fabricating a [0, 1]
    # sweep (the F3 no-fabrication policy applies to sweep bounds too).
    feature_min = None
    feature_max = None
    if request.vary_min is not None and request.vary_max is not None:
        feature_min = float(request.vary_min)
        feature_max = float(request.vary_max)
    elif training_data is not None and request.vary_feature in training_data.columns:
        series = training_data[request.vary_feature]
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if len(clean) > 0:
                feature_min = float(clean.min())
                feature_max = float(clean.max())

    if feature_min is None or feature_max is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Cannot determine a sweep range for feature "
                f"'{request.vary_feature}': no training data was retained for "
                f"this fit. Supply 'vary_min' and 'vary_max' in the request to "
                f"define the range explicitly."
            ),
        )

    if feature_min >= feature_max:
        feature_max = feature_min + 1.0

    sweep_values = np.linspace(feature_min, feature_max, request.n_points).tolist()

    # Build base row from baseline_features, filling missing with defaults
    base_row = {}
    for col in feature_cols:
        if col == request.vary_feature:
            continue
        if col in request.baseline_features:
            base_row[col] = request.baseline_features[col]
        else:
            base_row[col] = _get_default_value(col, training_data)

    # Build batch DataFrame
    rows = []
    for val in sweep_values:
        row = dict(base_row)
        row[request.vary_feature] = val
        rows.append(row)

    batch_df = pd.DataFrame(rows)
    for col in feature_cols:
        if col not in batch_df.columns:
            batch_df[col] = 0.0
    batch_df = batch_df[feature_cols]

    # Generate predictions
    pred_lower_list = None
    pred_upper_list = None

    if request.include_intervals:
        conformal_result = _try_conformal_predict(wf_fit, batch_df, request.alpha)
        if conformal_result is not None:
            pred_col = _find_pred_col(conformal_result)
            predictions = [float(v) for v in conformal_result[pred_col].tolist()]
            for lower_candidate in (".pred_lower", "lower", "yhat_lower"):
                if lower_candidate in conformal_result.columns:
                    pred_lower_list = [
                        float(v) for v in conformal_result[lower_candidate].tolist()
                    ]
                    break
            for upper_candidate in (".pred_upper", "upper", "yhat_upper"):
                if upper_candidate in conformal_result.columns:
                    pred_upper_list = [
                        float(v) for v in conformal_result[upper_candidate].tolist()
                    ]
                    break
        else:
            try:
                result = wf_fit.predict(batch_df)
            except Exception as e:
                logger.error(f"Sensitivity prediction failed for {wf_id}: {e}")
                raise HTTPException(
                    status_code=500, detail=f"Sensitivity prediction failed: {e}"
                )
            predictions = [float(v) for v in result[_find_pred_col(result)].tolist()]
    else:
        try:
            result = wf_fit.predict(batch_df)
        except Exception as e:
            logger.error(f"Sensitivity prediction failed for {wf_id}: {e}")
            raise HTTPException(
                status_code=500, detail=f"Sensitivity prediction failed: {e}"
            )
        predictions = [float(v) for v in result[_find_pred_col(result)].tolist()]

    return SensitivityResponse(
        feature=request.vary_feature,
        values=sweep_values,
        predictions=predictions,
        pred_lower=pred_lower_list,
        pred_upper=pred_upper_list,
        model_id=wf_id,
        group_val=resolved_group,
        method="sweep",
        kind="curve",
    )


def _sensitivity_via_library(
    *,
    request: SensitivityRequest,
    wf_id: str,
    wf_fit,
    resolved_group: Optional[str],
    method: str,
) -> SensitivityResponse:
    """Dispatch to WorkflowFit.sensitivity / py_sensitivity (FEAT-SENS)."""
    training_data = _get_training_data(wf_fit)
    if training_data is None or len(training_data) == 0:
        # Fall back to persisted test data when training buffer is absent.
        testdata_path = settings.RESULTS_DIR / f"{request.workflow_id}_testdata.parquet"
        if testdata_path.exists():
            try:
                training_data = pd.read_parquet(testdata_path)
            except Exception as e:
                logger.warning(f"Could not load testdata for sensitivity: {e}")
                training_data = None
    training_data = _cap_training_as_of(
        training_data,
        request.as_of,
        request.date_column,
        request.group_column,
    )
    if training_data is None or len(training_data) == 0:
        raise HTTPException(
            status_code=422,
            detail=(
                "Cannot run library sensitivity methods without retained training "
                "or test data for this job."
            ),
        )
    # A group of a pooled fit is scored on that group's own rows. The group
    # column keeps every level: a global fit encodes it as a predictor, and a
    # one-group frame would otherwise lose the other levels' columns.
    if request.group_val and resolved_group is None:
        group_col = _pooled_group_column(wf_fit, training_data, request.group_val)
        if group_col is not None:
            is_categorical = isinstance(training_data[group_col].dtype, pd.CategoricalDtype)
            levels = training_data[group_col].dropna().unique().tolist()
            training_data = _filter_training_data_to_group(
                wf_fit, training_data, request.group_val
            ).copy()
            if not is_categorical and all(isinstance(level, str) for level in levels):
                training_data[group_col] = pd.Categorical(
                    training_data[group_col], categories=sorted(levels)
                )

    grouped = None
    if method == "pfi":
        grouped = _normalize_importance_groups(
            request.groups, _get_feature_columns(wf_fit)
        )
    # A named group has to see every member. Restricting variables to the
    # optional focus feature would drop the rest of the group.
    variables = (
        None
        if grouped
        else ([request.vary_feature] if request.vary_feature else None)
    )
    history = (
        training_data
        if request.as_of
        else getattr(wf_fit, "_raw_training_data", None)
    )
    pfi_kwargs: Dict[str, Any] = {}
    if method == "pfi" and request.feature_level is not None:
        if request.feature_level == "derived" and grouped:
            raise HTTPException(
                status_code=400,
                detail="groups apply to feature_level='original' only.",
            )
        pfi_kwargs["feature_level"] = request.feature_level
        if request.feature_level == "derived":
            pfi_kwargs["rollup"] = request.rollup
    try:
        sens = wf_fit.sensitivity(
            training_data,
            method=method,
            variables=variables,
            history_buffer=history,
            sample_size=min(200, len(training_data)),
            grid_resolution=min(request.n_points, 50),
            groups=grouped,
            **pfi_kwargs,
        )
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Sensitivity extras unavailable: {e}",
        ) from e
    except SensitivityError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Library sensitivity ({method}) failed for {wf_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Sensitivity method '{method}' failed: {e}",
        ) from e

    group_names = set(grouped or {})
    scores_rows: List[SensitivityScoreRow] = []
    if getattr(sens, "scores", None) is not None and len(sens.scores) > 0:
        for _, row in sens.scores.iterrows():
            feature_name = str(row.get("feature", ""))
            scores_rows.append(
                SensitivityScoreRow(
                    feature=feature_name,
                    is_group=feature_name in group_names,
                    importance=(
                        float(row["importance"])
                        if row.get("importance") is not None
                        and pd.notna(row.get("importance"))
                        else None
                    ),
                    rank=(
                        int(row["rank"])
                        if row.get("rank") is not None and pd.notna(row.get("rank"))
                        else None
                    ),
                    importance_std=(
                        float(row["importance_std"])
                        if "importance_std" in sens.scores.columns
                        and pd.notna(row.get("importance_std"))
                        else None
                    ),
                    direction=(
                        str(row["direction"])
                        if "direction" in sens.scores.columns
                        and pd.notna(row.get("direction"))
                        else None
                    ),
                )
            )

    values: List[float] = []
    predictions: List[float] = []
    feature_name = request.vary_feature or ""
    if getattr(sens, "curves", None) is not None and len(sens.curves) > 0:
        curves = sens.curves
        if request.vary_feature and "feature" in curves.columns:
            curves = curves[curves["feature"] == request.vary_feature]
        if len(curves) == 0:
            curves = sens.curves
        if "feature" in curves.columns and not feature_name:
            feature_name = str(curves["feature"].iloc[0])
        if "feature_value" in curves.columns and "effect" in curves.columns:
            # Aggregate ICE to mean curve when multiple observation_id present
            if "observation_id" in curves.columns:
                agg = (
                    curves.groupby("feature_value", as_index=False)["effect"]
                    .mean()
                    .sort_values("feature_value")
                )
            else:
                agg = curves.sort_values("feature_value")
            values = [float(v) for v in agg["feature_value"].tolist()]
            predictions = [float(v) for v in agg["effect"].tolist()]

    kind = "curve" if values else "scores"
    return SensitivityResponse(
        feature=feature_name,
        values=values,
        predictions=predictions,
        pred_lower=None,
        pred_upper=None,
        model_id=wf_id,
        group_val=resolved_group,
        method=method,
        kind=kind,
        scores=scores_rows or None,
        feature_level=(
            (getattr(sens, "metadata", None) or {}).get("feature_level")
            if method == "pfi"
            else None
        ),
    )


class ImportanceStabilityRequest(BaseModel):
    """Resample importance: refit each analysis window, score the assessment rows."""

    workflow_id: str = Field(..., description="Job ID of the executed workflow")
    model_id: Optional[str] = Field(None, description="Specific model/workflow ID")
    group_val: Optional[str] = Field(
        None,
        description="Group value whose per-group fit's training rows are resampled",
    )
    method: str = Field("pfi", description="pfi, lofo, or shap")
    n_repeats: int = Field(5, ge=1, le=5, description="Permutation repeats for pfi")
    max_splits: int = Field(5, ge=2, le=5, description="Maximum resample windows")
    groups: Optional[Dict[str, List[str]]] = Field(
        None,
        description=(
            "Named column groups scored together. Each member must be a "
            "predictor of the fit."
        ),
    )


class ImportanceStabilitySummaryRow(BaseModel):
    variable: str
    mean: float
    sd: float
    cv: Optional[float] = None
    mean_rank: float
    rank_sd: float
    is_group: bool = False


class ImportanceStabilityDetailRow(BaseModel):
    split_id: str
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    variable: str
    importance: float
    rank: int


class ImportanceStabilityResponse(BaseModel):
    method: str
    model_id: str
    group_val: Optional[str] = None
    summary: List[ImportanceStabilitySummaryRow]
    detail: List[ImportanceStabilityDetailRow]


def _json_time(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number) or np.isinf(number):
        return None
    return number


@router.post("/importance-stability", response_model=ImportanceStabilityResponse)
def whatif_importance_stability(
    request: ImportanceStabilityRequest,
) -> ImportanceStabilityResponse:
    """Score importance on held-out windows of the stored training rows.

    The saved fit is not scored. Each split refits ``WorkflowFit.workflow``
    on its analysis rows and measures importance on its assessment rows.
    """
    if request.method not in ("pfi", "lofo", "shap"):
        raise HTTPException(
            status_code=400,
            detail="method must be 'pfi', 'lofo', or 'shap'",
        )

    fitted_wfs = _load_fitted_workflows(request.workflow_id)
    wf_id, wf_fit = _select_workflow(fitted_wfs, request.model_id, group_val=request.group_val)
    _base_wf_id, resolved_group = _split_composite_key(wf_id)
    training_data = _get_training_data(wf_fit)
    if request.group_val and resolved_group is None and training_data is not None:
        training_data = _filter_training_data_to_group(wf_fit, training_data, request.group_val)
    if training_data is None:
        raise HTTPException(
            status_code=400,
            detail="This fit has no stored training rows to resample.",
        )

    workflow = getattr(wf_fit, "workflow", None)
    if workflow is None or not callable(getattr(workflow, "fit", None)):
        raise HTTPException(
            status_code=400,
            detail="This fit has no workflow specification to refit per split.",
        )

    grouped = _normalize_importance_groups(
        request.groups, _get_feature_columns(wf_fit)
    )
    try:
        resamples = build_importance_resamples(training_data, max_splits=request.max_splits)
        result = importance_over_resamples(
            workflow,
            resamples=resamples,
            method=request.method,
            n_repeats=request.n_repeats,
            groups=grouped,
        )
    except (ValueError, TypeError, SensitivityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    group_names = set(grouped or {})
    summary = [
        ImportanceStabilitySummaryRow(
            variable=str(row.variable),
            mean=float(row.mean),
            sd=float(row.sd),
            cv=_finite_float(row.cv),
            mean_rank=float(row.mean_rank),
            rank_sd=float(row.rank_sd),
            is_group=str(row.variable) in group_names,
        )
        for row in result.summary.itertuples(index=False)
    ]
    detail = [
        ImportanceStabilityDetailRow(
            split_id=str(row.split_id),
            window_start=_json_time(row.window_start),
            window_end=_json_time(row.window_end),
            variable=str(row.variable),
            importance=float(row.importance),
            rank=int(row.rank),
        )
        for row in result.detail.itertuples(index=False)
    ]
    return ImportanceStabilityResponse(
        method=result.method,
        model_id=wf_id,
        group_val=resolved_group or request.group_val,
        summary=summary,
        detail=detail,
    )


class ProfilerRequest(BaseModel):
    """One shared What-If sweep for every selected model."""

    workflow_id: str = Field(..., description="Job ID of the executed workflow")
    model_ids: List[str] = Field(..., description="Fitted workflow ids to profile together")
    vary_feature: str = Field(..., description="Numeric feature varied on the shared axis")
    group_val: Optional[str] = Field(
        None,
        description="Group value for a nested fit. Applied to every model.",
    )
    baseline_features: Dict[str, Any] = Field(
        default_factory=dict,
        description="Values held constant for the features that are not varied",
    )
    vary_min: Optional[float] = Field(None, description="Shared lower bound of the axis")
    vary_max: Optional[float] = Field(None, description="Shared upper bound of the axis")
    n_points: int = Field(21, description="Points on the shared axis", ge=2, le=100)


class ProfilerCurve(BaseModel):
    """One model's sweep. ``error`` is set when that model could not be scored."""

    model_id: str
    values: List[float] = Field(default_factory=list)
    predictions: List[float] = Field(default_factory=list)
    error: Optional[str] = None


class ProfilerResponse(BaseModel):
    feature: str
    curves: List[ProfilerCurve]


@router.post("/profiler", response_model=ProfilerResponse)
def whatif_profiler(request: ProfilerRequest) -> ProfilerResponse:
    """Score every selected model on one What-If sweep.

    Each curve is ``whatif_sensitivity`` with ``method='sweep'`` and the same
    feature, bounds, baseline, and point count. The Compare tab plots those
    arrays directly, so a curve matches a single-model sensitivity call for
    the same inputs.
    """
    if not request.model_ids:
        raise HTTPException(status_code=400, detail="model_ids must name at least one model")
    if len(request.model_ids) > 8:
        raise HTTPException(status_code=400, detail="model_ids is limited to 8 models")

    curves: List[ProfilerCurve] = []
    for model_id in request.model_ids:
        sweep = SensitivityRequest(
            workflow_id=request.workflow_id,
            model_id=model_id,
            group_val=request.group_val,
            method="sweep",
            vary_feature=request.vary_feature,
            baseline_features=request.baseline_features,
            vary_min=request.vary_min,
            vary_max=request.vary_max,
            n_points=request.n_points,
            include_intervals=False,
        )
        try:
            sens = whatif_sensitivity(sweep)
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            curves.append(ProfilerCurve(model_id=model_id, error=detail))
            continue
        curves.append(
            ProfilerCurve(
                model_id=sens.model_id,
                values=sens.values,
                predictions=sens.predictions,
            )
        )
    return ProfilerResponse(feature=request.vary_feature, curves=curves)
