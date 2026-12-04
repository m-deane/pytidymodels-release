"""
Interpretability routes for SHAP analysis and model explanations.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
import asyncio
import numpy as np
import json
import logging
from collections import defaultdict

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from services.shap_availability import (
    describe_missing_shap,
    failure_for_model,
    missing_rows_detail,
    run_groups,
    select_group_rows,
)
from services.shap_on_demand import (
    OnDemandShapError,
    STATE_BUSY,
    STATE_FAILED,
    STATE_MISSING,
    STATE_UNAVAILABLE,
    STATE_UNSUPPORTED,
    ShapRefusal,
    compute_model_shap,
    is_nested_run,
    nested_group_rows,
    shap_state,
)

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class ShapRequest(BaseModel):
    """Request for SHAP values."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    data_id: Optional[str] = Field(None, description="Data file ID (optional)")
    max_samples: int = Field(100, description="Maximum number of samples to return", ge=1, le=1000)
    model_id: Optional[str] = Field(None, description="Specific model ID to analyze")
    group: Optional[str] = Field(None, description="Specific group to analyze")


class ForceRequest(BaseModel):
    """Request for force plot data."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    observation_index: int = Field(..., description="Index of observation to explain", ge=0)
    model_id: Optional[str] = Field(None, description="Specific model ID to analyze")
    group: Optional[str] = Field(None, description="Specific group to analyze")


class DependenceRequest(BaseModel):
    """Request for SHAP dependence plot data."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    feature: str = Field(..., description="Feature name for dependence plot")
    interaction_feature: Optional[str] = Field(None, description="Optional interaction feature")
    model_id: Optional[str] = Field(None, description="Specific model ID to analyze")
    group: Optional[str] = Field(None, description="Specific group to analyze")


class ShapModelRequest(BaseModel):
    """One model (and group) of a finished run, for the SHAP status and compute routes."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    model_id: str = Field(..., min_length=1, max_length=300, description="Model to explain")
    group: Optional[str] = Field(None, max_length=300, description="Group of a grouped run")


class ShapStatus(BaseModel):
    """Whether a model has SHAP values, can get them now, or why it cannot."""
    state: str  # ready | computable | unavailable | unsupported | missing
    message: str = ""
    # Text for whoever runs the server (for example the install command).
    admin_detail: Optional[str] = None


class ShapComputeResult(BaseModel):
    """What "Compute SHAP for this model" saved with the run."""
    model_id: str
    group: Optional[str] = None
    n_rows: int
    n_observations: int


class PooledShapFields(BaseModel):
    """Where the explained rows of a response come from."""
    pooled: bool = Field(
        default=False,
        description="True when the selected group has no fit of its own and is "
                    "explained by the pooled model fitted on every group",
    )
    pooled_scope: Optional[str] = Field(
        default=None,
        description="For pooled rows: 'group' when they are the selected group's own "
                    "test rows, 'all_groups' when the run did not record which group "
                    "each explained row belongs to",
    )


class ShapSummary(PooledShapFields):
    """SHAP summary statistics."""
    feature_names: List[str]
    importance: List[float] = Field(..., description="Mean absolute SHAP values per feature")
    values: List[List[float]] = Field(..., description="SHAP values matrix [observations x features]")
    base_value: float
    model_id: str


class ShapObservation(BaseModel):
    """One explained test row."""
    observation_id: int
    date: Optional[str] = None
    prediction: Optional[float] = None


class ShapObservations(PooledShapFields):
    """The explained rows of a model/group, ordered by date (then id)."""
    observations: List[ShapObservation]
    model_id: str


class ForcePlotData(PooledShapFields):
    """Force plot data for a single observation."""
    base_value: float
    features: List[str]
    values: List[float] = Field(..., description="SHAP values for each feature")
    feature_values: List[float] = Field(..., description="Actual feature values")
    prediction: float
    observation_index: int
    model_id: str


class WaterfallData(PooledShapFields):
    """Waterfall plot data for a single observation."""
    base_value: float
    features: List[str]
    values: List[float] = Field(..., description="SHAP values for each feature (sorted by magnitude)")
    feature_values: List[float] = Field(..., description="Actual feature values")
    cumulative: List[float] = Field(..., description="Cumulative sum from base to prediction")
    prediction: float
    observation_index: int
    model_id: str


class InteractionData(PooledShapFields):
    """SHAP interaction values."""
    feature_pairs: List[Tuple[str, str]]
    values: List[List[float]] = Field(..., description="Interaction values matrix")
    main_feature: str
    model_id: str
    # Honesty flags: when interactions are not true SHAP interaction values
    # (TreeExplainer interaction=True) but an approximation, the frontend must
    # be able to label them as such rather than present them as exact.
    approximate: bool = Field(
        default=False,
        description="True when values are an approximation, not exact SHAP interactions",
    )
    method: str = Field(
        default="shap_interaction",
        description="How values were produced (e.g. 'shap_interaction' or "
                    "'shap_magnitude_correlation_proxy')",
    )


class DependencePlotData(PooledShapFields):
    """SHAP dependence plot data."""
    feature: str
    feature_values: List[float]
    shap_values: List[float]
    interaction_feature: Optional[str] = None
    interaction_values: Optional[List[float]] = None
    model_id: str


class TemporalShapData(PooledShapFields):
    """Temporal SHAP values for time series."""
    timestamps: List[str]
    features: List[str]
    values: List[List[float]] = Field(..., description="SHAP values over time [timestamps x features]")
    predictions: List[float]
    actuals: Optional[List[float]] = None
    model_id: str


# ============================================================================
# Helper Functions
# ============================================================================


def _load_results(job_id: str) -> Dict[str, Any]:
    """Load results from disk."""
    # Validate the ID and resolved path before any disk access to prevent
    # path traversal via crafted workflow_id values (e.g. "../../etc/passwd").
    validate_safe_id(job_id, "workflow_id")
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)

    if not result_path.exists():
        logger.error(f"Results not found for job {job_id}")
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for job {job_id}. The workflow may still be running or may have failed."
        )

    try:
        with open(result_path, "r") as f:
            results = json.load(f)
        return results
    except Exception as e:
        logger.error(f"Failed to load results for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load results: {e}")


def _no_shap_detail(results: Dict[str, Any]) -> str:
    """Why a run carries no SHAP values, in words the user can act on.

    The reason the executor recorded (e.g. the shap package is missing), then
    "not requested", then — for runs saved before the reason was recorded —
    this server's own reason, then the first per-model failure.
    """
    return describe_missing_shap(results)


def _extract_shap_data(
    results: Dict[str, Any],
    model_id: Optional[str] = None,
    group: Optional[str] = None,
    max_samples: int = 100,
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract and organize SHAP values from results.

    With ``job_id``, a group of a nested run that the run did not explain is
    explained now from the persisted fit (services.shap_on_demand).
    """
    shap_data = results.get("shap_values", [])

    if not shap_data:
        raise HTTPException(status_code=404, detail=_no_shap_detail(results))

    # Filter by model_id if specified (support exact and partial matching)
    if model_id:
        # Try exact match first
        filtered = [
            s for s in shap_data
            if s.get("model_id") == model_id or s.get("wflow_id") == model_id
        ]
        # Fall back to partial/contains match (frontend may send display names)
        if not filtered:
            filtered = [
                s for s in shap_data
                if (model_id in str(s.get("model_id", ""))) or
                   (model_id in str(s.get("wflow_id", ""))) or
                   (str(s.get("model_id", "")) in model_id) or
                   (str(s.get("wflow_id", "")) in model_id)
            ]
        shap_data = filtered

    # Filter by group: the group's own rows (nested fits), else the pooled
    # model's rows for that group's test rows (global fit, or a standard fit on
    # panel data).
    model_rows = shap_data
    picked = select_group_rows(model_rows, group, run_groups(results) if group else None)
    shap_data = picked.rows

    on_demand_error = None
    if (
        not shap_data
        and group
        and job_id
        and is_nested_run(model_rows)
        and not failure_for_model(results, model_id, group)
    ):
        try:
            shap_data = nested_group_rows(job_id, results, model_rows, group)
        except OnDemandShapError as exc:
            on_demand_error = str(exc)

    if not shap_data:
        raise HTTPException(
            status_code=404,
            detail=missing_rows_detail(results, model_rows, model_id, group, on_demand_error),
        )

    # Organize SHAP data by observation
    obs_shap = defaultdict(dict)
    features_set = set()
    base_value = None
    predictions = {}
    feature_vals = defaultdict(dict)
    dates: Dict[Any, Any] = {}

    for row in shap_data[:max_samples * 100]:  # Sample more to ensure coverage
        obs_id = row.get("observation_id", 0)
        if obs_id >= max_samples:
            continue

        variable = row.get("variable", "unknown")
        shap_value = row.get("shap_value", 0)
        feature_value = row.get("feature_value")
        prediction = row.get("prediction")

        features_set.add(variable)
        obs_shap[obs_id][variable] = shap_value
        feature_vals[obs_id][variable] = feature_value

        if prediction is not None:
            predictions[obs_id] = prediction
        if row.get("date") is not None:
            dates[obs_id] = row["date"]

        if base_value is None:
            base_value = row.get("base_value", 0)

    # Get actual model_id from data
    actual_model_id = shap_data[0].get("model_id") or shap_data[0].get("wflow_id", "unknown")

    return {
        "obs_shap": obs_shap,
        "features": sorted(list(features_set)),
        "base_value": float(base_value or 0),
        "predictions": predictions,
        "feature_vals": feature_vals,
        "dates": dates,
        "model_id": actual_model_id,
        "pooled": picked.pooled,
        "pooled_scope": picked.pooled_scope,
    }


def _pooled_fields(shap_info: Dict[str, Any]) -> Dict[str, Any]:
    return {"pooled": shap_info["pooled"], "pooled_scope": shap_info["pooled_scope"]}


# ============================================================================
# Route Handlers
# ============================================================================


# A refusal's HTTP status: the server lacks SHAP, the request cannot be met
# for this model, or the run holds nothing to compute on.
_REFUSAL_STATUS = {
    STATE_UNAVAILABLE: 503,
    STATE_UNSUPPORTED: 422,
    STATE_FAILED: 422,
    STATE_MISSING: 404,
    STATE_BUSY: 409,
}


@router.post("/shap/status", response_model=ShapStatus)
async def get_shap_status(request: ShapModelRequest) -> ShapStatus:
    """Say whether SHAP values exist for a model, can be computed now, or why not.

    Never computes anything. Unknown or unsafe ``workflow_id`` is a 404 / 400.
    """
    results = _load_results(request.workflow_id)
    state = await asyncio.to_thread(
        shap_state, request.workflow_id, results, request.model_id, request.group
    )
    return ShapStatus(**state)


@router.post("/shap/compute", response_model=ShapComputeResult)
async def compute_shap(request: ShapModelRequest) -> ShapComputeResult:
    """Compute SHAP values for one model of a finished run and save them with it.

    Uses the fit and the test rows the run saved, with the run's own SHAP step
    and sample (at most 100 test rows), so nothing about the size is chosen by
    the caller. The model is looked up by id among the run's saved fits.

    Errors, each with a plain sentence as ``detail``:
        404: unknown run, or the run kept no fit / no test rows for the model.
        422: SHAP cannot explain this kind of model, or the computation failed.
        503: this server cannot compute SHAP (the package is not installed).
        409: another SHAP computation is running; this one was not queued.
    """
    results = _load_results(request.workflow_id)
    try:
        saved = await asyncio.to_thread(
            compute_model_shap, request.workflow_id, results, request.model_id, request.group
        )
    except ShapRefusal as refusal:
        raise HTTPException(
            status_code=_REFUSAL_STATUS.get(refusal.state, 422), detail=refusal.message
        )
    return ShapComputeResult(**saved)


@router.post("/shap/summary", response_model=ShapSummary)
async def get_shap_summary(request: ShapRequest) -> ShapSummary:
    """
    Get SHAP summary values for feature importance.

    Returns mean absolute SHAP values per feature and the full SHAP values matrix.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.max_samples,
        job_id=request.workflow_id,
    )

    # Build SHAP values matrix
    features = shap_info["features"]
    obs_shap = shap_info["obs_shap"]

    values = []
    for obs_id in sorted(obs_shap.keys()):
        obs_values = [float(obs_shap[obs_id].get(f, 0)) for f in features]
        values.append(obs_values)

    # Calculate mean absolute SHAP values for importance
    values_array = np.array(values)
    importance = np.mean(np.abs(values_array), axis=0).tolist()

    return ShapSummary(
        feature_names=features,
        importance=importance,
        values=values,
        base_value=shap_info["base_value"],
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )


@router.post("/shap/observations", response_model=ShapObservations)
async def get_shap_observations(request: ShapRequest) -> ShapObservations:
    """List the explained test rows of a model/group with their ids and dates.

    The waterfall and force routes take one of these ``observation_id`` values.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.max_samples,
        job_id=request.workflow_id,
    )
    dates = shap_info.get("dates") or {}
    predictions = shap_info["predictions"]
    obs_ids = sorted(
        shap_info["obs_shap"].keys(),
        key=lambda obs_id: (dates.get(obs_id) is None, str(dates.get(obs_id) or ""), obs_id),
    )
    observations = [
        ShapObservation(
            observation_id=int(obs_id),
            date=str(dates[obs_id]) if dates.get(obs_id) is not None else None,
            prediction=(
                float(predictions[obs_id]) if predictions.get(obs_id) is not None else None
            ),
        )
        for obs_id in obs_ids
    ]
    return ShapObservations(
        observations=observations,
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )


@router.post("/shap/force", response_model=ForcePlotData)
async def get_shap_force(request: ForceRequest) -> ForcePlotData:
    """
    Get force plot data for a specific observation.

    Shows how each feature contributes to moving the prediction from the base value.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.observation_index + 1,
        job_id=request.workflow_id,
    )

    obs_id = request.observation_index
    if obs_id not in shap_info["obs_shap"]:
        raise HTTPException(
            status_code=404,
            detail=f"Observation {obs_id} not found in SHAP data"
        )

    features = shap_info["features"]
    shap_values = [float(shap_info["obs_shap"][obs_id].get(f, 0)) for f in features]
    feature_values = [
        float(shap_info["feature_vals"][obs_id].get(f, 0))
        if shap_info["feature_vals"][obs_id].get(f) is not None
        else 0.0
        for f in features
    ]
    prediction = float(shap_info["predictions"].get(obs_id, shap_info["base_value"]))

    return ForcePlotData(
        base_value=shap_info["base_value"],
        features=features,
        values=shap_values,
        feature_values=feature_values,
        prediction=prediction,
        observation_index=obs_id,
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )


@router.post("/shap/waterfall", response_model=WaterfallData)
async def get_shap_waterfall(request: ForceRequest) -> WaterfallData:
    """
    Get waterfall plot data for a specific observation.

    Similar to force plot but sorted by SHAP value magnitude and with cumulative sums.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.observation_index + 1,
        job_id=request.workflow_id,
    )

    obs_id = request.observation_index
    if obs_id not in shap_info["obs_shap"]:
        raise HTTPException(
            status_code=404,
            detail=f"Observation {obs_id} not found in SHAP data"
        )

    # Get SHAP values and feature values
    features = shap_info["features"]
    shap_values = [float(shap_info["obs_shap"][obs_id].get(f, 0)) for f in features]
    feature_values = [
        float(shap_info["feature_vals"][obs_id].get(f, 0))
        if shap_info["feature_vals"][obs_id].get(f) is not None
        else 0.0
        for f in features
    ]

    # Sort by absolute SHAP value magnitude
    sorted_indices = sorted(
        range(len(shap_values)),
        key=lambda i: abs(shap_values[i]),
        reverse=True
    )

    sorted_features = [features[i] for i in sorted_indices]
    sorted_shap = [shap_values[i] for i in sorted_indices]
    sorted_feature_vals = [feature_values[i] for i in sorted_indices]

    # Calculate cumulative sum
    base = shap_info["base_value"]
    cumulative = [base]
    for val in sorted_shap:
        cumulative.append(cumulative[-1] + val)

    prediction = float(shap_info["predictions"].get(obs_id, cumulative[-1]))

    return WaterfallData(
        base_value=base,
        features=sorted_features,
        values=sorted_shap,
        feature_values=sorted_feature_vals,
        cumulative=cumulative,
        prediction=prediction,
        observation_index=obs_id,
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )


def _compute_interactions_from_shap(
    shap_info: Dict[str, Any],
    max_features: int = 15,
) -> InteractionData:
    """
    Approximate SHAP interaction values from existing per-observation SHAP values.

    Uses pairwise correlation of SHAP value magnitudes across observations as a
    proxy for feature interaction strength. This is an approximation -- true SHAP
    interaction values require TreeExplainer with interaction=True, but this
    correlation-based approach captures co-variation patterns effectively.
    """
    features = shap_info["features"][:max_features]
    obs_shap = shap_info["obs_shap"]

    if len(features) < 2 or len(obs_shap) < 3:
        raise HTTPException(
            status_code=400,
            detail="Insufficient SHAP data to compute interactions. "
                   "Need at least 2 features and 3 observations."
        )

    # Build SHAP matrix [observations x features]
    obs_ids = sorted(obs_shap.keys())
    matrix = np.array([
        [float(obs_shap[oid].get(f, 0)) for f in features]
        for oid in obs_ids
    ])

    # Compute pairwise interaction strength: correlation of absolute SHAP values
    abs_matrix = np.abs(matrix)
    n_features = len(features)
    feature_pairs = []
    values = []

    for i in range(n_features):
        for j in range(i + 1, n_features):
            # Correlation of absolute SHAP values as interaction proxy
            if abs_matrix[:, i].std() > 1e-10 and abs_matrix[:, j].std() > 1e-10:
                corr = float(np.corrcoef(abs_matrix[:, i], abs_matrix[:, j])[0, 1])
                # Scale by product of mean importances for magnitude
                magnitude = float(abs_matrix[:, i].mean() * abs_matrix[:, j].mean())
                interaction_strength = abs(corr) * magnitude
            else:
                interaction_strength = 0.0

            feature_pairs.append((features[i], features[j]))
            values.append([interaction_strength])

    model_id = shap_info.get("model_id", "unknown")

    return InteractionData(
        feature_pairs=feature_pairs,
        values=values,
        main_feature=features[0] if features else "",
        model_id=model_id,
        approximate=True,
        method="shap_magnitude_correlation_proxy",
        pooled=bool(shap_info.get("pooled")),
        pooled_scope=shap_info.get("pooled_scope"),
    )


@router.post("/shap/interactions", response_model=InteractionData)
async def get_shap_interactions(request: ShapRequest) -> InteractionData:
    """
    Get SHAP interaction values.

    If pre-computed interaction values are available from workflow execution,
    those are returned directly. Otherwise, interaction strength is approximated
    from existing SHAP values using pairwise correlation of SHAP magnitudes.
    """
    results = _load_results(request.workflow_id)

    # Check for pre-computed interaction values in results
    interaction_data = results.get("shap_interactions", [])

    if interaction_data:
        # Filter by model and group
        if request.model_id:
            interaction_data = [
                d for d in interaction_data
                if d.get("model_id") == request.model_id or d.get("wflow_id") == request.model_id
            ]

        if request.group:
            interaction_data = [d for d in interaction_data if d.get("group") == request.group]

        if interaction_data:
            # Extract feature pairs and values from pre-computed data
            feature_pairs = []
            values_dict = {}

            for row in interaction_data[:request.max_samples * 100]:
                f1 = row.get("feature1")
                f2 = row.get("feature2")
                val = row.get("interaction_value", 0)

                if f1 and f2:
                    pair = (f1, f2)
                    if pair not in feature_pairs:
                        feature_pairs.append(pair)
                    if pair not in values_dict:
                        values_dict[pair] = []
                    values_dict[pair].append(float(val))

            if feature_pairs:
                # Average interaction values across observations
                values = [[np.mean(values_dict[pair])] for pair in feature_pairs]

                main_feature = interaction_data[0].get("main_feature", feature_pairs[0][0] if feature_pairs else "")
                model_id = interaction_data[0].get("model_id") or interaction_data[0].get("wflow_id", "unknown")

                return InteractionData(
                    feature_pairs=feature_pairs,
                    values=values,
                    main_feature=main_feature,
                    model_id=model_id,
                )

    # Fallback: compute interactions from existing SHAP values. A 404 from
    # _extract_shap_data already says why there are none; pass it through.
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.max_samples,
        job_id=request.workflow_id,
    )
    return _compute_interactions_from_shap(shap_info)


@router.post("/shap/temporal", response_model=TemporalShapData)
async def get_shap_temporal(request: ShapRequest) -> TemporalShapData:
    """
    Get temporal SHAP values for time series models.

    Shows how feature importance changes over time.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=request.max_samples,
        job_id=request.workflow_id,
    )

    # Get outputs for timestamps and actuals
    outputs = results.get("outputs", [])
    if request.model_id:
        outputs = [
            o for o in outputs
            if o.get("model_id") == request.model_id or o.get("wflow_id") == request.model_id
        ]
    if request.group:
        outputs = [o for o in outputs if o.get("group") == request.group]

    # Build temporal data
    features = shap_info["features"]
    obs_shap = shap_info["obs_shap"]
    predictions = shap_info["predictions"]
    dates = shap_info.get("dates") or {}

    obs_ids = sorted(obs_shap.keys())
    timestamps = []
    actuals = []
    if obs_ids and all(obs_id in dates for obs_id in obs_ids):
        # The explained rows carry their own date (a random test sample, not
        # the first rows of the outputs): order and label them by it.
        obs_ids = sorted(obs_ids, key=lambda obs_id: (str(dates[obs_id]), obs_id))
        timestamps = [str(dates[obs_id]) for obs_id in obs_ids]
    else:
        # Extract timestamps from outputs if available
        for i, obs_id in enumerate(obs_ids):
            if i < len(outputs):
                # Try to get timestamp from various possible fields
                row = outputs[i]
                ts = row.get("date") or row.get("datetime") or row.get("time") or str(i)
                timestamps.append(str(ts))

                # Get actual values if available
                actual = row.get("actual") or row.get("y") or row.get(".outcome")
                if actual is not None:
                    actuals.append(float(actual))
            else:
                timestamps.append(str(obs_id))

    # Build SHAP values matrix over time
    values = []
    preds = []
    for obs_id in obs_ids:
        obs_values = [float(obs_shap[obs_id].get(f, 0)) for f in features]
        values.append(obs_values)
        preds.append(float(predictions.get(obs_id, 0)))

    return TemporalShapData(
        timestamps=timestamps[:len(values)],
        features=features,
        values=values,
        predictions=preds,
        actuals=actuals if actuals else None,
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )


@router.post("/shap/dependence", response_model=DependencePlotData)
async def get_shap_dependence(request: DependenceRequest) -> DependencePlotData:
    """
    Get SHAP dependence plot data.

    Shows the relationship between feature values and SHAP values,
    optionally colored by interaction with another feature.
    """
    results = _load_results(request.workflow_id)
    shap_info = _extract_shap_data(
        results,
        model_id=request.model_id,
        group=request.group,
        max_samples=1000,  # Get more samples for dependence plots
        job_id=request.workflow_id,
    )

    feature = request.feature
    if feature not in shap_info["features"]:
        raise HTTPException(
            status_code=404,
            detail=f"Feature '{feature}' not found in SHAP data. "
                   f"Available features: {shap_info['features']}"
        )

    # Extract feature values and SHAP values
    feature_values = []
    shap_values = []
    interaction_values = []

    obs_shap = shap_info["obs_shap"]
    feature_vals = shap_info["feature_vals"]

    for obs_id in sorted(obs_shap.keys()):
        feat_val = feature_vals[obs_id].get(feature)
        shap_val = obs_shap[obs_id].get(feature, 0)

        if feat_val is not None:
            feature_values.append(float(feat_val))
            shap_values.append(float(shap_val))

            # Get interaction feature values if specified
            if request.interaction_feature:
                int_val = feature_vals[obs_id].get(request.interaction_feature)
                interaction_values.append(float(int_val) if int_val is not None else 0.0)

    return DependencePlotData(
        feature=feature,
        feature_values=feature_values,
        shap_values=shap_values,
        interaction_feature=request.interaction_feature,
        interaction_values=interaction_values if interaction_values else None,
        model_id=shap_info["model_id"],
        **_pooled_fields(shap_info),
    )
