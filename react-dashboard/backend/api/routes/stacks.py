"""
Model stacking routes for ensemble creation and prediction.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import numpy as np
import pandas as pd
import uuid
import json
import logging
import threading

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory

router = APIRouter()
logger = logging.getLogger(__name__)

# In-memory storage for stack results (use Redis/database in production)
_stacks: Dict[str, Dict[str, Any]] = {}
# The stack routes run in the thread pool (plain def), so two requests can
# touch ``_stacks`` at once. Adding, removing, looking up or listing stacks
# holds ``_stacks_lock``; fitting one stack holds that stack's own lock (from
# ``_fit_locks``) so a second fit of the same stack waits and then reports it
# already fitted instead of fitting it twice.
_stacks_lock = threading.Lock()
_fit_locks: Dict[str, threading.Lock] = {}


def _get_stack(stack_id: str) -> Optional[Dict[str, Any]]:
    with _stacks_lock:
        return _stacks.get(stack_id)


def _fit_lock(stack_id: str) -> threading.Lock:
    with _stacks_lock:
        return _fit_locks.setdefault(stack_id, threading.Lock())


class StackConfig(BaseModel):
    """Configuration for stacking ensemble."""

    blend_type: str = "elastic_net"  # elastic_net, lasso, ridge
    penalty: float = 0.01
    mixture: Optional[float] = 0.5  # For elastic_net
    non_negative: bool = False
    # Optional parsnip meta-learner (see META_LEARNERS); elastic_net keeps the
    # penalised linear blend.
    meta_learner: Optional[str] = None


class CandidateConfig(BaseModel):
    """Configuration for adding candidates to stack."""

    results_id: str
    name: Optional[str] = None


class StackCreateRequest(BaseModel):
    """Request to create a new stacking ensemble."""

    candidates: List[CandidateConfig]
    config: StackConfig


class StackFitRequest(BaseModel):
    """Request to fit a stacking ensemble."""

    stack_id: str


class StackPredictRequest(BaseModel):
    """Request to make predictions with fitted stack."""

    stack_id: str
    data_file_id: str


class ModelWeight(BaseModel):
    """Weight for a single model in the ensemble."""

    model_name: str
    weight: float
    rank: int


class StackWeightsResponse(BaseModel):
    """Response containing model weights."""

    stack_id: str
    weights: List[ModelWeight]
    total_models: int
    non_zero_models: int
    status: str = "ok"
    message: Optional[str] = None


class StackResult(BaseModel):
    """Result from stack operation."""

    stack_id: str
    status: str
    message: Optional[str] = None
    n_candidates: Optional[int] = None
    blend_metric: Optional[float] = None


class StackPredictionsResponse(BaseModel):
    """Response containing stack predictions."""

    stack_id: str
    predictions: List[Dict[str, Any]]
    metrics: Optional[Dict[str, float]] = None


@router.post("/create", response_model=StackResult)
def create_stack(request: StackCreateRequest) -> StackResult:
    """
    Create a stacking ensemble from workflow results.

    Parameters
    ----------
    request : StackCreateRequest
        Configuration for stack creation including:
        - candidates: List of result IDs to include as base models
        - config: Stacking configuration (penalty, non_negative, etc.)

    Returns
    -------
    StackResult
        Stack ID and creation status

    Examples
    --------
    Create stack from two workflow results:
    ```json
    {
      "candidates": [
        {"results_id": "job-123", "name": "linear_models"},
        {"results_id": "job-456", "name": "tree_models"}
      ],
      "config": {
        "blend_type": "elastic_net",
        "penalty": 0.01,
        "mixture": 0.5,
        "non_negative": true
      }
    }
    ```
    """
    try:
        stack_id = str(uuid.uuid4())

        # Validate that all candidate results exist.  If any results file is
        # missing, the workflow was run without stacking — return a graceful
        # not_available response rather than a hard 404 error.
        missing_candidates = []
        for candidate in request.candidates:
            # Validate the id before path construction to prevent traversal.
            validate_safe_id(candidate.results_id, "results_id")
            results_path = settings.RESULTS_DIR / f"{candidate.results_id}.json"
            validate_path_within_directory(results_path, settings.RESULTS_DIR)
            if not results_path.exists():
                missing_candidates.append(candidate.results_id)

        if missing_candidates:
            logger.info(
                f"Stacking not available: results files not found for {missing_candidates}. "
                "This is expected for workflow runs that did not enable stacking."
            )
            return StackResult(
                stack_id=stack_id,
                status="not_available",
                message=(
                    "Stacking was not enabled for this workflow run. "
                    "Enable stacking in the workflow configuration to compare stacked ensembles."
                ),
                n_candidates=0,
            )

        # Create stack container
        with _stacks_lock:
            _stacks[stack_id] = {
                "stack_id": stack_id,
                "status": "created",
                "candidates": [c.model_dump() for c in request.candidates],
                "config": request.config.model_dump(),
                "fitted": False,
                "meta_learner": None,
                "weights": None,
            }

        logger.info(f"Created stack {stack_id} with {len(request.candidates)} candidates")

        return StackResult(
            stack_id=stack_id,
            status="created",
            message="Stack created successfully",
            n_candidates=len(request.candidates),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create stack: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create stack: {str(e)}")


@router.post("/fit", response_model=StackResult)
def fit_stack(request: StackFitRequest) -> StackResult:
    """
    Fit the stacking ensemble meta-learner.

    Uses cross-validated predictions from base models to train the
    meta-learner with elastic net regularization.

    Parameters
    ----------
    request : StackFitRequest
        Stack ID to fit

    Returns
    -------
    StackResult
        Fitting status and blend performance metric

    Examples
    --------
    ```json
    {
      "stack_id": "550e8400-e29b-41d4-a716-446655440000"
    }
    ```
    """
    try:
        stack = _get_stack(request.stack_id)
        if stack is None:
            raise HTTPException(status_code=404, detail=f"Stack not found: {request.stack_id}")

        with _fit_lock(request.stack_id):
            if stack["fitted"]:
                return StackResult(
                    stack_id=request.stack_id,
                    status="already_fitted",
                    message="Stack is already fitted",
                )

            # Import stacking functionality
            try:
                from py_stacks.stacks import stacks
            except ImportError:
                raise HTTPException(
                    status_code=501,
                    detail="py_stacks package not available. Install with: pip install py-tidymodels[stacks]",
                )

            # Load candidate predictions from results
            all_predictions = []
            for candidate in stack["candidates"]:
                # Defense-in-depth: re-validate the id before re-opening the file.
                validate_safe_id(candidate["results_id"], "results_id")
                results_path = settings.RESULTS_DIR / f"{candidate['results_id']}.json"
                validate_path_within_directory(results_path, settings.RESULTS_DIR)
                with open(results_path, "r") as f:
                    results = json.load(f)

                # Extract outputs with predictions
                outputs = pd.DataFrame(results.get("outputs", []))
                if not outputs.empty and ".pred" in outputs.columns:
                    outputs["candidate_name"] = candidate.get("name", candidate["results_id"])
                    all_predictions.append(outputs)

            if not all_predictions:
                raise HTTPException(
                    status_code=400, detail="No predictions found in candidate results"
                )

            # Create and fit stack
            stack_obj = stacks()

            # Add candidates (simplified - actual implementation depends on py_stacks API)
            for preds in all_predictions:
                stack_obj = stack_obj.add_candidates(preds)

            # Blend predictions with configured meta-learner
            config = stack["config"]
            meta_name = config.get("meta_learner")
            if meta_name and meta_name != "elastic_net":
                stack_obj = stack_obj.blend_predictions(meta_learner=_meta_learner_spec(meta_name))
            else:
                stack_obj = stack_obj.blend_predictions(
                    penalty=config["penalty"],
                    mixture=config.get("mixture", 0.5),
                    non_negative=config.get("non_negative", False),
                )

            # Extract model weights (non-linear meta-learners have none)
            try:
                weights = stack_obj.get_model_weights()
            except ValueError:
                weights = []

            # Update stack storage. ``fitted`` is set last: predict and weights
            # read the stack from other threads once it is True.
            stack["weights"] = (
                weights.to_dict(orient="records") if isinstance(weights, pd.DataFrame) else weights
            )
            stack["blended_stack"] = stack_obj  # Store BlendedStack for predict()
            stack["status"] = "fitted"
            stack["fitted"] = True

            # Calculate blend metric (if available)
            blend_metric = None
            if hasattr(stack_obj, "blend_metrics"):
                metrics = stack_obj.blend_metrics()
                blend_metric = metrics.get("rmse") if isinstance(metrics, dict) else None

            logger.info(f"Fitted stack {request.stack_id}")

            return StackResult(
                stack_id=request.stack_id,
                status="fitted",
                message="Stack fitted successfully",
                n_candidates=len(all_predictions),
                blend_metric=blend_metric,
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to fit stack: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fit stack: {str(e)}")


@router.post("/predict", response_model=StackPredictionsResponse)
def predict_stack(request: StackPredictRequest) -> StackPredictionsResponse:
    """
    Make predictions with fitted stacking ensemble.

    Parameters
    ----------
    request : StackPredictRequest
        Stack ID and data file ID for prediction

    Returns
    -------
    StackPredictionsResponse
        Predictions and metrics

    Examples
    --------
    ```json
    {
      "stack_id": "550e8400-e29b-41d4-a716-446655440000",
      "data_file_id": "test-data-789"
    }
    ```
    """
    try:
        stack = _get_stack(request.stack_id)
        if stack is None:
            raise HTTPException(status_code=404, detail=f"Stack not found: {request.stack_id}")

        if not stack["fitted"]:
            raise HTTPException(
                status_code=400, detail="Stack must be fitted before making predictions"
            )

        blended_stack = stack.get("blended_stack")
        if blended_stack is None:
            raise HTTPException(
                status_code=400,
                detail="Stack was fitted but BlendedStack object is missing. Re-fit the stack.",
            )

        # FB-5: honour the requested data_file_id. The only honest way to make
        # predictions on new data is to run each base model's fitted estimator on
        # that data and blend with the meta-learner — which BlendedStack.predict()
        # does, but ONLY when member_models is populated. If member_models is
        # empty we cannot evaluate the base models on the requested data, so we
        # MUST NOT silently fall back to the stored CV/training meta-features
        # (that would ignore data_file_id and return training-data predictions
        # mislabelled as predictions on the requested file). Match the py_stacks
        # library guard, which explicitly raises in this case.
        if not blended_stack.member_models:
            raise HTTPException(
                status_code=422,
                detail=(
                    "This stack was blended without fitted base models, so it cannot "
                    "make predictions on new data. Returning predictions on the stored "
                    "training meta-features would ignore the requested data_file_id and "
                    "misrepresent training-set predictions as out-of-sample. Re-create the "
                    "stack with fitted base models (pass fitted_models to add_candidates) "
                    "to enable prediction on new data."
                ),
            )

        # Load the requested data and run the genuine blended prediction path.
        from api.routes.data import _get_data

        data = _get_data(request.data_file_id)
        pred_df = blended_stack.predict(data)
        predictions = [
            {"row": i, ".pred": float(v), ".pred_lower": None, ".pred_upper": None}
            for i, v in enumerate(pred_df[".pred"])
        ]
        return StackPredictionsResponse(
            stack_id=request.stack_id,
            predictions=predictions,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to predict with stack: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to predict: {str(e)}")


@router.get("/weights/{stack_id}", response_model=StackWeightsResponse)
def get_stack_weights(stack_id: str) -> StackWeightsResponse:
    """
    Get model weights in the ensemble.

    Returns the contribution of each base model to the final
    ensemble prediction.

    Parameters
    ----------
    stack_id : str
        Stack identifier

    Returns
    -------
    StackWeightsResponse
        Model weights sorted by contribution

    Examples
    --------
    GET /stacks/weights/550e8400-e29b-41d4-a716-446655440000
    """
    try:
        stack = _get_stack(stack_id)
        if stack is None:
            # Return graceful not_available instead of 404 — stacking was not
            # enabled for this workflow run.
            return StackWeightsResponse(
                stack_id=stack_id,
                weights=[],
                total_models=0,
                non_zero_models=0,
                status="not_available",
                message=(
                    "Stacking was not enabled for this workflow run. "
                    "Enable stacking in the workflow configuration to compare stacked ensembles."
                ),
            )

        if not stack["fitted"]:
            # Stack exists but has not been fitted yet — return informational state.
            return StackWeightsResponse(
                stack_id=stack_id,
                weights=[],
                total_models=0,
                non_zero_models=0,
                status="not_fitted",
                message=(
                    "The stack ensemble has been created but not yet fitted. "
                    "Click 'Create Stack' to blend predictions and retrieve model weights."
                ),
            )

        weights_data = stack.get("weights", [])

        # Convert to ModelWeight objects
        weights = []
        if isinstance(weights_data, list):
            for i, w in enumerate(weights_data):
                if isinstance(w, dict):
                    weights.append(
                        ModelWeight(
                            model_name=w.get("model_name", f"model_{i}"),
                            weight=float(w.get("weight", 0.0)),
                            rank=i + 1,
                        )
                    )
        elif isinstance(weights_data, dict):
            for i, (name, weight) in enumerate(weights_data.items()):
                weights.append(
                    ModelWeight(
                        model_name=name,
                        weight=float(weight),
                        rank=i + 1,
                    )
                )

        # Sort by absolute weight descending
        weights.sort(key=lambda x: abs(x.weight), reverse=True)

        # Recompute ranks after sorting
        for i, w in enumerate(weights):
            w.rank = i + 1

        non_zero_count = sum(1 for w in weights if abs(w.weight) > 1e-6)

        logger.debug(f"Retrieved weights for stack {stack_id}")

        return StackWeightsResponse(
            stack_id=stack_id,
            weights=weights,
            total_models=len(weights),
            non_zero_models=non_zero_count,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get stack weights: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get weights: {str(e)}")


@router.get("/list")
def list_stacks() -> List[Dict[str, Any]]:
    """
    List all created stacking ensembles.

    Returns
    -------
    list
        List of stack metadata
    """
    try:
        stacks_list = []
        with _stacks_lock:
            stored = list(_stacks.items())
        for stack_id, stack_data in stored:
            stacks_list.append(
                {
                    "stack_id": stack_id,
                    "status": stack_data["status"],
                    "fitted": stack_data["fitted"],
                    "n_candidates": len(stack_data["candidates"]),
                }
            )

        return stacks_list

    except Exception as e:
        logger.error(f"Failed to list stacks: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list stacks: {str(e)}")


@router.delete("/delete/{stack_id}")
def delete_stack(stack_id: str) -> dict:
    """
    Delete a stacking ensemble.

    Parameters
    ----------
    stack_id : str
        Stack identifier to delete

    Returns
    -------
    dict
        Deletion confirmation
    """
    try:
        with _stacks_lock:
            removed = _stacks.pop(stack_id, None)
            _fit_locks.pop(stack_id, None)
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Stack not found: {stack_id}")

        logger.info(f"Deleted stack {stack_id}")
        return {"status": "deleted", "stack_id": stack_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete stack: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete stack: {str(e)}")


# ============================================================================
# Ensembles built from the fitted workflows of one job
# ============================================================================

META_LEARNERS = ("elastic_net", "linear_reg", "rand_forest", "boost_tree", "decision_tree")


class EnsembleRequest(BaseModel):
    """Combine several stored fits of one job into an ensemble.

    ``kind``:

    - ``simple``: :class:`py_stacks.SimpleEnsemble` (``type`` mean/median,
      optional ``weights``), with split-conformal prediction intervals
      calibrated on out-of-fold ensemble residuals of the training rows
      (members refit over ``v`` folds; expanding-window folds when any
      member is a time-series model).
    - ``stack``: :meth:`py_stacks.stacks.blend_predictions` on out-of-fold
      member predictions (v-fold refits of each member on the training rows;
      expanding-window refits in time order when any member is a time-series
      model, so no fold predicts rows that precede its training rows), with
      the elastic-net default or a parsnip ``meta_learner``.
    - ``nested``: :class:`py_stacks.NestedEnsemble` over per-group
      ``NestedWorkflowFit`` members (``nested_type`` average/weighted).
    """

    workflow_id: str
    model_ids: List[str]
    kind: str = "simple"
    type: str = "mean"
    weights: Optional[Dict[str, float]] = None
    alpha: float = 0.05
    meta_learner: str = "elastic_net"
    penalty: float = 0.01
    mixture: float = 1.0
    non_negative: bool = True
    v: int = 5
    nested_type: str = "average"
    metric: str = "rmse"


def _score(truth: np.ndarray, pred: np.ndarray) -> Dict[str, Optional[float]]:
    mask = np.isfinite(truth) & np.isfinite(pred)
    t, p = truth[mask], pred[mask]
    if len(t) == 0:
        return {"rmse": None, "mae": None, "r_squared": None, "n": 0}
    resid = t - p
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "mae": float(np.mean(np.abs(resid))),
        "r_squared": (1.0 - float(np.sum(resid**2)) / ss_tot) if ss_tot > 0 else None,
        "n": int(len(t)),
    }


def _clean(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _frame_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    return [{str(k): _clean(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def _load_job_test_data(job_id: str) -> Optional[pd.DataFrame]:
    path = settings.RESULTS_DIR / f"{job_id}_testdata.parquet"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    if path.exists():
        return pd.read_parquet(path)
    return None


def _meta_learner_spec(name: str):
    from py_parsnip import boost_tree, decision_tree, linear_reg, rand_forest

    if name == "linear_reg":
        return linear_reg()
    if name == "rand_forest":
        return rand_forest(trees=200).set_mode("regression")
    if name == "boost_tree":
        return boost_tree(trees=100).set_engine("xgboost").set_mode("regression")
    if name == "decision_tree":
        return decision_tree(tree_depth=4).set_mode("regression")
    raise HTTPException(
        status_code=400, detail=f"Unknown meta_learner '{name}'. Use one of {META_LEARNERS}."
    )


def _time_ordered_rows(train: pd.DataFrame) -> pd.DataFrame:
    """The training rows in time order, on a fresh ``0..n-1`` index.

    The rows are sorted by the frame's datetime column when it has exactly one
    and it is out of order (a stable sort, so equal dates keep their stored
    order); otherwise the stored order is kept, which is chronological for the
    time-split training frames the dashboard saves.
    """
    date_col = _datetime_column(train)
    if date_col is not None and not train[date_col].is_monotonic_increasing:
        train = train.sort_values(date_col, kind="stable")
    return train.reset_index(drop=True)


def _member_oof_expanding(
    name: str, wf_fit: Any, train: pd.DataFrame, outcome: str, v: int
) -> pd.DataFrame:
    """Out-of-fold member predictions over an expanding window of time.

    ``train`` is in time order (see :func:`_time_ordered_rows`) and is cut into
    ``v + 1`` consecutive blocks. The member's workflow is refit on blocks
    ``0..k-1`` and predicts block ``k``, so every prediction is for rows that
    follow the rows its refit saw. The first block is only ever training, so
    the result covers blocks ``1..v``, the same rows for every member.
    """
    workflow_spec = getattr(wf_fit, "workflow", None)
    if workflow_spec is None:
        raise HTTPException(
            status_code=422, detail=f"Member '{name}' has no workflow spec to refit per fold."
        )
    parts = []
    for k, (analysis_idx, assessment_idx) in enumerate(_calibration_splits(len(train), v, True)):
        analysis = train.iloc[analysis_idx].reset_index(drop=True)
        assessment = train.iloc[assessment_idx].reset_index(drop=True)
        try:
            pred = workflow_spec.fit(analysis).predict(assessment)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Member '{name}' could not be refit on the first {len(analysis)} training "
                    f"rows to predict the next {len(assessment)}: {exc}"
                ),
            ) from exc
        parts.append(
            pd.DataFrame(
                {
                    ".pred": pred[".pred"].to_numpy(dtype=float),
                    ".fold": k,
                    "actual": pd.to_numeric(assessment[outcome], errors="coerce").to_numpy(
                        dtype=float
                    ),
                }
            )
        )
    return pd.concat(parts).reset_index(drop=True)


def _member_oof(wf_fit: Any, train: pd.DataFrame, outcome: str, v: int) -> pd.DataFrame:
    """Out-of-fold member predictions: refit the member's workflow per fold."""
    from py_rsample import vfold_cv

    workflow_spec = getattr(wf_fit, "workflow", None)
    if workflow_spec is None:
        raise HTTPException(
            status_code=422, detail="A member has no workflow spec to refit per fold."
        )
    folds = vfold_cv(train, v=v, seed=42)
    parts = []
    for k, split in enumerate(folds.splits):
        analysis, assessment = split.analysis(), split.assessment()
        pred = workflow_spec.fit(analysis).predict(assessment)
        parts.append(
            pd.DataFrame(
                {
                    ".pred": pred[".pred"].to_numpy(dtype=float),
                    ".fold": k,
                    "_row": assessment.index.to_numpy(),
                    "actual": assessment[outcome].to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(parts).sort_values("_row").drop(columns="_row").reset_index(drop=True)


def _calibration_splits(n: int, v: int, time_ordered: bool) -> List[tuple]:
    """Index pairs ``(analysis, assessment)`` for out-of-fold calibration.

    v-fold (seeded shuffle) for cross-sectional members; for time-series
    members an expanding window over the rows in their stored order (the
    training frame is chronological), so every assessment block lies after
    the rows its refit saw.
    """
    if v < 2:
        raise HTTPException(
            status_code=400, detail="v must be at least 2 for out-of-fold calibration."
        )
    # Expanding windows split the rows into v + 1 chronological blocks (the first
    # is only ever training), so every block needs a row; v-fold needs v <= n.
    max_v = n - 1 if time_ordered else n
    if v > max_v:
        scheme = "expanding-window (v + 1 blocks)" if time_ordered else "v-fold"
        raise HTTPException(
            status_code=400,
            detail=(
                f"v={v} is too large for out-of-fold calibration on {n} training rows: "
                f"{scheme} calibration needs v <= {max_v}."
            ),
        )
    if time_ordered:
        blocks = np.array_split(np.arange(n), v + 1)
        return [
            (np.concatenate(blocks[:k]), blocks[k]) for k in range(1, len(blocks)) if len(blocks[k])
        ]
    from py_rsample import vfold_cv

    frame = pd.DataFrame({"_row": np.arange(n)})
    folds = vfold_cv(frame, v=v, seed=42)
    return [
        (split.analysis()["_row"].to_numpy(), split.assessment()["_row"].to_numpy())
        for split in folds.splits
    ]


def _oof_ensemble_residuals(
    members: Dict[str, Any],
    train: pd.DataFrame,
    outcome: str,
    *,
    v: int,
    weights: Optional[Dict[str, float]],
    type: str,
    time_ordered: bool,
) -> np.ndarray:
    """Out-of-fold residuals of the ensemble on the training rows.

    Each member's workflow is refit on the analysis rows of every fold, the
    fold refits are combined with :class:`py_stacks.SimpleEnsemble` (same
    ``weights``/``type``), and the ensemble is scored on the rows none of the
    refits saw. Residuals from the full fits' own training rows would be
    in-sample and give optimistic intervals (a flexible member such as a
    random forest nearly interpolates its training data).
    """
    from py_stacks import SimpleEnsemble

    data = train.reset_index(drop=True)
    residuals = []
    for analysis_idx, assessment_idx in _calibration_splits(len(data), v, time_ordered):
        analysis = data.iloc[analysis_idx].reset_index(drop=True)
        assessment = data.iloc[assessment_idx].reset_index(drop=True)
        fold_members = {}
        for name, fit in members.items():
            workflow_spec = getattr(fit, "workflow", None)
            if workflow_spec is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"Member '{name}' has no workflow spec to refit for out-of-fold calibration.",
                )
            fold_members[name] = workflow_spec.fit(analysis)
        pred = SimpleEnsemble(models=fold_members, weights=weights, type=type).predict(assessment)
        actual = pd.to_numeric(assessment[outcome], errors="coerce").to_numpy(dtype=float)
        residuals.append(actual - pred[".pred"].to_numpy(dtype=float))
    return np.concatenate(residuals)


def _conformal_half_width(residuals: np.ndarray, alpha: float, warnings_out: List[str]) -> float:
    """Split-conformal half-width: the ``ceil((n + 1)(1 - alpha))``-th smallest |residual|.

    Same rule as ``SimpleEnsemble.predict(type="pred_int")``. When that rank
    exceeds ``n`` the largest residual is used and a warning is reported.
    """
    abs_r = np.abs(np.asarray(residuals, dtype=float))
    abs_r = np.sort(abs_r[np.isfinite(abs_r)])
    n = len(abs_r)
    if n == 0:
        raise HTTPException(
            status_code=422, detail="No finite out-of-fold residuals for intervals."
        )
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        warnings_out.append(
            f"alpha={alpha} needs more than {n} calibration residuals for a finite split-conformal "
            "interval; the largest residual is used, so the coverage guarantee does not hold."
        )
        k = n
    return float(abs_r[k - 1])


@router.post("/ensemble")
def build_ensemble(request: EnsembleRequest) -> Dict[str, Any]:
    """Build and score an ensemble of stored fits (see :class:`EnsembleRequest`)."""
    from api.routes.whatif import (
        _get_outcome_column,
        _get_training_data,
        _is_time_series_model,
        _load_fitted_workflows,
    )

    validate_safe_id(request.workflow_id, "workflow_id")
    if len(request.model_ids) < 2:
        raise HTTPException(status_code=400, detail="Select at least two models to ensemble.")
    if request.kind not in ("simple", "stack", "nested"):
        raise HTTPException(status_code=400, detail="kind must be 'simple', 'stack' or 'nested'.")
    test = _load_job_test_data(request.workflow_id)

    if request.kind == "nested":
        return _build_nested_ensemble(request, test)

    fitted = _load_fitted_workflows(request.workflow_id)
    missing = [m for m in request.model_ids if m not in fitted]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Models not found: {missing}. Available: {list(fitted)}",
        )
    # A nested run fits each member once per group and also keeps the first
    # group's fit under the member's own name; blending that one fit over every
    # group's rows would score every group with one group's model.
    per_group = [
        m for m in request.model_ids if any(str(key).startswith(f"{m}__") for key in fitted)
    ]
    if per_group:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{', '.join(per_group)} {'was' if len(per_group) == 1 else 'were'} fitted "
                "once per group, so there is no single model to "
                f"{'average' if request.kind == 'simple' else 'stack'}. Use kind "
                "'nested' (Nested (per group)) to combine each group's own fits."
            ),
        )
    members = {m: fitted[m] for m in request.model_ids}
    first = members[request.model_ids[0]]
    outcome = _get_outcome_column(first)
    train = _get_training_data(first)
    if train is None:
        raise HTTPException(status_code=422, detail="The fits carry no training rows.")
    eval_data, eval_split = (test, "test") if test is not None and len(test) else (train, "train")
    if outcome not in eval_data.columns:
        raise HTTPException(
            status_code=422, detail=f"Outcome '{outcome}' missing from {eval_split} rows."
        )
    truth = pd.to_numeric(eval_data[outcome], errors="coerce").to_numpy(dtype=float)

    member_metrics = []
    for name, fit in members.items():
        try:
            pred = fit.predict(eval_data)[".pred"].to_numpy(dtype=float)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=422, detail=f"Member '{name}' cannot predict: {exc}"
            ) from exc
        member_metrics.append({"model": name, **_score(truth, pred)})

    response: Dict[str, Any] = {
        "kind": request.kind,
        "eval_split": eval_split,
        "outcome": outcome,
        "member_metrics": member_metrics,
        "warnings": [],
    }
    try:
        if request.kind == "simple":
            from py_stacks import SimpleEnsemble

            if request.type not in ("mean", "median"):
                raise HTTPException(status_code=400, detail="type must be 'mean' or 'median'.")
            if not 0.0 < request.alpha < 1.0:
                raise HTTPException(status_code=400, detail="alpha must be in (0, 1).")
            ensemble = SimpleEnsemble(models=members, weights=request.weights, type=request.type)
            point = ensemble.predict(eval_data)[".pred"].to_numpy(dtype=float)
            # Intervals are calibrated on OUT-OF-FOLD ensemble residuals of the
            # training rows (members refit per fold), not on the full fits' own
            # training residuals, which are in-sample and under-cover. The
            # evaluation rows stay untouched by calibration.
            time_ordered = any(_is_time_series_model(fit) for fit in members.values())
            calib = _oof_ensemble_residuals(
                members,
                train,
                outcome,
                v=request.v,
                weights=request.weights,
                type=request.type,
                time_ordered=time_ordered,
            )
            half_width = _conformal_half_width(calib, request.alpha, response["warnings"])
            lower = point - half_width
            upper = point + half_width
            inside = (truth >= lower) & (truth <= upper)
            response["weights"] = _frame_records(ensemble.get_model_weights())
            response["interval"] = {
                "alpha": request.alpha,
                "coverage": float(np.mean(inside[np.isfinite(truth)])),
                "mean_width": float(np.nanmean(upper - lower)),
                "calibration": "out_of_fold_expanding" if time_ordered else "out_of_fold_vfold",
                "n_calibration": int(np.isfinite(calib).sum()),
            }
            response["predictions"] = [
                {
                    "actual": _clean(t),
                    ".pred": _clean(p),
                    ".pred_lower": _clean(lo),
                    ".pred_upper": _clean(hi),
                }
                for t, p, lo, hi in zip(truth, point, lower, upper)
            ]
        else:
            from py_stacks import stacks as make_stack

            # Shuffled v-fold refits would train a time-series member on rows
            # that follow the ones it predicts, so a run with such a member
            # gets its out-of-fold predictions from an expanding window of
            # time instead (as the simple ensemble's interval calibration does).
            time_ordered = any(_is_time_series_model(fit) for fit in members.values())
            ordered_train = _time_ordered_rows(train) if time_ordered else train
            stack = make_stack()
            n_oof = 0
            for name, fit in members.items():
                if time_ordered:
                    oof = _member_oof_expanding(name, fit, ordered_train, outcome, request.v)
                else:
                    oof = _member_oof(fit, train, outcome, request.v)
                n_oof = int(len(oof))
                stack = stack.add_candidates(oof, name=name, fitted_models={name: fit})
            response["out_of_fold"] = {
                "scheme": "expanding_window" if time_ordered else "vfold",
                "v": request.v,
                "n_rows": n_oof,
                "n_train": int(len(train)),
            }
            if request.meta_learner == "elastic_net":
                blended = stack.blend_predictions(
                    penalty=request.penalty,
                    mixture=request.mixture,
                    non_negative=request.non_negative,
                )
            else:
                blended = stack.blend_predictions(
                    meta_learner=_meta_learner_spec(request.meta_learner)
                )
            point = blended.predict(eval_data)[".pred"].to_numpy(dtype=float)
            try:
                response["weights"] = _frame_records(blended.get_model_weights())
            except ValueError as exc:
                response["weights"] = []
                response["warnings"].append(str(exc))
            response["meta_learner"] = request.meta_learner
            response["predictions"] = [
                {"actual": _clean(t), ".pred": _clean(p)} for t, p in zip(truth, point)
            ]
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response["ensemble_metrics"] = _score(truth, point)
    return response


FIT_MODES = ("nested", "global", "standard")


def _run_fit_mode(job_id: str) -> Optional[str]:
    """How a job's workflows were fitted: ``nested``, ``global``, ``standard``.

    Read from the result's metadata; for results saved before the metadata
    recorded it, a saved per-group fit file means ``nested``, else the job's
    stored request decides. ``None`` when nothing records it.
    """
    from api.routes.results import _load_results

    try:
        mode = (_load_results(job_id).get("metadata") or {}).get("fit_mode")
    except HTTPException:
        mode = None
    if mode in FIT_MODES:
        return mode
    nested_path = settings.RESULTS_DIR / f"{job_id}_nested.pkl"
    validate_path_within_directory(nested_path, settings.RESULTS_DIR)
    if nested_path.exists():
        return "nested"
    from api.routes.workflow import _jobs

    request = (_jobs.get(job_id) or {}).get("workflow") or {}
    workflow_set = request.get("workflow_set") or {}
    group = (request.get("column_roles") or {}).get("group") or workflow_set.get("group_column")
    requested = workflow_set.get("fit_mode")
    if requested in ("nested", "global"):
        return requested if group else "standard"
    if requested == "standard":
        return "standard"
    if requested == "auto":
        return "nested" if group else "standard"
    return None


@router.get("/ensemble/run-mode/{workflow_id}")
def ensemble_run_mode(workflow_id: str) -> Dict[str, Any]:
    """How the job was fitted and whether its per-group fits were saved.

    ``fit_mode`` is ``nested`` (one model per group), ``global`` (one model
    pooled across groups), ``standard`` (one series) or ``None`` when the job
    does not record it. ``per_group_fits`` says whether ``kind='nested'``
    ensembles can be built for it.
    """
    validate_safe_id(workflow_id, "workflow_id")
    nested_path = settings.RESULTS_DIR / f"{workflow_id}_nested.pkl"
    validate_path_within_directory(nested_path, settings.RESULTS_DIR)
    return {"fit_mode": _run_fit_mode(workflow_id), "per_group_fits": nested_path.exists()}


def _datetime_column(frame: pd.DataFrame) -> Optional[str]:
    """The frame's only datetime column, or ``None`` when there is not exactly one."""
    columns = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    return columns[0] if len(columns) == 1 else None


def _split_ranking_rows(
    test: pd.DataFrame, group_col: str
) -> "tuple[pd.DataFrame, pd.DataFrame, List[Any]]":
    """Split every group's test rows into ranking rows and scored rows.

    Each group's rows, in time order (its datetime column, else row order),
    give their earlier half to ranking the members and their later half to
    scoring. A group with fewer than two rows cannot be split: its rows serve
    both purposes and the group is returned in the third element.
    """
    date_col = _datetime_column(test)
    ranking, scored, unsplit = [], [], []
    for group, rows in test.groupby(group_col, sort=False):
        if date_col is not None:
            rows = rows.sort_values(date_col, kind="stable")
        if len(rows) < 2:
            ranking.append(rows)
            scored.append(rows)
            unsplit.append(group)
            continue
        half = len(rows) // 2
        ranking.append(rows.iloc[:half])
        scored.append(rows.iloc[half:])
    return pd.concat(ranking), pd.concat(scored), unsplit


def _build_nested_ensemble(
    request: EnsembleRequest, test: Optional[pd.DataFrame]
) -> Dict[str, Any]:
    """Per-group NestedEnsemble scored on rows that did not choose its weights.

    ``nested_type='weighted'`` ranks the members within each group, so it
    ranks on the earlier half of each group's test rows and reports accuracy
    on the later half. ``average`` weights do not look at any rows, so it is
    scored on all test rows.
    """
    from py_stacks import NestedEnsemble

    from services.fit_store import load_nested_fits

    path = settings.RESULTS_DIR / f"{request.workflow_id}_nested.pkl"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    if not path.exists():
        raise HTTPException(
            status_code=422,
            detail="No nested (per-group) fits were saved for this job; run a nested workflow first.",
        )
    try:
        nested = load_nested_fits(path)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load nested fits: {exc}"
        ) from exc
    missing = [m for m in request.model_ids if m not in nested]
    if missing:
        raise HTTPException(
            status_code=404, detail=f"Nested models not found: {missing}. Available: {list(nested)}"
        )
    if test is None or not len(test):
        raise HTTPException(status_code=422, detail="Nested ensembles need the job's test rows.")
    members = {m: nested[m] for m in request.model_ids}
    group_col = getattr(next(iter(members.values())), "group_col", None)
    if group_col is None or group_col not in test.columns:
        raise HTTPException(
            status_code=422, detail=f"The job's test rows have no group column {group_col!r}."
        )

    warnings: List[str] = []
    ranked = request.nested_type == "weighted"
    if ranked:
        ranking_rows, scored_rows, unsplit = _split_ranking_rows(test, group_col)
        if unsplit:
            warnings.append(
                f"Groups {[str(g) for g in unsplit]} have fewer than two test rows, so their "
                "weights were chosen on the same rows they are scored on."
            )
    else:
        ranking_rows, scored_rows = test, test
    try:
        ensemble = NestedEnsemble(
            models=members,
            type=request.nested_type,
            average=request.type,
            test_data=ranking_rows,
            metric=request.metric,
        )
        accuracy = ensemble.accuracy(scored_rows)
        weights = ensemble.get_model_weights()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "kind": "nested",
        "eval_split": "test",
        "nested_type": request.nested_type,
        "weights": _frame_records(weights),
        "accuracy": _frame_records(accuracy),
        # Which test rows chose the weights and which were scored.
        "selection": {
            "ranked_on": "earlier_half" if ranked else None,
            "n_ranking_rows": int(len(ranking_rows)) if ranked else 0,
            "n_scored_rows": int(len(scored_rows)),
        },
        "warnings": warnings,
    }
