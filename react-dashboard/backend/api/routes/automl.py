"""
AutoML routes for one-click model training.

Provides endpoints to list available presets and trigger auto_ml() from
py_workflowsets, running cross-validated evaluation and returning a
leaderboard of ranked workflows.
"""

from fastapi import APIRouter, HTTPException, Request
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uuid
import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from services.as_of import apply_as_of
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class AutoMLBuildRequest(BaseModel):
    """Request to run auto_ml() on uploaded data."""
    file_id: str = Field(..., description="Id of the uploaded or sample dataset to model")
    preset: str = Field(
        "quick",
        description="Preset name: quick, interpretable, full, time_series, boosting",
    )
    outcome: str = Field(..., description="Name of the outcome (target) column")
    date_column: Optional[str] = Field(
        None, description="Name of the datetime column (auto-detected if None)"
    )
    group_column: Optional[str] = Field(
        None, description="Name of a grouping column (reserved for future use)"
    )
    as_of: Optional[Dict[str, Any]] = Field(
        None, description="Optional vintage snapshot applied before auto_ml"
    )


class LeaderboardEntry(BaseModel):
    """A single row in the leaderboard."""
    rank: int
    wflow_id: str
    metric: str
    value: float
    model: Optional[str] = None


class AutoMLBuildResponse(BaseModel):
    """Response from a completed auto_ml() run."""
    job_id: str
    preset: str
    n_workflows: int
    status: str
    leaderboard: List[Dict[str, Any]]
    data_info: Dict[str, Any]


class PresetInfo(BaseModel):
    """Metadata about a single preset."""
    name: str
    description: str
    estimated_time: str
    n_models: int
    icon: str


class PresetsResponse(BaseModel):
    """Available AutoML presets."""
    presets: List[PresetInfo]


# ============================================================================
# Preset Descriptions
# ============================================================================

_PRESET_DETAILS: List[Dict[str, Any]] = [
    {
        "name": "quick",
        "description": "Fast scan with 3 lightweight models (linear, random forest, XGBoost)",
        "estimated_time": "1-2 min",
        "n_models": 3,
        "icon": "Zap",
    },
    {
        "name": "interpretable",
        "description": "Models that provide coefficients or feature importance (linear, lasso, ridge, tree, KNN, GAM)",
        "estimated_time": "2-4 min",
        "n_models": 6,
        "icon": "Eye",
    },
    {
        "name": "full",
        "description": "Comprehensive comparison with 12 models including boosting, SVM, MLP, and PLS",
        "estimated_time": "5-15 min",
        "n_models": 12,
        "icon": "Layers",
    },
    {
        "name": "time_series",
        "description": "Time series models: ARIMA, ETS, Prophet, Theta, naive, plus linear and XGBoost",
        "estimated_time": "3-8 min",
        "n_models": 7,
        "icon": "Clock",
    },
    {
        "name": "boosting",
        "description": "All gradient boosting variants: XGBoost, LightGBM, CatBoost",
        "estimated_time": "2-5 min",
        "n_models": 3,
        "icon": "Rocket",
    },
]


# In-memory job storage for automl runs
_automl_jobs: Dict[str, Dict[str, Any]] = {}


# ============================================================================
# Helpers
# ============================================================================


def _load_uploaded_data(file_id: str) -> pd.DataFrame:
    """Load the dataset the request names.

    The route used to read whichever file in UPLOAD_DIR was written last, so a
    later upload by anyone replaced the dataset being modelled. ``_get_data``
    resolves the id the way every other route does (uploads, saved datasets and
    bundled samples) and answers 404 for an unknown one.
    """
    # Imported here: api.routes.data imports heavy optional modules at load.
    from api.routes.data import _get_data

    return _get_data(file_id).copy()


def _run_automl(
    data: pd.DataFrame,
    outcome: str,
    preset: str,
    date_column: Optional[str],
    group_column: Optional[str],
) -> Dict[str, Any]:
    """Run auto_ml() synchronously and return serializable results."""
    from py_workflowsets.auto_ml import auto_ml

    result = auto_ml(
        data,
        outcome=outcome,
        preset=preset,
        date_column=date_column,
        group_column=group_column,
        n_jobs=1,  # sequential in server context to avoid fork issues
        verbose=True,
        suppress_warnings=True,
    )

    # Build leaderboard
    lb_df = result.leaderboard(n=20)
    leaderboard = []
    for _, row in lb_df.iterrows():
        entry = {}
        for col in lb_df.columns:
            val = row[col]
            if isinstance(val, (np.int64, np.int32)):
                val = int(val)
            elif isinstance(val, (np.float64, np.float32)):
                val = None if np.isnan(val) else float(val)
            elif isinstance(val, np.bool_):
                val = bool(val)
            entry[col] = val
        leaderboard.append(entry)

    # Fit each leaderboard workflow on the full training data and extract
    # observation-level outputs so dashboard forecast/residual charts are
    # populated.  Failures are non-fatal: a warning is logged and that
    # workflow is skipped.
    outputs_rows: List[Dict[str, Any]] = []
    wf_set = result.workflow_set
    for lb_entry in leaderboard:
        wflow_id = lb_entry.get("wflow_id")
        if not wflow_id or wflow_id not in wf_set.workflows:
            continue
        try:
            wf = wf_set.workflows[wflow_id]
            wf_fit = wf.fit(data)
            out_df, _coef_df, _stats_df = wf_fit.extract_outputs()
            if out_df is not None and len(out_df) > 0:
                out_df = out_df.copy()
                out_df["wflow_id"] = wflow_id
                out_df["model_id"] = wflow_id
                if "split" not in out_df.columns:
                    out_df["split"] = "train"
                # Ensure group column is JSON-serialisable
                if "group" in out_df.columns:
                    out_df["group"] = out_df["group"].astype(str)
                outputs_rows.extend(out_df.to_dict("records"))
        except Exception as exc:
            logger.warning(
                "AutoML: could not extract outputs for workflow '%s': %s",
                wflow_id, exc,
            )

    # Determine the primary ranking metric so _save_automl_results can read
    # the real "<metric>_mean" column from each (wide-format) leaderboard row.
    # rank_results() returns wide format with columns like rank, wflow_id,
    # preprocessor, model, rmse_mean, rmse_std, rmse_n — there is NO 'value'
    # or 'mean' column, so the old entry.get("value") path always wrote 0.
    metric_name = getattr(result, "_metric", None) or "rmse"

    return {
        "n_workflows": len(result),
        "preset": result.preset,
        "leaderboard": leaderboard,
        "data_info": result.data_info,
        "outputs_rows": outputs_rows,
        "metric_name": metric_name,
    }


def _resolve_leaderboard_metric(
    entry: Dict[str, Any], metric_name: str
) -> Optional[tuple]:
    """Resolve the (metric_name, value) for one wide-format leaderboard row.

    rank_results() returns wide format: there is NO 'value'/'mean' column.
    The real per-workflow metric lives in ``<metric>_mean`` (e.g. 'rmse_mean').
    Returns ``(metric_name, float_value)`` or ``None`` when no real value is
    present, so the caller can SKIP the row rather than writing a fabricated 0.
    """
    # Preferred: the configured ranking metric's mean column.
    candidates = [f"{metric_name}_mean"]
    # Fall back to any other "*_mean" column (still a real metric).
    candidates += [k for k in entry.keys() if k.endswith("_mean") and k not in candidates]
    # Legacy long-format keys (kept for backward compatibility with stubs/tests).
    candidates += ["value", "mean"]

    for key in candidates:
        val = entry.get(key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if np.isnan(fval):
            continue
        resolved_name = key[:-5] if key.endswith("_mean") else metric_name
        return resolved_name, fval
    return None


def _save_automl_results(
    job_id: str,
    leaderboard: List[Dict[str, Any]],
    data_info: Dict[str, Any],
    preset: str,
    outputs_rows: Optional[List[Dict[str, Any]]] = None,
    metric_name: str = "rmse",
) -> None:
    """Save automl results to RESULTS_DIR in the standard format.

    The dashboard frontend loads results via /results/{job_id}/outputs,
    /results/{job_id}/coefficients, and /results/{job_id}/stats endpoints.
    These endpoints read from the JSON saved here.  Previous implementation
    saved empty outputs/coefficients/stats arrays, causing all dashboard
    metrics to show "N/A".

    Fix: Build stats rows from the REAL leaderboard metrics so the dashboard
    has data to display.  The leaderboard is wide format (rank_results output)
    with "<metric>_mean" columns — there is no 'value'/'mean' column, so the
    metric is sourced from "<metric>_mean" and rows with no real metric are
    SKIPPED rather than written as a fabricated 0 (AUTOML-1).

    Every leaderboard number is a cross-validation mean over auto_ml's
    resamples; an AutoML run has no held-out test split. The rows are therefore
    saved with split "cv" under the names the standard executor gives resample
    metrics: the mean as "<metric>", its spread as "<metric>_std".
    """
    # Populate outputs from extract_outputs() results gathered in _run_automl().
    # Fall back to an empty list when the caller did not supply rows (e.g. old
    # cached calls or future unit tests that stub _run_automl).
    outputs: List[Dict[str, Any]] = list(outputs_rows) if outputs_rows else []
    stats = []

    for rank_idx, entry in enumerate(leaderboard):
        wflow_id = entry.get("wflow_id", f"automl_{rank_idx}")

        # Resolve the REAL primary metric from the wide-format "<metric>_mean"
        # column.  Returns None when no real metric is present — in that case we
        # SKIP writing a primary metric row instead of fabricating a 0.
        resolved = _resolve_leaderboard_metric(entry, metric_name)

        # Derive a display model name from the wflow_id
        # e.g. "recipe_0_linear_reg_sklearn" -> "linear_reg_sklearn"
        model_name = wflow_id
        parts = wflow_id.split("_")
        # Try to strip recipe prefix (pattern: "recipe_N_...")
        if len(parts) > 2 and parts[0] == "recipe":
            model_name = "_".join(parts[2:])

        model_id = wflow_id

        if resolved is not None:
            resolved_metric, metric_value = resolved
            # Build a stats row for the primary metric so the dashboard can read it
            stats.append({
                "metric": resolved_metric,
                "value": float(metric_value),
                "split": "cv",
                "model": model_name,
                "wflow_id": wflow_id,
                "model_id": model_id,
            })
        else:
            logger.warning(
                "AutoML: leaderboard row '%s' has no real '%s_mean' metric; "
                "skipping primary metric stat row (no fabricated 0).",
                wflow_id, metric_name,
            )

        # Always add rank as a stat (it is real positional information)
        stats.append({
            "metric": "rank",
            "value": rank_idx + 1,
            "split": "cv",
            "model": model_name,
            "wflow_id": wflow_id,
            "model_id": model_id,
        })

        # Copy all numeric fields from the leaderboard entry as stats
        # (leaderboard contains <metric>_mean / <metric>_std / <metric>_n, etc.)
        for key, val in entry.items():
            if key in ("wflow_id", "metric", "value", "rank", "preprocessor", "model"):
                continue
            if isinstance(val, (int, float)) and not (isinstance(val, float) and np.isnan(val)):
                # "<metric>_mean" is the resample mean: saved as "<metric>".
                stat_name = key[:-5] if key.endswith("_mean") else key
                if resolved is not None and stat_name == resolved[0]:
                    continue  # the primary metric row above already holds it
                stats.append({
                    "metric": stat_name,
                    "value": float(val),
                    "split": "cv",
                    "model": model_name,
                    "wflow_id": wflow_id,
                    "model_id": model_id,
                })

    # Build model_stats from the same data (for backward compatibility).
    # Skip rows with no real metric instead of writing value=0.
    model_stats = []
    for entry in leaderboard:
        wflow_id = entry.get("wflow_id", "unknown")
        resolved = _resolve_leaderboard_metric(entry, metric_name)
        if resolved is None:
            continue
        resolved_metric, value = resolved
        model_stats.append({
            "wflow_id": wflow_id,
            "metric": resolved_metric,
            "value": value,
            "split": "cv",
            "source": "automl",
        })

    results = {
        "outputs": outputs,
        "coefficients": [],
        "stats": stats,
        "model_stats": model_stats,
        "metadata": {
            "source": "automl",
            "preset": preset,
            "data_info": data_info,
            "created_at": datetime.utcnow().isoformat(),
        },
    }

    result_path = settings.RESULTS_DIR / f"{job_id}.json"

    def _convert(obj):
        if obj is pd.NaT:
            return None
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32)):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, pd.Timestamp):
            return None if pd.isna(obj) else obj.isoformat()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    with open(result_path, "w") as f:
        json.dump(_convert(results), f, indent=2, default=str)

    logger.info(f"AutoML results saved to {result_path} ({len(stats)} stat rows for {len(leaderboard)} workflows)")


# ============================================================================
# Routes
# ============================================================================


@router.get("/presets", response_model=PresetsResponse)
async def get_presets() -> PresetsResponse:
    """Return available AutoML presets with descriptions."""
    return PresetsResponse(
        presets=[PresetInfo(**p) for p in _PRESET_DETAILS]
    )


@router.post("/build", response_model=AutoMLBuildResponse)
@limiter.limit(settings.RATE_LIMIT_EXECUTE)
async def build_automl(request: Request, body: AutoMLBuildRequest) -> AutoMLBuildResponse:
    """
    Run auto_ml() on uploaded data.

    Loads the dataset named by ``file_id``, runs the specified preset,
    and returns a leaderboard of ranked workflows.
    """
    job_id = str(uuid.uuid4())

    # Validate preset
    valid_presets = {"quick", "interpretable", "full", "time_series", "boosting"}
    if body.preset not in valid_presets:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid preset '{body.preset}'. Must be one of: {sorted(valid_presets)}",
        )

    # Load data, then drop vintages that were not yet known.
    try:
        data = _load_uploaded_data(body.file_id)
        data, _as_of_meta = apply_as_of(
            data,
            body.as_of,
            date_column=body.date_column,
            group_column=body.group_column,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load data: {str(e)}")

    # Validate outcome column
    if body.outcome not in data.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Outcome column '{body.outcome}' not found. Available: {list(data.columns)}",
        )

    # Run auto_ml in a thread pool (CPU-bound).
    # Imported here: api.routes.automl is loaded while main is still importing
    # routes, so a module-level `from main import ...` is circular.
    from main import active_workflow_pool

    loop = asyncio.get_running_loop()
    pool = active_workflow_pool(request.app)
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(
                pool,
                _run_automl,
                data,
                body.outcome,
                body.preset,
                body.date_column,
                body.group_column,
            ),
            timeout=600.0,  # 10-minute timeout
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="AutoML execution timed out after 10 minutes. Try a simpler preset.",
        )
    except Exception as e:
        logger.error(f"AutoML execution failed: {e}")
        raise HTTPException(status_code=500, detail=f"AutoML failed: {str(e)}")

    # Save results for dashboard consumption
    _save_automl_results(
        job_id,
        result["leaderboard"],
        result["data_info"],
        result["preset"],
        outputs_rows=result.get("outputs_rows"),
        metric_name=result.get("metric_name", "rmse"),
    )

    # Store job metadata
    _automl_jobs[job_id] = {
        "status": "complete",
        "preset": result["preset"],
        "n_workflows": result["n_workflows"],
        "leaderboard": result["leaderboard"],
        "data_info": result["data_info"],
        "created_at": datetime.utcnow().isoformat(),
    }

    return AutoMLBuildResponse(
        job_id=job_id,
        preset=result["preset"],
        n_workflows=result["n_workflows"],
        status="complete",
        leaderboard=result["leaderboard"],
        data_info=result["data_info"],
    )


@router.get("/status/{job_id}")
async def get_automl_status(job_id: str) -> Dict[str, Any]:
    """Get the status/results of an AutoML job."""
    if job_id not in _automl_jobs:
        raise HTTPException(status_code=404, detail=f"AutoML job not found: {job_id}")
    return _automl_jobs[job_id]
