"""
Conformal prediction routes for uncertainty quantification.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import numpy as np
import json
import logging

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class ConformalRequest(BaseModel):
    """Request for conformal prediction intervals."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    data_id: Optional[str] = Field(None, description="Data file ID (optional)")
    alpha: float = Field(0.05, description="Significance level (1-alpha = coverage)", ge=0.01, le=0.5)
    method: str = Field("auto", description="Conformal method to use")
    model_id: Optional[str] = Field(None, description="Specific model ID to analyze")
    group: Optional[str] = Field(None, description="Specific group to analyze")


class CompareRequest(BaseModel):
    """Request to compare conformal methods."""
    workflow_id: str = Field(..., description="Workflow/job ID containing the results")
    data_id: Optional[str] = Field(None, description="Data file ID (optional)")
    alpha: float = Field(0.05, description="Significance level", ge=0.01, le=0.5)
    methods: List[str] = Field(["split", "cv+", "jackknife+"], description="Methods to compare")
    model_id: Optional[str] = Field(None, description="Specific model ID to analyze")
    group: Optional[str] = Field(None, description="Specific group to analyze")
    # Enh 4: allow the frontend to slice the calibration set.
    #   - "last_20"  → use the final 20 % of rows for calibration (time-aware default)
    #   - "first_20" → use the first 20 % of rows (useful when the tail is dirty)
    #   - "custom"   → caller supplies calibration_start / calibration_end fractions
    #   - None/""    → use whatever the upstream run did (backwards compatible)
    calibration_slice: Optional[str] = Field(
        None,
        description="Calibration slice strategy: 'last_20', 'first_20', 'custom', or None.",
    )
    calibration_start: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Custom slice start (0-1 fraction of rows)."
    )
    calibration_end: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Custom slice end (0-1 fraction of rows)."
    )


class ConformalMethod(BaseModel):
    """Metadata for a conformal prediction method."""
    name: str
    description: str
    complexity: str = Field(..., description="O(1), O(K), O(n), etc.")
    best_for: List[str] = Field(default_factory=list, description="Scenarios where this method excels")


class ConformalResult(BaseModel):
    """Conformal prediction result."""
    predictions: List[float]
    lower: List[float] = Field(..., description="Lower prediction interval bounds")
    upper: List[float] = Field(..., description="Upper prediction interval bounds")
    coverage: float = Field(..., description="Empirical coverage on test set")
    method: str
    alpha: float
    model_id: str
    interval_widths: Optional[List[float]] = Field(None, description="Width of each prediction interval")
    mean_interval_width: Optional[float] = Field(None, description="Average interval width")


class ComparisonResult(BaseModel):
    """Comparison of multiple conformal methods."""
    methods: List[str]
    results: Dict[str, ConformalResult]
    alpha: float
    model_id: str
    summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Summary statistics comparing methods"
    )
    # Enh 4: surface any UserWarning-level caveats (e.g. too-small calibration
    # slice, unknown methods) so the dashboard can render an amber banner
    # instead of silently swallowing them.
    warnings: List[str] = Field(
        default_factory=list,
        description="Human-readable calibration / method caveats for the frontend.",
    )


# ============================================================================
# Constants
# ============================================================================


CONFORMAL_METHODS = {
    "split": ConformalMethod(
        name="split",
        description="Split conformal prediction - fastest, uses calibration set",
        complexity="O(1)",
        best_for=["Large datasets", "Real-time prediction", "Quick prototyping"]
    ),
    "cv+": ConformalMethod(
        name="cv+",
        description="Cross-validation+ conformal - better data efficiency",
        complexity="O(K)",
        best_for=["Medium datasets", "Better coverage", "K-fold CV available"]
    ),
    "jackknife+": ConformalMethod(
        name="jackknife+",
        description="Jackknife+ conformal - tightest intervals, leave-one-out",
        complexity="O(n)",
        best_for=["Small datasets", "Tightest intervals", "Maximum efficiency"]
    ),
    "enbpi": ConformalMethod(
        name="enbpi",
        description="Ensemble batch prediction intervals - for time series",
        complexity="O(B)",
        best_for=["Time series", "Sequential data", "Ensemble models"]
    ),
    "auto": ConformalMethod(
        name="auto",
        description="Automatic selection based on model and data characteristics",
        complexity="varies",
        best_for=["Default choice", "Unknown data characteristics", "General use"]
    ),
}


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


def _extract_conformal_predictions(
    results: Dict[str, Any],
    model_id: Optional[str] = None,
    group: Optional[str] = None,
    method: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Extract conformal predictions from results."""
    conformal_preds = results.get("conformal_predictions", [])

    if not conformal_preds:
        raise HTTPException(
            status_code=404,
            detail="No conformal predictions available. Enable conformal prediction during workflow execution."
        )

    # Filter by model_id
    if model_id:
        conformal_preds = [
            p for p in conformal_preds
            if p.get("model_id") == model_id or p.get("wflow_id") == model_id
        ]

    # Filter by group
    if group:
        conformal_preds = [p for p in conformal_preds if p.get("group") == group]

    # Filter by method
    if method:
        conformal_preds = [p for p in conformal_preds if p.get("method") == method]

    if not conformal_preds:
        filters = []
        if model_id:
            filters.append(f"model_id='{model_id}'")
        if group:
            filters.append(f"group='{group}'")
        if method:
            filters.append(f"method='{method}'")
        filter_str = ", ".join(filters) if filters else "specified filters"

        raise HTTPException(
            status_code=404,
            detail=f"No conformal predictions found for {filter_str}"
        )

    return conformal_preds


def _apply_calibration_slice(
    preds: List[Dict[str, Any]],
    strategy: Optional[str],
    start: Optional[float],
    end: Optional[float],
    warnings_list: List[str],
) -> List[Dict[str, Any]]:
    """Slice ``preds`` according to the caller-supplied calibration strategy.

    Appends a warning when the resulting slice is too small to produce a
    meaningful coverage estimate (< 10 rows) and falls back to the upstream
    calibration so the response is still usable.
    """
    if not strategy or not preds:
        return preds

    n = len(preds)
    if strategy == "last_20":
        cut = max(1, int(0.8 * n))
        sliced = preds[cut:]
    elif strategy == "first_20":
        cut = max(1, int(0.2 * n))
        sliced = preds[:cut]
    elif strategy == "custom" and start is not None and end is not None:
        lo = max(0, int(start * n))
        hi = min(n, int(end * n))
        sliced = preds[lo:hi] if hi > lo else preds
    else:
        return preds

    if len(sliced) < 10:
        warnings_list.append(
            f"Calibration slice '{strategy}' produced only {len(sliced)} rows; "
            "falling back to the upstream calibration so coverage stays meaningful."
        )
        return preds

    return sliced


def _calculate_coverage(
    actuals: List[float],
    lower: List[float],
    upper: List[float]
) -> float:
    """Calculate empirical coverage rate."""
    if not actuals or not lower or not upper:
        return 0.0

    n = min(len(actuals), len(lower), len(upper))
    covered = sum(
        1 for i in range(n)
        if lower[i] <= actuals[i] <= upper[i]
    )

    return covered / n if n > 0 else 0.0


def _build_conformal_result(
    conformal_preds: List[Dict[str, Any]],
    method: str,
    alpha: float,
    model_id: str
) -> ConformalResult:
    """Build ConformalResult from raw predictions."""
    # Extract predictions and intervals
    predictions = []
    lower_bounds = []
    upper_bounds = []
    actuals = []

    for pred in conformal_preds:
        predictions.append(float(pred.get("prediction", 0)))
        lower_bounds.append(float(pred.get("lower", 0)))
        upper_bounds.append(float(pred.get("upper", 0)))

        actual = pred.get("actual") or pred.get("y") or pred.get(".outcome")
        if actual is not None:
            actuals.append(float(actual))

    # Calculate interval widths
    interval_widths = [
        upper - lower
        for lower, upper in zip(lower_bounds, upper_bounds)
    ]
    mean_width = np.mean(interval_widths) if interval_widths else 0.0

    # Calculate coverage
    coverage = _calculate_coverage(actuals, lower_bounds, upper_bounds) if actuals else 0.0

    return ConformalResult(
        predictions=predictions,
        lower=lower_bounds,
        upper=upper_bounds,
        coverage=coverage,
        method=method,
        alpha=alpha,
        model_id=model_id,
        interval_widths=interval_widths,
        mean_interval_width=float(mean_width),
    )


# ============================================================================
# Route Handlers
# ============================================================================


@router.get("/methods", response_model=List[ConformalMethod])
async def get_methods() -> List[ConformalMethod]:
    """
    List available conformal prediction methods.

    Returns metadata for each method including description, complexity, and best use cases.
    """
    return list(CONFORMAL_METHODS.values())


@router.post("/predict", response_model=ConformalResult)
def get_conformal_predictions(request: ConformalRequest) -> ConformalResult:
    """
    Get conformal prediction intervals.

    Returns predictions with lower and upper bounds providing finite-sample
    coverage guarantees.
    """
    # Validate method
    if request.method not in CONFORMAL_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method '{request.method}'. Valid methods: {list(CONFORMAL_METHODS.keys())}"
        )

    results = _load_results(request.workflow_id)

    # Extract conformal predictions
    conformal_preds = _extract_conformal_predictions(
        results,
        model_id=request.model_id,
        group=request.group,
        method=request.method if request.method != "auto" else None
    )

    # If method is auto and multiple methods exist, pick the first one
    # (In real implementation, this would use heuristics to select best method)
    actual_method = request.method
    if request.method == "auto":
        methods_found = set(p.get("method", "split") for p in conformal_preds)
        if methods_found:
            # Prefer jackknife+ > cv+ > split > enbpi for auto selection
            preference_order = ["jackknife+", "cv+", "split", "enbpi"]
            for preferred in preference_order:
                if preferred in methods_found:
                    actual_method = preferred
                    break
            else:
                actual_method = list(methods_found)[0]

            # Re-filter by selected method
            conformal_preds = [
                p for p in conformal_preds
                if p.get("method") == actual_method
            ]

    # Get model_id from data
    model_id = request.model_id or conformal_preds[0].get("model_id") or conformal_preds[0].get("wflow_id", "unknown")

    # Build result
    result = _build_conformal_result(
        conformal_preds,
        method=actual_method,
        alpha=request.alpha,
        model_id=model_id
    )

    logger.info(
        f"Returned {len(result.predictions)} conformal predictions "
        f"(method={actual_method}, coverage={result.coverage:.3f})"
    )

    return result


@router.post("/compare", response_model=ComparisonResult)
def compare_methods(request: CompareRequest) -> ComparisonResult:
    """
    Compare multiple conformal prediction methods on the same data.

    Returns side-by-side comparison of coverage, interval width, and efficiency.
    """
    # Enh 4: accumulate user-facing caveats as we process the request so the
    # frontend can surface them without scraping the uvicorn logs.
    warnings_list: List[str] = []

    # Validate methods
    for method in request.methods:
        if method not in CONFORMAL_METHODS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid method '{method}'. Valid methods: {list(CONFORMAL_METHODS.keys())}"
            )

    # Enh 4: validate the calibration-slice request up front so we can warn
    # loudly instead of silently producing meaningless intervals.
    calib_slice = request.calibration_slice
    if calib_slice == "custom":
        if request.calibration_start is None or request.calibration_end is None:
            warnings_list.append(
                "calibration_slice='custom' requires calibration_start and calibration_end; "
                "falling back to the upstream calibration."
            )
            calib_slice = None
        elif request.calibration_start >= request.calibration_end:
            warnings_list.append(
                "calibration_start must be < calibration_end; falling back to the upstream calibration."
            )
            calib_slice = None
    elif calib_slice not in (None, "", "last_20", "first_20"):
        warnings_list.append(
            f"Unknown calibration_slice='{calib_slice}' — expected one of "
            "'last_20', 'first_20', 'custom'. Falling back to the upstream calibration."
        )
        calib_slice = None

    results = _load_results(request.workflow_id)

    # Get predictions for each method
    method_results = {}
    for method in request.methods:
        try:
            conformal_preds = _extract_conformal_predictions(
                results,
                model_id=request.model_id,
                group=request.group,
                method=method
            )

            # Enh 4: apply the requested calibration slice. We guard tiny
            # slices explicitly because a calibration set with fewer than 10
            # rows produces coverage estimates that aren't meaningful.
            conformal_preds = _apply_calibration_slice(
                conformal_preds,
                calib_slice,
                request.calibration_start,
                request.calibration_end,
                warnings_list,
            )

            model_id = (
                request.model_id or
                conformal_preds[0].get("model_id") or
                conformal_preds[0].get("wflow_id", "unknown")
            )

            method_results[method] = _build_conformal_result(
                conformal_preds,
                method=method,
                alpha=request.alpha,
                model_id=model_id
            )

        except HTTPException as e:
            # Method not available, log and continue
            logger.warning(f"Method '{method}' not available: {e.detail}")
            warnings_list.append(
                f"Method '{method}' could not be evaluated: {e.detail}"
            )
            continue

    if not method_results:
        raise HTTPException(
            status_code=404,
            detail=f"None of the requested methods {request.methods} have predictions available"
        )

    # Compute summary statistics
    summary = {
        "methods_compared": list(method_results.keys()),
        "coverage": {
            method: result.coverage
            for method, result in method_results.items()
        },
        "mean_interval_width": {
            method: result.mean_interval_width
            for method, result in method_results.items()
        },
        "target_coverage": 1 - request.alpha,
        "best_coverage": max(
            method_results.items(),
            key=lambda x: x[1].coverage
        )[0],
        "tightest_intervals": min(
            method_results.items(),
            key=lambda x: x[1].mean_interval_width or float('inf')
        )[0],
    }

    # Add efficiency metric (coverage relative to interval width)
    efficiency = {}
    for method, result in method_results.items():
        if result.mean_interval_width and result.mean_interval_width > 0:
            efficiency[method] = result.coverage / result.mean_interval_width
        else:
            efficiency[method] = 0.0

    summary["efficiency"] = efficiency
    if efficiency:
        summary["most_efficient"] = max(efficiency.items(), key=lambda x: x[1])[0]

    model_id = (
        request.model_id or
        list(method_results.values())[0].model_id
    )

    logger.info(
        f"Compared {len(method_results)} conformal methods "
        f"(best_coverage={summary['best_coverage']}, "
        f"tightest={summary['tightest_intervals']})"
    )

    return ComparisonResult(
        methods=list(method_results.keys()),
        results=method_results,
        alpha=request.alpha,
        model_id=model_id,
        summary=summary,
        warnings=warnings_list,
    )


@router.get("/coverage/{workflow_id}")
def get_coverage_diagnostics(
    workflow_id: str,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get coverage diagnostics for conformal predictions.

    Analyzes empirical coverage across different data slices and provides
    diagnostic information about calibration quality.
    """
    results = _load_results(workflow_id)

    # Get all conformal predictions
    conformal_preds = _extract_conformal_predictions(
        results,
        model_id=model_id,
        group=group,
        method=None  # Get all methods
    )

    # Group by method
    methods = {}
    for pred in conformal_preds:
        method = pred.get("method", "unknown")
        if method not in methods:
            methods[method] = []
        methods[method].append(pred)

    # Calculate diagnostics for each method
    diagnostics = {}
    for method, preds in methods.items():
        predictions = [float(p.get("prediction", 0)) for p in preds]
        lower = [float(p.get("lower", 0)) for p in preds]
        upper = [float(p.get("upper", 0)) for p in preds]
        actuals = [
            float(p.get("actual") or p.get("y") or p.get(".outcome", 0))
            for p in preds
            if p.get("actual") is not None or p.get("y") is not None or p.get(".outcome") is not None
        ]

        # Overall coverage
        overall_coverage = _calculate_coverage(actuals[:len(lower)], lower, upper)

        # Coverage by quantile (if actuals available)
        quantile_coverage = {}
        if actuals:
            actuals_sorted = sorted(enumerate(actuals[:len(lower)]), key=lambda x: x[1])
            n = len(actuals_sorted)
            for q in [0.25, 0.5, 0.75]:
                q_idx = int(q * n)
                q_indices = [idx for idx, _ in actuals_sorted[:q_idx]]
                q_lower = [lower[i] for i in q_indices]
                q_upper = [upper[i] for i in q_indices]
                q_actuals = [actuals[i] for i in q_indices]
                quantile_coverage[f"q{int(q*100)}"] = _calculate_coverage(q_actuals, q_lower, q_upper)

        # Interval width statistics
        widths = [u - l for l, u in zip(lower, upper)]
        width_stats = {
            "min": float(np.min(widths)) if widths else 0.0,
            "max": float(np.max(widths)) if widths else 0.0,
            "mean": float(np.mean(widths)) if widths else 0.0,
            "median": float(np.median(widths)) if widths else 0.0,
            "std": float(np.std(widths)) if widths else 0.0,
        }

        diagnostics[method] = {
            "overall_coverage": overall_coverage,
            "quantile_coverage": quantile_coverage,
            "interval_width_stats": width_stats,
            "n_predictions": len(predictions),
            "n_actuals": len(actuals),
        }

    return {
        "workflow_id": workflow_id,
        "model_id": model_id,
        "diagnostics": diagnostics,
        "methods_analyzed": list(methods.keys()),
    }
