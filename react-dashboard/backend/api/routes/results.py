"""
Results routes for accessing workflow results and dashboard data.
"""

from fastapi import APIRouter, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import json
import logging
import math
import re
import threading
from pathlib import Path
from scipy import stats as scipy_stats

try:  # C-speed JSON parse/serialize; stdlib json stays the fallback.
    import orjson
except ImportError:  # pragma: no cover - exercised only when orjson is absent
    orjson = None

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from services.relationship_context import relationship_context
from services.results_helpers import build_summary_rows, training_value_range
from services.shap_availability import (
    describe_missing_shap,
    missing_rows_detail as shap_missing_rows_detail,
    rows_for_group as shap_rows_for_group,
    run_groups as shap_run_groups,
)
from py_visualize.partial_residuals import (
    NoAdditiveTermsError,
    partial_residuals,
    smoother_xy,
)

router = APIRouter()
logger = logging.getLogger(__name__)


class OutputsResponse(BaseModel):
    """Response with outputs data.

    ``rows`` is the number of rows in *this page* (``len(data)``); ``total`` is
    the count of rows that match the active filters BEFORE pagination, and
    ``offset`` / ``limit`` echo the window applied. Existing callers that only
    read ``data`` / ``columns`` / ``rows`` are unaffected — the pagination
    fields are purely additive.
    """

    file_id: str
    rows: int
    data: List[Dict[str, Any]]
    columns: List[str]
    # Pagination metadata (additive; defaults keep legacy single-shot reads valid).
    total: int = 0
    offset: int = 0
    limit: Optional[int] = None


class CoefficientsResponse(BaseModel):
    """Response with coefficients data."""

    model: str
    coefficients: List[Dict[str, Any]]


class StatsResponse(BaseModel):
    """Response with model statistics."""

    model: str
    stats: List[Dict[str, Any]]


class ModelInfo(BaseModel):
    """Basic model information."""

    model_id: str
    model_type: str
    workflow: str
    group: Optional[str] = None
    formula: Optional[str] = None


class SHAPResponse(BaseModel):
    """SHAP values response."""

    model: str
    features: List[str]
    values: List[List[float]]
    base_value: float


class PDPResponse(BaseModel):
    """Partial dependence plot data."""

    model: str
    variable: str
    x_values: List[float]
    y_values: List[float]
    ice_lines: Optional[List[List[float]]] = None
    # F1: when the curve is not a real PDP/ALE computed from the fitted model
    # (e.g. a linear-from-coefficients approximation), flag it explicitly so the
    # frontend never presents an approximation as a true partial-dependence line.
    approximation: bool = False
    method: str = "model_pdp"
    # Which rows the curve is computed on. ``group`` is the requested group.
    # ``pooled`` is True when the model was fitted on every group (a global
    # fit, or a standard fit on panel data); ``pooled_scope`` is then 'group'
    # when the rows are the requested group's own and 'all_groups' when they
    # are every group's rows.
    group: Optional[str] = None
    pooled: bool = False
    pooled_scope: Optional[str] = None
    # For a curve computed from the fitted model on stored rows: the outcome
    # column (y-axis title), the observed feature values behind the curve (the
    # rug) and the library's suitability caveats for this feature.
    outcome: Optional[str] = None
    observed_values: Optional[List[float]] = None
    caveats: List[Dict[str, Any]] = Field(default_factory=list)


class ImportResultRequest(BaseModel):
    """Request body for POST /api/results/import (BR1).

    ``job_id`` is the identifier the result will be stored and retrieved under;
    ``result_json`` is the full result payload (outputs / coefficients / stats /
    metadata, etc.) to persist.
    """

    job_id: str
    result_json: Dict[str, Any]


class ImportResultResponse(BaseModel):
    """Response for a successful result import."""

    job_id: str
    status: str
    message: str


class ImportBundleRequest(BaseModel):
    """Import a CSV three-DataFrame bundle written by ``save_result_bundle``.

    Provide either ``bundle_path`` or the three frames as record lists
    (``outputs`` required). ``bundle_path`` names a directory inside the
    results directory or, when the operator set ``RESULT_BUNDLE_DIR``, inside
    that directory; a relative path is read against each of them. A ``job_id``
    that already has a stored result is refused unless ``overwrite`` is true.
    """

    job_id: str
    bundle_path: Optional[str] = None
    outputs: Optional[List[Dict[str, Any]]] = None
    coefficients: Optional[List[Dict[str, Any]]] = None
    stats: Optional[List[Dict[str, Any]]] = None
    overwrite: bool = False


def _allowed_bundle_dir(bundle_path: str) -> Path:
    """The existing directory ``bundle_path`` names inside an allowed base directory.

    A relative path is tried against each base in turn. The answer for a path outside those directories is the same whether or not
    the path exists, so the route cannot be used to probe the host's folders.
    """
    bases = [settings.RESULTS_DIR]
    if settings.RESULT_BUNDLE_DIR is not None:
        bases.append(settings.RESULT_BUNDLE_DIR)
    requested = Path(bundle_path)
    contained = False
    for base in bases:
        candidate = requested if requested.is_absolute() else base / requested
        try:
            resolved = validate_path_within_directory(candidate, base)
        except HTTPException:
            continue
        contained = True
        if resolved.is_dir():
            return resolved
    if contained:
        raise HTTPException(status_code=400, detail=f"Bundle directory not found: {bundle_path}")
    raise HTTPException(
        status_code=400,
        detail=(
            "bundle_path must be a directory inside the dashboard's results directory"
            + (" or its result bundle directory." if len(bases) > 1 else ".")
        ),
    )


@router.post("/import-bundle", response_model=ImportResultResponse)
async def import_result_bundle(request: ImportBundleRequest) -> ImportResultResponse:
    """Ingest ``save_result_bundle`` CSVs (or inline records) as a dashboard job."""
    from py_parsnip.result_bundle import load_result_bundle

    job_id = validate_safe_id(request.job_id, "job_id")
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)
    if result_path.exists() and not request.overwrite:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Job '{job_id}' already has a stored result. Import under another "
                "job_id, or send overwrite=true to replace it."
            ),
        )
    processed = None
    if request.bundle_path:
        bundle_dir = _allowed_bundle_dir(request.bundle_path)
        try:
            outputs_df, coefficients_df, stats_df, processed = load_result_bundle(bundle_dir)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to load result bundle: {e}") from e
        outputs = outputs_df.replace({np.nan: None}).to_dict(orient="records")
        coefficients = coefficients_df.replace({np.nan: None}).to_dict(orient="records")
        stats = stats_df.replace({np.nan: None}).to_dict(orient="records")
        bundle_path = str(bundle_dir)
    elif request.outputs:
        outputs = request.outputs
        coefficients = request.coefficients or []
        stats = request.stats or []
        bundle_path = None
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide bundle_path or outputs records from save_result_bundle CSVs",
        )

    payload = {
        "outputs": outputs,
        "coefficients": coefficients,
        "stats": stats,
        "source": "result_bundle",
        "bundle_path": bundle_path,
    }
    if processed is not None:
        payload["processed_data"] = processed.replace({np.nan: None}).to_dict(orient="records")

    settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    _results_cache.pop(job_id, None)
    return ImportResultResponse(
        job_id=job_id,
        status="imported",
        message=f"Result bundle imported as job '{job_id}'.",
    )


@router.get("/{job_id}/selected-features")
async def get_selected_features(job_id: str) -> Dict[str, Any]:
    """R-X03: recipe selection rollup persisted on the job payload."""
    results = _load_results(job_id)
    return {"job_id": job_id, "selected_features": results.get("selected_features") or {}}


def _load_fitted_workflows(job_id: str) -> Optional[dict]:
    """Load persisted fitted workflow objects from disk."""
    try:
        import joblib

        pkl_path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
        validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
        if pkl_path.exists():
            return joblib.load(pkl_path)
    except (FileNotFoundError, PermissionError) as e:
        logger.warning(f"Could not access fitted workflows for {job_id}: {e}")
    except (ImportError, ModuleNotFoundError):
        logger.warning("joblib not available for loading fitted workflows")
    except Exception as e:
        logger.warning(f"Could not load fitted workflows for {job_id}: {e}")
    return None


# Model types for which a coefficient line IS the partial dependence.
# A genuinely linear model has PDP(x) = intercept + b * x for feature x.
_LINEAR_MODEL_TYPES = {"linear_reg", "glm", "poisson_reg"}


def _is_linear_model(model_id: str, fitted_wfs: Optional[dict]) -> bool:
    """Return True only for genuinely linear models (linear_reg / glm / poisson_reg).

    F1: the linear-from-coefficients PDP/ALE approximation is only valid for
    linear models.  We detect the model type from the fitted workflow's spec
    when available, then fall back to substring matching on the model id /
    workflow id.  Returns False (no approximation) for anything we cannot
    positively confirm to be linear.
    """
    # 1. Authoritative source: the fitted workflow's spec.model_type.
    if fitted_wfs:
        wf_fit = fitted_wfs.get(model_id)
        if wf_fit is None:
            for key, fit in fitted_wfs.items():
                if str(key).startswith(model_id):
                    wf_fit = fit
                    break
        if wf_fit is not None:
            spec = getattr(wf_fit, "spec", None)
            model_type = getattr(spec, "model_type", None) if spec is not None else None
            if model_type:
                return model_type in _LINEAR_MODEL_TYPES

    # 2. Fall back to name matching (workflow ids embed the model type).
    needle = (model_id or "").lower()
    return any(mt in needle for mt in _LINEAR_MODEL_TYPES)


def _load_test_data(job_id: str) -> Optional[pd.DataFrame]:
    """Load persisted test data from disk."""
    try:
        parquet_path = settings.RESULTS_DIR / f"{job_id}_testdata.parquet"
        validate_path_within_directory(parquet_path, settings.RESULTS_DIR)
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)
    except (FileNotFoundError, PermissionError) as e:
        logger.warning(f"Could not access test data for {job_id}: {e}")
    except Exception as e:
        logger.warning(f"Could not load test data for {job_id}: {e}")
    return None


def _pdp_fit_and_rows(
    fitted_wfs: dict,
    test_data: pd.DataFrame,
    results: Dict[str, Any],
    model_id: str,
    group: Optional[str],
) -> tuple:
    """Fit and test rows a PDP/ICE/ALE request is computed on.

    Returns ``(wf_fit, rows, pooled, pooled_scope)``:

    - a group with its own fit (nested run): that fit on the group's test rows;
    - a group of a pooled fit (one model fitted on every group: a global fit,
      or a standard fit on panel data): the pooled fit on the group's test
      rows, ``pooled_scope='group'``;
    - no group: the model's fit on every test row, flagged ``pooled`` with
      ``pooled_scope='all_groups'`` when the run has groups and one fit.

    ``wf_fit`` is None when no stored fit matches the model. A group that is
    neither a per-group fit nor present in the test rows raises 404.
    """
    wflow_id = model_id.split(" | ")[0].strip()
    group_column = (results.get("metadata") or {}).get("group_column")
    has_group_rows = bool(group_column) and group_column in test_data.columns
    nested_prefix = f"{wflow_id}__"
    is_nested = any(str(key).startswith(nested_prefix) for key in fitted_wfs)

    wf_fit = fitted_wfs.get(model_id)
    if wf_fit is None and not is_nested:
        wf_fit = fitted_wfs.get(wflow_id)
    if wf_fit is None:
        # Try matching by key prefix (nested mode stores as "wf_id__group")
        for key, fit in fitted_wfs.items():
            if str(key).startswith(model_id):
                wf_fit = fit
                break

    if not group:
        pooled = bool(group_column) and not is_nested and wf_fit is not None
        return wf_fit, test_data, pooled, ("all_groups" if pooled else None)

    group_rows = (
        test_data[test_data[group_column].astype(str) == str(group)] if has_group_rows else None
    )
    own_fit = fitted_wfs.get(f"{nested_prefix}{group}")
    if own_fit is not None:
        if group_rows is None or group_rows.empty:
            evaluation = getattr(getattr(own_fit, "fit", None), "evaluation_data", None) or {}
            group_rows = evaluation.get("original_test_data")
        if not isinstance(group_rows, pd.DataFrame) or group_rows.empty:
            return None, test_data, False, None
        return own_fit, group_rows, False, None

    if is_nested or wf_fit is None or (group_rows is not None and group_rows.empty):
        raise HTTPException(
            status_code=404,
            detail=f"Group '{group}' has no fit and no test rows for model '{model_id}'.",
        )
    if group_rows is None:
        # The stored test rows carry no group column: every group's rows.
        return wf_fit, test_data, True, "all_groups"
    return wf_fit, group_rows, True, "group"


def _compute_pdp_from_model(
    wf_fit, test_data: pd.DataFrame, variable: str, n_grid: int = 30, include_ice: bool = False
) -> Optional[dict]:
    """Compute PDP (and optionally ICE) from a fitted workflow and test data."""
    try:
        # Sample data if too large
        sample_size = min(200, len(test_data))
        sample_df = (
            test_data.sample(n=sample_size, random_state=42)
            if len(test_data) > sample_size
            else test_data.copy()
        )

        if variable not in sample_df.columns:
            return None

        # Create grid of values for the variable
        var_values = sample_df[variable].dropna()
        if len(var_values) == 0:
            return None

        # Use quantile-based grid to avoid outlier-driven distortion
        grid = np.linspace(var_values.quantile(0.02), var_values.quantile(0.98), n_grid)

        # Compute partial dependence: for each grid value, set all rows to that value and predict.
        # A grid point whose predict() call fails has NO genuine y-value -- it must be
        # dropped, never fabricated (carrying forward the previous point, or hardcoding
        # 0.0, would silently misrepresent the curve while still claiming
        # approximation=False downstream).
        ice_lines = []
        pdp_values = []
        valid_x_values = []
        failed_points = 0

        for i, g_val in enumerate(grid):
            modified = sample_df.copy()
            modified[variable] = g_val
            try:
                preds = wf_fit.predict(modified)
                pred_col = ".pred" if ".pred" in preds.columns else preds.columns[0]
                pred_vals = preds[pred_col].values
                pdp_values.append(float(np.nanmean(pred_vals)))
                valid_x_values.append(float(g_val))
                if include_ice:
                    ice_lines.append(pred_vals.tolist()[:20])  # Keep first 20 for ICE
            except Exception as point_exc:
                failed_points += 1
                logger.warning(
                    f"PDP grid point {i} (variable={variable!r}, value={g_val!r}) failed to "
                    f"predict and was dropped from the curve rather than fabricated: {point_exc}"
                )

        if not pdp_values:
            # Every grid point failed -- there is nothing genuine to return.
            return None

        result = {
            "x_values": valid_x_values,
            "y_values": pdp_values,
        }
        if failed_points:
            result["failed_points"] = failed_points
        if include_ice and ice_lines:
            # Transpose: ice_lines[grid_point][instance] -> ice_lines[instance][grid_point].
            # ice_lines only contains successful grid points, so it stays index-aligned
            # with x_values/y_values above.
            n_instances = min(20, len(ice_lines[0])) if ice_lines else 0
            result["ice_lines"] = [
                [ice_lines[g][inst] for g in range(len(ice_lines))] for inst in range(n_instances)
            ]
        return result
    except Exception as e:
        logger.warning(f"PDP computation from model failed: {e}")
        return None


def _compute_ale_from_model(
    wf_fit, test_data: pd.DataFrame, variable: str, n_bins: int = 20
) -> Optional[dict]:
    """Compute ALE (Accumulated Local Effects) from a fitted workflow and test data."""
    try:
        sample_size = min(500, len(test_data))
        sample_df = (
            test_data.sample(n=sample_size, random_state=42)
            if len(test_data) > sample_size
            else test_data.copy()
        )

        if variable not in sample_df.columns:
            return None

        var_values = sample_df[variable].dropna().sort_values()
        if len(var_values) < 10:
            return None

        # Create quantile-based bin edges
        bin_edges = np.quantile(var_values, np.linspace(0, 1, n_bins + 1))
        bin_edges = np.unique(bin_edges)  # Remove duplicates
        if len(bin_edges) < 3:
            return None

        ale_values = []
        bin_centers = []

        for i in range(len(bin_edges) - 1):
            lower, upper = bin_edges[i], bin_edges[i + 1]
            # Select data points in this bin
            mask = (sample_df[variable] >= lower) & (sample_df[variable] <= upper)
            bin_data = sample_df[mask]

            if len(bin_data) == 0:
                continue

            try:
                # Predict with lower and upper boundary values
                data_lower = bin_data.copy()
                data_upper = bin_data.copy()
                data_lower[variable] = lower
                data_upper[variable] = upper

                preds_lower = wf_fit.predict(data_lower)
                preds_upper = wf_fit.predict(data_upper)

                pred_col_l = ".pred" if ".pred" in preds_lower.columns else preds_lower.columns[0]
                pred_col_u = ".pred" if ".pred" in preds_upper.columns else preds_upper.columns[0]

                # ALE: average of (f(upper) - f(lower)) for points in bin
                local_effect = float(
                    np.nanmean(preds_upper[pred_col_u].values - preds_lower[pred_col_l].values)
                )
                ale_values.append(local_effect)
                bin_centers.append(float((lower + upper) / 2))
            except Exception:
                continue

        if not ale_values:
            return None

        # Accumulate effects
        accumulated = np.cumsum(ale_values)
        # Center: subtract mean
        accumulated = accumulated - np.mean(accumulated)

        return {
            "x_values": bin_centers,
            "y_values": accumulated.tolist(),
        }
    except Exception as e:
        logger.warning(f"ALE computation from model failed: {e}")
        return None


# Results cache to avoid repeated disk reads
# Stores (timestamp, results) tuples for cache eviction
_results_cache: Dict[str, tuple] = {}  # job_id -> (timestamp, results)
# Plain-def routes (PDP, conformal, prediction intervals, ...) read the cache
# from thread-pool workers while async routes read it on the event loop, so
# every lookup, insert and eviction in ``_load_results`` holds this lock. The
# file is parsed outside it.
_results_cache_lock = threading.RLock()
_CACHE_TTL_SECONDS = settings.RESULTS_CACHE_TTL


def _cleanup_cache():
    """Evict expired entries from the cache."""
    import time

    current_time = time.time()

    # Remove entries older than TTL
    with _results_cache_lock:
        expired_keys = [
            key
            for key, (timestamp, _) in list(_results_cache.items())
            if current_time - timestamp > _CACHE_TTL_SECONDS
        ]
        for key in expired_keys:
            _results_cache.pop(key, None)
        _prune_outputs_index_cache()


# Per-job values derived from the outputs list (filter indexes, the /stats
# wflow_id -> model_id map, the /metadata scan). Each is computed lazily on the
# first request that needs it and reused afterwards, so a 300k-row job is no
# longer walked once per filter per request.
#
# job_id -> (outputs_list, {name: derived_value}). The outputs list itself is
# stored so a lookup can check identity (``entry[0] is outputs``): a reloaded,
# re-imported or test-patched results dict carries a different list object, and
# its derived values are rebuilt instead of served stale.
_outputs_index_cache: Dict[str, tuple] = {}

_OUTPUT_FILTER_FIELDS = ("model", "group", "split")


def _prune_outputs_index_cache(keep: Optional[str] = None) -> None:
    """Drop derived entries whose job is no longer in the results cache."""
    for key in list(_outputs_index_cache):
        if key != keep and key not in _results_cache:
            _outputs_index_cache.pop(key, None)


def _outputs_derived(job_id: str, outputs: list, name: str, builder):
    """Return ``builder(outputs)``, computed once per (job, outputs list)."""
    _prune_outputs_index_cache(keep=job_id)
    entry = _outputs_index_cache.get(job_id)
    if entry is None or entry[0] is not outputs:
        entry = (outputs, {})
        _outputs_index_cache[job_id] = entry
    derived = entry[1]
    if name not in derived:
        derived[name] = builder(outputs)
    return derived[name]


def _build_output_filter_index(outputs: list) -> Optional[Dict[str, Dict[Any, List[int]]]]:
    """Map each filter field's value to the ascending positions of its rows.

    Returns ``None`` when the rows cannot be indexed (a non-dict row or an
    unhashable value); callers then fall back to the plain list scan, which
    keeps the original behaviour for those malformed results exactly.
    """
    index: Dict[str, Dict[Any, List[int]]] = {f: {} for f in _OUTPUT_FILTER_FIELDS}
    by_model = index["model"]
    by_group = index["group"]
    by_split = index["split"]
    try:
        for i, o in enumerate(outputs):
            get = o.get
            by_model.setdefault(get("model"), []).append(i)
            by_group.setdefault(get("group"), []).append(i)
            by_split.setdefault(get("split"), []).append(i)
    except (AttributeError, TypeError):
        return None
    return index


def _filter_outputs(
    job_id: str,
    outputs: list,
    model: Optional[str],
    group: Optional[str],
    split: Optional[str],
) -> list:
    """Rows matching every given filter, in their original order.

    Same result as applying ``[o for o in outputs if o.get(field) == value]``
    for model, then group, then split: the smallest matching index list is
    taken, and the other filters are checked on those rows only.
    """
    filters = [(f, v) for f, v in zip(_OUTPUT_FILTER_FIELDS, (model, group, split)) if v]
    if not filters:
        return outputs

    index = _outputs_derived(job_id, outputs, "filter_index", _build_output_filter_index)
    if index is None:
        for field, value in filters:
            outputs = [o for o in outputs if o.get(field) == value]
        return outputs

    candidates = sorted(((index[f].get(v, ()), f, v) for f, v in filters), key=lambda c: len(c[0]))
    positions = candidates[0][0]
    rest = [(f, v) for _, f, v in candidates[1:]]
    if not rest:
        return [outputs[i] for i in positions]
    selected = []
    for i in positions:
        o = outputs[i]
        if all(o.get(f) == v for f, v in rest):
            selected.append(o)
    return selected


def _parse_results_file(result_path: Path) -> Dict[str, Any]:
    """Parse a results JSON file, preferring orjson.

    orjson rejects some inputs the stdlib parser accepts, most commonly the
    bare ``NaN`` tokens in files saved by the old ``json.dump`` path. Those
    files (and every file when orjson is missing) are read exactly as before,
    with ``json.load``, so the parsed values are unchanged.
    """
    if orjson is not None:
        with open(result_path, "rb") as f:
            raw = f.read()
        try:
            return orjson.loads(raw)
        except orjson.JSONDecodeError:
            pass
    with open(result_path, "r") as f:
        return json.load(f)


def _normalize_stats_tables(results: Dict[str, Any]) -> None:
    """Make ``stats`` / ``model_stats`` of a parsed results file usable, in place.

    Shared by ``_load_results`` and the run-history listing, so both read a
    stored run's stats the same way.
    """
    # Quick win #8: re-inflate the model_stats / stats alias. The executor
    # writes `model_stats: None` when model_stats was a byte-identical alias
    # of stats (it dedups only that identity case), so the saved JSON is
    # smaller and cheaper to re-parse. Restore the alias as early as possible
    # — BEFORE the normalization below — so every downstream endpoint and all
    # existing normalization logic see model_stats exactly as before. When the
    # executor genuinely diverged the two (CV / tuned paths), model_stats is a
    # real list on disk and this no-ops.
    if results.get("model_stats") is None and results.get("stats") is not None:
        results["model_stats"] = results["stats"]

    # Normalize results - convert model_stats to stats format if needed
    if not results.get("stats") and results.get("model_stats"):
        # Only label as "cv" when actual cross-validation was performed.
        # Plain fit_nested()/fit_global() produce per-group stats, not CV fold metrics.
        metadata = results.get("metadata", {})
        tuning_method = metadata.get("tuning_method", "none")
        has_cv = tuning_method not in ("none", "", None)
        results["stats"] = _convert_model_stats_to_stats(results["model_stats"], is_cv=has_cv)

    # Backfill: if stats exists but has no CV entries, merge them from model_stats
    stats = results.get("stats")
    model_stats = results.get("model_stats")
    if stats and model_stats:
        has_cv_in_stats = any(s.get("split") == "cv" for s in stats)
        if not has_cv_in_stats:
            cv_entries = [ms for ms in model_stats if ms.get("split") == "cv"]
            if cv_entries:
                converted = _convert_model_stats_to_stats(cv_entries, is_cv=True)
                results["stats"] = stats + converted


def _load_results(job_id: str) -> Dict[str, Any]:
    """Load results from disk or cache."""
    import time

    validate_safe_id(job_id, "job_id")

    # Check cache first
    with _results_cache_lock:
        cached = _results_cache.get(job_id)
        if cached is not None:
            _, results = cached
            # Update access time (LRU behavior)
            _results_cache[job_id] = (time.time(), results)
            return results

    # Load from disk
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)

    if not result_path.exists():
        logger.error(f"Results not found for job {job_id}")
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for job {job_id}. The workflow may still be running or may have failed.",
        )

    try:
        results = _parse_results_file(result_path)
    except json.JSONDecodeError as e:
        logger.error(f"Corrupt results JSON for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Results file for job {job_id} is corrupt and cannot be read.",
        )
    except (FileNotFoundError, PermissionError) as e:
        logger.error(f"Cannot access results file for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Cannot access results file: {e}")

    try:
        _normalize_stats_tables(results)

        # Sanitize epoch-zero dates from buggy SARIMAX outputs
        _sanitize_epoch_dates(results)

        # Cache the results with timestamp
        with _results_cache_lock:
            _cleanup_cache()  # Clean up before adding new entry
            _results_cache[job_id] = (time.time(), results)
        return results

    except Exception as e:
        logger.error(f"Failed to process results for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process results: {e}")


# A date string inside the first second of 1970-01-01 (UTC), with its
# sub-second digits captured: "1970-01-01", "1970-01-01T00:00:00",
# "1970-01-01T00:00:00.000000007".
_EPOCH_FIRST_SECOND = re.compile(r"^1970-01-01(?:[T ]00:00:00(?:\.(\d+))?)?(?:Z|\+00:00)?$")


def _sanitize_epoch_dates(results: Dict[str, Any]) -> None:
    """Null the dates a legacy bug wrote from an integer row index.

    Buggy SARIMAX outputs stored the integer index as the date. Read as a
    timestamp, row ``i`` became ``i`` nanoseconds after 1970-01-01, so such a
    series shows up either as numbers or as strings that differ only in their
    sub-second digits. Those dates are replaced with None so the frontend can
    handle them gracefully.

    A date is treated as that bug's output only on this evidence:

    - it is a number (a row index, not a timestamp); or
    - it is a nanosecond offset inside the first second of 1970-01-01; or
    - it is exactly 1970-01-01T00:00:00 and another row of the same series
      (model and group) is such an offset, which makes it row 0 of the index.

    A real observation dated 1970-01-01 (the first month of a monthly series,
    an hour of that day) is none of these and keeps its date.
    """
    outputs = results.get("outputs")
    if not outputs or not isinstance(outputs, list):
        return

    # Per series: the rows dated exactly at the epoch, and whether any row of
    # the series is a sub-second offset from it.
    epoch_rows: Dict[Any, List[Dict[str, Any]]] = {}
    offset_series = set()

    for row in outputs:
        date_val = row.get("date")
        if date_val is None:
            continue
        if isinstance(date_val, (int, float)):
            if -1 < date_val < 1_000_000:
                row["date"] = None
            continue
        if not isinstance(date_val, str) or not date_val.startswith("1970-01-01"):
            continue
        match = _EPOCH_FIRST_SECOND.match(date_val)
        if match is None:
            continue
        series = (
            str(row.get("model_id") or row.get("wflow_id") or row.get("model")),
            str(row.get("group")),
        )
        fraction = match.group(1)
        if fraction and int(fraction) > 0:
            row["date"] = None
            offset_series.add(series)
        else:
            epoch_rows.setdefault(series, []).append(row)

    for series in offset_series:
        for row in epoch_rows.get(series, []):
            row["date"] = None


def _sanitize_nonfinite(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN / +Inf / -Inf) with None.

    Mirrors the frontend ``sanitizeResultJson`` util, which strips bare
    ``NaN`` / ``Infinity`` value tokens from result exports so they parse as
    valid JSON. On the backend we operate on already-parsed Python objects, so
    the equivalent is to convert non-finite floats to ``None`` (JSON ``null``)
    before persisting — this keeps the stored file strictly RFC-8259 valid and
    therefore round-trippable by the GET route's ``json.load``.

    No fabrication: a missing/invalid number becomes an explicit ``null``, never
    a made-up value.
    """
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {k: _sanitize_nonfinite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in value]
    return value


def _sanitize_result_json(results: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize an imported result payload prior to persistence.

    Reuses the same cleaning the GET path applies on load:
    1. ``_sanitize_nonfinite`` — converts NaN/Inf floats to ``None`` so the
       stored JSON is valid (parity with the frontend ``sanitizeResultJson``).
    2. ``_sanitize_epoch_dates`` — nulls the integer-index dates (numbers and
       nanosecond offsets from 1970-01-01) of legacy buggy SARIMAX outputs.

    Returns the sanitized dict (mutates a fresh copy; the input is left intact).
    """
    sanitized = _sanitize_nonfinite(results)
    if not isinstance(sanitized, dict):
        # Caller-level validation guarantees a dict, but stay defensive.
        raise HTTPException(
            status_code=400,
            detail="Result payload must be a JSON object.",
        )
    _sanitize_epoch_dates(sanitized)
    return sanitized


def _convert_model_stats_to_stats(
    model_stats: List[Dict[str, Any]],
    is_cv: bool = False,
) -> List[Dict[str, Any]]:
    """Convert model_stats format (from WorkflowSetResults) to stats format expected by frontend.

    Args:
        model_stats: Raw model_stats dicts from the executor.
        is_cv: Whether actual cross-validation was performed. When True, metrics
            are labelled with split="cv". When False (plain fit_nested/fit_global),
            metrics keep their original split or default to "train".
    """
    stats = []
    for ms in model_stats:
        # model_stats has: wflow_id, metric, mean, std, n, preprocessor, model, group (optional)
        # stats expects: metric, value, split, model, wflow_id, group, model_id
        wflow_id = ms.get("wflow_id", "workflow_1")
        model = ms.get("model", "unknown")
        metric = ms.get("metric", "rmse")
        value = ms.get("mean", ms.get("value", 0))
        group = ms.get("group")

        # Create a model_id from available info - do NOT include group
        # Group is a separate filter dimension, not part of the model identity
        model_id = f"{wflow_id} | {model}"

        # Only label as "cv" when actual cross-validation was performed.
        # For plain grouped results (fit_nested/fit_global without CV), preserve
        # the original split value or default to "train".
        if is_cv:
            split = "cv"
        else:
            split = ms.get("split", "train")

        stats.append(
            {
                "metric": metric,
                "value": value,
                "split": split,
                "model": model,
                "wflow_id": wflow_id,
                "group": group,
                "model_id": model_id,
                "std": ms.get("std"),
                "n": ms.get("n"),
            }
        )

    return stats


@router.post("/import", response_model=ImportResultResponse)
async def import_results(request: ImportResultRequest) -> ImportResultResponse:
    """Import a result JSON payload and persist it for later retrieval (BR1).

    The payload is sanitized (non-finite floats -> null, epoch-zero dates ->
    null) and written to ``RESULTS_DIR/<job_id>.json``. After import the result
    is retrievable through the existing ``GET /api/results/{job_id}`` route.

    Idempotent: re-importing the same ``job_id`` overwrites the stored file
    (upsert semantics).

    Errors:
        400 — invalid ``job_id`` (empty / path traversal / bad format) or a
              non-object ``result_json``.
        500 — the file could not be written to disk.
    """
    # 1. Validate the id (rejects path traversal, enforces safe charset).
    job_id = validate_safe_id(request.job_id, "job_id")

    # 2. Sanitize the payload so the persisted file is valid, round-trippable JSON.
    sanitized = _sanitize_result_json(request.result_json)

    # 3. Resolve a destination strictly inside RESULTS_DIR (defence in depth).
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)

    # 4. Persist to disk.
    try:
        settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w") as f:
            json.dump(sanitized, f, indent=2)
    except (OSError, TypeError, ValueError) as e:
        logger.error(f"Failed to write imported results for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to store imported results: {e}",
        )

    # 5. Invalidate any cached copy so the next GET reads the freshly imported file.
    _results_cache.pop(job_id, None)

    logger.info(f"Imported results for job {job_id} ({result_path})")
    return ImportResultResponse(
        job_id=job_id,
        status="imported",
        message=f"Results imported and stored for job '{job_id}'.",
    )


@router.get("/{job_id}")
async def get_results(job_id: str) -> Dict[str, Any]:
    """Get complete workflow results including outputs, coefficients, stats, and metadata."""
    results = _load_results(job_id)
    return results


# Files a run leaves in RESULTS_DIR beside ``{job_id}.json``: the fitted
# workflows, the nested fits, the held-out rows, and the pre-``_fitted`` pickle
# name the Story route still reads.
_RUN_ARTEFACT_SUFFIXES = ("_fitted.pkl", "_nested.pkl", "_testdata.parquet", ".pkl")
_UNFINISHED_JOB_STATUSES = ("pending", "running")


def _forget_job_in_memory(job_id: str) -> None:
    """Drop every in-process cache entry that belongs to ``job_id``."""
    from api.routes import whatif as whatif_routes
    from services import shap_on_demand

    _results_cache.pop(job_id, None)
    _outputs_index_cache.pop(job_id, None)
    for key in [k for k in list(_shap_frame_cache) if k[0] == job_id]:
        _shap_frame_cache.pop(key, None)
    whatif_routes._fitted_wf_cache.pop(job_id, None)
    with shap_on_demand._cache_lock:
        for key in [k for k in shap_on_demand._cache if k[0] == job_id]:
            del shap_on_demand._cache[key]


@router.delete("/{job_id}")
async def delete_results(job_id: str) -> Dict[str, Any]:
    """Delete a run: its result file, its sibling artefacts and its caches.

    Removes ``{job_id}.json``, ``{job_id}_fitted.pkl``, ``{job_id}_nested.pkl``,
    ``{job_id}_testdata.parquet``, the run-history summary
    ``_run_index/{job_id}.json`` and the job-store entry. Models saved from the
    run (``saved_models/``) are copies and are kept.

    Errors:
        400: invalid ``job_id`` (empty, path traversal, bad format).
        404: no result file and no job-store entry for ``job_id``.
        409: the job is still pending or running; cancel it or wait for it.
    """
    from api.routes import workflow as workflow_routes
    from services.run_history import index_dir

    job_id = validate_safe_id(job_id, "job_id")
    results_dir = settings.RESULTS_DIR
    result_path = validate_path_within_directory(results_dir / f"{job_id}.json", results_dir)

    removed: List[str] = []
    with workflow_routes._jobs_lock:
        job = workflow_routes._jobs.get(job_id)
        if job is not None and job.get("status") in _UNFINISHED_JOB_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Job {job_id} is still {job.get('status')}. "
                    "Cancel it or wait for it to finish, then delete it."
                ),
            )
        if job is None and not result_path.is_file():
            raise HTTPException(status_code=404, detail=f"Results not found for job {job_id}.")

        candidates = [result_path]
        candidates += [
            validate_path_within_directory(results_dir / f"{job_id}{suffix}", results_dir)
            for suffix in _RUN_ARTEFACT_SUFFIXES
        ]
        index_root = index_dir(results_dir)
        candidates.append(validate_path_within_directory(index_root / f"{job_id}.json", index_root))
        try:
            for path in candidates:
                if path.is_file():
                    path.unlink()
                    removed.append(str(path.relative_to(results_dir.resolve())))
        except OSError as e:
            logger.error(f"Failed to delete results for {job_id}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to delete results: {e}")
        finally:
            # Whatever was removed, nothing cached may outlive the files.
            _forget_job_in_memory(job_id)

        if job is not None:
            workflow_routes._jobs.pop(job_id, None)
            workflow_routes._job_subscribers.pop(job_id, None)
            workflow_routes._persist_jobs()

    logger.info(f"Deleted results for job {job_id}: {removed}")
    return {"job_id": job_id, "status": "deleted", "removed": removed}


@router.get("/{job_id}/outputs")
async def get_outputs(
    job_id: str,
    model: Optional[str] = None,
    group: Optional[str] = None,
    split: Optional[str] = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100000, le=500000),
) -> OutputsResponse:
    """Get outputs rows with optional filtering and offset/limit pagination.

    The frontend can lazy-page by issuing repeated requests with an advancing
    ``offset`` instead of pulling the entire outputs array (potentially 100k+
    rows) in one shot. ``total`` reports the filtered row count so the caller
    knows when it has paged through everything.

    Backward compatible: omitting ``offset`` (default 0) reproduces the legacy
    "first ``limit`` rows" behaviour exactly.
    """
    results = _load_results(job_id)
    outputs = results.get("outputs", [])

    # Apply filters through the per-job row index (built once per job).
    outputs = _filter_outputs(job_id, outputs, model, group, split)

    total = len(outputs)

    # Window: offset + limit. Slicing a list is O(page) once offset is applied.
    page = outputs[offset : offset + limit]

    # Derive columns from the full filtered set's first row when the page is
    # empty (e.g. offset past the end) so the schema is still reported.
    if page:
        columns = list(page[0].keys())
    elif outputs:
        columns = list(outputs[0].keys())
    else:
        columns = []

    # Fast path: serialize with orjson and return the bytes directly. This
    # skips the pydantic validation copy of every row (OutputsResponse init)
    # and pydantic's JSON encoder. For values parsed from a results file
    # (str / int / float / bool / None / list / str-keyed dict) the bytes match
    # pydantic's output, including NaN/Inf -> null; test_results_large_outputs
    # checks this. Rows that are not plain dicts, or values orjson refuses
    # (ints beyond 64 bits, lone surrogates), take the original pydantic path.
    if orjson is not None and all(type(o) is dict for o in page):
        try:
            body = orjson.dumps(
                {
                    "file_id": job_id,
                    "rows": len(page),
                    "data": page,
                    "columns": columns,
                    "total": total,
                    "offset": offset,
                    "limit": limit,
                }
            )
        except (orjson.JSONEncodeError, TypeError):
            body = None
        if body is not None:
            return Response(content=body, media_type="application/json")

    return OutputsResponse(
        file_id=job_id,
        rows=len(page),
        data=page,
        columns=columns,
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get("/{job_id}/coefficients")
async def get_coefficients(
    job_id: str,
    model: Optional[str] = None,
    group: Optional[str] = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=500000, le=500000),
) -> List[Dict[str, Any]]:
    """Get coefficients rows with optional filtering and offset/limit pagination.

    Returns a bare JSON array (unchanged top-level shape) so existing callers
    that read the response as ``CoefficientRow[]`` keep working. ``offset`` /
    ``limit`` let the frontend lazy-page large coefficient tables instead of
    pulling every row; their defaults (offset 0, limit 500000) reproduce the
    legacy "return all" behaviour for any realistic coefficient count.

    Pagination metadata (filtered total + window) is exposed via response
    headers so the array body stays backward compatible:
      - ``X-Total-Count``: filtered row count before paging
      - ``X-Offset`` / ``X-Limit``: the applied window
    """
    results = _load_results(job_id)
    coefficients = results.get("coefficients", [])

    if model:
        coefficients = [c for c in coefficients if c.get("model") == model]
    if group:
        coefficients = [c for c in coefficients if c.get("group") == group]

    total = len(coefficients)
    page = coefficients[offset : offset + limit]

    return JSONResponse(
        content=jsonable_encoder(page),
        headers={
            "X-Total-Count": str(total),
            "X-Offset": str(offset),
            "X-Limit": str(limit),
        },
    )


def _build_stats_model_id_maps(outputs: list) -> Tuple[Dict[str, str], set]:
    """One pass over outputs: wflow_id -> (last) model_id, plus all model_ids."""
    wflow_to_model_id: Dict[str, str] = {}
    for o in outputs:
        wf = o.get("wflow_id", "")
        mid = o.get("model_id", "")
        if wf and mid and wf != mid:
            wflow_to_model_id[wf] = mid
    output_model_ids: set = set()
    if wflow_to_model_id:
        output_model_ids = {o.get("model_id") for o in outputs}
    return wflow_to_model_id, output_model_ids


@router.get("/{job_id}/stats")
async def get_stats(
    job_id: str,
    model: Optional[str] = None,
    group: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Get stats DataFrame."""
    results = _load_results(job_id)
    stats = results.get("stats", [])

    # Backfill: CV stats may use wflow_id as model_id (e.g., "Basic Recipe_ARIMA")
    # instead of the full model_id (e.g., "Basic Recipe_ARIMA | arima_reg").
    # Remap orphaned model_ids to match the output model_id pattern.
    outputs = results.get("outputs", [])
    if outputs:
        # Both maps depend only on outputs, so they are built once per job.
        wflow_to_model_id, output_model_ids = _outputs_derived(
            job_id, outputs, "stats_model_id_maps", _build_stats_model_id_maps
        )
        if wflow_to_model_id:
            for s in stats:
                sid = s.get("model_id", "")
                if sid and sid not in output_model_ids and sid in wflow_to_model_id:
                    s["model_id"] = wflow_to_model_id[sid]

    if model:
        stats = [s for s in stats if s.get("model") == model]
    if group:
        stats = [s for s in stats if s.get("group") == group]

    return stats


@router.get("/{job_id}/models")
async def list_models(job_id: str) -> List[ModelInfo]:
    """List all models in results."""
    results = _load_results(job_id)

    # Get unique models
    seen = set()
    models = []
    for s in results.get("stats", []):
        model_id = s["model_id"]
        if model_id not in seen:
            seen.add(model_id)
            formula = None
            for stat in results["stats"]:
                if stat["model_id"] == model_id and stat["metric"] == "formula":
                    formula = stat["value"]
                    break

            models.append(
                ModelInfo(
                    model_id=model_id,
                    model_type=s["model"],
                    workflow=s["wflow_id"],
                    group=s.get("group"),
                    formula=formula,
                )
            )

    return models


@router.get("/{job_id}/groups")
async def list_groups(job_id: str) -> List[str]:
    """List all groups in results."""
    results = _load_results(job_id)
    groups = set()
    for s in results.get("stats", []):
        if s.get("group"):
            groups.add(s["group"])
    return sorted(list(groups))


@router.get("/{job_id}/workflows")
async def list_workflows(job_id: str) -> List[str]:
    """List all workflows in results."""
    results = _load_results(job_id)
    workflows = set()
    for s in results.get("stats", []):
        if s.get("wflow_id"):
            workflows.add(s["wflow_id"])
    return sorted(list(workflows))


@router.get("/{job_id}/shap/{model_id}")
async def get_shap_values(
    job_id: str,
    model_id: str,
    group: Optional[str] = None,
) -> SHAPResponse:
    """Get SHAP values for a model."""
    results = _load_results(job_id)
    shap_data = results.get("shap_values", [])

    if shap_data:
        # Filter by model_id — handle format mismatch: SHAP stores wflow_id
        # (e.g. "Basic Recipe_Linear Regression") but frontend sends pipe-format
        # model_id (e.g. "Basic Recipe_Linear Regression | linear_reg")
        wflow_id_part = model_id.split(" | ")[0].strip() if " | " in model_id else model_id
        model_shap = [
            s
            for s in shap_data
            if s.get("model_id") == model_id
            or s.get("wflow_id") == model_id
            or s.get("wflow_id") == wflow_id_part
            or s.get("model_id") == wflow_id_part
        ]

        # The group's own rows, else the pooled model's rows of that group.
        all_model_shap = model_shap
        model_shap, _pooled = shap_rows_for_group(
            all_model_shap, group, shap_run_groups(results) if group else None
        )

        if model_shap:
            # Group by observation to create matrix format
            # SHAP data has: observation_id, variable, shap_value, abs_shap, feature_value, base_value, prediction
            from collections import defaultdict

            obs_shap = defaultdict(dict)
            features_set = set()
            base_value = None

            for row in model_shap:
                obs_id = row.get("observation_id", 0)
                variable = row.get("variable", "unknown")
                shap_value = row.get("shap_value", 0)
                features_set.add(variable)
                obs_shap[obs_id][variable] = shap_value
                if base_value is None:
                    base_value = row.get("base_value", 0)

            features = sorted(list(features_set))
            values = []

            for obs_id in sorted(obs_shap.keys()):
                obs_values = [float(obs_shap[obs_id].get(f, 0)) for f in features]
                values.append(obs_values)

            return SHAPResponse(
                model=model_id,
                features=features,
                values=values,
                base_value=float(base_value or 0),
            )

    # No SHAP values for this model: say why (missing shap package, not
    # requested, or the recorded per-model failure).
    if not shap_data:
        detail = describe_missing_shap(results)
    else:
        detail = shap_missing_rows_detail(results, all_model_shap, model_id, group)
    raise HTTPException(status_code=404, detail=detail)


@router.get("/{job_id}/pdp/{model_id}")
def get_pdp_data(
    job_id: str,
    model_id: str,
    variable: str,
    include_ice: bool = False,
    plot_type: str = "PDP",
    group: Optional[str] = None,
) -> PDPResponse:
    """Get partial dependence or ALE plot data.

    Computes PDP/ICE/ALE from a fitted model + test data when available.
    Falls back to output binning or coefficient-based estimation.

    Args:
        plot_type: "PDP", "ICE", or "ALE" (determines computation method)
        group: the selected group. A nested run uses that group's own fit; a
            pooled fit (global, or standard on panel data) is evaluated on the
            group's test rows.
    """
    results = _load_results(job_id)
    outputs = results.get("outputs", [])
    coefficients = results.get("coefficients", [])
    scope: Dict[str, Any] = {"group": group, "pooled": False, "pooled_scope": None}

    # Strategy 1: Use persisted fitted model + test data for proper PDP/ALE
    fitted_wfs = _load_fitted_workflows(job_id)
    test_data = _load_test_data(job_id)

    if fitted_wfs and test_data is not None and len(test_data) > 0:
        wf_fit, pdp_rows, pooled, pooled_scope = _pdp_fit_and_rows(
            fitted_wfs, test_data, results, model_id, group
        )
        scope.update(pooled=pooled, pooled_scope=pooled_scope)

        if wf_fit is not None and variable in pdp_rows.columns:
            if plot_type == "ALE":
                ale_result = _compute_ale_from_model(wf_fit, pdp_rows, variable)
                if ale_result:
                    return PDPResponse(
                        model=model_id,
                        variable=variable,
                        x_values=ale_result["x_values"],
                        y_values=ale_result["y_values"],
                        ice_lines=None,
                        approximation=False,
                        method="model_ale",
                        **scope,
                        **relationship_context(
                            wf_fit, pdp_rows, variable, "ALE", sample_size=500, n_bins=20
                        ),
                    )
            else:
                pdp_result = _compute_pdp_from_model(
                    wf_fit,
                    pdp_rows,
                    variable,
                    include_ice=(include_ice or plot_type == "ICE"),
                )
                if pdp_result:
                    if pdp_result.get("failed_points"):
                        logger.warning(
                            f"PDP for job={job_id} model={model_id} variable={variable}: "
                            f"{pdp_result['failed_points']} of {len(pdp_result['x_values']) + pdp_result['failed_points']} "
                            "grid points failed to predict and were dropped (not fabricated)."
                        )
                    return PDPResponse(
                        model=model_id,
                        variable=variable,
                        x_values=pdp_result["x_values"],
                        y_values=pdp_result["y_values"],
                        ice_lines=pdp_result.get("ice_lines"),
                        approximation=False,
                        method="model_pdp",
                        **scope,
                        **relationship_context(
                            wf_fit,
                            pdp_rows,
                            variable,
                            "ICE" if plot_type == "ICE" else "PDP",
                            sample_size=200,
                        ),
                    )

    # The estimates below are not computed on the stored test rows, so they
    # name the model (pooled or not) without claiming which rows it was run on.
    scope["pooled_scope"] = None

    # Strategy 2: Use outputs if they contain the variable
    model_outputs = [
        o for o in outputs if o.get("model_id") == model_id or o.get("wflow_id") == model_id
    ]

    # Fall back to partial matching for nested models (key format: "wf_id__group")
    if not model_outputs:
        model_outputs = [
            o
            for o in outputs
            if model_id in str(o.get("model_id", ""))
            or model_id in str(o.get("wflow_id", ""))
            or str(o.get("model_id", "")) in model_id
            or str(o.get("wflow_id", "")) in model_id
        ]

    # A group's curve comes from that group's own rows when the run has them.
    if group:
        group_outputs = [o for o in model_outputs if str(o.get("group")) == str(group)]
        if group_outputs:
            model_outputs = group_outputs

    # Check variable exists across any output row (not just first)
    has_variable = model_outputs and any(variable in o for o in model_outputs[:10])

    if model_outputs and has_variable:
        df = pd.DataFrame(model_outputs)

        pred_col = ".pred" if ".pred" in df.columns else "fitted"
        if pred_col not in df.columns:
            pred_col = next(
                (c for c in df.columns if "pred" in c.lower() or "fitted" in c.lower()), None
            )

        if pred_col and variable in df.columns:
            df_clean = df[[variable, pred_col]].dropna()

            if len(df_clean) > 10:
                n_bins = min(20, len(df_clean) // 5)
                df_clean = df_clean.copy()
                df_clean["bin"] = pd.qcut(df_clean[variable], q=n_bins, duplicates="drop")

                if plot_type == "ALE":
                    # ALE from outputs: compute accumulated local effects by binning
                    # Sort by variable value and compute first-differences between bin means
                    grouped = (
                        df_clean.groupby("bin", observed=True)
                        .agg({variable: "mean", pred_col: "mean"})
                        .sort_values(variable)
                    )

                    bin_centers = grouped[variable].tolist()
                    bin_preds = grouped[pred_col].tolist()

                    # Compute local effects (differences between consecutive bins)
                    ale_values = [0.0]  # first bin is baseline
                    for i in range(1, len(bin_preds)):
                        ale_values.append(bin_preds[i] - bin_preds[i - 1])

                    # Accumulate and center
                    accumulated = np.cumsum(ale_values)
                    accumulated = accumulated - np.mean(accumulated)

                    return PDPResponse(
                        model=model_id,
                        variable=variable,
                        x_values=[float(x) for x in bin_centers],
                        y_values=[float(y) for y in accumulated],
                        ice_lines=None,
                        approximation=True,
                        method="binned_outputs",
                        **scope,
                    )

                grouped = (
                    df_clean.groupby("bin", observed=True)
                    .agg({variable: "mean", pred_col: "mean"})
                    .sort_values(variable)
                )

                x_values = grouped[variable].tolist()
                y_values = grouped[pred_col].tolist()

                # ICE lines cannot be honestly derived from binned outputs: doing
                # so requires assuming a (linear) slope, which fabricates per-
                # instance curves.  Return None so the frontend hides the ICE
                # overlay instead of showing made-up lines (F1).
                ice_lines = None

                return PDPResponse(
                    model=model_id,
                    variable=variable,
                    x_values=[float(x) for x in x_values],
                    y_values=[float(y) for y in y_values],
                    ice_lines=ice_lines,
                    approximation=True,
                    method="binned_outputs",
                    **scope,
                )

    # Strategy 3: linear-from-coefficients APPROXIMATION.
    # This is only valid for genuinely linear models (linear_reg / glm), where
    # the partial dependence of a feature IS its coefficient times the feature.
    # For non-linear models (trees, boosting, SVM, MLP, GAM, ...) a coefficient
    # line is NOT the partial dependence and must NOT be fabricated.  F1: gate to
    # linear models and flag the result as an explicit approximation; otherwise
    # fall through to the 404 below (no real PDP available).
    model_coefs = [
        c for c in coefficients if c.get("model_id") == model_id or c.get("wflow_id") == model_id
    ]
    # A group with its own coefficients (nested run) uses them, not another group's.
    if group:
        group_coefs = [c for c in model_coefs if str(c.get("group")) == str(group)]
        if group_coefs:
            model_coefs = group_coefs
    var_coef = next(
        (c for c in model_coefs if c.get("term") == variable or c.get("variable") == variable), None
    )

    if var_coef and _is_linear_model(model_id, fitted_wfs):
        coef_value = var_coef.get("estimate", var_coef.get("coefficient", 1.0))
        intercept = next(
            (
                c.get("estimate", 0)
                for c in model_coefs
                if c.get("term") == "(Intercept)" or c.get("term") == "Intercept"
            ),
            0,
        )

        # Use test data range if available, otherwise default
        if test_data is not None and variable in test_data.columns:
            var_vals = test_data[variable].dropna()
            x_min, x_max = float(var_vals.quantile(0.02)), float(var_vals.quantile(0.98))
        else:
            # Test data was not persisted (e.g. pyarrow missing): use the real
            # training range from the fitted workflow, never a made-up 0..100 grid.
            train_range = training_value_range(fitted_wfs, model_id, variable)
            if train_range is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Cannot compute partial dependence for '{variable}' on model "
                        f"'{model_id}': the test data was not persisted (parquet support is "
                        "missing or the job predates persistence) and the training data for "
                        "this variable is not available, so no real x grid can be derived."
                    ),
                )
            x_min, x_max = train_range

        x_values = list(np.linspace(x_min, x_max, 30).astype(float))

        if plot_type == "ALE":
            # ALE from coefficients: for a linear model, ALE is the marginal effect
            # centered at zero. For variable x with coefficient b, ALE(x) = b * (x - mean_x)
            mean_x = (x_min + x_max) / 2.0
            y_values = [float(coef_value * (x - mean_x)) for x in x_values]
            return PDPResponse(
                model=model_id,
                variable=variable,
                x_values=x_values,
                y_values=y_values,
                ice_lines=None,
                approximation=True,
                method="linear_from_coefficients",
                **scope,
            )

        y_values = [float(intercept + coef_value * x) for x in x_values]

        # ICE lines cannot be computed from coefficients alone (no per-instance
        # variation available).  Return None so the frontend knows to hide the
        # ICE overlay instead of displaying fabricated data.
        ice_lines = None

        return PDPResponse(
            model=model_id,
            variable=variable,
            x_values=x_values,
            y_values=y_values,
            ice_lines=ice_lines,
            approximation=True,
            method="linear_from_coefficients",
            **scope,
        )

    # No PDP data available - return error with available variable info
    available_vars = set()
    if model_outputs:
        for o in model_outputs[:5]:
            available_vars.update(
                k
                for k in o.keys()
                if k
                not in {
                    "model_id",
                    "wflow_id",
                    "group",
                    ".pred",
                    "fitted",
                    "residual",
                    "actual",
                    "split",
                    "observation_id",
                    "date",
                    ".resid",
                }
            )
    available_coef_terms = set()
    if model_coefs:
        available_coef_terms = {c.get("term") or c.get("variable", "") for c in model_coefs}

    detail = f"Cannot compute partial dependence for variable '{variable}' on model '{model_id}'."
    if available_vars:
        detail += f" Available output variables: {sorted(available_vars)[:20]}."
    if available_coef_terms:
        detail += f" Available coefficient terms: {sorted(available_coef_terms)[:20]}."
    if not available_vars and not available_coef_terms:
        detail += " No output variables or coefficients found. Fitted model may not be available (nested mode models are persisted on new executions)."

    raise HTTPException(status_code=404, detail=detail)


@router.get("/{job_id}/summary")
async def get_summary_stats(
    job_id: str,
    models: Optional[List[str]] = Query(default=None),
    include_counts: bool = Query(
        default=False,
        description=(
            "When true, attach per-model observation counts (n_obs / n_train / "
            "n_test) derived from the outputs array. Off by default so the "
            "summary stays cheap (stats/coefficients only) — enable it when the "
            "comparison table needs row counts without fetching the outputs."
        ),
    ),
) -> List[Dict[str, Any]]:
    """Get summary statistics for model comparison — the lightweight leaderboard feed.

    This is the SUMMARY surface the frontend uses to render hundreds of models
    without transferring a single observation row: it pivots the (already
    summary-level) ``stats`` into one wide row per model
    (``{split}_{metric}`` columns + ``formula``), and rebuilds each formula
    from the final coefficients. The full ``outputs`` array is never touched
    unless ``include_counts=true`` (which only counts rows, never returns them).

    H-P3-3: CV-origin rows are emitted under both the raw ``{split}_{metric}``
    key AND a disambiguating ``cv_{split}_{metric}`` key, so the Model Details
    page can distinguish final-fit metrics from resample-CV metrics. A row is
    considered CV-origin when:

    - ``split`` is ``"cv"`` (already the case), or
    - the row carries ``source == "cv"`` (reserved for future re-assembly
      rows), or
    - there is already a non-CV value for the same ``{split}_{metric}`` key
      and the new value differs — we prefer the final-fit value for the raw
      key and store the CV-origin value under ``cv_*``.
    """
    results = _load_results(job_id)
    # Keyed by (model_id, group): model_id excludes the group, so a nested job's
    # groups must not collapse into one row (services/results_helpers.py).
    return build_summary_rows(
        results.get("stats", []),
        results.get("coefficients", []),
        results.get("outputs", []) if include_counts else None,
        models=models,
        include_counts=include_counts,
    )


class ResultsMetadataResponse(BaseModel):
    """Lightweight result metadata — counts + column schemas, NO observation rows.

    Lets the frontend size pagination, render column pickers, and show row
    counts for hundreds of models without ever transferring the (potentially
    100k+ row) outputs array. Every field here is a count or a column-name list;
    no observation, coefficient, or stat *values* are included.
    """

    job_id: str
    # Global row counts for each large array.
    n_outputs: int = 0
    n_coefficients: int = 0
    n_stats: int = 0
    n_models: int = 0
    n_groups: int = 0
    # Column schemas (union of keys) so the client can build column pickers.
    output_columns: List[str] = []
    coefficient_columns: List[str] = []
    # Per-model output row counts: model_id -> total rows (no values).
    output_rows_by_model: Dict[str, int] = {}
    # Distinct dimension values for filter widgets.
    models: List[str] = []
    groups: List[str] = []
    splits: List[str] = []
    # Pass-through of the run's own metadata block (mode, tuning_method, etc.).
    metadata: Dict[str, Any] = {}


_COLUMN_SCAN_ROWS = 200


def _scan_outputs_for_metadata(outputs: list) -> tuple:
    """Single pass over outputs: column union, per-model counts, dimensions.

    The column union only reads the first ``_COLUMN_SCAN_ROWS`` rows since the
    schema is uniform across a result's outputs (avoids an O(rows * cols) walk
    on huge runs); counts/dimensions still scan every row.
    """
    output_columns: set = set()
    output_rows_by_model: Dict[str, int] = {}
    models: set = set()
    groups: set = set()
    splits: set = set()
    for i, o in enumerate(outputs):
        if i < _COLUMN_SCAN_ROWS:
            output_columns.update(o.keys())
        mid = o.get("model_id")
        if mid is not None:
            output_rows_by_model[mid] = output_rows_by_model.get(mid, 0) + 1
            models.add(mid)
        g = o.get("group")
        if g is not None:
            groups.add(g)
        sp = o.get("split")
        if sp is not None:
            splits.add(sp)
    return output_columns, output_rows_by_model, models, groups, splits


@router.get("/{job_id}/metadata", response_model=ResultsMetadataResponse)
async def get_results_metadata(job_id: str) -> ResultsMetadataResponse:
    """Return result counts + column schemas WITHOUT the heavy arrays.

    This is the cheapest entry point for a large multi-model result: the
    frontend calls it first to learn how many output rows / models / coefficient
    rows exist (so it can decide page sizes and which models to lazy-load) and
    which columns are available — all without pulling a single observation.

    Cost is one O(rows) walk over outputs to collect the column union, distinct
    dimension values, and per-model counts. No observation data leaves the
    server.
    """
    results = _load_results(job_id)
    outputs = results.get("outputs", []) or []
    coefficients = results.get("coefficients", []) or []
    stats = results.get("stats", []) or []

    coefficient_columns: set = set()

    # The outputs scan depends only on outputs, so it runs once per job; the
    # cached containers are copied here because the stats fallback below adds
    # to ``models`` / ``groups``.
    scan = _outputs_derived(job_id, outputs, "metadata_scan", _scan_outputs_for_metadata)
    output_columns: set = set(scan[0])
    output_rows_by_model: Dict[str, int] = dict(scan[1])
    models: set = set(scan[2])
    groups: set = set(scan[3])
    splits: set = set(scan[4])

    for i, c in enumerate(coefficients):
        if i >= _COLUMN_SCAN_ROWS:
            break
        if isinstance(c, dict):
            coefficient_columns.update(c.keys())

    # Fall back to stats for the model/group universe when outputs are empty
    # (e.g. raw-path TS runs that emit no per-observation rows).
    if not models:
        for s in stats:
            mid = s.get("model_id")
            if mid:
                models.add(mid)
            g = s.get("group")
            if g is not None:
                groups.add(g)

    return ResultsMetadataResponse(
        job_id=job_id,
        n_outputs=len(outputs),
        n_coefficients=len(coefficients),
        n_stats=len(stats),
        n_models=len(models),
        n_groups=len(groups),
        output_columns=sorted(output_columns),
        coefficient_columns=sorted(coefficient_columns),
        output_rows_by_model=output_rows_by_model,
        models=sorted(models),
        groups=sorted(groups),
        splits=sorted(splits),
        metadata=results.get("metadata", {}) or {},
    )


@router.get("/{job_id}/cv")
async def get_cv_results(job_id: str) -> List[Dict[str, Any]]:
    """Get cross-validation results."""
    results = _load_results(job_id)
    cv_results = results.get("cv_results", [])

    # Return empty list if no CV was performed (frontend handles this gracefully)
    return cv_results


# ============================================================================
# Leaderboard (I9) — ranked models + GENUINE per-fold CV sparkline trajectories
# ============================================================================

# HONESTY HOLD (I9): a leaderboard row's ``cvTrajectory`` is populated ONLY from
# real per-fold CV values persisted as ``cv_fold_metrics`` by the executor. When
# no genuine fold-level series exists for a row, ``cvTrajectory`` stays ``None``
# and ``cvTrajectoryStatus`` is the explicit string ``"pending"`` — the endpoint
# NEVER averages, interpolates, or otherwise fabricates a trajectory.

# Metrics offered for ranking, with "better" direction. Mirrors the frontend
# LEADERBOARD_METRICS so client and server agree on rank order.
_LEADERBOARD_METRIC_DIRECTION: Dict[str, str] = {
    "test_rmse": "asc",
    "test_mae": "asc",
    "test_mape": "asc",
    "test_smape": "asc",
    "test_rsq": "desc",
    "cv_rmse": "asc",
    "cv_rsq": "desc",
    "aic": "asc",
    "bic": "asc",
}

# Map a leaderboard primary metric to the underlying stats (metric, split) pair.
# ``r_squared`` is accepted as an alias of ``rsq`` (engines differ).
_LEADERBOARD_METRIC_SOURCE: Dict[str, Dict[str, Any]] = {
    "test_rmse": {"bases": ["rmse"], "splits": [None, "test"]},
    "test_mae": {"bases": ["mae"], "splits": [None, "test"]},
    "test_mape": {"bases": ["mape"], "splits": [None, "test"]},
    "test_smape": {"bases": ["smape"], "splits": [None, "test"]},
    "test_rsq": {"bases": ["rsq", "r_squared"], "splits": [None, "test"]},
    "cv_rmse": {"bases": ["rmse"], "splits": ["cv"]},
    "cv_rsq": {"bases": ["rsq", "r_squared"], "splits": ["cv"]},
    "aic": {"bases": ["aic"], "splits": [None, "train", "test"]},
    "bic": {"bases": ["bic"], "splits": [None, "train", "test"]},
}

# All metric names that count as a real "ranking" metric (any split). Used to
# tell genuine leaderboard buckets apart from metadata-only ones (U3/M8).
_RANKING_METRIC_BASES: set = {
    base for src in _LEADERBOARD_METRIC_SOURCE.values() for base in src["bases"]
}


class LeaderboardRowDTO(BaseModel):
    """A single ranked leaderboard row (matches the frontend DTO)."""

    rank: Optional[int] = None
    model_id: str
    model: str = ""
    wflow_id: str = ""
    group: Optional[str] = None
    engine: Optional[str] = None
    primaryValue: Optional[float] = None
    test_rmse: Optional[float] = None
    test_mae: Optional[float] = None
    test_mape: Optional[float] = None
    test_smape: Optional[float] = None
    test_rsq: Optional[float] = None
    cv_rmse: Optional[float] = None
    cv_rsq: Optional[float] = None
    aic: Optional[float] = None
    bic: Optional[float] = None
    # HONESTY HOLD: real per-fold series or None (never fabricated).
    cvTrajectory: Optional[List[float]] = None
    # Which base metric the trajectory represents (e.g. "rmse"); None when pending.
    cvTrajectoryMetric: Optional[str] = None
    # "per_fold" when cvTrajectory is real fold-level data; "pending" otherwise.
    cvTrajectoryStatus: str = "pending"
    # Every stored per-fold metric of the same configuration as cvTrajectory:
    # metric -> [{"fold", "value"}, ...] in fold order, each point with the
    # fold's assessment rows ("n") and dates ("start", "end") when the run
    # recorded them. None when the row has no fold-level data.
    cvFolds: Optional[Dict[str, List[Dict[str, Any]]]] = None


class LeaderboardResponse(BaseModel):
    """Leaderboard payload: ranked rows + the primary metric used."""

    primary_metric: str
    rows: List[LeaderboardRowDTO]


def _stat_value(
    stats: List[Dict[str, Any]],
    model_id: str,
    group: Optional[str],
    bases: List[str],
    splits: List[Optional[str]],
) -> Optional[float]:
    """Pull a single finite metric value from the long-format stats rows.

    Matches rows on ``model_id`` (+ ``group`` when set), one of ``bases`` as the
    metric name, and a split in ``splits`` (``None`` = split absent). When
    several rows match (e.g. multiple folds collapsed to one stat), returns the
    mean — this is the same aggregation the frontend applies and operates on
    already-summarized stats, NOT on per-fold data, so no fabrication occurs.
    """
    for split in splits:
        for base in bases:
            matches: List[float] = []
            for s in stats:
                if s.get("model_id") != model_id:
                    continue
                if group is not None and (s.get("group") or None) != group:
                    continue
                if s.get("metric") != base:
                    continue
                s_split = s.get("split")
                if split is None:
                    if s_split not in (None, "", "test"):
                        continue
                else:
                    if s_split != split:
                        continue
                v = s.get("value")
                if (
                    isinstance(v, (int, float))
                    and not (isinstance(v, bool))
                    and math.isfinite(float(v))
                ):
                    matches.append(float(v))
            if matches:
                return sum(matches) / len(matches)
    return None


def _build_fold_trajectory_index(
    cv_fold_metrics: List[Dict[str, Any]],
) -> Dict[tuple, Dict[str, List[tuple]]]:
    """Index genuine per-fold rows by (model_id, group) -> metric -> [(fold, value, config, selected)].

    ``selected`` is the row's ``selected`` flag: True for the tuned
    configuration the run refitted, False for the other candidates, None for
    runs saved before the flag existed or without tuning.
    Pure restructuring of real persisted values; never invents data.
    """
    index: Dict[tuple, Dict[str, List[tuple]]] = {}
    for row in cv_fold_metrics or []:
        model_id = row.get("model_id")
        if not model_id:
            continue
        metric = row.get("metric")
        value = row.get("value")
        if metric is None or not isinstance(value, (int, float)):
            continue
        if isinstance(value, bool) or not math.isfinite(float(value)):
            continue
        group = row.get("group")
        key = (model_id, group if group is not None else None)
        fold = row.get("fold")
        config = row.get("config")
        selected = row.get("selected")
        index.setdefault(key, {}).setdefault(metric, []).append(
            (fold, float(value), config, selected if isinstance(selected, bool) else None)
        )
    return index


def _fold_sort_key(fold: Any):
    """Order folds: numeric where possible (Fold02 -> 2), lexical otherwise."""
    if fold is None:
        return (1, "")
    s = str(fold)
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        return (0, int(digits))
    return (1, s)


def _is_ungrouped_label(group: Optional[str]) -> bool:
    """True for None/"" and the "global" / "-" labels of an ungrouped fit."""
    if group is None:
        return True
    text = str(group).strip().lower()
    return text in ("", "global", "-")


def _resolve_trajectory(
    fold_index: Dict[tuple, Dict[str, List[tuple]]],
    model_id: str,
    group: Optional[str],
    preferred_bases: List[str],
    allow_alias: bool = True,
) -> tuple:
    """Return (trajectory, metric_base) of GENUINE per-fold values, or (None, None).

    Tries each preferred base metric in turn. For a chosen metric, if multiple
    hyperparameter configs contributed folds we restrict to a single config so
    the series is a real same-config trajectory and never a cross-config
    mixture: the config the tuned model was refitted with (rows flagged
    ``selected``), else, for runs saved without the flag, the one with the most
    folds (ties broken by config id). Values are ordered by fold. No averaging
    or interpolation is performed.

    ``allow_alias`` lets an ungrouped label ("global", "-") use the fold rows
    stored under another ungrouped label of the same model. The leaderboard
    turns it off when the model already has a row keyed exactly like its fold
    rows, so the series is shown once.
    """
    key = (model_id, group if group is not None else None)
    per_metric = fold_index.get(key)
    if not per_metric and allow_alias and _is_ungrouped_label(group):
        # A single-series fit can store its stats under "global" (or "-")
        # and its fold rows without a group: all of these name the same
        # series. Real panel groups never alias, so no cross-group mixing.
        aliases = sorted(
            (k for k in fold_index if k[0] == model_id and _is_ungrouped_label(k[1])),
            key=lambda k: (k[1] is not None, str(k[1])),
        )
        for alias_key in aliases:
            per_metric = fold_index.get(alias_key)
            if per_metric:
                break
    if not per_metric:
        return None, None
    for base in preferred_bases:
        entries = per_metric.get(base)
        if not entries:
            continue
        configs = {e[2] for e in entries}
        if len(configs) > 1:
            selected = [e for e in entries if e[3] is True]
            if selected:
                # The tuned configuration the run selected and refitted.
                entries = selected
            else:
                # Pick one real config: most folds, then deterministic by id.
                from collections import Counter

                counts = Counter(e[2] for e in entries)
                best_config = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
                entries = [e for e in entries if e[2] == best_config]
        ordered = sorted(entries, key=lambda e: _fold_sort_key(e[0]))
        traj = [e[1] for e in ordered]
        if len(traj) >= 1:
            return traj, base
    return None, None


def _fold_windows_index(cv_fold_metrics: List[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    """(model_id, group, fold) -> the assessment window the run recorded for the fold."""
    windows: Dict[tuple, Dict[str, Any]] = {}
    for row in cv_fold_metrics or []:
        window = {
            name: row[key]
            for name, key in (("n", "assess_n"), ("start", "assess_start"), ("end", "assess_end"))
            if row.get(key) is not None
        }
        if window:
            windows.setdefault((row.get("model_id"), row.get("group"), row.get("fold")), window)
    return windows


def _resolve_fold_points(
    fold_index: Dict[tuple, Dict[str, List[tuple]]],
    fold_windows: Dict[tuple, Dict[str, Any]],
    model_id: str,
    group: Optional[str],
    allow_alias: bool = True,
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Every stored metric's per-fold points for a row, or None.

    Each metric's values are the ones ``_resolve_trajectory`` returns for it
    (same key aliasing, same single configuration), paired with the fold label
    the run stored and that fold's assessment window when recorded.
    """
    key = (model_id, group if group is not None else None)
    keys = [key]
    if allow_alias and _is_ungrouped_label(group):
        keys += sorted(
            (k for k in fold_index if k[0] == model_id and _is_ungrouped_label(k[1]) and k != key),
            key=lambda k: (k[1] is not None, str(k[1])),
        )
    source_key = next((k for k in keys if fold_index.get(k)), None)
    if source_key is None:
        return None
    out: Dict[str, List[Dict[str, Any]]] = {}
    for metric in fold_index[source_key]:
        values, _ = _resolve_trajectory(fold_index, model_id, group, [metric], allow_alias)
        if not values:
            continue
        entries = fold_index[source_key][metric]
        configs = {e[2] for e in entries}
        if len(configs) > 1:
            selected = [e for e in entries if e[3] is True]
            if selected:
                entries = selected
            else:
                from collections import Counter

                counts = Counter(e[2] for e in entries)
                best = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
                entries = [e for e in entries if e[2] == best]
        ordered = sorted(entries, key=lambda e: _fold_sort_key(e[0]))
        if [e[1] for e in ordered] != values:
            # Never pair labels with values chosen by a different rule.
            continue
        points = []
        for fold, value, _config, _selected in ordered:
            point: Dict[str, Any] = {"fold": None if fold is None else str(fold), "value": value}
            point.update(fold_windows.get((source_key[0], source_key[1], fold), {}))
            points.append(point)
        out[str(metric)] = points
    return out or None


@router.get("/{job_id}/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard(
    job_id: str,
    primary_metric: str = Query("test_rmse"),
) -> LeaderboardResponse:
    """Rank models by a real metric and attach GENUINE per-fold CV sparklines.

    HONESTY HOLD (I9): rows are ranked on the chosen ``primary_metric`` computed
    from real, backend-sourced stats. Each row's ``cvTrajectory`` is filled ONLY
    from persisted per-fold CV values; when no fold-level series is available the
    trajectory stays ``None`` and ``cvTrajectoryStatus`` is ``"pending"``. The
    endpoint never fabricates a trajectory.
    """
    if primary_metric not in _LEADERBOARD_METRIC_DIRECTION:
        primary_metric = "test_rmse"

    results = _load_results(job_id)

    # Prefer the normalized long-format stats (built by _load_results); fall back
    # to raw model_stats. Both are summary-level (no per-fold detail).
    stats = results.get("stats") or results.get("model_stats") or []
    cv_fold_metrics = results.get("cv_fold_metrics", []) or []
    fold_index = _build_fold_trajectory_index(cv_fold_metrics)
    fold_windows = _fold_windows_index(cv_fold_metrics)

    # Enumerate unique (model_id, group) identities present in the stats.
    # Also collect the engine name from the engine stat row.
    #
    # U3/M8 fix — leaderboard double-count: a single ungrouped fit emits its
    # performance metrics under group="global" but its model-level metadata
    # rows (hyperparam_*, engine, inference_available, and an occasional
    # all-None junk row) under group=None. Enumerating both buckets produced a
    # phantom (model_id, None) identity with no real metrics alongside the real
    # (model_id, "global") row. We therefore only create an identity for a
    # bucket that carries at least one *ranking* metric; the metadata-only
    # bucket is dropped. Grouped/global fits are unaffected — their per-group
    # and pooled buckets each carry real metrics.
    keys_with_metric: set = set()
    for s in stats:
        model_id = s.get("model_id")
        if model_id and s.get("metric") in _RANKING_METRIC_BASES and s.get("value") is not None:
            keys_with_metric.add((model_id, s.get("group") or None))

    identities: Dict[tuple, Dict[str, Any]] = {}
    engine_by_key: Dict[tuple, str] = {}
    for s in stats:
        model_id = s.get("model_id")
        if not model_id:
            continue
        group = s.get("group") or None
        key = (model_id, group)
        # Skip metadata-only buckets (no ranking metric) so they don't surface
        # as phantom leaderboard rows. Fall back to keeping the key when NO
        # bucket for this model has a ranking metric (degenerate result) so the
        # model still appears rather than vanishing entirely.
        if keys_with_metric and key not in keys_with_metric:
            any_metric_for_model = any(mid == model_id for (mid, _g) in keys_with_metric)
            if any_metric_for_model:
                continue
        if key not in identities:
            identities[key] = {
                "model_id": model_id,
                "model": s.get("model", "") or "",
                "wflow_id": s.get("wflow_id", "") or "",
                "group": group,
            }
        # Collect engine name from the dedicated engine stat row.
        if s.get("metric") == "engine" and isinstance(s.get("value"), str):
            engine_by_key[key] = s["value"]

    # Per-metric source for ranking + the carried display columns.
    carried_metrics = [
        "test_rmse",
        "test_mae",
        "test_mape",
        "test_smape",
        "test_rsq",
        "cv_rmse",
        "cv_rsq",
        "aic",
        "bic",
    ]

    # Models with an ungrouped row keyed exactly like their fold rows. Their
    # other ungrouped rows (e.g. the train-only "global" bucket of a
    # single-series fit) do not borrow the series a second time.
    models_with_exact_series = {
        mid for (mid, g) in identities if _is_ungrouped_label(g) and fold_index.get((mid, g))
    }

    rows: List[LeaderboardRowDTO] = []
    for (model_id, group), ident in identities.items():
        row_values: Dict[str, Optional[float]] = {}
        for m in carried_metrics:
            src = _LEADERBOARD_METRIC_SOURCE[m]
            row_values[m] = _stat_value(stats, model_id, group, src["bases"], src["splits"])

        primary_value = row_values.get(primary_metric)

        # Resolve a genuine per-fold trajectory. Prefer the base metric of the
        # primary ranking metric (e.g. cv_rmse / test_rmse -> "rmse"); fall back
        # to "rmse" so a CV run still shows a real series even when ranking on
        # AIC/BIC (which have no fold-level analogue).
        preferred_bases = list(
            dict.fromkeys(_LEADERBOARD_METRIC_SOURCE[primary_metric]["bases"] + ["rmse"])
        )
        trajectory, traj_metric = _resolve_trajectory(
            fold_index,
            model_id,
            group,
            preferred_bases,
            allow_alias=model_id not in models_with_exact_series,
        )

        rows.append(
            LeaderboardRowDTO(
                rank=None,
                model_id=model_id,
                model=ident["model"],
                wflow_id=ident["wflow_id"],
                group=group,
                engine=engine_by_key.get((model_id, group)),
                primaryValue=primary_value,
                test_rmse=row_values.get("test_rmse"),
                test_mae=row_values.get("test_mae"),
                test_mape=row_values.get("test_mape"),
                test_smape=row_values.get("test_smape"),
                test_rsq=row_values.get("test_rsq"),
                cv_rmse=row_values.get("cv_rmse"),
                cv_rsq=row_values.get("cv_rsq"),
                aic=row_values.get("aic"),
                bic=row_values.get("bic"),
                cvTrajectory=trajectory,
                cvTrajectoryMetric=traj_metric,
                cvTrajectoryStatus="per_fold" if trajectory is not None else "pending",
                cvFolds=(
                    _resolve_fold_points(
                        fold_index,
                        fold_windows,
                        model_id,
                        group,
                        allow_alias=model_id not in models_with_exact_series,
                    )
                    if trajectory is not None
                    else None
                ),
            )
        )

    # Rank only rows that carry a real primary value; the rest sort to the end
    # with rank=None (never a fabricated rank).
    direction = _LEADERBOARD_METRIC_DIRECTION[primary_metric]
    ranked = [r for r in rows if r.primaryValue is not None]
    unranked = [r for r in rows if r.primaryValue is None]
    ranked.sort(
        key=lambda r: r.primaryValue,
        reverse=(direction == "desc"),
    )
    for i, r in enumerate(ranked):
        r.rank = i + 1

    return LeaderboardResponse(primary_metric=primary_metric, rows=ranked + unranked)


# ============================================================================
# E4-backend: Desirability (Derringer-Suich) + Pareto (NSGA-II) scoring
# ============================================================================
# Mirrors WorkflowSetResults.desirability() / .pareto() (py_workflowsets) but
# operates on the JSON-persisted long-format `stats` rows for a job instead of
# a live py-tidymodels object, so scoring works from any saved result on disk.
# Computed over per-model TEST-split stats (C4-server); when a job has no test
# rows at all (legacy/CV-only jobs), falls back to TRAIN-split metrics and each
# row reports which split was used via `"split"`.

# A metric can be persisted under either name depending on which code path
# wrote it -- py_yardstick's r_squared() vs. the "rsq" shorthand some engines
# use (see CLAUDE.md). Both directions are tried so a caller's metric name
# always finds whichever spelling the job actually stored.
_SCORING_METRIC_ALIASES: Dict[str, str] = {"r_squared": "rsq", "rsq": "r_squared"}


def _metric_value(row: Dict[str, Any], name: str) -> Optional[float]:
    """Look up ``name`` in a pivoted per-model metric row, trying the
    r_squared/rsq alias when the exact name is absent. Never fabricates."""
    v = row.get(name)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    alias = _SCORING_METRIC_ALIASES.get(name)
    if alias:
        v = row.get(alias)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _pivot_model_metrics(
    stats: List[Dict[str, Any]], split: str
) -> Dict[Tuple[str, Optional[str]], Dict[str, Any]]:
    """Pivot long-format ``{metric, value, split, model_id, wflow_id, group}``
    stats rows for one split into one wide ``{metric_name: value}`` dict per
    ``(model_id, group)``.
    """
    pivot: Dict[Tuple[str, Optional[str]], Dict[str, Any]] = {}
    for row in stats:
        metric = row.get("metric")
        if not metric:
            continue
        value = row.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if not math.isfinite(float(value)):
            continue
        row_split = row.get("split")
        if split == "train":
            # extract_outputs() rows are implicitly train-split and often leave
            # `split` unset/blank; accept those plus an explicit "train".
            if row_split not in (None, "", "train"):
                continue
        else:
            if row_split != split:
                continue
        model_id = row.get("model_id") or row.get("wflow_id")
        if not model_id:
            continue
        group = row.get("group") or None
        key = (model_id, group)
        entry = pivot.setdefault(
            key,
            {
                "model_id": model_id,
                "wflow_id": row.get("wflow_id", model_id),
                "model": row.get("model", "") or "",
                "group": group,
            },
        )
        entry[str(metric)] = float(value)
    return pivot


def _model_metric_rows_for_scoring(
    results: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], str]:
    """Per-model wide metric dicts for scoring, preferring TEST-split stats
    (C4-server) and falling back to TRAIN-split when the job has no test rows.

    Returns ``(rows, split_used)``.
    """
    stats = results.get("stats") or results.get("model_stats") or []
    has_test = any(s.get("split") == "test" for s in stats)
    split = "test" if has_test else "train"
    pivot = _pivot_model_metrics(stats, split)
    return list(pivot.values()), split


def _derringer_desirability(
    x: Optional[float], goal: str, low: float, high: float, exponent: float
) -> float:
    """One-metric Derringer-Suich ramp; mirrors
    ``WorkflowSetResults._derringer_desirability``. A missing/non-finite value
    maps to 0 (unacceptable/unknown), never fabricated.
    """
    if x is None or not math.isfinite(x):
        return 0.0
    span = high - low
    if goal == "minimize":
        if x <= low:
            d = 1.0
        elif x >= high:
            d = 0.0
        else:
            d = ((high - x) / span) ** exponent
    else:  # maximize
        if x <= low:
            d = 0.0
        elif x >= high:
            d = 1.0
        else:
            d = ((x - low) / span) ** exponent
    return float(min(max(d, 0.0), 1.0))


class DesirabilityTargetSpec(BaseModel):
    """One metric's Derringer-Suich ramp target."""

    goal: str = Field(..., description="'minimize' or 'maximize'")
    low: float
    high: float
    exponent: float = 1.0


class DesirabilityRequest(BaseModel):
    """POST body for ``/{job_id}/desirability``.

    ``group_targets`` (optional) gives per-group ramps, ``{group: {metric:
    target}}``, for runs whose rows are separate series: a row of a listed
    group takes its group's target for each metric that group names and
    ``targets`` for the rest. With it, ``rank`` counts within each group.
    """

    targets: Dict[str, DesirabilityTargetSpec]
    weights: Optional[Dict[str, float]] = None
    group_targets: Optional[Dict[str, Dict[str, DesirabilityTargetSpec]]] = None


def _check_desirability_target(label: str, spec: DesirabilityTargetSpec) -> None:
    if spec.goal not in ("minimize", "maximize"):
        raise HTTPException(
            status_code=400,
            detail=f"{label}.goal must be 'minimize' or 'maximize'; got {spec.goal!r}.",
        )
    if spec.high == spec.low:
        raise HTTPException(
            status_code=400,
            detail=f"{label} requires low != high (got low={spec.low}, high={spec.high}).",
        )


@router.post("/{job_id}/desirability")
async def get_desirability(job_id: str, request: DesirabilityRequest) -> Dict[str, Any]:
    """Derringer-Suich desirability scoring over per-model TEST-split metrics.

    Each requested metric maps onto an absolute 0-1 ramp via its ``low``/
    ``high``/``exponent`` target; the per-model overall score is the weighted
    geometric mean of the per-metric scores (zero-tolerance: any metric
    scoring 0 zeroes the whole row) -- the same semantics as
    ``WorkflowSetResults.desirability()``. Response rows are sorted by
    descending ``desirability``.

    With ``group_targets`` each listed group is scored on its own ramps (see
    :class:`DesirabilityRequest`), rows are sorted by group and then by
    descending ``desirability``, and ``rank`` restarts at 1 in every group:
    series on different scales are never ranked against each other.
    """
    if not request.targets:
        raise HTTPException(
            status_code=400, detail="desirability requires a non-empty 'targets' dict."
        )
    for metric_name, spec in request.targets.items():
        _check_desirability_target(f"targets['{metric_name}']", spec)
    group_targets = request.group_targets or {}
    for group_name, specs in group_targets.items():
        for metric_name, spec in specs.items():
            _check_desirability_target(f"group_targets['{group_name}']['{metric_name}']", spec)

    results = _load_results(job_id)
    model_rows, split_used = _model_metric_rows_for_scoring(results)

    present = [
        m for m in request.targets if any(_metric_value(r, m) is not None for r in model_rows)
    ]
    if not present:
        # Graceful degradation: the frontend hides the scoring control on a
        # 404 (old/empty jobs never fabricate a score).
        raise HTTPException(
            status_code=404,
            detail=f"None of the requested desirability metrics "
            f"{list(request.targets)} are present in job {job_id}'s stats.",
        )

    used_weights: Dict[str, float] = {
        m: float((request.weights or {}).get(m, 1.0)) for m in present
    }
    total_w = sum(used_weights.values())
    if total_w <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Sum of weights must be positive; got {used_weights}.",
        )

    scored_rows: List[Dict[str, Any]] = []
    for row in model_rows:
        row_group_targets = (
            group_targets.get(str(row["group"])) if row["group"] is not None else None
        ) or {}
        d_components: Dict[str, float] = {}
        for metric_name in present:
            spec = row_group_targets.get(metric_name) or request.targets[metric_name]
            x = _metric_value(row, metric_name)
            d_components[f"d_{metric_name}"] = _derringer_desirability(
                x, spec.goal, spec.low, spec.high, spec.exponent
            )
        log_sum = 0.0
        zero = False
        for metric_name in present:
            d = d_components[f"d_{metric_name}"]
            if d <= 0.0:
                zero = True
            log_sum += used_weights[metric_name] * math.log(max(d, 1e-12))
        overall = 0.0 if zero else float(math.exp(log_sum / total_w))
        scored_rows.append(
            {
                "model_id": row["model_id"],
                "wflow_id": row["wflow_id"],
                "model": row["model"],
                "group": row["group"],
                "split": split_used,
                "desirability": overall,
                # Which ramps scored the row: its group's own, or the shared ones.
                "bounds": "group" if row_group_targets else "pooled",
                **d_components,
            }
        )

    scored_rows.sort(key=lambda r: r["desirability"], reverse=True)
    if group_targets:
        # Stable sort: within a group the rows keep descending desirability.
        scored_rows.sort(key=lambda r: "" if r["group"] is None else str(r["group"]))
        counts: Dict[Any, int] = {}
        for r in scored_rows:
            counts[r["group"]] = counts.get(r["group"], 0) + 1
            r["rank"] = counts[r["group"]]
    else:
        for i, r in enumerate(scored_rows):
            r["rank"] = i + 1

    return {"rows": scored_rows}


def _pareto_ranks(obj_matrix: np.ndarray) -> np.ndarray:
    """Pareto ranks (0 = non-dominated) for rows of an all-minimise objective matrix.

    Two or more objectives use NSGA-II's ``fast_non_dominated_sort``; a single
    objective ranks by sorted order, with ties sharing a rank.
    """
    from py_recipes.utils.nsga2 import fast_non_dominated_sort

    if obj_matrix.shape[1] >= 2:
        _, ranks = fast_non_dominated_sort(obj_matrix)
        return np.asarray(ranks, dtype=int)
    single = obj_matrix[:, 0]
    order = np.argsort(single, kind="mergesort")
    ranks = np.empty(len(single), dtype=int)
    current_rank = 0
    ranks[order[0]] = 0
    for k in range(1, len(order)):
        if single[order[k]] > single[order[k - 1]]:
            current_rank = k
        ranks[order[k]] = current_rank
    return ranks


@router.get("/{job_id}/pareto")
async def get_pareto(
    job_id: str,
    metrics: str = Query(
        ...,
        description="Comma-separated metric:goal pairs, e.g. "
        "'rmse:minimize,r_squared:maximize'.",
    ),
) -> Dict[str, Any]:
    """NSGA-II Pareto front over per-model TEST-split metrics, within each group.

    ``pareto_rank == 0`` is the non-dominated front; higher ranks are
    dominated only by strictly-lower ranks. Uses the canonical
    ``fast_non_dominated_sort`` (``py_recipes.utils.nsga2``) -- the same
    primitive ``WorkflowSetResults.pareto()`` and the GA feature-selection
    step use.

    Ranks are computed separately for each ``group``: on a nested run every
    group is its own series, often on its own scale, so a row is compared
    only with the other rows of its group. Rows without a group form one
    partition, so a standard (single-series) run ranks all its rows together.
    """
    parsed: Dict[str, str] = {}
    for part in metrics.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid metrics entry {part!r}; expected "
                f"'name:minimize' or 'name:maximize'.",
            )
        name, goal = part.split(":", 1)
        name = name.strip()
        goal = goal.strip()
        if goal not in ("minimize", "maximize"):
            raise HTTPException(
                status_code=400,
                detail=f"metrics['{name}'] goal must be 'minimize' or "
                f"'maximize'; got {goal!r}.",
            )
        parsed[name] = goal
    if not parsed:
        raise HTTPException(
            status_code=400,
            detail="pareto requires a non-empty 'metrics' query, e.g. "
            "'rmse:minimize,r_squared:maximize'.",
        )

    results = _load_results(job_id)
    model_rows, split_used = _model_metric_rows_for_scoring(results)

    # Only rows carrying every requested metric enter the objective space --
    # a missing (NaN) objective would corrupt NSGA-II's pairwise comparisons.
    usable_rows = [r for r in model_rows if all(_metric_value(r, m) is not None for m in parsed)]
    if not usable_rows:
        raise HTTPException(
            status_code=404,
            detail=f"None of the requested pareto metrics {list(parsed)} are "
            f"present (with values on every model) in job {job_id}'s stats.",
        )

    metric_names = list(parsed.keys())
    objective_cols = []
    for name in metric_names:
        col = np.array([_metric_value(r, name) for r in usable_rows], dtype=float)
        objective_cols.append(-col if parsed[name] == "maximize" else col)
    obj_matrix = np.column_stack(objective_cols)

    # Partition by group so each series gets its own front.
    partitions: Dict[Any, List[int]] = {}
    for idx, row in enumerate(usable_rows):
        partitions.setdefault(row.get("group"), []).append(idx)
    ranks = np.empty(len(usable_rows), dtype=int)
    for indices in partitions.values():
        ranks[indices] = _pareto_ranks(obj_matrix[indices])

    scored_rows = []
    for row, rank in zip(usable_rows, ranks):
        out = {
            "model_id": row["model_id"],
            "wflow_id": row["wflow_id"],
            "model": row["model"],
            "group": row["group"],
            "split": split_used,
            "pareto_rank": int(rank),
        }
        for name in metric_names:
            out[name] = _metric_value(row, name)
        scored_rows.append(out)

    scored_rows.sort(key=lambda r: (r["pareto_rank"], r.get(metric_names[0], 0.0)))
    return {"rows": scored_rows}


@router.get("/{job_id}/diebold-mariano/options")
async def get_diebold_mariano_options(job_id: str) -> Dict[str, Any]:
    """Models and groups with test-split predictions, for the significance panel.

    Each model carries ``forecast_kind`` (``row``: predicts each test row from
    observed predictors; ``window``: forecasts the whole test window from the
    end of training; ``unknown``) and its scored test rows per group, from
    which the panel sets the default ``h``.
    """
    from services.pairwise_significance import significance_options

    return significance_options(_load_results(job_id))


@router.get("/{job_id}/diebold-mariano")
async def get_diebold_mariano(
    job_id: str,
    model_a: str = Query(..., min_length=1, description="model_id of the first model."),
    model_b: str = Query(..., min_length=1, description="model_id of the second model."),
    group: Optional[str] = Query(default=None, description="Required when the run has groups."),
    h: Optional[int] = Query(
        default=None,
        ge=1,
        description="Forecast horizon. Omitted: 1 for models that predict each row from "
        "observed predictors, the test-window length when either model forecasts the window "
        "from the end of training.",
    ),
    loss: str = Query(default="squared", description="'squared' or 'absolute'."),
) -> Dict[str, Any]:
    """Diebold-Mariano test of two models on the run's TEST-split predictions.

    The two models' test rows are paired on ``date`` within one group (row
    order when the run has no date column), and ``py_yardstick.dm_test`` runs
    on their errors: two-sided, with the Harvey-Leybourne-Newbold correction.
    Groups are never pooled; a run with several groups needs ``group``.

    The route refuses instead of returning a number when the test cannot be
    computed: 404 for an unknown model or group, 400 for the same model twice
    or a bad ``loss``, 422 when a group is missing, the models were scored on
    different rows, their predictions are identical, there are fewer than
    ``max(3, 2 * h)`` paired predictions, or ``pairs x h`` is above the work
    limit of the route.
    """
    from fastapi.concurrency import run_in_threadpool

    from services.pairwise_significance import SignificanceRefusal, diebold_mariano

    results = _load_results(job_id)
    try:
        # The test costs about (pairs x h) operations: run it off the event loop.
        return await run_in_threadpool(
            diebold_mariano, results, model_a, model_b, group=group, h=h, loss=loss
        )
    except SignificanceRefusal as refusal:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail)


@router.get("/{job_id}/diebold-mariano/matrix")
async def get_diebold_mariano_matrix(
    job_id: str,
    group: Optional[str] = Query(
        default=None, max_length=200, description="Required when the run has groups."
    ),
    h: Optional[int] = Query(default=None, ge=1, description="Forecast horizon; 1 when omitted."),
    loss: str = Query(default="squared", max_length=20, description="'squared' or 'absolute'."),
) -> Dict[str, Any]:
    """Diebold-Mariano test of every pair of the run's models, Holm-adjusted.

    Each pair is tested exactly as ``/diebold-mariano`` tests it. A pair that
    route would refuse comes back with ``status: "refused"`` and its reason, and
    no number; the Holm adjustment counts only the pairs with a p-value. The
    whole request is refused (400/404/422) for a bad ``loss``, a missing or
    unknown group, fewer than two models, more than 12 models, or a total of
    ``rows x h`` over all pairs above the work limit of the pair route.
    """
    from fastapi.concurrency import run_in_threadpool

    from services.pairwise_significance import SignificanceRefusal, diebold_mariano_matrix

    results = _load_results(job_id)
    try:
        return await run_in_threadpool(diebold_mariano_matrix, results, group=group, h=h, loss=loss)
    except SignificanceRefusal as refusal:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail)


@router.get("/{job_id}/errors")
async def get_workflow_errors(job_id: str) -> List[Dict[str, Any]]:
    """Get per-workflow errors (recipe creation failures, fit failures, etc.)."""
    results = _load_results(job_id)
    return results.get("workflow_errors", [])


# ============================================================================
# Tuning Landscape (GAP-D1)
# ============================================================================


class TuneCombination(BaseModel):
    """A single hyperparameter combination result."""

    params: Dict[str, Any]
    metric: str
    mean: float
    std: Optional[float] = None
    n: Optional[int] = None
    wflow_id: Optional[str] = None
    model: Optional[str] = None
    group: Optional[str] = None
    engine: Optional[str] = None
    # What kind of number ``mean`` is. "tuning": a resample estimate from the
    # tuning run (mean over CV folds). "final_fit": the score of the model fitted
    # with its final hyperparameters, on the data split named in ``split``.
    # None when the landscape was rebuilt from cv_results and the kind is unknown.
    source: Optional[str] = None
    # Data split behind a "final_fit" score ("test" or "train"); None otherwise.
    split: Optional[str] = None


def _model_type_by_workflow(stats: list) -> Dict[str, str]:
    """Map each wflow_id to its model type, read from stats rows.

    Only workflows seen with exactly one model type are kept, so a combo is
    never labelled with a model type the stats contradict.
    """
    seen: Dict[str, set] = {}
    for row in stats or []:
        if not isinstance(row, dict):
            continue
        wflow_id = row.get("wflow_id")
        model = row.get("model")
        if not wflow_id or not model:
            continue
        seen.setdefault(str(wflow_id), set()).add(str(model))
    return {wflow_id: next(iter(models)) for wflow_id, models in seen.items() if len(models) == 1}


class TuneSelection(BaseModel):
    """Best and 1-SE parameters one workflow's own tuner selected."""

    wflow_id: Optional[str] = None
    best_params: Optional[Dict[str, Any]] = None
    one_se_params: Optional[Dict[str, Any]] = None


class TuneLandscapeResponse(BaseModel):
    """Response with tuning landscape data for hyperparameter visualisation."""

    available: bool
    combinations: List[TuneCombination]
    best_params: Optional[Dict[str, Any]] = None
    one_se_params: Optional[Dict[str, Any]] = None
    # Workflow that best_params / one_se_params belong to. None when the run
    # had one TuneResults or was stored before workflows were recorded.
    best_wflow_id: Optional[str] = None
    one_se_wflow_id: Optional[str] = None
    # Per-workflow selections; empty for results stored before they existed.
    selections: List[TuneSelection] = []
    available_metrics: List[str] = []
    tuning_method: Optional[str] = None


def _present_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Drop parameters a row does not have.

    Results stored before the executor skipped them carry ``None`` for every
    parameter another workflow tunes (NaN after the workflows were concatenated).
    The executor never stores a real ``None`` value, so these are absences.
    """
    return {k: v for k, v in (params or {}).items() if v is not None}


@router.get("/{job_id}/tune_landscape", response_model=TuneLandscapeResponse)
async def get_tune_landscape(job_id: str) -> TuneLandscapeResponse:
    """
    Get the tuning landscape (all hyperparameter combinations and their metrics)
    for a completed tuning run.

    Returns all evaluated hyperparameter combinations with their mean metric values,
    the best parameters, and the 1-SE rule parameters if available.

    If no explicit tune_landscape was serialised by the executor, falls back to
    reconstructing a landscape from cv_results or model_stats.
    """
    results = _load_results(job_id)

    # Primary path: executor serialised a tune_landscape key
    tune_landscape = results.get("tune_landscape")
    if tune_landscape:
        combinations_raw = tune_landscape.get("combinations", [])
        combinations = []
        stats_for_groups = results.get("stats") or results.get("model_stats") or []
        # Pooled tuning combos carry a wflow_id but no model type; the stats
        # rows name the model type of each workflow.
        model_by_wflow = _model_type_by_workflow(stats_for_groups)
        # Check if any combo actually has non-empty params
        has_useful_params = False
        for combo in combinations_raw:
            params = _present_params(combo.get("params"))
            if params:
                has_useful_params = True
            combinations.append(
                TuneCombination(
                    params=params,
                    metric=combo.get("metric", "rmse"),
                    mean=combo.get("mean", 0.0),
                    std=combo.get("std"),
                    n=combo.get("n"),
                    wflow_id=combo.get("wflow_id"),
                    model=combo.get("model") or model_by_wflow.get(combo.get("wflow_id")),
                    group=combo.get("group"),
                    engine=combo.get("engine"),
                    # The executor serialises a landscape only from tuning
                    # results, so every combo here is a resample estimate.
                    source="tuning",
                )
            )

        # Only return if at least some combos have actual params;
        # otherwise fall through to the fallback paths
        if has_useful_params:
            # Supplement with per-group combos from hyperparam_* stats rows.
            # For nested/grouped runs, tuning is done globally (no per-group CV),
            # so the primary combos have no group. The stats contain per-group
            # fitted model hyperparameters that let users filter by group.
            if stats_for_groups:
                group_combos = _build_landscape_from_stats(stats_for_groups)
                # Only add combos that actually have a group (avoid duplicating global data)
                for gc in group_combos:
                    if gc.group:
                        combinations.append(gc)

            return TuneLandscapeResponse(
                available=True,
                combinations=combinations,
                available_metrics=tune_landscape.get("available_metrics", []),
                best_params=tune_landscape.get("best_params"),
                one_se_params=tune_landscape.get("one_se_params"),
                best_wflow_id=tune_landscape.get("best_wflow_id"),
                one_se_wflow_id=tune_landscape.get("one_se_wflow_id"),
                selections=[
                    TuneSelection(
                        wflow_id=s.get("wflow_id"),
                        best_params=s.get("best_params"),
                        one_se_params=s.get("one_se_params"),
                    )
                    for s in tune_landscape.get("selections") or []
                    if isinstance(s, dict)
                ],
                tuning_method=tune_landscape.get("tuning_method")
                or results.get("metadata", {}).get("tuning_method"),
            )

    # Fallback A: reconstruct from cv_results (ranked tuning results)
    cv_results = results.get("cv_results", [])
    if cv_results:
        combinations = []
        best_params = None
        best_mean = None

        for row in cv_results:
            # cv_results rows have metric columns like rmse, mae, etc. plus param columns
            # Separate known metric/meta columns from parameter columns
            meta_cols = {
                "wflow_id",
                "model",
                "preprocessor",
                "model_id",
                "group",
                "rank",
                "split",
                "source",
                "fit_mode",
                "n",
            }
            # Known metric names
            metric_cols = {
                "rmse",
                "mae",
                "mape",
                "smape",
                "rsq",
                "rse",
                "mase",
                "mda",
                "rsq_trad",
                "adj_rsq",
                "r_squared",
                "adjusted_r_squared",
                "test_rmse",
                "test_mae",
                "test_mape",
                "test_smape",
                "test_rsq",
                "test_rse",
                "test_mase",
                "test_mda",
                "test_rsq_trad",
                "test_adj_rsq",
            }

            params = {}
            primary_metric = None
            primary_value = None

            for k, v in row.items():
                if k in meta_cols or v is None:
                    continue
                if k in metric_cols or k.startswith("test_") or k.startswith("train_"):
                    # First metric found becomes primary
                    if primary_metric is None and isinstance(v, (int, float)):
                        primary_metric = k
                        primary_value = float(v)
                else:
                    # Likely a parameter
                    params[k] = v

            if primary_metric is not None and primary_value is not None:
                combinations.append(
                    TuneCombination(
                        params=params,
                        metric=primary_metric,
                        mean=primary_value,
                        std=row.get("std"),
                        n=row.get("n"),
                        wflow_id=row.get("wflow_id"),
                        model=row.get("model"),
                        group=row.get("group"),
                    )
                )
                if best_mean is None or primary_value < best_mean:
                    best_mean = primary_value
                    best_params = params

        # Only return if at least some combos have actual params
        has_useful_params = any(c.params for c in combinations)
        if combinations and has_useful_params:
            return TuneLandscapeResponse(
                available=True,
                combinations=combinations,
                best_params=best_params,
                one_se_params=None,
                tuning_method=results.get("metadata", {}).get("tuning_method"),
            )

    # Fallback B: reconstruct from hyperparam stats + model performance metrics.
    # This handles fit_nested results where hyperparameters are stored as
    # individual "hyperparam_*" rows in stats, keyed by (wflow_id, group).
    # Guard: only run Fallback B for actual tuning jobs. Non-tuning runs
    # (fit_resamples, none) would produce fake "configurations" from fixed
    # model parameters stored as hyperparam_* stats rows.
    metadata = results.get("metadata", {})
    actual_tuning_method = metadata.get("tuning_method", "none")
    if actual_tuning_method in ("none", "fit_resamples", "fit_resamples_only"):
        return TuneLandscapeResponse(
            available=False,
            combinations=[],
            best_params=None,
            one_se_params=None,
            tuning_method=actual_tuning_method,
        )

    stats = results.get("stats") or results.get("model_stats") or []
    if stats:
        combinations = _build_landscape_from_stats(stats)
        if combinations:
            # Determine best params (lowest metric value)
            best_combo = min(combinations, key=lambda c: c.mean)
            return TuneLandscapeResponse(
                available=True,
                combinations=combinations,
                best_params=best_combo.params,
                one_se_params=None,
                tuning_method=actual_tuning_method,
            )

    # No tuning data available
    return TuneLandscapeResponse(
        available=False,
        combinations=[],
        best_params=None,
        one_se_params=None,
        tuning_method=actual_tuning_method,
    )


def _build_landscape_from_stats(stats: list) -> List[TuneCombination]:
    """
    Build a configuration landscape from hyperparam_* stat rows.

    Each stat row has: wflow_id, group, metric, value, model, model_id, etc.
    Hyperparameters are stored as metric="hyperparam_<name>", value=<val>.
    Performance metrics (rmse, mae, etc.) are stored as metric="rmse", etc.
    Engine info is stored as metric="engine", value=<engine_name>.

    We group by (wflow_id, group) to reconstruct per-model-per-group
    parameter sets and pair them with their test-split performance metric.
    """
    from collections import defaultdict

    # Preferred metric priority (test split preferred over train)
    METRIC_PRIORITY = [
        "rmse",
        "mae",
        "mape",
        "smape",
        "r_squared",
        "adj_r_squared",
        "mda",
        "mase",
        "rse",
    ]

    # Collect data grouped by (wflow_id, group)
    hp_data: Dict[tuple, Dict[str, Any]] = defaultdict(dict)
    perf_data: Dict[tuple, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    engine_data: Dict[tuple, str] = {}
    meta_data: Dict[tuple, Dict[str, str]] = {}

    perf_metric_names = set(METRIC_PRIORITY)

    for row in stats:
        if not isinstance(row, dict):
            continue
        metric = row.get("metric") or ""
        wflow_id = row.get("wflow_id") or ""
        group = row.get("group") or ""
        key = (wflow_id, group)

        if metric.startswith("hyperparam_"):
            param_name = metric[len("hyperparam_") :]
            hp_data[key][param_name] = row.get("value")
            # Store meta info once per key
            if key not in meta_data:
                meta_data[key] = {
                    "wflow_id": wflow_id,
                    "group": group,
                    "model": row.get("model", ""),
                    "model_id": row.get("model_id", ""),
                }
        elif metric == "engine":
            engine_data[key] = str(row.get("value", ""))
        elif metric in perf_metric_names:
            split = row.get("split", "")
            try:
                perf_data[key][metric][split] = float(row["value"])
            except (ValueError, TypeError):
                pass

    if not hp_data:
        return []

    # Build combinations
    combinations: List[TuneCombination] = []

    for key, params in hp_data.items():
        if not params:
            continue

        meta = meta_data.get(key, {})
        wflow_id = meta.get("wflow_id", key[0])
        group = meta.get("group", key[1])
        model = meta.get("model", "")

        # Find best available performance metric (prefer test split)
        primary_metric = None
        primary_value = None
        primary_split = None
        for m in METRIC_PRIORITY:
            if m in perf_data.get(key, {}):
                splits = perf_data[key][m]
                if "test" in splits:
                    primary_metric = m
                    primary_value = splits["test"]
                    primary_split = "test"
                    break
                elif "train" in splits:
                    primary_metric = m
                    primary_value = splits["train"]
                    primary_split = "train"
                    break
                elif "" in splits:
                    primary_metric = m
                    primary_value = splits[""]
                    break

        if primary_metric is None or primary_value is None:
            # No performance metric found; skip this combination
            continue

        # Compute std across groups for same wflow_id if possible
        # (we leave std as None for individual group combos)

        engine = engine_data.get(key)

        combinations.append(
            TuneCombination(
                params=params,
                metric=primary_metric,
                mean=primary_value,
                std=None,
                n=None,
                wflow_id=wflow_id or None,
                model=model or None,
                group=group or None,
                engine=engine,
                # These rows score the fitted model on one data split; they
                # are not resample estimates from the tuning run.
                source="final_fit",
                split=primary_split,
            )
        )

    return combinations


class ConformalPredictionsResponse(BaseModel):
    """Response with conformal prediction intervals."""

    job_id: str
    alpha: Optional[float] = None
    rows: int
    data: List[Dict[str, Any]]
    columns: List[str]


@router.get("/{job_id}/conformal")
def get_conformal_predictions(
    job_id: str,
    model: Optional[str] = None,
    group: Optional[str] = None,
    limit: int = Query(default=100000, le=500000),
) -> ConformalPredictionsResponse:
    """Get conformal prediction intervals."""
    results = _load_results(job_id)
    conformal_predictions = results.get("conformal_predictions", [])

    if not conformal_predictions:
        # No conformal predictions generated
        return ConformalPredictionsResponse(
            job_id=job_id,
            alpha=results.get("metadata", {}).get("conformal_alpha"),
            rows=0,
            data=[],
            columns=[],
        )

    # Apply filters
    if model:
        conformal_predictions = [
            c
            for c in conformal_predictions
            if c.get("model_id") == model or c.get("wflow_id") == model
        ]
    if group:
        conformal_predictions = [c for c in conformal_predictions if c.get("group") == group]

    # Limit results
    conformal_predictions = conformal_predictions[:limit]

    columns = list(conformal_predictions[0].keys()) if conformal_predictions else []

    return ConformalPredictionsResponse(
        job_id=job_id,
        alpha=results.get("metadata", {}).get("conformal_alpha"),
        rows=len(conformal_predictions),
        data=conformal_predictions,
        columns=columns,
    )


# ============================================================================
# Interval calibration (R1)
# ============================================================================


class CalibrationRecord(BaseModel):
    """One (model, alpha) interval-calibration record — real yardstick metrics."""

    model_id: str
    wflow_id: Optional[str] = None
    alpha: float
    nominal_coverage: float = Field(..., description="Target coverage = 1 - alpha")
    coverage: Optional[float] = Field(None, description="Empirical interval_coverage")
    interval_width: Optional[float] = Field(None, description="Mean interval width")
    winkler_score: Optional[float] = Field(None, description="Mean Winkler score")
    n: int = Field(..., description="Number of valid intervals scored")


class CalibrationResponse(BaseModel):
    """Interval-calibration response.

    `available` is False (and `records` empty) when the run did not compute
    prediction intervals with an alignable truth column, so the frontend gates
    the reliability chart on availability rather than fabricating one.
    """

    job_id: str
    available: bool
    records: List[CalibrationRecord]


@router.get("/{job_id}/calibration", response_model=CalibrationResponse)
async def get_interval_calibration(
    job_id: str,
    model: Optional[str] = None,
) -> CalibrationResponse:
    """Return REAL interval-calibration metrics (coverage / interval_width /
    winkler) per (model, alpha), computed by the executor via yardstick.

    Gated: when the run did not generate prediction intervals (or no truth could
    be aligned), `available` is False and `records` is empty. The frontend uses
    that flag to decide whether to render the reliability chart — no fabrication.
    """
    results = _load_results(job_id)
    calibration = results.get("calibration") or []

    if model:
        calibration = [
            c for c in calibration if c.get("model_id") == model or c.get("wflow_id") == model
        ]

    records: List[CalibrationRecord] = []
    for rec in calibration:
        if not isinstance(rec, dict):
            continue
        try:
            records.append(
                CalibrationRecord(
                    model_id=str(rec.get("model_id", "unknown")),
                    wflow_id=rec.get("wflow_id"),
                    alpha=float(rec.get("alpha")),
                    nominal_coverage=float(
                        rec.get("nominal_coverage", 1.0 - float(rec.get("alpha", 0.05)))
                    ),
                    coverage=(float(rec["coverage"]) if rec.get("coverage") is not None else None),
                    interval_width=(
                        float(rec["interval_width"])
                        if rec.get("interval_width") is not None
                        else None
                    ),
                    winkler_score=(
                        float(rec["winkler_score"])
                        if rec.get("winkler_score") is not None
                        else None
                    ),
                    n=int(rec.get("n", 0)),
                )
            )
        except (TypeError, ValueError):
            # Skip malformed rows rather than 500 — never fabricate a record.
            continue

    return CalibrationResponse(
        job_id=job_id,
        available=len(records) > 0,
        records=records,
    )


# ============================================================================
# QQ Plot Data (Part 1a)
# ============================================================================


class QQPlotResponse(BaseModel):
    """Response with QQ plot data computed via scipy."""

    model_id: str
    theoretical_quantiles: List[float]
    sample_quantiles: List[float]
    line_slope: float
    line_intercept: float
    n_points: int
    shapiro_stat: Optional[float] = None
    shapiro_p: Optional[float] = None
    n_residuals: Optional[int] = None
    reference_line: Optional[List[List[float]]] = None


@router.get("/{job_id}/qq/{model_id}", response_model=QQPlotResponse)
async def get_qq_plot(
    job_id: str,
    model_id: str,
    group: Optional[str] = None,
) -> QQPlotResponse:
    """
    Get QQ plot data for a model's residuals.

    Uses scipy.stats.probplot to compute theoretical quantiles against
    the standardized residuals, returning the reference line slope/intercept.
    """
    results = _load_results(job_id)
    outputs = results.get("outputs", [])

    if not outputs:
        raise HTTPException(status_code=404, detail="No outputs available for QQ plot")

    # Filter by model_id
    model_outputs = [
        o for o in outputs if o.get("model_id") == model_id or o.get("wflow_id") == model_id
    ]
    if not model_outputs:
        # Try matching on the model field combined with wflow_id
        model_outputs = [o for o in outputs if model_id in str(o.get("model_id", ""))]

    if group:
        model_outputs = [o for o in model_outputs if o.get("group") == group]

    if not model_outputs:
        raise HTTPException(status_code=404, detail=f"No outputs found for model '{model_id}'")

    # Extract residuals
    residuals = []
    for o in model_outputs:
        r = o.get("residuals")
        if r is not None and not (isinstance(r, float) and np.isnan(r)):
            residuals.append(float(r))

    if len(residuals) < 3:
        raise HTTPException(
            status_code=400,
            detail="Insufficient residual data for QQ plot (need at least 3 points)",
        )

    residuals_arr = np.array(residuals)

    # Use scipy.stats.probplot for proper theoretical quantiles
    (theoretical, sample), (slope, intercept, _r) = scipy_stats.probplot(residuals_arr, dist="norm")

    # Compute Shapiro-Wilk test (for n < 5000)
    shapiro_stat_val = None
    shapiro_p_val = None
    if len(residuals_arr) < 5000:
        try:
            stat, p = scipy_stats.shapiro(residuals_arr)
            shapiro_stat_val = float(stat)
            shapiro_p_val = float(p)
        except Exception:
            pass

    # Reference line: [[min_theoretical, min_fitted], [max_theoretical, max_fitted]]
    ref_line = [
        [float(theoretical[0]), float(slope * theoretical[0] + intercept)],
        [float(theoretical[-1]), float(slope * theoretical[-1] + intercept)],
    ]

    return QQPlotResponse(
        model_id=model_id,
        theoretical_quantiles=[float(t) for t in theoretical],
        sample_quantiles=[float(s) for s in sample],
        line_slope=float(slope),
        line_intercept=float(intercept),
        n_points=len(residuals),
        shapiro_stat=shapiro_stat_val,
        shapiro_p=shapiro_p_val,
        n_residuals=len(residuals),
        reference_line=ref_line,
    )


# ============================================================================
# Feature Importance (Part 1b)
# ============================================================================


class FeatureImportanceItem(BaseModel):
    """A single feature's importance score."""

    feature: str
    importance: float
    rank: Optional[int] = None
    coefficient: Optional[float] = None
    direction: Optional[str] = None  # "positive" or "negative"


class FeatureImportanceResponse(BaseModel):
    """Response with feature importance data."""

    model_id: str
    source: str  # "coefficients", "shap", or "tree_importance"
    features: List[FeatureImportanceItem]


@router.get("/{job_id}/importance/{model_id}", response_model=FeatureImportanceResponse)
async def get_feature_importance(
    job_id: str,
    model_id: str,
    group: Optional[str] = None,
    top_n: int = Query(default=20, le=100),
) -> FeatureImportanceResponse:
    """
    Get feature importance for a model.

    Strategy:
    1. Linear models: abs(coefficient) normalized to [0, 1]
    2. SHAP values: mean |SHAP| per feature
    3. Tree models: feature_importances_ if available
    Falls back through strategies in order.
    """
    results = _load_results(job_id)

    # Strategy 1: Coefficients
    coefficients = results.get("coefficients", [])
    model_coefs = [
        c for c in coefficients if c.get("model_id") == model_id or c.get("wflow_id") == model_id
    ]
    if group:
        model_coefs = [c for c in model_coefs if c.get("group") == group]

    if model_coefs:
        # Filter out intercept and non-feature terms
        feature_coefs = [
            c
            for c in model_coefs
            if c.get("term", c.get("variable", ""))
            not in ("(Intercept)", "Intercept", "intercept", "")
        ]

        if feature_coefs:
            items = []
            max_abs = 0.0
            for c in feature_coefs:
                name = c.get("term", c.get("variable", "unknown"))
                coef_val = c.get("estimate", c.get("coefficient", 0.0))
                if coef_val is None:
                    coef_val = 0.0
                abs_val = abs(float(coef_val))
                if abs_val > max_abs:
                    max_abs = abs_val
                items.append((name, float(coef_val), abs_val))

            # Normalize to [0, 1]
            features = []
            for name, coef_val, abs_val in items:
                norm = abs_val / max_abs if max_abs > 0 else 0.0
                features.append(
                    FeatureImportanceItem(
                        feature=name,
                        importance=round(norm, 4),
                        coefficient=round(coef_val, 6),
                        direction="positive" if coef_val >= 0 else "negative",
                    )
                )

            # Sort by importance descending, assign rank, take top_n
            features.sort(key=lambda x: x.importance, reverse=True)
            for i, f in enumerate(features):
                f.rank = i + 1
            features = features[:top_n]

            return FeatureImportanceResponse(
                model_id=model_id,
                source="coefficients",
                features=features,
            )

    # Strategy 2: SHAP values
    shap_data = results.get("shap_values", [])
    wflow_id_part = model_id.split(" | ")[0].strip() if " | " in model_id else model_id
    model_shap = [
        s
        for s in shap_data
        if s.get("model_id") == model_id
        or s.get("wflow_id") == model_id
        or s.get("wflow_id") == wflow_id_part
        or s.get("model_id") == wflow_id_part
    ]
    if group:
        model_shap = [s for s in model_shap if s.get("group") == group]

    if model_shap:
        # Compute mean |SHAP| per feature
        from collections import defaultdict

        feature_shap: Dict[str, List[float]] = defaultdict(list)
        for row in model_shap:
            variable = row.get("variable", "unknown")
            shap_value = row.get("shap_value", row.get("abs_shap", 0))
            if shap_value is not None:
                feature_shap[variable].append(abs(float(shap_value)))

        if feature_shap:
            features = []
            max_mean = 0.0
            raw_means = {}
            for feat, vals in feature_shap.items():
                mean_val = np.mean(vals)
                raw_means[feat] = mean_val
                if mean_val > max_mean:
                    max_mean = mean_val

            for feat, mean_val in raw_means.items():
                norm = mean_val / max_mean if max_mean > 0 else 0.0
                features.append(
                    FeatureImportanceItem(
                        feature=feat,
                        importance=round(float(norm), 4),
                    )
                )

            features.sort(key=lambda x: x.importance, reverse=True)
            for i, f in enumerate(features):
                f.rank = i + 1
            features = features[:top_n]

            return FeatureImportanceResponse(
                model_id=model_id,
                source="shap",
                features=features,
            )

    # No importance data available
    raise HTTPException(
        status_code=404,
        detail=f"No feature importance data available for model '{model_id}'. "
        f"Run workflow with coefficients or SHAP enabled.",
    )


# ============================================================================
# Model Performance Traffic Lights
# ============================================================================


class TrafficLightMetric(BaseModel):
    """A single metric with traffic light status."""

    metric: str
    value: float
    status: str  # "pass", "warning", "fail"
    threshold_pass: float
    threshold_warning: float
    split: Optional[str] = None


class TrafficLightResponse(BaseModel):
    """Response with traffic light indicators for a model."""

    model_id: str
    overall_status: str  # "pass", "warning", "fail"
    metrics: List[TrafficLightMetric]


# Default thresholds for traffic lights
_TRAFFIC_LIGHT_THRESHOLDS = {
    # (pass_threshold, warning_threshold, higher_is_better)
    "rsq": (0.8, 0.5, True),
    "r_squared": (0.8, 0.5, True),
    "rsq_trad": (0.8, 0.5, True),
    "adj_rsq": (0.75, 0.45, True),
    "adjusted_r_squared": (0.75, 0.45, True),
    "mda": (0.55, 0.50, True),
    "rmse": (None, None, False),  # Relative -- handled below
    "mae": (None, None, False),
    "mape": (10.0, 25.0, False),  # percentage
    "smape": (10.0, 25.0, False),
}


@router.get("/{job_id}/traffic_lights/{model_id}", response_model=TrafficLightResponse)
async def get_traffic_lights(
    job_id: str,
    model_id: str,
    group: Optional[str] = None,
) -> TrafficLightResponse:
    """
    Get traffic light indicators (pass/warning/fail) for a model's metrics.

    Uses predefined thresholds for common metrics:
    - R-squared: green > 0.8, amber > 0.5, red <= 0.5
    - MAPE: green < 10%, amber < 25%, red >= 25%
    - MDA: green > 0.55, amber > 0.50, red <= 0.50
    """
    results = _load_results(job_id)
    stats = results.get("stats", [])

    model_stats = [
        s for s in stats if s.get("model_id") == model_id or s.get("wflow_id") == model_id
    ]
    if group:
        model_stats = [s for s in model_stats if s.get("group") == group]

    if not model_stats:
        raise HTTPException(status_code=404, detail=f"No statistics found for model '{model_id}'")

    traffic_metrics = []
    statuses = []

    for s in model_stats:
        metric_name = s.get("metric", "")
        value = s.get("value")
        split = s.get("split")

        if metric_name == "formula" or value is None:
            continue

        try:
            value = float(value)
        except (ValueError, TypeError):
            continue

        thresholds = _TRAFFIC_LIGHT_THRESHOLDS.get(metric_name)
        if thresholds is None:
            continue

        pass_thresh, warn_thresh, higher_is_better = thresholds

        # Skip metrics without absolute thresholds (RMSE/MAE are scale-dependent)
        if pass_thresh is None:
            continue

        if higher_is_better:
            if value >= pass_thresh:
                status = "pass"
            elif value >= warn_thresh:
                status = "warning"
            else:
                status = "fail"
        else:
            if value <= pass_thresh:
                status = "pass"
            elif value <= warn_thresh:
                status = "warning"
            else:
                status = "fail"

        statuses.append(status)
        traffic_metrics.append(
            TrafficLightMetric(
                metric=metric_name,
                value=round(value, 4),
                status=status,
                threshold_pass=pass_thresh,
                threshold_warning=warn_thresh,
                split=split,
            )
        )

    # Overall status: worst of all metrics
    if "fail" in statuses:
        overall = "fail"
    elif "warning" in statuses:
        overall = "warning"
    elif statuses:
        overall = "pass"
    else:
        overall = "warning"  # No thresholds matched

    return TrafficLightResponse(
        model_id=model_id,
        overall_status=overall,
        metrics=traffic_metrics,
    )


# ============================================================================
# Prediction Intervals
# ============================================================================


class PredictionIntervalsResponse(BaseModel):
    """Response with prediction interval data for plotting."""

    model_id: str
    dates: List[Optional[str]]
    pred: List[float]
    pred_lower: List[float]
    pred_upper: List[float]
    method: str  # "conformal", "residual_based", or "none"
    alpha: Optional[float] = None
    n_points: int = 0


@router.get("/{job_id}/prediction-intervals/{model_id}", response_model=PredictionIntervalsResponse)
def get_prediction_intervals(
    job_id: str,
    model_id: str,
    group: Optional[str] = None,
    split: Optional[str] = None,
    alpha: float = 0.05,
) -> PredictionIntervalsResponse:
    """
    Get prediction intervals for a model.

    Strategy:
    1. Conformal predictions: use .pred_lower/.pred_upper if available
    2. Residual-based: mean +/- z * std(residuals) as fallback
    """
    results = _load_results(job_id)

    # Strategy 1: Check conformal predictions
    conformal = results.get("conformal_predictions", [])
    if conformal:
        model_conformal = [
            c for c in conformal if c.get("model_id") == model_id or c.get("wflow_id") == model_id
        ]
        if group:
            model_conformal = [c for c in model_conformal if c.get("group") == group]
        if split:
            model_conformal = [c for c in model_conformal if c.get("split") == split]

        if model_conformal:
            dates = []
            pred = []
            pred_lower = []
            pred_upper = []

            for row in model_conformal:
                dates.append(str(row.get("date")) if row.get("date") is not None else None)
                pred_val = row.get(".pred", row.get("pred", row.get("fitted")))
                lower_val = row.get(".pred_lower", row.get("pred_lower"))
                upper_val = row.get(".pred_upper", row.get("pred_upper"))

                if pred_val is not None and lower_val is not None and upper_val is not None:
                    pred.append(float(pred_val))
                    pred_lower.append(float(lower_val))
                    pred_upper.append(float(upper_val))
                else:
                    # Skip rows with missing interval data
                    dates.pop()

            if pred:
                return PredictionIntervalsResponse(
                    model_id=model_id,
                    dates=dates,
                    pred=pred,
                    pred_lower=pred_lower,
                    pred_upper=pred_upper,
                    method="conformal",
                    alpha=results.get("metadata", {}).get("conformal_alpha", alpha),
                    n_points=len(pred),
                )

    # Strategy 2: Residual-based intervals from outputs
    outputs = results.get("outputs", [])
    model_outputs = [
        o for o in outputs if o.get("model_id") == model_id or o.get("wflow_id") == model_id
    ]
    if group:
        model_outputs = [o for o in model_outputs if o.get("group") == group]
    if split:
        model_outputs = [o for o in model_outputs if o.get("split") == split]

    if model_outputs:
        dates = []
        pred = []
        residuals = []

        for row in model_outputs:
            pred_val = row.get(".pred", row.get("pred", row.get("fitted")))
            resid_val = row.get("residuals", row.get("residual"))

            if pred_val is not None and not (isinstance(pred_val, float) and np.isnan(pred_val)):
                dates.append(str(row.get("date")) if row.get("date") is not None else None)
                pred.append(float(pred_val))
                if resid_val is not None and not (
                    isinstance(resid_val, float) and np.isnan(resid_val)
                ):
                    residuals.append(float(resid_val))

        if pred and residuals:
            from scipy.stats import norm

            z = norm.ppf(1 - alpha / 2)
            resid_std = float(np.std(residuals))
            pred_lower = [p - z * resid_std for p in pred]
            pred_upper = [p + z * resid_std for p in pred]

            return PredictionIntervalsResponse(
                model_id=model_id,
                dates=dates,
                pred=pred,
                pred_lower=pred_lower,
                pred_upper=pred_upper,
                method="residual_based",
                alpha=alpha,
                n_points=len(pred),
            )

    raise HTTPException(
        status_code=404,
        detail=f"No prediction data available for model '{model_id}'. "
        "Run workflow with conformal intervals enabled or ensure model outputs include predictions.",
    )


# ============================================================================
# Partial residuals (design matrix + component)
# ============================================================================

_PARTIAL_RESIDUAL_SAMPLE = 2000


class ComparePartialResidualsRequest(BaseModel):
    """One or more fitted models and an additive term."""

    job_id: str
    model_ids: List[str]
    term: Optional[str] = None
    split: str = "train"


class PartialResidualPoint(BaseModel):
    x: float
    partial_residual: float
    component: float


class PartialResidualPanel(BaseModel):
    model_id: str
    term: str = ""
    split: str
    n: int = 0
    n_available: int = 0
    sampled: bool = False
    points: List[PartialResidualPoint] = Field(default_factory=list)
    smoother_x: List[float] = Field(default_factory=list)
    smoother_y: List[float] = Field(default_factory=list)
    terms: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class ComparePartialResidualsResponse(BaseModel):
    term: str = ""
    split: str
    panels: List[PartialResidualPanel]


def _lookup_fitted(fitted: dict, model_id: str):
    if model_id in fitted:
        return fitted[model_id]
    prefix = "{0}__".format(model_id)
    matches = [value for key, value in fitted.items() if str(key).startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    return None


def _rows_for_split(wf_fit, split: str) -> pd.DataFrame:
    model_fit = wf_fit
    inner = getattr(wf_fit, "fit", None)
    if inner is not None and hasattr(inner, "fit_data"):
        model_fit = inner
    if split == "train":
        data = (getattr(model_fit, "fit_data", None) or {}).get("original_training_data")
        if data is None:
            data = getattr(wf_fit, "_raw_training_data", None)
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("Training rows are not stored on this fit.")
        return data
    evaluation = getattr(model_fit, "evaluation_data", None) or {}
    data = evaluation.get("original_test_data")
    if data is None:
        data = evaluation.get("test_data")
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError(
            "Test rows are not stored on this fit. Evaluate the workflow before requesting split='test'."
        )
    return data


def _panel_from_fit(wf_fit, model_id: str, term: Optional[str], split: str) -> PartialResidualPanel:
    try:
        data = _rows_for_split(wf_fit, split)
        frame = partial_residuals(wf_fit, data, term=None, split=split)
    except (NoAdditiveTermsError, ValueError, TypeError) as exc:
        return PartialResidualPanel(model_id=model_id, split=split, error=str(exc))

    terms = list(dict.fromkeys(frame["term"].tolist()))
    if term is not None and term not in terms:
        return PartialResidualPanel(
            model_id=model_id,
            split=split,
            terms=terms,
            error="Term '{0}' is not an additive term on this fit. Available terms: {1}.".format(
                term, ", ".join(terms)
            ),
        )
    chosen = term if term in terms else terms[0]
    subset = frame.loc[frame["term"] == chosen]
    n_available = int(len(subset))
    sampled = n_available > _PARTIAL_RESIDUAL_SAMPLE
    if sampled:
        subset = subset.sample(n=_PARTIAL_RESIDUAL_SAMPLE, random_state=0)
    points = [
        PartialResidualPoint(
            x=float(row.x),
            partial_residual=float(row.partial_residual),
            component=float(row.component),
        )
        for row in subset.itertuples(index=False)
    ]
    smooth_x, smooth_y = smoother_xy(
        [point.x for point in points],
        [point.partial_residual for point in points],
    )
    return PartialResidualPanel(
        model_id=model_id,
        term=chosen,
        split=split,
        n=len(points),
        n_available=n_available,
        sampled=sampled,
        points=points,
        smoother_x=smooth_x,
        smoother_y=smooth_y,
        terms=terms,
    )


@router.post("/partial-residuals", response_model=ComparePartialResidualsResponse)
def compare_partial_residuals(
    request: ComparePartialResidualsRequest,
) -> ComparePartialResidualsResponse:
    """Partial residuals for the named models on the named split.

    Points come from :func:`py_visualize.partial_residuals.partial_residuals`
    on the stored fit. ``n`` is the number of points returned; ``n_available``
    is the split size before the 2000-row sample.
    """
    if request.split not in ("train", "test"):
        raise HTTPException(status_code=422, detail="split must be 'train' or 'test'")
    if not request.model_ids:
        raise HTTPException(status_code=422, detail="model_ids must name at least one model")

    validate_safe_id(request.job_id, "job_id")
    fitted = _load_fitted_workflows(request.job_id)
    if not fitted:
        raise HTTPException(
            status_code=404,
            detail="No fitted workflow found for job '{0}'.".format(request.job_id),
        )

    panels = []
    for model_id in request.model_ids:
        wf_fit = _lookup_fitted(fitted, model_id)
        if wf_fit is None:
            panels.append(
                PartialResidualPanel(
                    model_id=model_id,
                    split=request.split,
                    error="No fitted workflow found for model '{0}'.".format(model_id),
                )
            )
            continue
        panels.append(_panel_from_fit(wf_fit, model_id, request.term, request.split))

    chosen_term = request.term or next((panel.term for panel in panels if panel.term), "")
    return ComparePartialResidualsResponse(term=chosen_term, split=request.split, panels=panels)


# ============================================================================
# SHAP over time (standard-path fits only)
# ============================================================================

_SHAP_SAMPLE = 200
_SHAP_PERIODS = ("observation", "day", "week", "month", "quarter", "year")
_SHAP_PERIOD_FREQ = {
    "day": "D",
    "week": "W",
    "month": "M",
    "quarter": "Q",
    "year": "Y",
}
_RESAMPLE_IMPORTANCE_HINT = "Use resample importance instead."
# (job_id, model_id, split, date_column) -> (n_available, n_rows, shap frame)
_shap_frame_cache = {}


class ShapTemporalRequest(BaseModel):
    """Per-row SHAP on one split, aggregated to mean absolute SHAP by period."""

    job_id: str
    model_ids: List[str]
    split: str = "train"
    period: str = "month"
    features: Optional[List[str]] = None
    date_column: Optional[str] = None


class ShapTemporalPoint(BaseModel):
    model_id: str
    feature: str
    period: str
    mean_abs_shap: float
    n: int


class ShapTemporalResponse(BaseModel):
    split: str
    period: str
    n_rows: int = 0
    n_available: int = 0
    sampled: bool = False
    features: List[str] = Field(default_factory=list)
    points: List[ShapTemporalPoint] = Field(default_factory=list)


def _model_type_of(wf_fit) -> str:
    spec = getattr(wf_fit, "spec", None)
    inner = getattr(wf_fit, "fit", None)
    if spec is None and inner is not None:
        spec = getattr(inner, "spec", None)
    return str(getattr(spec, "model_type", None) or "unknown")


def _shap_unavailable_detail(exc: BaseException, model_type: str) -> str:
    text = str(exc)
    if isinstance(exc, ImportError) or "not installed" in text.lower():
        return (
            "SHAP is not installed. Install the interpret extra "
            '(pip install -e ".[interpret]"). {0}'.format(_RESAMPLE_IMPORTANCE_HINT)
        )
    lowered = text.lower()
    if "bayesian" in lowered or "pymc" in lowered:
        return "SHAP is not available for Bayesian engines such as {0}. {1}".format(
            model_type, _RESAMPLE_IMPORTANCE_HINT
        )
    return "SHAP is not available for raw-path time-series engines such as {0}. {1}".format(
        model_type, _RESAMPLE_IMPORTANCE_HINT
    )


def _with_date_column(data: pd.DataFrame, date_column: Optional[str]) -> pd.DataFrame:
    frame = data.copy()
    if "date" in frame.columns and not frame["date"].isna().all():
        return frame
    chosen = date_column if date_column and date_column in frame.columns else None
    if chosen is None:
        for column in frame.columns:
            if pd.api.types.is_datetime64_any_dtype(frame[column]):
                chosen = column
                break
    if chosen is not None and chosen != "date":
        frame["date"] = frame[chosen]
    return frame


def _aggregate_abs_shap(shap_df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Mean |SHAP| per feature per period. ``period='observation'`` keeps each row."""
    frame = shap_df.copy()
    if "abs_shap" not in frame.columns:
        frame["abs_shap"] = frame["shap_value"].abs()
    if period == "observation":
        frame["_period"] = frame["observation_id"].map(
            lambda value: str(int(value)) if pd.notna(value) else ""
        )
    else:
        if "date" not in frame.columns or frame["date"].isna().all():
            raise ValueError("This split has no date column, so period must be 'observation'.")
        dates = pd.to_datetime(frame["date"], errors="coerce")
        frame["_period"] = dates.dt.to_period(_SHAP_PERIOD_FREQ[period]).astype(str)
        frame.loc[dates.isna(), "_period"] = "unknown"
    grouped = (
        frame.groupby(["variable", "_period"], sort=False)["abs_shap"]
        .agg(["mean", "count"])
        .reset_index()
    )
    grouped.columns = ["feature", "period", "mean_abs_shap", "n"]
    return grouped


def _explain_split(job_id: str, model_id: str, wf_fit, split: str, date_column: Optional[str]):
    data = _with_date_column(_rows_for_split(wf_fit, split), date_column)
    n_available = int(len(data))
    sampled = n_available > _SHAP_SAMPLE
    if sampled:
        data = data.sample(n=_SHAP_SAMPLE, random_state=0)
    cache_key = (job_id, model_id, split, date_column or "")
    cached = _shap_frame_cache.get(cache_key)
    if cached is not None and cached[0] == n_available:
        return cached[1], cached[2], n_available, sampled
    shap_df = wf_fit.explain(data, check_additivity=False)
    _shap_frame_cache[cache_key] = (n_available, len(data), shap_df)
    return len(data), shap_df, n_available, sampled


@router.post("/shap-temporal", response_model=ShapTemporalResponse)
def compare_shap_temporal(request: ShapTemporalRequest) -> ShapTemporalResponse:
    """Mean absolute SHAP by period for the named models and split.

    Only the rows of ``split`` are explained. When that split is longer than
    200 rows, a fixed sample of 200 is explained and ``sampled`` is true.
    ``n_rows`` is the number of rows explained; ``n_available`` is the split
    size before sampling. Raw-path, Bayesian, and missing-shap fits answer
    422 and point at What-If resample importance.
    """
    if request.split not in ("train", "test"):
        raise HTTPException(status_code=422, detail="split must be 'train' or 'test'")
    if request.period not in _SHAP_PERIODS:
        raise HTTPException(
            status_code=422,
            detail="period must be one of {0}".format(", ".join(_SHAP_PERIODS)),
        )
    if not request.model_ids:
        raise HTTPException(status_code=422, detail="model_ids must name at least one model")

    validate_safe_id(request.job_id, "job_id")
    fitted = _load_fitted_workflows(request.job_id)
    if not fitted:
        raise HTTPException(
            status_code=404,
            detail="No fitted workflow found for job '{0}'.".format(request.job_id),
        )

    points = []
    features = []
    n_rows = 0
    n_available = 0
    sampled = False
    for model_id in request.model_ids:
        wf_fit = _lookup_fitted(fitted, model_id)
        if wf_fit is None:
            raise HTTPException(
                status_code=404,
                detail="No fitted workflow found for model '{0}'.".format(model_id),
            )
        model_type = _model_type_of(wf_fit)
        try:
            explained, shap_df, available, did_sample = _explain_split(
                request.job_id, model_id, wf_fit, request.split, request.date_column
            )
            aggregated = _aggregate_abs_shap(shap_df, request.period)
        except (ImportError, NotImplementedError) as exc:
            raise HTTPException(
                status_code=422, detail=_shap_unavailable_detail(exc, model_type)
            ) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        n_rows = explained
        n_available = available
        sampled = did_sample
        for row in aggregated.itertuples(index=False):
            feature = str(row.feature)
            if feature not in features:
                features.append(feature)
            if request.features and feature not in request.features:
                continue
            points.append(
                ShapTemporalPoint(
                    model_id=model_id,
                    feature=feature,
                    period=str(row.period),
                    mean_abs_shap=float(row.mean_abs_shap),
                    n=int(row.n),
                )
            )

    return ShapTemporalResponse(
        split=request.split,
        period=request.period,
        n_rows=n_rows,
        n_available=n_available,
        sampled=sampled,
        features=features,
        points=points,
    )
